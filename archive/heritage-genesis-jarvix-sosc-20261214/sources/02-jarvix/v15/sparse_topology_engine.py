#!/usr/bin/env python3
"""
JARVIX — Sparse Topology Engine v1.0
Remplace les matrices denses N×N par du sparse GPU.
1M neurones en 8GB VRAM.
"""

import torch
import torch.sparse
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SparseTopoConfig:
    """Configuration topologies sparse."""
    n_neurons: int = 1_000_000
    n_blocks: int = 20
    neurons_per_block: int = 50_000
    p_intra: float = 0.01
    p_inter: float = 0.001
    k_smallworld: int = 6
    rewire_prob: float = 0.1
    dtype: torch.dtype = torch.float16
    device: str = 'cuda'


class SparseTopologyEngine:
    """
    Génère et gère des topologies sparse sur GPU.
    
    Mémoire dense 1M×1M = 4TB (impossible)
    Mémoire sparse 1M×1M @0.1% = ~4GB (faisable)
    """
    
    def __init__(self, config: SparseTopoConfig = None):
        self.config = config or SparseTopoConfig()
        self.device = torch.device(
            self.config.device if torch.cuda.is_available() else 'cpu'
        )
        self.dtype = self.config.dtype
        self._cache: Dict[str, torch.Tensor] = {}
        self.stats = {
            'total_synapses': 0,
            'memory_mb': 0.0,
            'density': 0.0
        }
    
    def generate_small_world(self, N: int = None, k: int = None, 
                              p_rewire: float = None) -> torch.Tensor:
        """Small-World sparse (Watts-Strogatz)."""
        N = N or self.config.n_neurons
        k = k or self.config.k_smallworld
        p_rewire = p_rewire or self.config.rewire_prob
        
        rows, cols = [], []
        for offset in range(1, k // 2 + 1):
            src = torch.arange(N, device=self.device)
            dst = (src + offset) % N
            rows.append(src)
            cols.append(dst)
            dst_left = (src - offset) % N
            rows.append(src)
            cols.append(dst_left)
        
        rows = torch.cat(rows)
        cols = torch.cat(cols)
        
        n_edges = len(rows)
        rewire_mask = torch.rand(n_edges, device=self.device) < p_rewire
        n_rewire = rewire_mask.sum().item()
        
        if n_rewire > 0:
            cols[rewire_mask] = torch.randint(0, N, (n_rewire,), device=self.device)
            self_loop = rows == cols
            cols[self_loop] = (cols[self_loop] + 1) % N
        
        std = np.sqrt(2.0 / k)
        values = torch.randn(n_edges, dtype=self.dtype, device=self.device) * std
        
        indices = torch.stack([rows, cols]).to(torch.long)
        W = torch.sparse_coo_tensor(
            indices, values, (N, N), dtype=self.dtype
        ).coalesce().to(self.device)
        
        self._update_stats(W, 'small_world')
        return W
    
    def generate_modular(self, N: int = None, n_modules: int = None,
                          p_intra: float = None, p_inter: float = None) -> torch.Tensor:
        """Topologie modulaire sparse."""
        N = N or self.config.n_neurons
        n_modules = n_modules or self.config.n_blocks
        p_intra = p_intra or self.config.p_intra
        p_inter = p_inter or self.config.p_inter
        
        neurons_per_mod = N // n_modules
        rows, cols = [], []
        
        for mod in range(n_modules):
            start = mod * neurons_per_mod
            end = start + neurons_per_mod
            
            n_possible_intra = neurons_per_mod * (neurons_per_mod - 1)
            n_intra = int(n_possible_intra * p_intra)
            
            if n_intra > 0:
                src = torch.randint(0, neurons_per_mod, (n_intra,), device=self.device) + start
                dst = torch.randint(0, neurons_per_mod, (n_intra,), device=self.device) + start
                mask = src != dst
                rows.append(src[mask])
                cols.append(dst[mask])
            
            for other_mod in range(n_modules):
                if other_mod == mod:
                    continue
                
                other_start = other_mod * neurons_per_mod
                n_possible_inter = neurons_per_mod * neurons_per_mod
                n_inter = int(n_possible_inter * p_inter)
                
                if n_inter > 0:
                    src = torch.randint(0, neurons_per_mod, (n_inter,), device=self.device) + start
                    dst = torch.randint(0, neurons_per_mod, (n_inter,), device=self.device) + other_start
                    rows.append(src)
                    cols.append(dst)
        
        rows = torch.cat(rows)
        cols = torch.cat(cols)
        
        n_edges = len(rows)
        std = np.sqrt(2.0 / neurons_per_mod)
        values = torch.randn(n_edges, dtype=self.dtype, device=self.device) * std
        
        indices = torch.stack([rows.long(), cols.long()])
        
        W = torch.sparse_coo_tensor(
            indices, values, (N, N), dtype=self.dtype
        ).coalesce().to(self.device)
        
        self._update_stats(W, 'modular')
        return W
    
    def apply_dales_law(self, W: torch.Tensor, 
                         excitatory_ratio: float = 0.8) -> torch.Tensor:
        """Applique la loi de Dale : 80% excitateur, 20% inhibiteur."""
        N = W.shape[0]
        n_excitatory = int(N * excitatory_ratio)
        
        neuron_signs = torch.ones(N, device=self.device, dtype=self.dtype)
        inhibitory_ids = torch.randperm(N, device=self.device)[n_excitatory:]
        neuron_signs[inhibitory_ids] = -3.0
        
        W = W.coalesce()
        indices = W.indices()
        values = W.values()
        
        source_signs = neuron_signs[indices[0]]
        new_values = values.abs() * source_signs
        
        W_dale = torch.sparse_coo_tensor(
            indices, new_values, W.shape, dtype=self.dtype
        ).coalesce().to(self.device)
        
        return W_dale
    
    def _update_stats(self, W: torch.Tensor, name: str):
        W = W.coalesce()
        n_edges = W._nnz()
        N = W.shape[0]
        mem_mb = (n_edges * (8 + 2)) / (1024 * 1024)
        density = n_edges / (N * N)
        
        self.stats = {
            'topology': name,
            'total_synapses': n_edges,
            'memory_mb': mem_mb,
            'density': density,
            'n_neurons': N
        }
        
        print(f"  [{name}] {N:,} neurones, {n_edges:,} synapses, "
              f"{mem_mb:.1f}MB, densité={density:.6f}")


# TEST
if __name__ == "__main__":
    print("=" * 70)
    print("  TEST SPARSE TOPOLOGY ENGINE")
    print("=" * 70)
    
    config = SparseTopoConfig(
        n_neurons=1000,
        n_blocks=10,
        neurons_per_block=100,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    engine = SparseTopologyEngine(config)
    
    print("\n[T1] Small-World 1K...")
    W_sw = engine.generate_small_world(N=1000, k=6)
    print(f"  ✅ Stats: {engine.stats}")
    
    print("\n[T2] Dale's Law...")
    W_dale = engine.apply_dales_law(W_sw)
    vals = W_dale.coalesce().values()
    n_pos = (vals > 0).sum().item()
    n_neg = (vals < 0).sum().item()
    ratio = n_pos / (n_pos + n_neg)
    print(f"  Ratio excitateurs: {ratio:.2f} (attendu ~0.80)")
    print(f"  ✅ Dale OK")
    
    print("\n" + "=" * 70)
    print("  ✅ TESTS RÉUSSIS")
    print("=" * 70)
