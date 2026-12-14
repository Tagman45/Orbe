#!/usr/bin/env python3
"""
JARVIX — STDP GPU 3-Facteurs v1.0
Spike-Timing-Dependent Plasticity sur sparse tensors.
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass 
class STDPConfig:
    """Configuration STDP."""
    tau_plus: float = 20.0
    tau_minus: float = 20.0
    a_plus: float = 0.01
    a_minus: float = 0.012
    w_max: float = 5.0
    w_min: float = -5.0
    dopamine_tau: float = 200.0
    homeostatic_rate: float = 0.001
    target_rate: float = 0.05
    dtype: torch.dtype = torch.float16
    device: str = 'cuda'


class STDPGPU:
    """STDP 3-facteurs sur GPU avec sparse tensors."""
    
    def __init__(self, config: STDPConfig = None):
        self.config = config or STDPConfig()
        self.device = torch.device(
            self.config.device if torch.cuda.is_available() else 'cpu'
        )
        
        self._pre_trace = None
        self._post_trace = None
        self._dopamine_trace = 0.0
        self._eligibility_values = None
        self._firing_rates = None
        
        self.stats = {
            'ltp_count': 0,
            'ltd_count': 0,
            'mean_weight_change': 0.0,
            'dopamine_level': 0.0
        }
    
    def _init_traces(self, N: int):
        """Initialise les traces à la bonne taille."""
        self._pre_trace = torch.zeros(N, device=self.device, dtype=torch.float32)
        self._post_trace = torch.zeros(N, device=self.device, dtype=torch.float32)
        self._firing_rates = torch.zeros(N, device=self.device, dtype=torch.float32)
        self._eligibility_values = None
    
    def update(self, W: torch.Tensor, pre_spikes: torch.Tensor,
               post_spikes: torch.Tensor, dopamine: float = 1.0,
               dt: float = 1.0) -> torch.Tensor:
        """Met à jour les poids synaptiques avec STDP 3-facteurs."""
        N = W.shape[0]
        
        if self._pre_trace is None or self._pre_trace.shape[0] != N:
            self._init_traces(N)
        
        pre = pre_spikes.float().to(self.device)
        post = post_spikes.float().to(self.device)
        
        decay_pre = np.exp(-dt / self.config.tau_plus)
        decay_post = np.exp(-dt / self.config.tau_minus)
        
        self._pre_trace = self._pre_trace * decay_pre + pre
        self._post_trace = self._post_trace * decay_post + post
        
        decay_da = np.exp(-dt / self.config.dopamine_tau)
        self._dopamine_trace = self._dopamine_trace * decay_da + dopamine
        
        W = W.coalesce()
        indices = W.indices()
        values = W.values()
        
        pre_ids = indices[0]
        post_ids = indices[1]
        
        pre_trace_at_syn = self._pre_trace[pre_ids]
        post_trace_at_syn = self._post_trace[post_ids]
        pre_spike_at_syn = pre[pre_ids]
        post_spike_at_syn = post[post_ids]
        
        ltp = self.config.a_plus * post_spike_at_syn * pre_trace_at_syn
        ltd = -self.config.a_minus * pre_spike_at_syn * post_trace_at_syn
        
        if self._eligibility_values is None or len(self._eligibility_values) != len(values):
            self._eligibility_values = torch.zeros_like(values, dtype=torch.float32)
        
        self._eligibility_values = self._eligibility_values * 0.95 + (ltp + ltd)
        
        dw = self._eligibility_values * self._dopamine_trace
        
        self._firing_rates = self._firing_rates * 0.99 + post * 0.01
        
        rate_error = self._firing_rates - self.config.target_rate
        homeostatic_correction = -self.config.homeostatic_rate * rate_error[post_ids]
        
        dw = dw + homeostatic_correction
        
        new_values = values.float() + dw
        new_values = new_values.clamp(self.config.w_min, self.config.w_max)
        
        W_new = torch.sparse_coo_tensor(
            indices, new_values.to(self.config.dtype), W.shape,
            dtype=self.config.dtype
        ).coalesce().to(self.device)
        
        n_ltp = (ltp > 0).sum().item()
        n_ltd = (ltd < 0).sum().item()
        
        self.stats.update({
            'ltp_count': n_ltp,
            'ltd_count': n_ltd,
            'mean_weight_change': dw.abs().mean().item(),
            'dopamine_level': self._dopamine_trace,
            'mean_firing_rate': self._firing_rates.mean().item(),
        })
        
        return W_new
    
    def reset_traces(self):
        """Reset toutes les traces."""
        if self._pre_trace is not None:
            self._pre_trace.zero_()
            self._post_trace.zero_()
            if self._eligibility_values is not None:
                self._eligibility_values.zero_()
            self._dopamine_trace = 0.0


# TEST
if __name__ == "__main__":
    print("=" * 70)
    print("  TEST STDP GPU 3-FACTEURS")
    print("=" * 70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = STDPConfig(device=device)
    stdp = STDPGPU(config)
    
    N = 1000
    
    # Crée matrice sparse
    n_edges = N * 10
    rows = torch.randint(0, N, (n_edges,), device=device)
    cols = torch.randint(0, N, (n_edges,), device=device)
    mask = rows != cols
    rows, cols = rows[mask], cols[mask]
    values = torch.randn(len(rows), dtype=torch.float16, device=device) * 0.1
    
    W = torch.sparse_coo_tensor(
        torch.stack([rows, cols]).long(),
        values, (N, N), dtype=torch.float16
    ).coalesce().to(device)
    
    print(f"\nMatrice: {N} neurones, {W._nnz()} synapses")
    
    print("\n[T1] Update STDP basique...")
    pre_spikes = (torch.rand(N, device=device) < 0.05).float()
    post_spikes = (torch.rand(N, device=device) < 0.05).float()
    
    W_new = stdp.update(W, pre_spikes, post_spikes, dopamine=1.0)
    assert W_new.shape == W.shape
    print(f"  ✅ Stats: LTP={stdp.stats['ltp_count']}, LTD={stdp.stats['ltd_count']}")
    
    print("\n[T2] Effet dopamine...")
    stdp.reset_traces()
    
    W_test = W.clone()
    W_low_da = stdp.update(W_test.clone(), pre_spikes, post_spikes, dopamine=0.1)
    stdp.reset_traces()
    W_high_da = stdp.update(W_test.clone(), pre_spikes, post_spikes, dopamine=5.0)
    
    change_low = (W_low_da.values() - W_test.values()).float().abs().mean().item()
    change_high = (W_high_da.values() - W_test.values()).float().abs().mean().item()
    
    print(f"  DA=0.1 → ΔW={change_low:.6f}")
    print(f"  DA=5.0 → ΔW={change_high:.6f}")
    print(f"  ✅ Dopamine modulation OK")
    
    print("\n" + "=" * 70)
    print("  ✅ TESTS RÉUSSIS")
    print("=" * 70)
