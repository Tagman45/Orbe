#!/usr/bin/env python3
"""
JARVIX — Dynamic Thalamus GPU v1.0
Routage adaptatif inter-modules basé sur l'activité.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import time


@dataclass
class ThalamusConfig:
    """Configuration du thalamus."""
    n_modules: int = 20
    neurons_per_module: int = 50_000
    n_channels: int = 8
    gate_threshold: float = 0.3
    plasticity_rate: float = 0.01
    decay: float = 0.95
    dtype: torch.dtype = torch.float16
    device: str = 'cuda'


class ThalamicGate(torch.nn.Module):
    """Gate thalamique pour un canal de communication."""
    
    def __init__(self, n_modules: int, dtype=torch.float16, device='cuda'):
        super().__init__()
        self.n_modules = n_modules
        self.device = device
        
        self.gate_weights = torch.nn.Parameter(
            torch.randn(n_modules, n_modules, dtype=torch.float32, device=device) * 0.1
        )
        
        self.gate_bias = torch.nn.Parameter(
            torch.full((n_modules, n_modules), -0.5, 
                       dtype=torch.float32, device=device)
        )
        
        self.activity_trace = torch.zeros(
            n_modules, dtype=torch.float32, device=device
        )
    
    def forward(self, module_activities: torch.Tensor) -> torch.Tensor:
        """Calcule les gates de communication."""
        co_activity = torch.outer(module_activities, module_activities)
        raw_gate = self.gate_weights * co_activity + self.gate_bias
        gates = torch.sigmoid(raw_gate)
        gates = gates * (1 - torch.eye(self.n_modules, device=self.device))
        
        self.activity_trace = 0.95 * self.activity_trace + 0.05 * module_activities.detach()
        
        return gates


class DynamicThalamus:
    """Thalamus dynamique GPU."""
    
    def __init__(self, config: ThalamusConfig = None):
        self.config = config or ThalamusConfig()
        self.device = torch.device(
            self.config.device if torch.cuda.is_available() else 'cpu'
        )
        
        n_mod = self.config.n_modules
        npb = self.config.neurons_per_module
        
        self.gates = [
            ThalamicGate(n_mod, device=self.device)
            for _ in range(self.config.n_channels)
        ]
        
        self.feature_dim = 64
        self.comm_buffers = torch.zeros(
            self.config.n_channels, n_mod, self.feature_dim,
            dtype=torch.float32, device=self.device
        )
        
        # Compresseurs : [n_mod, feature_dim, npb] pour mv(W.t(), x)
        self.compressors = torch.randn(
            n_mod, self.feature_dim, npb,
            dtype=torch.float16, device=self.device
        ) * np.sqrt(2.0 / npb)
        
        # Décompresseurs : [n_mod, npb, feature_dim] pour mv(W, x)
        self.decompressors = torch.randn(
            n_mod, npb, self.feature_dim,
            dtype=torch.float16, device=self.device
        ) * np.sqrt(2.0 / self.feature_dim)
        
        self.channel_attention = torch.ones(
            self.config.n_channels, device=self.device
        ) / self.config.n_channels
        
        self.neuromodulators = {
            'dopamine': 1.0,
            'serotonin': 1.0,
            'norepinephrine': 1.0,
            'acetylcholine': 1.0
        }
        
        self.routing_history = []
        self.stats = {
            'total_routes': 0,
            'gates_open': 0,
            'avg_gate_value': 0.0,
            'dominant_channel': 0
        }
    
    def route(self, module_spikes: Dict[int, torch.Tensor],
              reward: float = 0.0) -> Dict[int, torch.Tensor]:
        """Route les spikes entre modules via le thalamus."""
        n_mod = self.config.n_modules
        
        module_activities = torch.zeros(n_mod, device=self.device)
        module_features = torch.zeros(
            n_mod, self.feature_dim, 
            dtype=torch.float32, device=self.device
        )
        
        for mod_id, spikes in module_spikes.items():
            if mod_id >= n_mod:
                continue
            
            activity = spikes.float().mean()
            module_activities[mod_id] = activity
            
            compressed = torch.mv(
                self.compressors[mod_id].float(),
                spikes.float()
            )
            module_features[mod_id] = compressed
        
        all_gates = []
        for ch, gate in enumerate(self.gates):
            g = gate(module_activities)
            g = self._apply_neuromodulation(g, ch)
            all_gates.append(g)
        
        gates_tensor = torch.stack(all_gates)
        
        for ch in range(self.config.n_channels):
            routed = torch.mm(all_gates[ch], module_features)
            self.comm_buffers[ch] = routed
        
        attn = self.channel_attention.view(-1, 1, 1)
        combined = (self.comm_buffers * attn).sum(dim=0)
        
        thalamic_input = {}
        
        for mod_id in range(n_mod):
            signal = torch.mv(
                self.decompressors[mod_id].float(),
                combined[mod_id]
            )
            
            if signal.abs().max() > 0:
                signal = signal / signal.abs().max() * module_activities[mod_id]
            
            thalamic_input[mod_id] = signal.to(self.config.dtype)
        
        if reward != 0.0:
            self._update_plasticity(gates_tensor, module_activities, reward)
        
        avg_gate = gates_tensor.mean().item()
        gates_open = (gates_tensor > self.config.gate_threshold).sum().item()
        
        self.stats.update({
            'total_routes': self.stats['total_routes'] + 1,
            'gates_open': gates_open,
            'avg_gate_value': avg_gate,
            'dominant_channel': self.channel_attention.argmax().item(),
        })
        
        return thalamic_input
    
    def _apply_neuromodulation(self, gates: torch.Tensor, 
                                channel: int) -> torch.Tensor:
        """Applique les neuromodulateurs aux gates."""
        da = self.neuromodulators['dopamine']
        se = self.neuromodulators['serotonin']
        ne = self.neuromodulators['norepinephrine']
        
        if da > 1.2:
            gates = gates + (da - 1.0) * 0.1
        
        if se < 0.8:
            threshold = 0.3 * (1.0 / max(se, 0.1))
            gates = gates * (gates > threshold).float()
        
        if ne > 1.2:
            gates = torch.pow(gates, 1.0 / ne)
        
        return gates.clamp(0, 1)
    
    def set_neuromodulator(self, name: str, value: float):
        """Set un neuromodulateur (0.0 à 3.0)."""
        if name in self.neuromodulators:
            self.neuromodulators[name] = max(0.0, min(3.0, value))
    
    def _update_plasticity(self, gates: torch.Tensor,
                           activities: torch.Tensor, reward: float):
        """Plasticité hebbienne modulée par la récompense."""
        lr = self.config.plasticity_rate
        
        for ch, gate_module in enumerate(self.gates):
            with torch.no_grad():
                gate_vals = gates[ch]
                co_act = torch.outer(activities, activities)
                delta = lr * reward * co_act * gate_vals
                gate_module.gate_weights.data += delta
                gate_module.gate_weights.data.clamp_(-5, 5)


# TEST
if __name__ == "__main__":
    print("=" * 70)
    print("  TEST DYNAMIC THALAMUS")
    print("=" * 70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    config = ThalamusConfig(
        n_modules=10,
        neurons_per_module=100,
        n_channels=4,
        device=device
    )
    
    thalamus = DynamicThalamus(config)
    
    print("\n[T1] Routage basique...")
    spikes = {}
    for i in range(10):
        spikes[i] = torch.rand(100, device=device, dtype=torch.float16)
    
    output = thalamus.route(spikes)
    assert len(output) == 10
    assert output[0].shape == (100,)
    print(f"  ✅ Routage OK | Gates open: {thalamus.stats['gates_open']}")
    
    print("\n[T2] Neuromodulation...")
    thalamus.set_neuromodulator('dopamine', 2.0)
    output_da = thalamus.route(spikes)
    gates_da = thalamus.stats['gates_open']
    print(f"  Dopamine haute → {gates_da} gates ouvertes")
    print(f"  ✅ Neuromodulation OK")
    
    print("\n" + "=" * 70)
    print("  ✅ TESTS RÉUSSIS")
    print("=" * 70)
