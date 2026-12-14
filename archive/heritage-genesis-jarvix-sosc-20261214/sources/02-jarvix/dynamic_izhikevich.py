#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX v11.0 — DYNAMIC IZHIKEVICH

Izhikevich avec Homéostasie pour Criticalité.

24 patterns de Izhikevich (2003) avec ajustement dynamique :
  - V_th (seuil effectif)
  - I_bg (background current)
  - noise_scale (bruit)
  - p_inhib (inhibition)
  - input_duty (input pulsé)

Usage :
    from multi_snn.dynamic_izhikevich import DynamicIzhikevich
    
    snn = DynamicIzhikevich(n_neurons=500, pattern='RS')  # Regular Spiking
    spikes, FR, Fano, avalanches = snn.step(I_ext)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional


class DynamicIzhikevich(nn.Module):
    """
    Izhikevich Dynamique avec Homéostasie.
    
    Patterns supportés (Izhikevich 2003) :
      - RS  : Regular Spiking (excitateur)
      - FS  : Fast Spiking (inhibiteur)
      - CH  : Chattering (bursts)
      - IB  : Intrinsically Bursting
      - LTS : Low-Threshold Spiking
      - TC  : Thalamo-Cortical
      - RZ  : Resonator
    """
    
    # Paramètres Izhikevich par pattern (a, b, c, d)
    PATTERNS = {
        'RS' : {'a': 0.02, 'b': 0.2,  'c': -65.0, 'd': 8.0},    # Regular Spiking
        'FS' : {'a': 0.1,  'b': 0.2,  'c': -65.0, 'd': 2.0},    # Fast Spiking
        'CH' : {'a': 0.02, 'b': 0.2,  'c': -50.0, 'd': 2.0},    # Chattering
        'IB' : {'a': 0.02, 'b': 0.2,  'c': -55.0, 'd': 4.0},    # Intrinsically Bursting
        'LTS': {'a': 0.02, 'b': 0.2,  'c': -56.0, 'd': 5.0},    # Low-Threshold Spiking
        'TC' : {'a': 0.02, 'b': 0.25, 'c': -65.0, 'd': 0.5},    # Thalamo-Cortical
        'RZ' : {'a': 0.1,  'b': 0.26, 'c': -65.0, 'd': 2.0},    # Resonator
    }
    
    def __init__(
        self,
        n_neurons: int = 500,
        device: str = 'cuda',
        pattern: str = 'RS',
        I_bg: float = 12.0,      # ✅ AUGMENTÉ (vs 8.0) — Pour activité Izhikevich
        noise_scale: float = 20.0, # ✅ AUGMENTÉ (vs 15.0) — Pour variabilité
        p_inhib: float = 0.2,
        input_duty: float = 0.10,
    ):
        super().__init__()
        
        self.n = n_neurons
        self.device = torch.device(device)
        self.pattern = pattern.upper()
        
        # Vérifier pattern
        if self.pattern not in self.PATTERNS:
            raise ValueError(f"Pattern '{pattern}' inconnu. Choix : {list(self.PATTERNS.keys())}")
        
        # Paramètres Izhikevich (FIXES)
        params = self.PATTERNS[self.pattern]
        self.a = params['a']
        self.b = params['b']
        self.c = params['c']
        self.d = params['d']
        self.dt = 0.1  # ms
        
        # Variables d'état
        self.v = torch.full((n_neurons,), -65.0, device=self.device)  # Voltage
        self.u = torch.zeros(n_neurons, device=self.device)           # Recovery
        self.spikes = torch.zeros(n_neurons, device=self.device)
        
        # Paramètres HOMÉOSTATIQUES (ajustables) — TENSORS pour clamp
        self.V_th = torch.tensor(-50.0, device=self.device)  # Seuil effectif
        self.I_bg = torch.tensor(I_bg, device=self.device)   # Background
        self.noise_scale = torch.tensor(noise_scale, device=self.device)  # Bruit
        self.p_inhib = torch.tensor(p_inhib, device=self.device)  # Inhibition
        self.input_duty = input_duty  # Float (pas besoin de tensor)
        
        # Objectifs homéostasie
        self.FR_target = 0.10       # 10%
        self.Fano_target = 2.0      # Non-Poisson
        self.target_avalanches = 15 # par 100 steps
        
        # Tracking
        self.prev_FR = 0.0
        self.avalanches = 0
        self.spike_history = torch.zeros(100, n_neurons, device=self.device)
        self.history_idx = 0
        
        # Learning rates (plus lents que LIF — Izhikevich plus stable)
        self.k_V_th = 0.008
        self.k_I = 0.03
        self.k_noise = 0.008
        self.k_inhib = 0.01
    
    def step(self, I_ext_base: torch.Tensor) -> Tuple[torch.Tensor, float, float, int]:
        """
        Une étape Izhikevich avec homéostasie.
        
        Équations :
          dv/dt = 0.04v² + 5v + 140 - u + I
          du/dt = a(bv - u)
          if v >= V_th: v = c, u = u + d
        
        Args :
            I_ext_base : Input externe de base
        
        Returns :
            spikes, FR, Fano, avalanches
        """
        # 1. Input pulsé (10% du temps)
        mask = (torch.rand(self.n, device=self.device) < self.input_duty).float()
        I_ext = I_ext_base * mask * self.I_bg
        
        # 2. Bruit (clampé pour stabilité)
        noise = torch.clamp(torch.randn(self.n, device=self.device), -3, 3) * self.noise_scale
        
        # 3. Inhibition (sur fraction p_inhib)
        inhib_mask = torch.rand(self.n, device=self.device) < self.p_inhib
        I_inhib = torch.zeros(self.n, device=self.device)
        I_inhib[inhib_mask] = -3.0  # Hyperpolarisation
        
        # 4. Courant total
        I_total = I_ext + noise + I_inhib
        
        # 5. Équations Izhikevich (Euler)
        dv = (0.04 * self.v**2 + 5*self.v + 140 - self.u + I_total) * self.dt
        du = (self.a * (self.b * self.v - self.u)) * self.dt
        
        self.v += dv
        self.u += du
        
        # 6. Détection spikes (seuil effectif ajustable)
        self.spikes = (self.v >= self.V_th).float()
        
        # Reset après spike
        self.v[self.spikes.bool()] = self.c
        self.u[self.spikes.bool()] += self.d
        
        # 7. Mesures
        FR = self.spikes.float().mean()
        
        # Fano sur historique
        self.spike_history[self.history_idx] = self.spikes
        self.history_idx = (self.history_idx + 1) % 100
        
        mean_spikes = self.spike_history.mean()
        if mean_spikes > 1e-6:
            Fano = self.spike_history.var() / mean_spikes
        else:
            Fano = 1.0
        
        # 8. Détection avalanches
        if FR >= 0.01 and self.prev_FR < 0.01:
            self.avalanches += 1
        self.prev_FR = FR
        
        # Reset périodique (tous les 100 steps)
        if self.history_idx == 0:
            self.avalanches = 0
        
        # 9. Ajustements homéostatiques
        fr_error = FR - self.FR_target
        aval_error = self.avalanches - self.target_avalanches
        
        # V_th ajustable
        self.V_th += self.k_V_th * fr_error + 0.003 * aval_error
        self.V_th = self.V_th.clamp(-55.0, -40.0)
        
        # I_bg ajustable
        self.I_bg += self.k_I * (self.FR_target - FR)
        self.I_bg = self.I_bg.clamp(3.0, 15.0)
        
        # noise_scale ajustable
        self.noise_scale += self.k_noise * (self.Fano_target - Fano)
        self.noise_scale = self.noise_scale.clamp(5.0, 25.0)
        
        # p_inhib ajustable
        self.p_inhib += self.k_inhib * (Fano - self.Fano_target)
        self.p_inhib = self.p_inhib.clamp(0.05, 0.50)
        
        return (
            self.spikes.clone(),
            FR,
            Fano,
            self.avalanches,
        )
    
    def get_criticality_score(self) -> float:
        """Score de criticalité (0-100%)"""
        FR = self.spikes.float().mean()
        mean_spikes = self.spike_history.mean()
        Fano = self.spike_history.var() / mean_spikes if mean_spikes > 1e-6 else 1.0
        avalanche_rate = self.avalanches / 100 * 100
        
        score = 0.0
        
        # FR (33 pts)
        if 0.05 <= FR <= 0.15:
            score += 33.0
        else:
            score += max(0, 33.0 - abs(FR - 0.10) * 300)
        
        # Fano (33 pts)
        if 1.0 <= Fano <= 3.0:
            score += 33.0
        else:
            score += max(0, 33.0 - abs(Fano - 2.0) * 15)
        
        # Avalanches (34 pts)
        if 10 <= avalanche_rate <= 20:
            score += 34.0
        else:
            score += max(0, 34.0 - abs(avalanche_rate - 15) * 3)
        
        return score
    
    def info(self) -> Dict:
        """Informations sur le modèle"""
        return {
            'model': 'Izhikevich',
            'pattern': self.pattern,
            'n_neurons': self.n,
            'V_th': self.V_th.item() if isinstance(self.V_th, torch.Tensor) else self.V_th,
            'I_bg': self.I_bg.item() if isinstance(self.I_bg, torch.Tensor) else self.I_bg,
            'noise_scale': self.noise_scale.item() if isinstance(self.noise_scale, torch.Tensor) else self.noise_scale,
            'p_inhib': self.p_inhib.item() if isinstance(self.p_inhib, torch.Tensor) else self.p_inhib,
            'criticality_score': self.get_criticality_score(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# TEST RAPIDE
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*80)
    print("  JARVIX v11.0 — TEST DYNAMIC IZHIKEVICH")
    print("="*80)
    print()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    snn = DynamicIzhikevich(n_neurons=500, device=device, pattern='RS')
    
    print(f"  Pattern : {snn.pattern}")
    print(f"  Device  : {device}")
    print(f"  Info    : {snn.info()}")
    print()
    
    print("  Simulation (500 steps)...")
    print(f"{'Step':<6} | {'FR':<6} | {'Fano':<6} | {'Aval':<6} | {'V_th':<8} | {'Score':<6}")
    print("-"*80)
    
    for step in range(500):
        I_ext = torch.randn(500, device=device) * 1.0
        spikes, FR, Fano, avalanches = snn.step(I_ext)
        
        if step % 100 == 0:
            score = snn.get_criticality_score()
            print(f"{step:<6} | {FR*100:<6.1f}% | {Fano:<6.2f} | {avalanches:<6} | {snn.V_th:<8.2f} | {score:<6.1f}/100")
    
    print()
    print(f"  Score final : {snn.get_criticality_score():.1f}/100")
    print(f"  Info final  : {snn.info()}")
    print()
    print("="*80)
    print("  [OK] TEST DYNAMIC IZHIKEVICH TERMINÉ")
    print("="*80)
