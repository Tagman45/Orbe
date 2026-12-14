#!/usr/bin/env python3
"""
Homéostasie — Phase 4
=====================

Régulation homéostatique du firing rate.
Inspiré de : Turrigiano 2008 (synaptic scaling)

Objectif : Maintenir firing rate cible (10%) sur long terme.
Résultat attendu : Stabilité CV 0.5-0.8 sur 100k cycles.
"""

import sys
import numpy as np
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent / "core"))

from lif_reservoir import LIFReservoir, ReservoirParams


class HomeostaticRegulator:
    """
    Régulateur homéostatique — Maintient firing rate cible.
    
    Mécanisme : Synaptic scaling (Turrigiano 2008)
      - Si firing rate > cible → downscale I_ext
      - Si firing rate < cible → upscale I_ext
    
    Constante de temps : 5-10 secondes (lent, régulation long terme)
    """
    
    def __init__(self, target_rate: float = 0.1, tau_homeo: float = 5.0):
        """
        Initialise régulateur homéostatique.
        
        Args:
            target_rate: Firing rate cible (10% = 0.1)
            tau_homeo: Constante de temps (secondes)
        """
        self.target_rate = target_rate
        self.tau_homeo = tau_homeo
        self.running_rate = 0.0
        self.I_ext_scale = 1.0
    
    def update(self, spikes: np.ndarray, dt: float) -> float:
        """
        Met à jour le facteur d'échelle I_ext.
        
        Args:
            spikes: Spikes actuels (bool array)
            dt: Pas de temps (secondes)
        
        Returns:
            Facteur d'échelle pour I_ext
        """
        # Taux de firing courant
        current_rate = np.mean(spikes)
        
        # Low-pass filter (intégration temporelle)
        alpha = dt / self.tau_homeo
        self.running_rate = (1 - alpha) * self.running_rate + alpha * current_rate
        
        # Erreur homéostatique
        error = self.target_rate - self.running_rate
        
        # Ajustement facteur d'échelle (synaptic scaling)
        # Fonction tanh pour éviter explosion
        self.I_ext_scale = 1.0 + 0.5 * np.tanh(error * 10)
        
        # Clip pour stabilité
        self.I_ext_scale = np.clip(self.I_ext_scale, 0.5, 2.0)
        
        return self.I_ext_scale
    
    def get_statistics(self) -> dict:
        """Stats"""
        return {
            'target_rate': self.target_rate,
            'running_rate': self.running_rate,
            'I_ext_scale': self.I_ext_scale,
            'error': self.target_rate - self.running_rate
        }


class LIFReservoirHomeo(LIFReservoir):
    """LIF Reservoir avec homéostasie"""
    
    def __init__(self, n: int, params: Optional[ReservoirParams] = None,
                 seed: int = 42, target_rate: float = 0.1, tau_homeo: float = 5.0):
        super().__init__(n, params, seed)
        
        # Régulateur homéostatique
        self.regulator = HomeostaticRegulator(target_rate, tau_homeo)
    
    def step(self, t: float, I_ext: Optional[np.ndarray] = None) -> np.ndarray:
        """Step avec homéostasie"""
        # Appliquer scaling homéostatique
        if I_ext is not None:
            scale = self.regulator.I_ext_scale
            I_ext = I_ext * scale
        
        # Step normal
        spikes = super().step(t, I_ext)
        
        # Mettre à jour homéostasie
        self.regulator.update(spikes, self.p.dt)
        
        return spikes


def benchmark_homeostasis(n_cycles: int = 100000) -> dict:
    """Benchmark avec homéostasie"""
    print("="*70)
    print("  PHASE 4 — HOMÉOSTASIE")
    print("="*70)
    print()
    print(f"  Cycles: {n_cycles}")
    print(f"  Target rate: 10%")
    print(f"  Tau homeo: 5.0s")
    print()
    
    # LIF avec homéostasie
    lif = LIFReservoirHomeo(
        n=50,
        params=ReservoirParams(
            tau=0.025,
            v_th=-0.045,
            I_ext_std=2000e-12
        ),
        seed=42,
        target_rate=0.1,
        tau_homeo=5.0
    )
    
    # Mesures
    firing_rates = []
    cv_values = []
    homeo_scales = []
    
    # Simulation par cycles de 1000 steps
    n_cycles_short = n_cycles // 1000
    
    print(f"  Simulation en cours...")
    
    for cycle in range(n_cycles_short):
        # Run 1 seconde (1000 steps)
        result = lif.run(duration=1.0)
        
        # Firing rate
        rate = np.mean(result['spike_history'], axis=1)
        mean_rate = np.mean(rate)
        firing_rates.append(mean_rate)
        
        # CV
        spikes = result['spike_history']
        all_times = np.where(spikes.flatten() > 0)[0]
        if len(all_times) >= 3:
            isi = np.diff(all_times)
            cv = np.std(isi) / np.mean(isi) if np.mean(isi) > 0 else 1.0
            cv_values.append(cv)
        
        # Homéo scale
        homeo_scales.append(lif.regulator.I_ext_scale)
        
        # Progress
        if (cycle + 1) % 20 == 0:
            print(f"    Cycle {cycle+1}/{n_cycles_short}: "
                  f"Rate={mean_rate:.3f}, CV={cv:.3f}, Scale={lif.regulator.I_ext_scale:.2f}")
    
    print()
    print("="*70)
    print("  RÉSULTATS")
    print("="*70)
    
    # Statistiques
    mean_rate = np.mean(firing_rates[-50:])  # 50 dernières secondes
    std_rate = np.std(firing_rates[-50:])
    
    mean_cv = np.mean(cv_values[-50:])
    std_cv = np.std(cv_values[-50:])
    
    mean_scale = np.mean(homeo_scales[-50:])
    
    print(f"  Firing rate (fin): {mean_rate:.3f} ± {std_rate:.3f} (cible: 0.1)")
    print(f"  CV (fin): {mean_cv:.3f} ± {std_cv:.3f} (cible: 0.5-0.8)")
    print(f"  I_ext scale (fin): {mean_scale:.2f} (cible: 1.0)")
    print()
    
    # Interprétation
    print("="*70)
    print("  INTERPRÉTATION")
    print("="*70)
    
    if 0.08 <= mean_rate <= 0.12:
        print(f"  ✅ Firing rate STABLE ({mean_rate:.3f})")
    elif 0.05 <= mean_rate <= 0.15:
        print(f"  ⚠️  Firing rate ACCEPTABLE ({mean_rate:.3f})")
    else:
        print(f"  ❌ Firing rate INSTABLE ({mean_rate:.3f})")
    
    if 0.5 <= mean_cv <= 1.2:
        print(f"  ✅ CV OPTIMAL ({mean_cv:.3f})")
    elif 0.3 <= mean_cv <= 1.5:
        print(f"  ⚠️  CV ACCEPTABLE ({mean_cv:.3f})")
    else:
        print(f"  ❌ CV SOUS-OPTIMAL ({mean_cv:.3f})")
    
    if 0.8 <= mean_scale <= 1.2:
        print(f"  ✅ Homéostasie ÉQUILIBRÉE (scale={mean_scale:.2f})")
    else:
        print(f"  ⚠️  Homéostasie DÉRÉGULÉE (scale={mean_scale:.2f})")
    
    print("="*70)
    print()
    
    return {
        'mean_rate': mean_rate,
        'std_rate': std_rate,
        'mean_cv': mean_cv,
        'std_cv': std_cv,
        'mean_scale': mean_scale,
        'n_cycles': n_cycles
    }


if __name__ == "__main__":
    result = benchmark_homeostasis(n_cycles=50000)  # 50k cycles
    
    # Sauvegarde
    import json
    from datetime import datetime
    
    result_path = Path(__file__).parent / "phase4_homeostasis_result.json"
    with open(result_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'phase': 'Phase 4 - Homéostasie',
            'result': result
        }, f, indent=2)
    
    print(f"Résultat sauvegardé: {result_path}")
    print()
