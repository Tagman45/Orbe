#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — AUTOSCALER                                                          ║
║  Auto-scaling dynamique de N                                                   ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from typing import Dict, Optional, Any
from dataclasses import dataclass


@dataclass
class AutoscalerConfig:
    """Configuration de l'Autoscaler."""
    min_neurons: int = 128
    max_neurons: int = 50000
    target_latency_ms: float = 10.0
    latency_tolerance: float = 5.0
    resize_cooldown: int = 50


class Autoscaler:
    """
    Autoscaler — Ajustement dynamique de N.
    
    Capacités :
      • Auto-scaling N=128→50k
      • Monitoring performance
      • Resize dynamique
      • Latency targeting
    """
    
    def __init__(self, config: Optional[AutoscalerConfig] = None):
        self.config = config or AutoscalerConfig()
        
        # État actuel
        self.current_n = self.config.min_neurons
        self.last_resize_step = 0
        
        # Monitoring
        self.latency_history = []
        self.performance_history = []
        
        # Statistiques
        self.stats = {
            'n_resizes': 0,
            'avg_latency': 0.0,
            'target_met': True
        }
        
    def monitor(self, latency_ms: float, step: int, 
                performance: float = None):
        """
        Surveille la performance.
        
        Args :
            latency_ms : Latence actuelle
            step : Step actuel
            performance : Score de performance
        """
        self.latency_history.append(latency_ms)
        
        if performance is not None:
            self.performance_history.append(performance)
        
        # Moyenne mobile
        if len(self.latency_history) > 100:
            self.latency_history.pop(0)
        
        self.stats['avg_latency'] = np.mean(self.latency_history)
        self.stats['target_met'] = self.stats['avg_latency'] <= self.config.target_latency_ms
        
        # Décider resize
        if step - self.last_resize_step >= self.config.resize_cooldown:
            self._maybe_resize(step)
    
    def _maybe_resize(self, step: int):
        """Décide si on doit redimensionner."""
        avg_latency = self.stats['avg_latency']
        
        # Trop lent → réduire N
        if avg_latency > self.config.target_latency_ms + self.config.latency_tolerance:
            new_n = max(self.config.min_neurons, int(self.current_n * 0.8))
            self._resize(new_n, step)
        
        # Trop rapide → augmenter N
        elif avg_latency < self.config.target_latency_ms - self.config.latency_tolerance:
            new_n = min(self.config.max_neurons, int(self.current_n * 1.2))
            self._resize(new_n, step)
    
    def _resize(self, new_n: int, step: int):
        """
        Redimensionne N.
        
        Args :
            new_n : Nouveau N
            step : Step actuel
        """
        if new_n == self.current_n:
            return
        
        old_n = self.current_n
        self.current_n = new_n
        self.last_resize_step = step
        self.stats['n_resizes'] += 1
    
    def get_recommended_n(self) -> int:
        """Retourne N recommandé."""
        return self.current_n
    
    def should_resize(self) -> bool:
        """Vérifie si resize nécessaire."""
        return len(self.latency_history) > 0 and (
            self.stats['avg_latency'] > self.config.target_latency_ms + self.config.latency_tolerance or
            self.stats['avg_latency'] < self.config.target_latency_ms - self.config.latency_tolerance
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """Statistiques."""
        return {
            **self.stats,
            'current_n': self.current_n,
            'min_n': self.config.min_neurons,
            'max_n': self.config.max_neurons,
            'target_latency': self.config.target_latency_ms,
            'latency_history_length': len(self.latency_history)
        }
    
    def reset(self):
        """Réinitialise."""
        self.current_n = self.config.min_neurons
        self.last_resize_step = 0
        self.latency_history = []
        self.performance_history = []
        self.stats = {
            'n_resizes': 0,
            'avg_latency': 0.0,
            'target_met': True
        }


# ============================================================================
# TESTS
# ============================================================================

def run_tests():
    """Tests de l'Autoscaler."""
    print("\n" + "="*70)
    print("  JARVIX — Tests Autoscaler")
    print("="*70)
    
    p = t = 0
    
    def test(nom, ok, info=""):
        nonlocal p, t
        t += 1
        p += ok
        status = "[OK]" if ok else "[FAIL]"
        print(f"  {status} {nom}" + (f" ({info})" if info else ""))
    
    # T1 : Création
    try:
        autoscaler = Autoscaler(AutoscalerConfig())
        test("T1 Création Autoscaler", True)
        test("T2 Current N", autoscaler.current_n == 128)
    except Exception as e:
        test("T1-T2 Création", False, str(e))
        return p == t
    
    # T2 : Monitor (latence normale)
    try:
        for step in range(60):
            autoscaler.monitor(latency_ms=8.0, step=step)
        
        test("T3 Monitor", len(autoscaler.latency_history) == 60)
        test("T4 Target met", autoscaler.stats['target_met'] == True)
    except Exception as e:
        test("T3-T4 Monitor", False, str(e))
    
    # T3 : Monitor (latence élevée)
    try:
        autoscaler2 = Autoscaler()
        
        for step in range(100):
            autoscaler2.monitor(latency_ms=20.0, step=step)
        
        test("T5 High latency detected", autoscaler2.stats['target_met'] == False)
        test("T6 N resizes", autoscaler2.stats['n_resizes'] > 0)
    except Exception as e:
        test("T5-T6 High latency", False, str(e))
    
    # T4 : Get recommended N
    try:
        n = autoscaler.get_recommended_n()
        test("T7 Get recommended N", n >= 128)
        test("T8 Get recommended N", n <= 50000)
    except Exception as e:
        test("T7-T8 Get recommended N", False, str(e))
    
    # T5 : Should resize
    try:
        should = autoscaler.should_resize()
        test("T9 Should resize", isinstance(should, bool))
    except Exception as e:
        test("T9 Should resize", False, str(e))
    
    # T6 : Statistics
    try:
        stats = autoscaler.get_statistics()
        test("T10 Statistics", 'current_n' in stats)
        test("T11 Avg latency", 'avg_latency' in stats)
    except Exception as e:
        test("T10-T11 Statistics", False, str(e))
    
    # T7 : Reset
    try:
        autoscaler.reset()
        test("T12 Reset", autoscaler.current_n == 128)
        test("T13 Reset history", len(autoscaler.latency_history) == 0)
    except Exception as e:
        test("T12-T13 Reset", False, str(e))
    
    print(f"\n  {p}/{t} tests passés\n")
    return p == t


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
