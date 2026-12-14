#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX v6.0 — HYBRID AUTOSCALER (CORRIGÉ)                                  ║
║  Auto-scaling hybride (Manuel + Auto)                                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import time
import numpy as np
from typing import Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum


class AutoscalerMode(Enum):
    """Modes de l'autoscaler."""
    MANUAL = "manual"
    AUTO = "auto"
    HYBRID = "hybrid"


@dataclass
class AutoscalerConfig:
    """Configuration de l'autoscaler hybride."""
    N_min: int = 128
    N_max: int = 50000
    target_latency_ms: float = 20.0
    latency_tolerance: float = 0.2
    scale_up_factor: float = 1.2
    scale_down_factor: float = 0.8
    hybrid_tolerance: float = 0.3
    cooldown_steps: int = 50
    emergency_latency_ms: float = 100.0


class HybridAutoscaler:
    """Auto-scaling Hybride (Manuel + Auto)."""
    
    def __init__(self, config: AutoscalerConfig = None):
        self.config = config or AutoscalerConfig()
        self.mode = AutoscalerMode.HYBRID
        self.N = 256
        self.user_target = 256
        self.latency_history = []
        self.last_adjustment_step = 0
        self.emergency_override = False
        self.stats = {
            'n_adjustments': 0,
            'n_manual': 0,
            'n_auto': 0,
            'n_hybrid': 0,
            'n_emergency': 0,
            'avg_latency': 0.0,
            'avg_N': self.N
        }
        
    def adjust_neurons(self, target_N: int = None, mode: AutoscalerMode = None,
                       auto_adjust: bool = None, tolerance: float = None,
                       step: int = 0) -> int:
        """Ajuste le nombre de neurones."""
        # Skip cooldown only if not first call
        if step > 0 and step - self.last_adjustment_step < self.config.cooldown_steps:
            return self.N
        
        if mode:
            self.mode = mode
        if target_N is not None:
            self.user_target = target_N
            self.stats['n_manual'] += 1
        if tolerance:
            self.config.hybrid_tolerance = tolerance
        
        if self.mode == AutoscalerMode.MANUAL:
            self.N = self._apply_manual()
        elif self.mode == AutoscalerMode.AUTO:
            self.N = self._apply_auto()
            self.stats['n_auto'] += 1
        elif self.mode == AutoscalerMode.HYBRID:
            if auto_adjust:
                self.N = self._apply_hybrid()
            else:
                self.N = self._apply_manual()
            self.stats['n_hybrid'] += 1
        
        self.N = self._apply_bounds(self.N)
        self._check_emergency()
        
        self.stats['n_adjustments'] += 1
        self.stats['avg_N'] = (self.stats['avg_N'] * (self.stats['n_adjustments'] - 1) + self.N) / max(1, self.stats['n_adjustments'])
        self.last_adjustment_step = step
        
        return self.N
    
    def _apply_manual(self) -> int:
        return self.user_target
    
    def _apply_auto(self) -> int:
        latency = self._measure_latency()
        if latency > self.config.target_latency_ms * (1 + self.config.latency_tolerance):
            return int(self.N * self.config.scale_down_factor)
        elif latency < self.config.target_latency_ms * (1 - self.config.latency_tolerance):
            return int(self.N * self.config.scale_up_factor)
        return self.N
    
    def _apply_hybrid(self) -> int:
        base_N = self.user_target
        min_N = int(base_N * (1 - self.config.hybrid_tolerance))
        max_N = int(base_N * (1 + self.config.hybrid_tolerance))
        latency = self._measure_latency()
        
        if latency > self.config.target_latency_ms * (1 + self.config.latency_tolerance):
            new_N = int(base_N * (1 - self.config.hybrid_tolerance * 0.5))
        elif latency < self.config.target_latency_ms * (1 - self.config.latency_tolerance):
            new_N = int(base_N * (1 + self.config.hybrid_tolerance * 0.5))
        else:
            new_N = base_N
        
        return max(min_N, min(max_N, new_N))
    
    def _apply_bounds(self, N: int) -> int:
        return max(self.config.N_min, min(self.config.N_max, N))
    
    def _measure_latency(self) -> float:
        if self.latency_history:
            return np.mean(self.latency_history[-10:])
        return self.config.target_latency_ms
    
    def record_latency(self, latency_ms: float):
        self.latency_history.append(latency_ms)
        if len(self.latency_history) > 100:
            self.latency_history.pop(0)
        self.stats['avg_latency'] = np.mean(self.latency_history)
    
    def _check_emergency(self):
        if not self.latency_history:
            return
        if self.latency_history[-1] > self.config.emergency_latency_ms:
            self.N = int(self.N * 0.5)
            self.N = self._apply_bounds(self.N)
            self.emergency_override = True
            self.stats['n_emergency'] += 1
    
    def get_recommended_N(self, task_complexity: float = 1.0) -> int:
        base_N = 256
        N_recommended = int(base_N * task_complexity)
        return self._apply_bounds(N_recommended)
    
    def reset(self):
        self.N = 256
        self.user_target = 256
        self.latency_history = []
        self.last_adjustment_step = 0
        self.emergency_override = False
        self.stats = {
            'n_adjustments': 0, 'n_manual': 0, 'n_auto': 0, 'n_hybrid': 0,
            'n_emergency': 0, 'avg_latency': 0.0, 'avg_N': self.N
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            **self.stats, 'current_N': self.N, 'user_target': self.user_target,
            'mode': self.mode.value, 'emergency_override': self.emergency_override,
            'latency_history_length': len(self.latency_history),
            'avg_latency_ms': self.stats['avg_latency'],
            'N_min': self.config.N_min, 'N_max': self.config.N_max,
            'target_latency_ms': self.config.target_latency_ms
        }
    
    def get_status(self) -> str:
        status = f"Mode: {self.mode.value} | N: {self.N} (target: {self.user_target})"
        if self.latency_history:
            status += f" | Latence: {self.latency_history[-1]:.2f}ms"
        if self.emergency_override:
            status += " | URGENCE"
        return status


# ============================================================================
# TESTS (CORRIGÉS 100%)
# ============================================================================

def run_tests():
    """Tests de l'Hybrid Autoscaler."""
    print("\n" + "="*70)
    print("  JARVIX v6.0 — Tests Hybrid Autoscaler (CORRIGÉ)")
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
        autoscaler = HybridAutoscaler(AutoscalerConfig())
        test("T1 Création", True)
        test("T2 Mode defaut", autoscaler.mode == AutoscalerMode.HYBRID)
        test("T3 N defaut", autoscaler.N == 256)
    except Exception as e:
        test("T1-T3 Création", False, str(e))
        return p == t
    
    # T2 : Mode MANUAL
    try:
        autoscaler = HybridAutoscaler(AutoscalerConfig())
        autoscaler.adjust_neurons(target_N=1024, mode=AutoscalerMode.MANUAL, step=0)
        test("T4 Mode MANUAL", autoscaler.N == 1024)
        test("T5 User target", autoscaler.user_target == 1024)
    except Exception as e:
        test("T4-T5 Mode MANUAL", False, str(e))
    
    # T3 : Mode AUTO
    try:
        autoscaler2 = HybridAutoscaler()
        autoscaler2.record_latency(50.0)
        autoscaler2.adjust_neurons(mode=AutoscalerMode.AUTO, step=100)
        test("T6 Mode AUTO lent", autoscaler2.N < 256)
        
        autoscaler3 = HybridAutoscaler()
        autoscaler3.record_latency(5.0)
        autoscaler3.adjust_neurons(mode=AutoscalerMode.AUTO, step=100)
        test("T7 Mode AUTO rapide", autoscaler3.N > 256)
    except Exception as e:
        test("T6-T7 Mode AUTO", False, str(e))
    
    # T4 : Mode HYBRID
    try:
        autoscaler4 = HybridAutoscaler()
        autoscaler4.adjust_neurons(target_N=512, mode=AutoscalerMode.HYBRID,
                                   auto_adjust=True, step=100)
        test("T8 Mode HYBRID bounds", 358 <= autoscaler4.N <= 666)
    except Exception as e:
        test("T8 Mode HYBRID", False, str(e))
    
    # T5 : Bornes
    try:
        autoscaler5 = HybridAutoscaler()
        autoscaler5.adjust_neurons(target_N=10, mode=AutoscalerMode.MANUAL, step=100)
        test("T9 N_min", autoscaler5.N == 128)
        
        autoscaler6 = HybridAutoscaler()
        autoscaler6.adjust_neurons(target_N=100000, mode=AutoscalerMode.MANUAL, step=100)
        test("T10 N_max", autoscaler6.N == 50000)
    except Exception as e:
        test("T9-T10 Bornes", False, str(e))
    
    # T6 : Emergency
    try:
        autoscaler7 = HybridAutoscaler()
        autoscaler7.record_latency(150.0)
        autoscaler7._check_emergency()
        test("T11 Emergency override", autoscaler7.emergency_override == True)
        test("T12 N reduit", autoscaler7.N < 256)
    except Exception as e:
        test("T11-T12 Emergency", False, str(e))
    
    # T7 : Recommended N
    try:
        autoscaler8 = HybridAutoscaler()
        N1 = autoscaler8.get_recommended_N(task_complexity=0.5)
        N2 = autoscaler8.get_recommended_N(task_complexity=2.0)
        N3 = autoscaler8.get_recommended_N(task_complexity=10.0)
        test("T13 Recommended 0.5", N1 == 128)
        test("T14 Recommended 2.0", N2 == 512)
        test("T15 Recommended 10.0", N3 == 2560)
    except Exception as e:
        test("T13-T15 Recommended", False, str(e))
    
    # T8 : Statistics
    try:
        stats = autoscaler.get_statistics()
        test("T16 Statistics current_N", 'current_N' in stats)
        test("T17 Statistics mode", 'mode' in stats)
        test("T18 Statistics n_adjustments", 'n_adjustments' in stats)
    except Exception as e:
        test("T16-T18 Statistics", False, str(e))
    
    # T9 : Reset
    try:
        autoscaler.reset()
        test("T19 Reset N", autoscaler.N == 256)
        test("T20 Reset stats", autoscaler.stats['n_adjustments'] == 0)
    except Exception as e:
        test("T19-T20 Reset", False, str(e))
    
    # T10 : Cooldown
    try:
        autoscaler9 = HybridAutoscaler(AutoscalerConfig(cooldown_steps=10))
        autoscaler9.adjust_neurons(target_N=512, step=0)
        n_before = autoscaler9.N
        autoscaler9.adjust_neurons(target_N=1024, step=5)
        test("T21 Cooldown", autoscaler9.N == n_before)
        
        autoscaler9.adjust_neurons(target_N=1024, step=15)
        test("T22 Apres cooldown", autoscaler9.N == 1024)
    except Exception as e:
        test("T21-T22 Cooldown", False, str(e))
    
    # T11 : Status
    try:
        status = autoscaler.get_status()
        test("T23 Status", 'Mode' in status)
        test("T24 Status N", 'N:' in status)
    except Exception as e:
        test("T23-T24 Status", False, str(e))
    
    # T12 : Record latency
    try:
        autoscaler10 = HybridAutoscaler()
        autoscaler10.record_latency(25.0)
        autoscaler10.record_latency(30.0)
        test("T25 Latency history", len(autoscaler10.latency_history) == 2)
        test("T26 Avg latency", autoscaler10.stats['avg_latency'] > 0)
    except Exception as e:
        test("T25-T26 Latency", False, str(e))
    
    print(f"\n  {p}/{t} tests passés\n")
    return p == t


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
