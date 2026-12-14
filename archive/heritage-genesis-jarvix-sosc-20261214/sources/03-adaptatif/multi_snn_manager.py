#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX v8.0 — MULTI-SNN MANAGER                                             ║
║  PROCÉDURE qui gère TOUS les autres SNN                                      ║
║  Orchestration, routing, et coordination multi-SNN                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import sys
import time
import torch
import numpy as np
from typing import Dict, List, Any, Optional

sys.path.insert(0, 'D:/JARVIX')

from snn_external.unified_wrappers import create_unified_snn


class MultiSNNManager:
    """
    PROCÉDURE Multi-SNN — Gère TOUS les autres SNN
    
    Capacités :
      - Crée et stocke multiple SNN
      - Route les inputs vers le bon SNN
      - Combine les outputs de plusieurs SNN
      - Orchestre l'exécution parallèle
    """
    
    def __init__(self, device: str = 'cuda'):
        self.device = torch.device(device)
        self.snn_dict: Dict[str, Any] = {}
        self.snn_stats: Dict[str, Dict] = {}
        
        # SNN disponibles
        self.available_snn = [
            'LIF', 'Izhikevich', 'PhysicalSNN',
            'MSF', 'AdEx', 'SRM', 'Theta', 'NLIF', 'QIF', 'IF-SFA', 'HH',
            'CortexNexus', 'TopoSNN', 'DynamicGrowth', 'RGA', 'Blackwell',
        ]
        
        print(f"\n  MultiSNN Manager initialisé")
        print(f"  Device : {device}")
        print(f"  SNN disponibles : {len(self.available_snn)}")
    
    def add_snn(self, snn_name: str, n_neurons: int = 256) -> bool:
        """Ajoute un SNN au manager"""
        try:
            snn = create_unified_snn(snn_name, n_neurons, str(self.device))
            self.snn_dict[snn_name] = {
                'snn': snn,
                'n_neurons': n_neurons,
                'created_at': time.time(),
            }
            self.snn_stats[snn_name] = {
                'total_spikes': 0,
                'total_steps': 0,
                'last_activity': 0,
            }
            print(f"    [OK] {snn_name} ajouté ({n_neurons} neurones)")
            return True
        except Exception as e:
            print(f"    [FAIL] {snn_name}: {str(e)[:60]}")
            return False
    
    def add_all_snn(self, n_neurons: int = 256) -> Dict[str, bool]:
        """Ajoute TOUS les SNN disponibles"""
        results = {}
        for snn_name in self.available_snn:
            results[snn_name] = self.add_snn(snn_name, n_neurons)
        return results
    
    def route_input(self, input_data: torch.Tensor, snn_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Route l'input vers un SNN spécifique ou tous
        
        Args :
            input_data : Input tensor
            snn_name : Nom du SNN (None = tous)
        
        Returns :
            results : Dict avec résultats
        """
        results = {}
        
        if snn_name:
            # Un seul SNN
            if snn_name in self.snn_dict:
                snn_info = self.snn_dict[snn_name]
                snn = snn_info['snn']
                
                t0 = time.perf_counter()
                spikes = snn.step(input_data)
                elapsed = time.perf_counter() - t0
                
                # Update stats
                self.snn_stats[snn_name]['total_spikes'] += int(spikes.sum())
                self.snn_stats[snn_name]['total_steps'] += 1
                self.snn_stats[snn_name]['last_activity'] = time.time()
                
                results[snn_name] = {
                    'spikes': int(spikes.sum()),
                    'fr': float(spikes.mean()),
                    'time_ms': elapsed * 1000,
                }
        else:
            # Tous les SNN
            for name, snn_info in self.snn_dict.items():
                snn = snn_info['snn']
                
                t0 = time.perf_counter()
                spikes = snn.step(input_data)
                elapsed = time.perf_counter() - t0
                
                # Update stats
                self.snn_stats[name]['total_spikes'] += int(spikes.sum())
                self.snn_stats[name]['total_steps'] += 1
                self.snn_stats[name]['last_activity'] = time.time()
                
                results[name] = {
                    'spikes': int(spikes.sum()),
                    'fr': float(spikes.mean()),
                    'time_ms': elapsed * 1000,
                }
        
        return results
    
    def combine_outputs(self, results: Dict[str, Any], method: str = 'vote') -> torch.Tensor:
        """
        Combine les outputs de plusieurs SNN
        
        Args :
            results : Résultats du routing
            method : 'vote', 'mean', 'max', 'weighted'
        
        Returns :
            combined : Output combiné
        """
        if not results:
            return torch.zeros(1)

        spike_counts = torch.tensor([float(r['spikes']) for r in results.values()])

        if method == 'vote':
            # Vote majoritaire
            return (spike_counts > spike_counts.mean()).float()
        elif method == 'mean':
            # Moyenne
            return spike_counts.mean()
        elif method == 'max':
            # Maximum
            return spike_counts.max()
        elif method == 'weighted':
            # Pondéré par la vitesse
            weights = torch.tensor([1.0 / max(r['time_ms'], 0.001) for r in results.values()])
            return (spike_counts * weights).sum() / weights.sum()
        else:
            return spike_counts.float().mean()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne les statistiques globales"""
        total_spikes = sum(s['total_spikes'] for s in self.snn_stats.values())
        total_steps = sum(s['total_steps'] for s in self.snn_stats.values())
        
        return {
            'n_snn': len(self.snn_dict),
            'total_spikes': total_spikes,
            'total_steps': total_steps,
            'avg_spikes_per_step': total_spikes / max(total_steps, 1),
            'snn_stats': self.snn_stats,
        }
    
    def get_active_snn(self, time_window: float = 60.0) -> List[str]:
        """Retourne les SNN actifs dans la fenêtre de temps"""
        now = time.time()
        active = []
        for name, stats in self.snn_stats.items():
            if now - stats['last_activity'] < time_window:
                active.append(name)
        return active
    
    def benchmark_all(self, n_steps: int = 100, n_neurons: int = 256) -> Dict[str, Any]:
        """Benchmark tous les SNN"""
        print(f"\n  Benchmark {n_steps} steps, {n_neurons} neurones...")
        
        results = {}
        
        for snn_name in self.available_snn:
            try:
                snn = create_unified_snn(snn_name, n_neurons, str(self.device))
                
                I_ext = torch.ones(n_neurons, device=self.device) * 1.0
                
                t0 = time.perf_counter()
                total_spikes = 0
                
                for _ in range(n_steps):
                    spikes = snn.step(I_ext)
                    total_spikes += int(spikes.sum())
                
                elapsed = time.perf_counter() - t0
                
                results[snn_name] = {
                    'cycles_per_sec': n_steps / elapsed,
                    'spikes_per_sec': total_spikes / elapsed,
                    'total_spikes': total_spikes,
                    'time_ms': elapsed * 1000,
                }
                
                print(f"    {snn_name:<20} : {results[snn_name]['cycles_per_sec']:>8.1f} c/s, {results[snn_name]['spikes_per_sec']:>10.0f} sp/s")
                
            except Exception as e:
                results[snn_name] = {'error': str(e)}
                print(f"    {snn_name:<20} : [FAIL] {str(e)[:40]}")
        
        return results


# ═══════════════════════════════════════════════════════════════════════════════
# TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*80)
    print("  JARVIX v8.0 — MULTI-SNN MANAGER")
    print("  PROCÉDURE qui gère TOUS les SNN")
    print("="*80 + "\n")
    
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Créer manager
    manager = MultiSNNManager(device=DEVICE)
    
    # Ajouter quelques SNN
    print("\n  Ajout de SNN...")
    manager.add_snn('LIF', 256)
    manager.add_snn('Izhikevich', 256)
    manager.add_snn('HH', 256)
    manager.add_snn('PhysicalSNN', 256)
    manager.add_snn('Theta', 256)
    
    # Test routing
    print("\n  Test routing...")
    I_ext = torch.ones(256, device=DEVICE) * 1.0
    results = manager.route_input(I_ext)
    
    print(f"\n  Résultats routing:")
    for name, result in results.items():
        print(f"    {name:<20} : {result['spikes']:>6} spikes, {result['time_ms']:>7.2f} ms")
    
    # Test combine
    combined = manager.combine_outputs(results, method='vote')
    print(f"\n  Output combiné (vote) : {combined}")
    
    # Stats
    stats = manager.get_statistics()
    print(f"\n  Statistiques globales:")
    print(f"    SNN actifs : {stats['n_snn']}")
    print(f"    Total spikes : {stats['total_spikes']}")
    print(f"    Total steps : {stats['total_steps']}")
    
    # Benchmark
    print("\n" + "="*80)
    print("  BENCHMARK TOUS LES SNN")
    print("="*80)
    
    benchmark_results = manager.benchmark_all(n_steps=100, n_neurons=256)
    
    print("\n" + "="*80)
    print("  TOP 5 VITESSE")
    print("="*80)
    
    ok_results = [(n, r.get('cycles_per_sec', 0)) for n, r in benchmark_results.items() if 'error' not in r]
    sorted_snn = sorted(ok_results, key=lambda x: x[1], reverse=True)[:5]
    
    for i, (name, value) in enumerate(sorted_snn, 1):
        print(f"    {i}. {name:<20} : {value:>8.1f} c/s")
    
    print("\n" + "="*80)
    print("  [OK] MULTI-SNN MANAGER FONCTIONNEL")
    print("="*80 + "\n")
