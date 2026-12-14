#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX v9.9 — TRUE AUTO-SCALE (CPU + GPU + RAM)
================================================
Le système se débrouille TOUT SEUL avec CPU + GPU + RAM
Aucune limite artificielle — hardware only
"""

import torch
import gc
from typing import Dict, List, Optional


class TrueAutoScaler:
    """
    Le système DÉCIDE TOUT SEUL comment utiliser CPU + GPU + RAM.
    Aucune intervention humaine — hardware only.
    """
    
    def __init__(self, max_usage: float = 0.90):
        self.max_usage = max_usage
        self.devices = self._scan_all_devices()
        
    def _scan_all_devices(self) -> Dict:
        """Scan TOUS les devices disponibles (CPU + GPU + NPU)."""
        
        devices = {
            'cpu': {'available': True, 'memory_gb': float('inf')},
            'cuda': [],
        }
        
        # CPU — RAM système disponible
        try:
            import psutil
            ram = psutil.virtual_memory()
            devices['cpu']['memory_gb'] = (ram.available * self.max_usage) / (1024**3)
        except:
            devices['cpu']['memory_gb'] = 16.0  # Fallback
        
        # GPU CUDA — TOUS les GPU
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                vram_free = props.total_memory - torch.cuda.memory_allocated(i)
                vram_usable = (vram_free * self.max_usage) / (1024**3)
                
                devices['cuda'].append({
                    'id': i,
                    'name': props.name,
                    'vram_usable_gb': vram_usable,
                    'compute_capability': props.major,
                })
        
        return devices
    
    def allocate_neurons(self, total_snn: int = 20,
                         neurons_per_snn: int = 256) -> dict:
        """
        Allocation optimale SNN → devices.
        CORRECTION : bytes_per_neuron réel (N-dépendant), guard remaining_neurons ≥ 0.

        Args:
            total_snn       : Nombre de SNN à créer
            neurons_per_snn : Taille cible de chaque SNN

        Returns:
            dict avec allocation, total_neurons, hardware
        """
        # CORRECTION : bytes_per_neuron réel (matrice W incluse)
        bpn        = self._bytes_per_neuron(neurons_per_snn)
        snn_mem_gb = (neurons_per_snn * bpn) / (1024**3)

        allocation  = []
        placed      = 0

        # GPU d'abord (performance), CPU ensuite
        for gpu in self.devices['cuda']:
            if placed >= total_snn:
                break
            gpu_cap = int(gpu['vram_usable_gb'] / snn_mem_gb)
            slots   = min(gpu_cap, total_snn - placed)
            for _ in range(slots):
                allocation.append({
                    'device':      f'cuda:{gpu["id"]}',
                    'neurons':     neurons_per_snn,
                    'device_type': 'gpu',
                    'device_name': gpu['name'],
                })
            placed += slots

        # CPU pour le reste
        cpu_cap = int(self.devices['cpu']['memory_gb'] / snn_mem_gb)
        slots   = min(cpu_cap, total_snn - placed)
        for _ in range(slots):
            allocation.append({
                'device':      'cpu',
                'neurons':     neurons_per_snn,
                'device_type': 'cpu',
                'device_name': 'CPU',
            })
        placed += slots

        if placed < total_snn:
            print(f"  [WARN] Mémoire insuffisante : {placed}/{total_snn} SNN placés")

        return {
            'total_snn':       total_snn,
            'placed_snn':      placed,
            'total_neurons':   sum(a['neurons'] for a in allocation),
            'bytes_per_neuron': bpn,
            'allocation':      allocation,
            'hardware': {
                'cpu_gb':    round(self.devices['cpu']['memory_gb'], 2),
                'gpu_count': len(self.devices['cuda']),
                'gpu_total_gb': round(
                    sum(g['vram_usable_gb'] for g in self.devices['cuda']), 2
                ),
            },
        }

    @staticmethod
    def _bytes_per_neuron(N: int) -> int:
        """Bytes réels par neurone LIF (matrice W incluse)."""
        return (4 + 4 + 4) + N * 4 + 21 * 4 + 8 * 4
    
    def print_status(self):
        """Affiche statut hardware SANS LIMITES."""
        print("=" * 70)
        print("  JARVIX v9.9 — TRUE AUTO-SCALE (CPU + GPU + RAM)")
        print("=" * 70)
        
        print(f"\n  CPU:")
        print(f"    RAM util.   : {self.devices['cpu']['memory_gb']:.1f} GB ({self.max_usage*100:.0f}%)")
        
        print(f"\n  GPU:")
        if self.devices['cuda']:
            for i, gpu in enumerate(self.devices['cuda']):
                print(f"    GPU {i}       : {gpu['name']}")
                print(f"      VRAM util.  : {gpu['vram_usable_gb']:.1f} GB ({self.max_usage*100:.0f}%)")
        else:
            print(f"    Aucun GPU CUDA détecté")
        
        # Capacité totale
        total_memory = self.devices['cpu']['memory_gb']
        for gpu in self.devices['cuda']:
            total_memory += gpu['vram_usable_gb']
        
        total_neurons = int((total_memory * 1024**3) / 100)
        
        print(f"\n  CAPACITÉS (LE SYSTÈME SE DÉBROUILLE) :")
        print(f"    Mémoire tot. : {total_memory:.1f} GB")
        print(f"    Neurones max : {total_neurons:,}")
        print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# TEST AUTONOME
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    scaler = TrueAutoScaler(max_usage=0.90)
    scaler.print_status()
    
    print("\n  Allocation automatique pour 20 SNN...")
    alloc = scaler.allocate_neurons(total_snn=20)
    
    print(f"\n  Total SNN       : {alloc['total_snn']}")
    print(f"  Total Neurones  : {alloc['total_neurons']:,}")
    print(f"\n  Allocation :")
    
    gpu_count = sum(1 for a in alloc['allocation'] if a['device_type'] == 'gpu')
    cpu_count = sum(1 for a in alloc['allocation'] if a['device_type'] == 'cpu')
    
    print(f"    GPU : {gpu_count} SNN")
    print(f"    CPU : {cpu_count} SNN")
    
    for i, info in enumerate(alloc['allocation'][:5]):
        print(f"    SNN {i:<2} : {info['neurons']:>12,} neurones -> {info['device']} ({info['device_name']})")
    
    if len(alloc['allocation']) > 5:
        print(f"    ... et {len(alloc['allocation']) - 5} autres SNN")
