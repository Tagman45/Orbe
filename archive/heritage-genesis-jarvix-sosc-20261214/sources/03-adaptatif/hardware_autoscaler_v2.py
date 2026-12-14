#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX v9.8 — HARDWARE AUTO-SCALER V2
======================================
Le système décide TOUT SEUL de la distribution CPU/GPU/RAM
Aucune limite artificielle — seulement hardware
"""

import torch
import gc
from typing import Dict, List, Tuple, Optional
import time


def _bytes_per_neuron(N: int) -> int:
    """
    Calcule les bytes réels par neurone pour LIF (N=taille réseau).
    CORRECTION : 100 bytes était x21 trop optimiste.
    Formule : états(12) + W(N*4) + delay_buffer(21*4) + attn_res(8*4)
    """
    etats    = 4 + 4 + 4          # V (f32) + spikes (f32) + refractory (i32)
    poids    = N * 4               # ligne de W [N, N] float32
    delay    = 21 * 4              # SynapticDelayBuffer max_delay=20
    attnres  = 8 * 4               # AttnResMembrane K=8 blocs
    return etats + poids + delay + attnres


class HardwareDetector:
    """Détecte hardware et calcule capacités MAX sans limites artificielles."""

    def __init__(self, max_usage: float = 0.90):
        """
        Args:
            max_usage : % max hardware à utiliser (0.90 = 90%)
        """
        self.max_usage = max_usage
        self.devices   = self._detect_all_devices()

    def _detect_all_devices(self) -> Dict:
        """Détecte TOUS les devices disponibles (CPU + GPU + NPU)."""

        devices = {
            'cpu':  {'available': True,  'memory_gb': 8.0},
            'cuda': [],
            'npu':  {'available': False, 'memory_gb': 0},
        }

        # CPU — mémoire système disponible
        try:
            import psutil
            ram = psutil.virtual_memory()
            devices['cpu']['memory_gb'] = (ram.available * self.max_usage) / (1024**3)
        except ImportError:
            # psutil absent : fallback sans crash
            import os
            if os.path.exists('/proc/meminfo'):
                # Linux fallback
                with open('/proc/meminfo') as f:
                    for line in f:
                        if 'MemAvailable' in line:
                            kb = int(line.split()[1])
                            devices['cpu']['memory_gb'] = (kb * 1024 * self.max_usage) / (1024**3)
                            break
            # Windows/Mac sans psutil → garde 8.0 GB

        # GPU CUDA — tous les GPU disponibles
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props      = torch.cuda.get_device_properties(i)
                vram_free  = props.total_memory - torch.cuda.memory_allocated(i)
                vram_usable = (vram_free * self.max_usage) / (1024**3)

                devices['cuda'].append({
                    'id':             i,
                    'name':           props.name,
                    'vram_total_gb':  props.total_memory / (1024**3),
                    'vram_usable_gb': vram_usable,
                    'compute_cap':    f"{props.major}.{props.minor}",
                })

        # NPU AMD Ryzen AI (XDNA) — détection correcte
        # CORRECTION : xlink-clinfo est pour Intel Movidius, pas Ryzen AI
        # Ryzen AI XDNA se détecte via DirectML ou onnxruntime
        try:
            import subprocess
            # Méthode 1 : ROCm / HIP (GPU AMD)
            result = subprocess.run(
                ['rocminfo'], capture_output=True, text=True, timeout=3
            )
            if result.returncode == 0 and 'NPU' in result.stdout:
                devices['npu']['available'] = True
                devices['npu']['memory_gb'] = 4.0
        except Exception:
            pass

        if not devices['npu']['available']:
            try:
                # Méthode 2 : onnxruntime-directml (Ryzen AI XDNA sur Windows)
                import onnxruntime as ort
                providers = ort.get_available_providers()
                if 'DmlExecutionProvider' in providers:
                    devices['npu']['available'] = True
                    devices['npu']['memory_gb'] = 2.0   # NPU partagé RAM système
                    devices['npu']['provider']  = 'DmlExecutionProvider'
            except ImportError:
                pass

        return devices

    def get_optimal_distribution(self, total_snn: int = 20,
                                  neurons_per_snn: int = 256) -> dict:
        """
        Calcule la distribution optimale SNN → devices.

        CORRECTION : utilise _bytes_per_neuron(N) réel au lieu de 100 fixe.
        Distribution : GPU en premier (par capacité VRAM), puis CPU.

        Args:
            total_snn       : Nombre de SNN à créer
            neurons_per_snn : Taille de chaque SNN (pour calcul mémoire exact)

        Returns:
            dict avec distribution, total_neurons, hardware
        """
        bpn          = _bytes_per_neuron(neurons_per_snn)
        snn_mem_gb   = (neurons_per_snn * bpn) / (1024**3)
        distribution = []

        # File de devices disponibles : GPU d'abord (plus rapide), CPU ensuite
        device_queue: List[Tuple] = []
        for gpu in self.devices['cuda']:
            cap = int(gpu['vram_usable_gb'] / snn_mem_gb)
            device_queue.append((f'cuda:{gpu["id"]}', 'gpu', gpu['name'], cap))

        cpu_cap = int(self.devices['cpu']['memory_gb'] / snn_mem_gb)
        device_queue.append(('cpu', 'cpu', 'CPU', cpu_cap))

        # Remplissage greedy : remplit chaque device jusqu'à sa capacité
        queue_idx   = 0
        placed      = 0
        while placed < total_snn and queue_idx < len(device_queue):
            dev, dtype, dname, cap = device_queue[queue_idx]
            slots = min(cap, total_snn - placed)
            for _ in range(slots):
                distribution.append({
                    'device':      dev,
                    'neurons':     neurons_per_snn,
                    'priority':    1.0 if dtype == 'gpu' else 0.7,
                    'device_type': dtype,
                    'device_name': dname,
                })
            placed    += slots
            queue_idx += 1

        # Si pas assez de mémoire pour tous → avertissement
        if placed < total_snn:
            print(f"  [WARN] Mémoire insuffisante : {placed}/{total_snn} SNN placés")

        return {
            'total_snn':     total_snn,
            'placed_snn':    placed,
            'total_neurons': sum(d['neurons'] for d in distribution),
            'bytes_per_neuron': bpn,
            'snn_mem_gb':    round(snn_mem_gb, 4),
            'distribution':  distribution,
            'hardware': {
                'cpu_gb':       round(self.devices['cpu']['memory_gb'], 2),
                'gpu_count':    len(self.devices['cuda']),
                'gpu_total_gb': round(sum(g['vram_usable_gb'] for g in self.devices['cuda']), 2),
                'npu_available': self.devices['npu']['available'],
            },
        }
    
    def print_capabilities(self):
        """Affiche capacités hardware SANS LIMITES."""
        print("=" * 70)
        print("  JARVIX v9.14 — CAPACITÉS HARDWARE (SANS LIMITES)")
        print("=" * 70)

        print(f"\n  CPU:")
        print(f"    Disponible  : OUI")
        print(f"    RAM util.   : {self.devices['cpu']['memory_gb']:.1f} GB ({self.max_usage*100:.0f}%)")

        print(f"\n  GPU:")
        if self.devices['cuda']:
            for i, gpu in enumerate(self.devices['cuda']):
                print(f"    GPU {i}       : {gpu['name']} (sm_{gpu['compute_cap'].replace('.', '')})")
                print(f"      VRAM util.  : {gpu['vram_usable_gb']:.1f} GB ({self.max_usage*100:.0f}%)")
        else:
            print(f"    Disponible  : NON")

        print(f"\n  NPU (Ryzen AI XDNA / DirectML):")
        npu = self.devices['npu']
        print(f"    Disponible  : {'OUI' if npu['available'] else 'NON'}")
        if npu['available']:
            print(f"    Provider    : {npu.get('provider', 'inconnu')}")

        # Capacités réelles (bytes_per_neuron correct)
        n_ref = 256   # taille SNN référence
        bpn   = _bytes_per_neuron(n_ref)
        total_memory = self.devices['cpu']['memory_gb']
        for gpu in self.devices['cuda']:
            total_memory += gpu['vram_usable_gb']
        total_neurons = int((total_memory * 1024**3) / bpn)

        print(f"\n  CAPACITÉS TOTALES (bytes_per_neuron={bpn} pour N={n_ref}) :")
        print(f"    Mémoire tot. : {total_memory:.1f} GB")
        print(f"    Neurones max : {total_neurons:,}")
        print(f"    NOTE: bytes_per_neuron corrigé (était 100, réel={bpn})")
        print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# TEST AUTONOME
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    detector = HardwareDetector(max_usage=0.90)
    detector.print_capabilities()

    print("\n  Distribution automatique pour 20 SNN (N=256)...")
    dist = detector.get_optimal_distribution(total_snn=20, neurons_per_snn=256)

    print(f"\n  Total SNN        : {dist['total_snn']}")
    print(f"  SNN placés       : {dist['placed_snn']}")
    print(f"  Total Neurones   : {dist['total_neurons']:,}")
    print(f"  Mémoire/SNN      : {dist['snn_mem_gb']:.4f} GB")
    print(f"  bytes/neurone    : {dist['bytes_per_neuron']} (corrigé)")
    print(f"\n  Distribution :")

    gpu_count = sum(1 for d in dist['distribution'] if d['device_type'] == 'gpu')
    cpu_count = sum(1 for d in dist['distribution'] if d['device_type'] == 'cpu')
    print(f"    GPU : {gpu_count} SNN")
    print(f"    CPU : {cpu_count} SNN")

    for i, info in enumerate(dist['distribution'][:5]):
        print(f"    SNN {i:<2} : {info['neurons']:>8,} neurones -> {info['device']}")

    if len(dist['distribution']) > 5:
        print(f"    ... et {len(dist['distribution']) - 5} autres SNN")
