#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX v9.9 — DEBUG SNN SILENT
===============================
Pourquoi certains SNN ne spikent pas ?
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from multi_snn.all_19_snn import SNN_FACTORY

print("=" * 70)
print("  JARVIX v9.9 — DEBUG SNN SILENT")
print("=" * 70)

# SNN à tester
silent_snns = ['FractalSNN', 'HH', 'Izhikevich', 'QIF']

print("\n  Test des SNN SILENT avec différents inputs...\n")

for name in silent_snns:
    print(f"  {'='*60}")
    print(f"  {name}")
    print(f"  {'='*60}")
    
    try:
        snn = SNN_FACTORY[name](n_neurons=1000, device='cpu')
        
        # Test avec différents inputs
        test_cases = [
            ("Input faible", torch.randn(1000) * 0.5),
            ("Input moyen", torch.randn(1000) * 2.0),
            ("Input fort", torch.randn(1000) * 5.0),
            ("Input très fort", torch.randn(1000) * 10.0),
            ("Input constant", torch.ones(1000) * 5.0),
        ]
        
        for test_name, I_ext in test_cases:
            spikes = snn.forward(I_ext)
            fr = spikes.float().mean().item() * 100
            n_spikes = int(spikes.sum().item())
            
            status = "ACTIF" if fr > 0.1 else "SILENT"
            print(f"    {test_name:<15} : {fr:>6.2f}% — {n_spikes:>4} spikes — {status}")
        
        # Vérifier paramètres internes
        if hasattr(snn, 'v'):
            print(f"\n    État interne :")
            print(f"      v (membrane)     : min={snn.v.min().item():.3f}, max={snn.v.max().item():.3f}")
        
        if hasattr(snn, 'threshold'):
            print(f"      threshold        : {snn.threshold if isinstance(snn.threshold, (int, float)) else f'min={snn.threshold.min().item():.3f}, max={snn.threshold.max().item():.3f}'}")
        
        if hasattr(snn, 'tau'):
            print(f"      tau              : min={snn.tau.min().item():.3f}, max={snn.tau.max().item():.3f}")
        
    except Exception as e:
        print(f"    ERREUR : {str(e)[:60]}")
    
    print()

print("=" * 70)
print("  ANALYSE TERMINÉE")
print("=" * 70)

# Résumé
print("\n  RÉSUMÉ :")
print("  " + "-" * 68)

for name in silent_snns:
    try:
        snn = SNN_FACTORY[name](n_neurons=1000, device='cpu')
        I = torch.randn(1000) * 10.0
        spikes = snn.forward(I)
        fr = spikes.float().mean().item() * 100
        
        if fr < 0.1:
            cause = "⚠️  Seuil trop haut OU Input insuffisant"
        else:
            cause = "✓ OK avec input fort"
        
        print(f"  {name:<15} : {fr:>6.2f}% — {cause}")
    except Exception as e:
        print(f"  {name:<15} : ERREUR — {str(e)[:40]}")

print("\n" + "=" * 70)
print("\n  SOLUTIONS POSSIBLES :")
print("  1. Augmenter l'input (I_ext * 10 ou plus)")
print("  2. Baisser le seuil (threshold)")
print("  3. Changer les constantes (tau, v_rest, etc.)")
print("=" * 70 + "\n")
