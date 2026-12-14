#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX v9.5 — BENCHMARK COMPLET DES 19 SNN
===========================================
Mesure les performances individuelles et interconnectées de tous les SNN.

Métriques collectées :
  - Vitesse (steps/sec)
  - Firing rate moyen
  - Diversité des patterns (Lempel-Ziv)
  - Stabilité (CV du FR)
  - Mémoire (Hurst exponent)
  - Complexité (entropie de Shannon)
  - Sensibilité aux inputs
  - Consommation mémoire VRAM
"""

import torch
import time
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import defaultdict
from multi_snn.all_19_snn import ALL_19_SNN, create_unified_snn
from multi_snn.full_interconnect import FullInterconnectBus


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRIQUES
# ─────────────────────────────────────────────────────────────────────────────

def lempel_ziv_complexity(spike_train: torch.Tensor) -> float:
    """Complexité Lempel-Ziv d'un train de spikes."""
    seq = (spike_train.float() > 0.5).cpu().numpy().astype(bool)
    n = len(seq)
    if n == 0:
        return 0.0
    words = set()
    w = ""
    for bit in seq:
        w += "1" if bit else "0"
        if w not in words:
            words.add(w)
            w = ""
    return len(words) / max(n / max(np.log2(n + 1), 1.0), 1.0)


def shannon_entropy(spike_train: torch.Tensor, bins: int = 16) -> float:
    """Entropie de Shannon d'un train de spikes."""
    hist = torch.histc(spike_train.float(), bins=bins, min=0, max=1)
    prob = hist / (hist.sum() + 1e-10)
    prob = prob[prob > 0]
    return float(-torch.sum(prob * torch.log2(prob)).item())


def hurst_exponent(fr_history: List[float]) -> float:
    """Exposant de Hurst (mémoire long-terme)."""
    if len(fr_history) < 10:
        return 0.5
    x = np.array(fr_history) - np.mean(fr_history)
    cumsum = np.cumsum(x)
    R = cumsum.max() - cumsum.min()
    S = np.std(x) + 1e-8
    RS = R / S
    if RS <= 0:
        return 0.0
    return np.clip(np.log(max(RS, 1.0)) / np.log(len(fr_history)), 0.0, 1.0)


def cv_fr(fr_history: List[float]) -> float:
    """Coefficient de variation du firing rate (stabilité)."""
    if len(fr_history) < 5:
        return 0.0
    arr = np.array(fr_history)
    mean = arr.mean()
    if mean < 1e-6:
        return 0.0
    return arr.std() / mean


# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARK INDIVIDUEL
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_individual_snn(snn_name: str, n_neurons: int = 128,
                              n_steps: int = 100,
                              device: str = 'cuda') -> Dict[str, Any]:
    """
    Benchmark individuel d'un SNN.
    
    Métriques :
      - Vitesse (steps/sec)
      - Firing rate moyen et std
      - LZ complexity
      - Shannon entropy
      - Hurst exponent
      - CV (stabilité)
      - Sensibilité (réponse à différents inputs)
      - Mémoire VRAM (estimée)
    """
    
    try:
        snn = create_unified_snn(snn_name, n_neurons, device, bus=None)
        snn.eval()
        
        # Warmup
        I_warmup = torch.randn(n_neurons, device=device) * 0.5
        for _ in range(10):
            snn.forward(I_warmup)
        snn.reset()
        
        # Collecte des données
        fr_history = []
        spike_trains = []
        times = []
        
        # Benchmark de vitesse
        t_start = time.perf_counter()
        
        for step in range(n_steps):
            # Input variable pour tester la sensibilité
            I_ext = torch.randn(n_neurons, device=device) * (0.3 + 0.4 * np.random.rand())
            
            t0 = time.perf_counter()
            spikes = snn.forward(I_ext)
            t1 = time.perf_counter()
            
            fr = spikes.float().mean().item()
            fr_history.append(fr)
            spike_trains.append(spikes.cpu().clone())
            times.append(t1 - t0)
        
        t_total = time.perf_counter() - t_start
        steps_per_sec = n_steps / t_total
        
        # Calcul des métriques
        fr_arr = np.array(fr_history)
        fr_mean = float(fr_arr.mean())
        fr_std = float(fr_arr.std())
        
        # Concaténer tous les spike trains pour LZ
        all_spikes = torch.cat(spike_trains)
        lz = lempel_ziv_complexity(all_spikes)
        
        # Entropie de Shannon (sur le FR)
        entropy = shannon_entropy(torch.tensor(fr_history))
        
        # Hurst (mémoire long-terme)
        hurst = hurst_exponent(fr_history)
        
        # CV (stabilité)
        cv = cv_fr(fr_history)
        
        # Sensibilité (variance de la réponse à inputs variables)
        sensitivity = float(np.std(fr_arr) / (fr_mean + 1e-8))
        
        # Latence
        latency_ms = float(np.mean(times) * 1000)
        
        # VRAM estimée (paramètres + buffers)
        vram_mb = sum(p.numel() * p.element_size() for p in snn.parameters())
        vram_mb += sum(b.numel() * b.element_size() for b in snn.buffers())
        vram_mb = vram_mb / (1024 * 1024)
        
        # Score composite (0-100)
        # Pondération : vitesse (30%), diversité (25%), stabilité (25%), mémoire (20%)
        speed_score = min(steps_per_sec / 2000, 1.0) * 30  # Normalisé à 2000 steps/sec max
        diversity_score = min(lz / 1.5, 1.0) * 25  # LZ max théorique ≈ 1.5
        stability_score = max(0, (1 - cv)) * 25  # CV bas = stable
        memory_score = max(0, (1 - hurst + 0.5)) * 20  # Hurst ≈ 0.5-0.8
        
        composite_score = speed_score + diversity_score + stability_score + memory_score
        
        return {
            'snn_name': snn_name,
            'status': 'OK',
            
            # Performance
            'steps_per_sec': round(steps_per_sec, 1),
            'latency_ms': round(latency_ms, 3),
            'total_time_s': round(t_total, 2),
            
            # Activité
            'fr_mean': round(fr_mean, 4),
            'fr_std': round(fr_std, 4),
            'fr_cv': round(cv, 4),
            
            # Complexité
            'lz_complexity': round(lz, 4),
            'shannon_entropy': round(entropy, 4),
            'hurst_exponent': round(hurst, 4),
            
            # Sensibilité
            'sensitivity': round(sensitivity, 4),
            
            # Mémoire
            'vram_mb': round(vram_mb, 2),
            
            # Score composite
            'composite_score': round(composite_score, 1),
        }
        
    except Exception as e:
        return {
            'snn_name': snn_name,
            'status': 'FAIL',
            'error': str(e)[:100],
        }


# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARK INTERCONNECTÉ
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_interconnected(n_neurons: int = 128,
                              n_steps: int = 100,
                              device: str = 'cuda') -> Dict[str, Any]:
    """
    Benchmark des 19 SNN interconnectés.
    
    Métriques :
      - Performance globale (steps/sec)
      - Flux moyen dans le bus
      - Synchronisation (corrélations)
      - Avalanches
      - Plasticité (évolution des poids)
      - Contribution par SNN
    """
    
    try:
        # Initialiser le bus
        bus = FullInterconnectBus(
            ALL_19_SNN,
            device=device,
            use_plasticity=True,
            use_reward=True,
            sleep_interval=n_steps // 2
        )
        
        # Créer tous les SNN
        snns = {}
        for name in ALL_19_SNN:
            snns[name] = create_unified_snn(name, n_neurons, device, bus=None)
        
        # Collecte des données
        fr_by_snn = defaultdict(list)
        flux_history = []
        weight_start = bus.get_weight_matrix().clone()
        
        t_start = time.perf_counter()
        
        for step in range(n_steps):
            I_ext = torch.randn(n_neurons, device=device) * 0.5
            
            # Faire tourner chaque SNN
            for name, snn in snns.items():
                spikes = snn.forward(I_ext)
                bus.publish(name, spikes, reward=0.1 * np.random.rand())
                fr = spikes.float().mean().item()
                fr_by_snn[name].append(fr)
            
            flux_history.append(bus.flux_history[-1]['total_flux'] if bus.flux_history else 0)
        
        t_total = time.perf_counter() - t_start
        steps_per_sec = n_steps / t_total
        
        # Métriques globales
        weight_end = bus.get_weight_matrix()
        weight_change = (weight_end - weight_start).abs().mean().item()
        
        mean_flux = float(np.mean(flux_history))
        max_flux = float(np.max(flux_history))
        avalanche_count = bus.avalanche_count
        
        # Corrélations inter-SNN
        correlations = []
        for i, name1 in enumerate(ALL_19_SNN):
            for name2 in ALL_19_SNN[i+1:]:
                fr1 = np.array(fr_by_snn[name1])
                fr2 = np.array(fr_by_snn[name2])
                if fr1.std() > 1e-8 and fr2.std() > 1e-8:
                    corr = np.corrcoef(fr1, fr2)[0, 1]
                    correlations.append(corr)
        
        mean_correlation = float(np.mean(correlations)) if correlations else 0.0
        max_correlation = float(np.max([abs(c) for c in correlations])) if correlations else 0.0
        
        # Contribution par SNN
        snn_contributions = {}
        for name in ALL_19_SNN:
            fr_arr = np.array(fr_by_snn[name])
            snn_contributions[name] = {
                'fr_mean': float(fr_arr.mean()),
                'fr_std': float(fr_arr.std()),
                'cv': float(fr_arr.std() / (fr_arr.mean() + 1e-8)),
            }
        
        # Score d'efficacité collective
        # Basé sur : diversité (corrélations basses), stabilité (CV bas), flux modéré
        diversity_collective = 1 - abs(mean_correlation)  # Plus corrélations basses = mieux
        stability_collective = 1 - np.mean([c['cv'] for c in snn_contributions.values()])
        flux_optimal = 1 - abs(mean_flux - 0.3) / 0.3  # Flux optimal ≈ 0.3
        
        collective_score = (diversity_collective * 40 + 
                           stability_collective * 40 + 
                           flux_optimal * 20)
        
        return {
            'status': 'OK',
            
            # Performance globale
            'steps_per_sec': round(steps_per_sec, 1),
            'total_time_s': round(t_total, 2),
            
            # Flux
            'mean_flux': round(mean_flux, 4),
            'max_flux': round(max_flux, 4),
            'avalanche_count': avalanche_count,
            
            # Synchronisation
            'mean_correlation': round(mean_correlation, 4),
            'max_correlation': round(max_correlation, 4),
            
            # Plasticité
            'weight_change': round(weight_change, 4),
            
            # Contributions par SNN
            'snn_contributions': snn_contributions,
            
            # Score collectif
            'collective_score': round(collective_score, 1),
        }
        
    except Exception as e:
        return {
            'status': 'FAIL',
            'error': str(e)[:100],
        }


# ─────────────────────────────────────────────────────────────────────────────
# RAPPORT COMPLET
# ─────────────────────────────────────────────────────────────────────────────

def generate_full_report(individual_results: List[Dict],
                         interconnected_result: Dict) -> str:
    """Génère un rapport texte complet des performances."""
    
    lines = []
    lines.append("=" * 80)
    lines.append("  JARVIX v9.5 — RAPPORT COMPLET DES PERFORMANCES DES 19 SNN")
    lines.append("=" * 80)
    lines.append("")
    
    # ── 1. PERFORMANCE INDIVIDUELLE ────────────────────────────────────────
    lines.append("─" * 80)
    lines.append("  1. PERFORMANCE INDIVIDUELLE (par SNN)")
    lines.append("─" * 80)
    lines.append("")
    
    # Trier par score composite
    sorted_individual = sorted(
        [r for r in individual_results if r.get('status') == 'OK'],
        key=lambda x: x['composite_score'],
        reverse=True
    )
    
    # En-tête du tableau
    lines.append(f"  {'Rang':<5} {'SNN':<15} {'Score':<8} {'Steps/s':<10} {'FR%':<8} {'LZ':<6} {'CV':<6} {'Hurst':<6}")
    lines.append("  " + "─" * 75)
    
    for rank, r in enumerate(sorted_individual, 1):
        lines.append(f"  {rank:<5} {r['snn_name']:<15} {r['composite_score']:<8.1f} "
                    f"{r['steps_per_sec']:<10.1f} {r['fr_mean']*100:<8.2f} "
                    f"{r['lz_complexity']:<6.3f} {r['fr_cv']:<6.3f} {r['hurst_exponent']:<6.3f}")
    
    lines.append("")
    
    # Meilleurs et moins bons
    if sorted_individual:
        best = sorted_individual[0]
        worst = sorted_individual[-1]
        
        lines.append("  🏆 MEILLEURS PERFORMEURS INDIVIDUELS :")
        lines.append(f"     • Score global    : {best['snn_name']} ({best['composite_score']:.1f}/100)")
        lines.append(f"     • Vitesse         : {max(sorted_individual, key=lambda x: x['steps_per_sec'])['snn_name']} "
                    f"({max(sorted_individual, key=lambda x: x['steps_per_sec'])['steps_per_sec']:.1f} steps/s)")
        lines.append(f"     • Diversité (LZ)  : {max(sorted_individual, key=lambda x: x['lz_complexity'])['snn_name']} "
                    f"({max(sorted_individual, key=lambda x: x['lz_complexity'])['lz_complexity']:.3f})")
        lines.append(f"     • Stabilité (CV)  : {min(sorted_individual, key=lambda x: x['fr_cv'])['snn_name']} "
                    f"({min(sorted_individual, key=lambda x: x['fr_cv'])['fr_cv']:.3f})")
        lines.append(f"     • Mémoire (Hurst) : {min(sorted_individual, key=lambda x: x['hurst_exponent'])['snn_name']} "
                    f"({min(sorted_individual, key=lambda x: x['hurst_exponent'])['hurst_exponent']:.3f})")
        
        lines.append("")
        lines.append("  📉 MOINS BONS PERFORMEURS INDIVIDUELS :")
        lines.append(f"     • Score global    : {worst['snn_name']} ({worst['composite_score']:.1f}/100)")
        lines.append(f"     • Vitesse         : {min(sorted_individual, key=lambda x: x['steps_per_sec'])['snn_name']} "
                    f"({min(sorted_individual, key=lambda x: x['steps_per_sec'])['steps_per_sec']:.1f} steps/s)")
        lines.append(f"     • Instable (CV)   : {max(sorted_individual, key=lambda x: x['fr_cv'])['snn_name']} "
                    f"({max(sorted_individual, key=lambda x: x['fr_cv'])['fr_cv']:.3f})")
    
    lines.append("")
    
    # ── 2. PERFORMANCE INTERCONNECTÉE ──────────────────────────────────────
    lines.append("─" * 80)
    lines.append("  2. PERFORMANCE INTERCONNECTÉE (19 SNN ensemble)")
    lines.append("─" * 80)
    lines.append("")
    
    if interconnected_result.get('status') == 'OK':
        ir = interconnected_result
        
        lines.append(f"  Performance globale :")
        lines.append(f"    • Steps/sec         : {ir['steps_per_sec']:.1f}")
        lines.append(f"    • Temps total       : {ir['total_time_s']:.2f} s")
        lines.append(f"    • Score collectif   : {ir['collective_score']:.1f}/100")
        lines.append("")
        
        lines.append(f"  Dynamique collective :")
        lines.append(f"    • Flux moyen        : {ir['mean_flux']:.4f}")
        lines.append(f"    • Flux max          : {ir['max_flux']:.4f}")
        lines.append(f"    • Avalanches        : {ir['avalanche_count']}")
        lines.append(f"    • Corrélation moy.  : {ir['mean_correlation']:.4f}")
        lines.append(f"    • Corrélation max   : {ir['max_correlation']:.4f}")
        lines.append("")
        
        lines.append(f"  Plasticité :")
        lines.append(f"    • Changement poids  : {ir['weight_change']:.4f}")
        lines.append("")
        
        # Meilleurs contributeurs
        contribs = ir['snn_contributions']
        
        best_fr = max(contribs.items(), key=lambda x: x[1]['fr_mean'])
        most_stable = min(contribs.items(), key=lambda x: x[1]['cv'])
        most_variable = max(contribs.items(), key=lambda x: x[1]['cv'])
        
        lines.append(f"  🏆 MEILLEURS CONTRIBUTEURS (interconnecté) :")
        lines.append(f"     • FR le plus élevé   : {best_fr[0]} ({best_fr[1]['fr_mean']*100:.2f}%)")
        lines.append(f"     • Plus stable        : {most_stable[0]} (CV={most_stable[1]['cv']:.3f})")
        
        lines.append("")
        lines.append(f"  📉 CONTRIBUTEURS MOINS PERFORMANTS :")
        lines.append(f"     • FR le plus faible  : {min(contribs.items(), key=lambda x: x[1]['fr_mean'])[0]} "
                    f"({min(contribs.items(), key=lambda x: x[1]['fr_mean'])[1]['fr_mean']*100:.2f}%)")
        lines.append(f"     • Plus variable      : {most_variable[0]} (CV={most_variable[1]['cv']:.3f})")
    
    lines.append("")
    
    # ── 3. PROFIL DÉTAILLÉ PAR SNN ─────────────────────────────────────────
    lines.append("─" * 80)
    lines.append("  3. PROFIL DÉTAILLÉ PAR SNN")
    lines.append("─" * 80)
    lines.append("")
    
    for r in sorted_individual:
        name = r['snn_name']
        
        # Déterminer les points forts et faibles
        strengths = []
        weaknesses = []
        
        if r['steps_per_sec'] > 1000:
            strengths.append("Rapide")
        elif r['steps_per_sec'] < 300:
            weaknesses.append("Lent")
        
        if r['lz_complexity'] > 0.8:
            strengths.append("Diversifié")
        elif r['lz_complexity'] < 0.4:
            weaknesses.append("Peu diversifié")
        
        if r['fr_cv'] < 0.3:
            strengths.append("Stable")
        elif r['fr_cv'] > 0.7:
            weaknesses.append("Instable")
        
        if r['hurst_exponent'] < 0.6:
            strengths.append("Mémoire courte")
        elif r['hurst_exponent'] > 0.8:
            weaknesses.append("Trop persistant")
        
        if r['fr_mean'] > 0.3:
            strengths.append("Actif")
        elif r['fr_mean'] < 0.05:
            weaknesses.append("Peu actif")
        
        strengths_str = ", ".join(strengths) if strengths else "Aucun point fort marqué"
        weaknesses_str = ", ".join(weaknesses) if weaknesses else "Aucune faiblesse marquée"
        
        lines.append(f"  {name}:")
        lines.append(f"    • Score composite : {r['composite_score']:.1f}/100")
        lines.append(f"    • Vitesse         : {r['steps_per_sec']:.1f} steps/s ({r['latency_ms']:.2f} ms/step)")
        lines.append(f"    • Firing rate     : {r['fr_mean']*100:.2f}% (σ={r['fr_std']*100:.2f}%)")
        lines.append(f"    • Stabilité (CV)  : {r['fr_cv']:.3f}")
        lines.append(f"    • Diversité (LZ)  : {r['lz_complexity']:.3f}")
        lines.append(f"    • Entropie        : {r['shannon_entropy']:.3f} bits")
        lines.append(f"    • Mémoire (Hurst) : {r['hurst_exponent']:.3f}")
        lines.append(f"    • Sensibilité     : {r['sensitivity']:.3f}")
        lines.append(f"    • VRAM            : {r['vram_mb']:.1f} MB")
        lines.append(f"    • Points forts    : {strengths_str}")
        lines.append(f"    • Faiblesses      : {weaknesses_str}")
        lines.append("")
    
    lines.append("")
    lines.append("=" * 80)
    lines.append("  FIN DU RAPPORT")
    lines.append("=" * 80)
    
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def run_full_benchmark(n_neurons: int = 128,
                       n_steps: int = 100,
                       device: str = 'cuda') -> Tuple[List[Dict], Dict, str]:
    """
    Lance le benchmark complet et retourne les résultats.
    """
    
    print("=" * 80)
    print(f"  JARVIX v9.5 — BENCHMARK COMPLET DES 19 SNN")
    print("=" * 80)
    print(f"  Configuration : N={n_neurons} neurones, {n_steps} steps, device={device}")
    print("")
    
    # 1. Benchmarks individuels
    print("[1/3] Benchmarks individuels...")
    individual_results = []
    
    for i, snn_name in enumerate(ALL_19_SNN, 1):
        print(f"  [{i:2d}/19] {snn_name:<15} ...", end=" ", flush=True)
        result = benchmark_individual_snn(snn_name, n_neurons, n_steps, device)
        individual_results.append(result)
        
        if result['status'] == 'OK':
            print(f"✓ {result['steps_per_sec']:>6.1f} steps/s, score={result['composite_score']:>5.1f}")
        else:
            print(f"✗ FAIL: {result.get('error', 'Unknown')[:40]}")
    
    print("")
    
    # 2. Benchmark interconnecté
    print("[2/3] Benchmark interconnecté (19 SNN ensemble)...")
    interconnected_result = benchmark_interconnected(n_neurons, n_steps, device)
    
    if interconnected_result['status'] == 'OK':
        print(f"  ✓ {interconnected_result['steps_per_sec']:.1f} steps/s, "
              f"score collectif={interconnected_result['collective_score']:.1f}")
    else:
        print(f"  ✗ FAIL: {interconnected_result.get('error', 'Unknown')[:40]}")
    
    print("")
    
    # 3. Génération du rapport
    print("[3/3] Génération du rapport...")
    report = generate_full_report(individual_results, interconnected_result)
    
    print("")
    print("  ✓ Rapport généré")
    print("")
    
    return individual_results, interconnected_result, report


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Benchmark complet des 19 SNN")
    parser.add_argument('--n_neurons', type=int, default=128,
                       help="Nombre de neurones par SNN (défaut: 128)")
    parser.add_argument('--n_steps', type=int, default=100,
                       help="Nombre de steps (défaut: 100)")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help="Device: cpu ou cuda (défaut: auto)")
    parser.add_argument('--output', type=str, default=None,
                       help="Fichier de sortie pour le rapport (optionnel)")
    
    args = parser.parse_args()
    
    # Lancer le benchmark
    individual, interconnected, report = run_full_benchmark(
        n_neurons=args.n_neurons,
        n_steps=args.n_steps,
        device=args.device
    )
    
    # Afficher le rapport
    print(report)
    
    # Sauvegarder si demandé
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n  >> Rapport sauvegardé dans : {args.output}")
    
    # Sauvegarde automatique dans docs/
    default_output = 'docs/BENCHMARK_19_SNN.md'
    with open(default_output, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\n  >> Rapport sauvegardé dans : {default_output}")
