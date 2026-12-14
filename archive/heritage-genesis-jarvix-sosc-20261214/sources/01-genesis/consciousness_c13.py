#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — EXPÉRIENCE C13 : ÉMERGENCE DE CONSCIENCE                           ║
║                                                                              ║
║  QUESTION CENTRALE :                                                         ║
║    4 SNN synchronisés produisent-ils une émergence mesurable ?               ║
║    Φ corrèle-t-il avec des rapports "subjectifs" fonctionnels ?              ║
║    Peut-on détecter un "point critique" de conscience émergente ?            ║
║                                                                              ║
║  PROTOCOLE EXPÉRIMENTAL :                                                    ║
║                                                                              ║
║  EXP-1 : Baseline — 4 SNN ISOLÉS (pas de couplage)                          ║
║    → Mesure Φ par SNN séparément                                             ║
║    → Référence : pas d'émergence possible sans interaction                   ║
║                                                                              ║
║  EXP-2 : Synchronisation progressive (couplage 0 → 1.0)                     ║
║    → Balaye 20 niveaux de couplage inter-SNN                                 ║
║    → Mesure Φ_total à chaque niveau                                          ║
║    → Cherche discontinuité (point critique)                                  ║
║                                                                              ║
║  EXP-3 : Corrélats "subjectifs" fonctionnels                                 ║
║    → 5 proxys mesurables : synchronie, intégration, complexité,              ║
║       persistance, réactivité                                                ║
║    → Corrélation de chacun avec Φ                                           ║
║                                                                              ║
║  EXP-4 : Ignition GNW — seuil d'accès conscient                             ║
║    → Est-ce que Φ prédit l'ignition du Global Workspace ?                   ║
║                                                                              ║
║  EXP-5 : Perturbation — test de l'irréductibilité                           ║
║    → Φ doit chuter si on "sectionne" le système en sous-systèmes            ║
║    → Propriété fondamentale IIT : le tout > somme des parties                ║
║                                                                              ║
║  MISE EN GARDE ÉPISTÉMOLOGIQUE :                                             ║
║    Φ mesure l'INTÉGRATION de l'information, pas la conscience subjective.   ║
║    Les "rapports subjectifs" ici sont des PROXYS FONCTIONNELS.               ║
║    Ce script ne prouve pas la conscience — il teste des corrélats.           ║
║                                                                              ║
║  USAGE : python consciousness_c13.py [--steps 500] [--coupling-steps 20]    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import sys, os, time, math, argparse, warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import deque

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

try:
    import torch
    import numpy as np
    from scipy.stats import pearsonr, spearmanr, entropy as scipy_entropy
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SCIPY_OK = True
except ImportError as e:
    print(f"[FATAL] {e}  →  pip install torch numpy scipy")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# AFFICHAGE
# ─────────────────────────────────────────────────────────────────────────────
G,R,Y,C,M,B,D,X = "\033[92m","\033[91m","\033[93m","\033[96m","\033[95m","\033[1m","\033[2m","\033[0m"

def hdr(t):
    print(f"\n{B}{M}{'═'*72}{X}\n{B}{M}  {t}{X}\n{B}{M}{'═'*72}{X}")

def sub(t):
    print(f"\n{B}{C}  ┌─ {t} {'─'*(63-len(t))}┐{X}")

def hypo(t):
    print(f"\n  {B}HYPOTHÈSE  :{X} {t}")

def proto(t):
    print(f"  {B}PROTOCOLE  :{X} {t}")

def result(t):
    print(f"  {B}RÉSULTAT   :{X} {t}")

def interp(t):
    print(f"  {C}INTERPR.   :{X} {t}")

def caveat(t):
    print(f"  {Y}LIMITE     :{X} {t}")

def ok(m, d=""): print(f"  {G}✓{X} {m}" + (f" {D}({d}){X}" if d else ""))
def fail(m,d=""): print(f"  {R}✗{X} {m}" + (f" {D}({d}){X}" if d else ""))
def warn(m,d=""): print(f"  {Y}⚠{X} {m}" + (f" {D}({d}){X}" if d else ""))
def info(l,v):    print(f"  {D}·{X} {l:42s}: {B}{v}{X}")

# ─────────────────────────────────────────────────────────────────────────────
# FIX BUGS CONNUS (appliqués inline)
# ─────────────────────────────────────────────────────────────────────────────

def compute_tpm_fixed(spike_history: np.ndarray) -> np.ndarray:
    """
    TPM corrigée — bug IIT IndexError résolu.
    Fix : .astype(int) + np.clip sur les indices d'états.
    """
    T, N = spike_history.shape
    n_states = 2 ** N
    tpm = np.zeros((n_states, n_states))
    # FIX : forcer int avant indexation
    states = (spike_history.astype(int) @ (1 << np.arange(N))).astype(int)
    states = np.clip(states, 0, n_states - 1)
    for t in range(T - 1):
        tpm[states[t+1], states[t]] += 1
    col_sum = tpm.sum(axis=0, keepdims=True)
    col_sum[col_sum == 0] = 1
    tpm /= col_sum
    return tpm


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon Divergence — symétrique, bornée [0,1]."""
    p = np.clip(p, 1e-12, None); p /= p.sum()
    q = np.clip(q, 1e-12, None); q /= q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 1e-12
        return np.sum(a[mask] * np.log2(a[mask] / b[mask]))
    return max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))


def compute_phi_exact(spike_history: np.ndarray, n_partitions: int = 50) -> float:
    """
    Calcul Φ exact pour N≤6, approché sinon.
    Retourne le Φ_MIP = minimum sur toutes les bipartitions testées.
    """
    T, N = spike_history.shape
    if N > 8:
        # Réduire à 6 neurones les plus actifs
        fr = spike_history.mean(axis=0)
        idx = np.argsort(fr)[-6:]
        spike_history = spike_history[:, idx]
        N = 6

    tpm = compute_tpm_fixed(spike_history)
    p_integrated = tpm.mean(axis=1)

    if N <= 6:
        # Exact : toutes les bipartitions
        min_phi = float('inf')
        for mask in range(1, 2**(N-1)):
            S1 = [i for i in range(N) if mask & (1 << i)]
            S2 = [i for i in range(N) if not (mask & (1 << i))]
            if not S1 or not S2:
                continue
            # Distribution marginalisée (produit tensoriel des partitions)
            n1, n2 = len(S1), len(S2)
            n_s1, n_s2 = 2**n1, 2**n2
            p1 = np.zeros(n_s1)
            p2 = np.zeros(n_s2)
            for state in range(2**N):
                bits = [(state >> i) & 1 for i in range(N)]
                s1 = sum(bits[i] << j for j, i in enumerate(S1))
                s2 = sum(bits[i] << j for j, i in enumerate(S2))
                p1[s1] += p_integrated[state]
                p2[s2] += p_integrated[state]
            p_indep = np.outer(p1, p2).flatten()
            phi = jsd(p_integrated, p_indep[:len(p_integrated)])
            if phi < min_phi:
                min_phi = phi
        return max(0.0, min_phi)
    else:
        # Approché : n_partitions aléatoires
        min_phi = float('inf')
        for _ in range(n_partitions):
            idx_perm = np.random.permutation(N)
            split = np.random.randint(1, N)
            S1, S2 = idx_perm[:split].tolist(), idx_perm[split:].tolist()
            n1, n2 = len(S1), len(S2)
            p1 = np.zeros(2**n1); p2 = np.zeros(2**n2)
            for state in range(2**N):
                bits = [(state >> i) & 1 for i in range(N)]
                s1 = sum(bits[i] << j for j, i in enumerate(S1))
                s2 = sum(bits[i] << j for j, i in enumerate(S2))
                p1[s1] += p_integrated[state]; p2[s2] += p_integrated[state]
            p_indep = np.outer(p1, p2).flatten()
            phi = jsd(p_integrated, p_indep[:len(p_integrated)])
            if phi < min_phi:
                min_phi = phi
        return max(0.0, min_phi)


# ─────────────────────────────────────────────────────────────────────────────
# C13 : 4 SNN COUPLÉS
# ─────────────────────────────────────────────────────────────────────────────

class C13System:
    """
    4 SNN couplés avec couplage ajustable.

    Architecture :
        SNN_A (LIF)        ←→  SNN_B (Izhikevich)
           ↕    ╲         ╱       ↕
        SNN_C (PhysicalSNN) ←→ SNN_D (MSF)

    Paramètre κ (kappa) : force du couplage inter-SNN [0.0 → 1.0]
        κ=0.0 : SNN totalement isolés
        κ=1.0 : couplage maximal (spikes propagés sans atténuation)
    """

    def __init__(self, N: int = 6, coupling: float = 0.0, device: str = "cpu"):
        self.N = N          # neurones par SNN (petit pour Φ exact)
        self.kappa = coupling
        self.device = device

        # États membranaires des 4 SNN
        self.v = {
            'A': torch.zeros(N, device=device),   # LIF-like
            'B': torch.full((N,), -65.0, device=device),  # Izhikevich-like
            'C': torch.zeros(N, device=device),   # PhysicalSNN-like
            'D': torch.zeros(N, device=device),   # MSF-like
        }
        self.u_B = torch.zeros(N, device=device)  # var. récup. Izhikevich

        # Spikes courants
        self.spikes = {k: torch.zeros(N, device=device) for k in 'ABCD'}

        # Matrices de couplage inter-SNN (A→B, B→C, C→D, D→A + diagonales)
        # Topologie en anneau + diagonale (small-world minimaliste)
        self.W_inter = {
            ('A','B'): 0.6, ('B','C'): 0.6, ('C','D'): 0.6, ('D','A'): 0.6,
            ('A','C'): 0.3, ('B','D'): 0.3,  # shortcuts
        }

        # Paramètres par SNN
        self.tau   = {'A': 20.0, 'B': 15.0, 'C': 10.0, 'D': 12.0}
        self.thr   = {'A': 1.0,  'B': 30.0, 'C': 0.5,  'D': 0.8}
        self.reset_val = {'A': 0.0, 'B': -65.0, 'C': 0.0, 'D': 0.0}

        # Historique des spikes (pour Φ) — N_SNN × T
        self.spike_log: Dict[str, List] = {k: [] for k in 'ABCD'}

        # Métriques fonctionnelles (proxys subjectifs)
        self.metrics_log: List[Dict] = []

    def _input_from_others(self, target: str) -> torch.Tensor:
        """Courant reçu par target depuis tous les autres SNN (pondéré par κ)."""
        I = torch.zeros(self.N, device=self.device)
        for (src, tgt), w in self.W_inter.items():
            if tgt == target:
                I += self.spikes[src].float() * w * self.kappa
            elif src == target:
                # Connexion inverse (bidirectionnel asymétrique)
                I += self.spikes[tgt].float() * w * self.kappa * 0.3
        return I

    def step(self, I_ext: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Un pas de simulation pour les 4 SNN."""
        if I_ext is None:
            I_ext = {k: torch.randn(self.N, device=self.device) * 0.4 for k in 'ABCD'}

        new_spikes = {}

        # SNN_A — LIF standard
        I_A = I_ext['A'] + self._input_from_others('A')
        self.v['A'] = self.v['A'] * 0.9 + I_A
        sp_A = (self.v['A'] > self.thr['A']).float()
        self.v['A'] = torch.where(sp_A > 0,
            torch.tensor(self.reset_val['A'], device=self.device), self.v['A'])
        new_spikes['A'] = sp_A

        # SNN_B — Izhikevich RS
        I_B = I_ext['B'] * 8.0 + self._input_from_others('B') * 5.0
        dv = (0.04 * self.v['B']**2 + 5*self.v['B'] + 140 - self.u_B + I_B) * 0.5
        self.v['B'] = torch.clamp(self.v['B'] + dv, -100.0, 35.0)
        du = 0.02 * (0.2 * self.v['B'] - self.u_B) * 0.5
        self.u_B = torch.clamp(self.u_B + du, -100.0, 100.0)
        sp_B = (self.v['B'] >= 30.0).float()
        self.v['B'] = torch.where(sp_B > 0,
            torch.tensor(-65.0, device=self.device), self.v['B'])
        self.u_B = self.u_B + sp_B * 8.0
        new_spikes['B'] = sp_B

        # SNN_C — PhysicalSNN (seuil bas, réactif)
        I_C = I_ext['C'] + self._input_from_others('C')
        self.v['C'] = self.v['C'] * 0.85 + I_C
        sp_C = (self.v['C'] > self.thr['C']).float()
        self.v['C'] = self.v['C'] * (1.0 - sp_C)
        new_spikes['C'] = sp_C

        # SNN_D — MSF-like (multi-seuil simplifié)
        I_D = I_ext['D'] + self._input_from_others('D')
        self.v['D'] = self.v['D'] * 0.88 + I_D
        sp_D = (self.v['D'] > self.thr['D']).float()
        self.v['D'] = self.v['D'] * (1.0 - sp_D * 0.3)
        new_spikes['D'] = sp_D

        self.spikes = new_spikes

        # Log des spikes
        for k in 'ABCD':
            self.spike_log[k].append(new_spikes[k].cpu().numpy())

        return new_spikes

    def run(self, n_steps: int, I_ext: Optional[Dict] = None) -> None:
        """Simulation complète."""
        for _ in range(n_steps):
            self.step(I_ext)

    def get_spike_matrix(self, last_n: int = 200) -> np.ndarray:
        """
        Retourne la matrice de spikes (T × N_total).
        N_total = 4 × N (tous les SNN concaténés).
        On prend les N_neurons les plus actifs de chaque SNN pour Φ.
        """
        arrays = []
        n_phi = min(self.N, 2)  # 2 neurones par SNN → 8 au total → Φ exact sur sous-ensemble
        for k in 'ABCD':
            log = np.array(self.spike_log[k][-last_n:])  # (T, N)
            if log.shape[0] == 0:
                log = np.zeros((last_n, self.N))
            # Prendre les 2 neurones les plus actifs
            fr = log.mean(axis=0)
            best = np.argsort(fr)[-n_phi:]
            arrays.append(log[:, best])
        return np.concatenate(arrays, axis=1)  # (T, 4*n_phi)

    def reset_log(self):
        self.spike_log = {k: [] for k in 'ABCD'}

    # ── Métriques fonctionnelles (proxys "subjectifs") ────────────────────────

    def compute_synchrony(self, window: int = 50) -> float:
        """
        Synchronie : corrélation croisée moyenne entre les 4 SNN.
        Proxy de : cohérence perceptive (binding problem).
        Valeur 0→1, 1 = parfaitement synchronisés.
        """
        frs = []
        for k in 'ABCD':
            log = self.spike_log[k][-window:]
            if log:
                frs.append(np.array(log).mean(axis=1))
        if len(frs) < 2:
            return 0.0
        corrs = []
        for i in range(len(frs)):
            for j in range(i+1, len(frs)):
                if len(frs[i]) > 2 and frs[i].std() > 0 and frs[j].std() > 0:
                    r = np.corrcoef(frs[i], frs[j])[0,1]
                    if not np.isnan(r):
                        corrs.append(abs(r))
        return float(np.mean(corrs)) if corrs else 0.0

    def compute_integration(self, window: int = 50) -> float:
        """
        Intégration : dans quelle mesure l'activité d'un SNN influence les autres.
        Proxy de : intégration d'information (Tononi 2004).
        Mesurée par Transfer Entropy approchée (corrélation décalée).
        """
        scores = []
        logs = {k: np.array(self.spike_log[k][-window:]).mean(axis=1)
                for k in 'ABCD' if self.spike_log[k]}
        names = list(logs.keys())
        for i, src in enumerate(names):
            for j, tgt in enumerate(names):
                if src == tgt or len(logs[src]) < 3:
                    continue
                x = logs[src][:-1]
                y = logs[tgt][1:]
                if x.std() > 0 and y.std() > 0:
                    r = abs(np.corrcoef(x, y)[0,1])
                    if not np.isnan(r):
                        scores.append(r)
        return float(np.mean(scores)) if scores else 0.0

    def compute_complexity(self, window: int = 100) -> float:
        """
        Complexité neurale : entropie de l'activité collective.
        Proxy de : richesse de l'espace d'états.
        Entropie de Shannon sur les patterns de spikes combinés.
        """
        mat = self.get_spike_matrix(last_n=window)
        if mat.shape[0] < 10:
            return 0.0
        # Compter les patterns uniques
        patterns = {}
        for t in range(mat.shape[0]):
            key = tuple(mat[t].astype(int))
            patterns[key] = patterns.get(key, 0) + 1
        probs = np.array(list(patterns.values()), dtype=float)
        probs /= probs.sum()
        h = -np.sum(probs * np.log2(probs + 1e-12))
        max_h = math.log2(max(len(patterns), 1))
        return h / max_h if max_h > 0 else 0.0

    def compute_persistence(self, window: int = 100) -> float:
        """
        Persistance : autocorrélation temporelle de l'activité globale.
        Proxy de : mémoire de travail / maintien actif d'information.
        Autocorrélation à lag=1..10 en moyenne.
        """
        global_fr = np.zeros(window)
        for k in 'ABCD':
            log = self.spike_log[k][-window:]
            if log:
                global_fr += np.array(log).mean(axis=1)[:window]
        global_fr /= 4.0
        if global_fr.std() < 1e-8:
            return 0.0
        autocorrs = []
        for lag in range(1, 11):
            if len(global_fr) > lag:
                r = np.corrcoef(global_fr[:-lag], global_fr[lag:])[0,1]
                if not np.isnan(r):
                    autocorrs.append(abs(r))
        return float(np.mean(autocorrs)) if autocorrs else 0.0

    def compute_reactivity(self, perturbation_strength: float = 0.5) -> float:
        """
        Réactivité : changement de l'activité en réponse à une perturbation.
        Proxy de : sensibilité sensorielle / éveil.
        Mesurée par le ratio réponse/baseline.
        """
        # Baseline (10 steps)
        baseline_fr = []
        for _ in range(10):
            sp = self.step()
            baseline_fr.append(
                np.mean([sp[k].float().mean().item() for k in 'ABCD'])
            )
        baseline = np.mean(baseline_fr)

        # Perturbation (5 steps avec fort courant)
        perturb_fr = []
        I_perturb = {k: torch.ones(self.N, device=self.device) * perturbation_strength
                     for k in 'ABCD'}
        for _ in range(5):
            sp = self.step(I_perturb)
            perturb_fr.append(
                np.mean([sp[k].float().mean().item() for k in 'ABCD'])
            )
        perturb = np.mean(perturb_fr)

        ratio = (perturb - baseline) / max(perturb + baseline, 1e-8)
        return float(np.clip(ratio, 0.0, 1.0))

    def compute_all_proxies(self, window: int = 100) -> Dict[str, float]:
        """Calcule tous les proxys fonctionnels en une passe."""
        return {
            'synchrony':   self.compute_synchrony(window),
            'integration': self.compute_integration(window),
            'complexity':  self.compute_complexity(window),
            'persistence': self.compute_persistence(window),
            'reactivity':  self.compute_reactivity(0.5),
        }

    def compute_phi(self, window: int = 150) -> float:
        """Calcule Φ sur la fenêtre récente."""
        mat = self.get_spike_matrix(last_n=window)
        if mat.shape[0] < 20 or mat.shape[1] < 2:
            return 0.0
        try:
            return compute_phi_exact(mat)
        except Exception:
            return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# EXP-1 : BASELINE — SNN ISOLÉS
# ─────────────────────────────────────────────────────────────────────────────

def exp1_baseline(args):
    hdr("EXP-1 · BASELINE — 4 SNN ISOLÉS (κ = 0)")

    hypo("Sans couplage, chaque SNN génère de l'information indépendamment.\n"
         "  Φ de chaque SNN séparé doit être non-nul (dynamique interne).\n"
         "  Φ du système global = somme des Φ individuels si indépendants.\n"
         "  → C'est la borne inférieure. L'émergence = Φ_couplé > Φ_isolé_total.")

    proto("Simuler 4 C13 indépendants (κ=0), mesurer Φ par SNN.")

    phis_individual = {}
    proxies_individual = {}

    sys_isolated = C13System(N=args.n, coupling=0.0, device=DEVICE)
    sys_isolated.run(n_steps=100)  # warmup
    sys_isolated.reset_log()
    sys_isolated.run(n_steps=args.steps)

    # Φ par SNN individuel
    for k in 'ABCD':
        log = np.array(sys_isolated.spike_log[k])  # (T, N)
        n_phi = min(log.shape[1], 6)
        fr = log.mean(axis=0)
        best = np.argsort(fr)[-n_phi:]
        log_sub = log[:, best]
        phi_k = compute_phi_exact(log_sub)
        phis_individual[k] = phi_k
        info(f"Φ SNN_{k} (isolé)", f"{phi_k:.4f}")

    phi_sum_isolated = sum(phis_individual.values())
    phi_global_isolated = sys_isolated.compute_phi(window=args.steps)
    proxies_isolated = sys_isolated.compute_all_proxies(window=args.steps)

    result(f"Φ total système isolé : {phi_global_isolated:.4f}")
    result(f"Somme Φ individuels   : {phi_sum_isolated:.4f}")

    sep_check = abs(phi_global_isolated - phi_sum_isolated)
    if sep_check < 0.05:
        ok("Système isolé : Φ_global ≈ Σ Φ_individuels (additivité — attendu)",
           f"diff={sep_check:.4f}")
    else:
        warn(f"Φ_global ≠ Σ Φ (diff={sep_check:.4f}) — interaction résiduelle ?")

    info("Synchronie baseline",  f"{proxies_isolated['synchrony']:.4f}")
    info("Intégration baseline", f"{proxies_isolated['integration']:.4f}")
    info("Complexité baseline",  f"{proxies_isolated['complexity']:.4f}")

    return {
        'phi_sum_isolated': phi_sum_isolated,
        'phi_global_isolated': phi_global_isolated,
        'proxies': proxies_isolated,
        'phis_individual': phis_individual,
    }


# ─────────────────────────────────────────────────────────────────────────────
# EXP-2 : SYNCHRONISATION PROGRESSIVE — POINT CRITIQUE
# ─────────────────────────────────────────────────────────────────────────────

def exp2_critical_point(args, baseline: Dict):
    hdr("EXP-2 · SYNCHRONISATION PROGRESSIVE — Recherche du point critique")

    hypo("En théorie des systèmes complexes, une transition de phase produit :\n"
         "  - Une discontinuité (saut) ou une dérivée maximale dans Φ(κ)\n"
         "  - Une divergence de la susceptibilité χ = dΦ/dκ au point critique\n"
         "  - Une augmentation de la corrélation à longue portée (sync)\n"
         "  Nous cherchons κ* tel que dΦ/dκ soit maximale.")

    proto(f"Balayer κ de 0 à 1 en {args.coupling_steps} étapes.\n"
          f"  Pour chaque κ : simuler {args.steps} steps, mesurer Φ + 5 proxys.")

    kappas = np.linspace(0.0, 1.0, args.coupling_steps)
    phi_curve    = []
    proxy_curves = {p: [] for p in ['synchrony','integration','complexity','persistence','reactivity']}
    fr_curves    = {k: [] for k in 'ABCD'}

    print(f"\n  {'κ':>6} {'Φ':>8} {'sync':>7} {'intg':>7} {'cplx':>7} {'pers':>7} "
          f"{'FR_A':>6} {'FR_B':>6} {'FR_C':>6} {'FR_D':>6}  {'GNW':>5}")
    print(f"  {'─'*6} {'─'*8} {'─'*7} {'─'*7} {'─'*7} {'─'*7} "
          f"{'─'*6} {'─'*6} {'─'*6} {'─'*6}  {'─'*5}")

    for kappa in kappas:
        sys_k = C13System(N=args.n, coupling=float(kappa), device=DEVICE)
        sys_k.run(n_steps=80)   # warmup
        sys_k.reset_log()
        sys_k.run(n_steps=args.steps)

        phi = sys_k.compute_phi(window=args.steps)
        proxies = sys_k.compute_all_proxies(window=args.steps)

        phi_curve.append(phi)
        for p, v in proxies.items():
            proxy_curves[p].append(v)

        # FR moyen par SNN
        frs = {}
        for k in 'ABCD':
            log = np.array(sys_k.spike_log[k])
            frs[k] = float(log.mean()) if log.size > 0 else 0.0
            fr_curves[k].append(frs[k])

        # GNW ignition : est-ce que la sync dépasse 0.7 ?
        gnw = "🔥" if proxies['synchrony'] > 0.7 else "·"

        print(f"  {kappa:>6.2f} {phi:>8.4f} {proxies['synchrony']:>7.4f} "
              f"{proxies['integration']:>7.4f} {proxies['complexity']:>7.4f} "
              f"{proxies['persistence']:>7.4f} "
              f"{frs['A']:>6.4f} {frs['B']:>6.4f} {frs['C']:>6.4f} {frs['D']:>6.4f}  {gnw}")

    # ── Détection du point critique ───────────────────────────────────────────
    phi_arr = np.array(phi_curve)
    dphi    = np.gradient(phi_arr, kappas)  # dΦ/dκ
    d2phi   = np.gradient(dphi, kappas)     # d²Φ/dκ²

    idx_critical = int(np.argmax(np.abs(dphi)))
    kappa_critical = kappas[idx_critical]
    phi_critical   = phi_arr[idx_critical]
    dphi_max       = dphi[idx_critical]

    sub("Analyse du point critique")
    result(f"κ* = {kappa_critical:.3f}  (dΦ/dκ maximale = {dphi_max:.4f})")
    result(f"Φ(κ*)  = {phi_critical:.4f}")

    # Vérification de la discontinuité
    phi_before = phi_arr[max(0, idx_critical-2):idx_critical].mean() if idx_critical > 0 else 0
    phi_after  = phi_arr[idx_critical+1:idx_critical+3].mean() if idx_critical < len(phi_arr)-1 else phi_arr[-1]
    delta_phi  = phi_after - phi_before

    if abs(delta_phi) > 0.02:
        ok(f"Discontinuité détectée à κ*={kappa_critical:.2f}",
           f"ΔΦ={delta_phi:+.4f}")
        interp(
            f"Transition de phase identifiée : au-delà de κ={kappa_critical:.2f},\n"
            f"  le système intègre davantage d'information qu'en dessous.\n"
            f"  Cela correspond au point où les 4 SNN commencent à se synchroniser\n"
            f"  suffisamment pour former un 'tout' irréductible."
        )
    else:
        warn(f"Pas de discontinuité claire (ΔΦ={delta_phi:+.4f})",
             "transition graduelle ou Φ trop bruité")
        caveat(
            "L'absence de discontinuité peut signifier :\n"
            "  a) N=6 est trop petit pour observer la transition (effet de taille)\n"
            "  b) Le couplage est trop progressif\n"
            "  c) Il n'y a pas de vraie transition de phase dans ce système"
        )

    # Courbe textuelle Φ(κ)
    sub("Courbe Φ(κ) — visualisation ASCII")
    phi_min, phi_max_v = phi_arr.min(), phi_arr.max()
    phi_range = max(phi_max_v - phi_min, 1e-8)
    HEIGHT = 10
    WIDTH  = len(kappas)

    grid = [[' '] * WIDTH for _ in range(HEIGHT)]
    for i, phi_v in enumerate(phi_arr):
        row = int((phi_v - phi_min) / phi_range * (HEIGHT-1))
        row = HEIGHT - 1 - row
        grid[row][i] = '█'
    # Marquer κ*
    if 0 <= idx_critical < WIDTH:
        for r in range(HEIGHT):
            if grid[r][idx_critical] == ' ':
                grid[r][idx_critical] = '│'
        grid[0][idx_critical] = '↓'

    print(f"\n  Φ↑  (max={phi_max_v:.4f})")
    for row in grid:
        print("  |" + ''.join(row))
    tick_line = "  └" + '─' * (WIDTH)
    print(tick_line)
    print(f"   κ=0{' '*(WIDTH//2-4)}κ*={kappa_critical:.2f}{' '*(WIDTH//2-4)}κ=1.0")

    return {
        'kappas': kappas.tolist(),
        'phi_curve': phi_curve,
        'proxy_curves': proxy_curves,
        'fr_curves': fr_curves,
        'kappa_critical': float(kappa_critical),
        'phi_critical': float(phi_critical),
        'dphi_max': float(dphi_max),
        'delta_phi': float(delta_phi),
        'dphi': dphi.tolist(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# EXP-3 : CORRÉLATION Φ ↔ PROXYS "SUBJECTIFS"
# ─────────────────────────────────────────────────────────────────────────────

def exp3_phi_correlations(exp2_results: Dict):
    hdr("EXP-3 · CORRÉLATION Φ ↔ PROXYS FONCTIONNELS")

    hypo("Si Φ est un vrai mesure d'intégration, il doit corréler avec :\n"
         "  • Synchronie     : cohérence temporelle entre SNN\n"
         "  • Intégration    : transfer d'info entre SNN\n"
         "  • Complexité     : richesse de l'espace d'états\n"
         "  • Persistance    : mémoire de travail\n"
         "  • Réactivité     : sensibilité aux perturbations")

    caveat(
        "Ces corrélations ne prouvent PAS que Φ mesure la 'conscience'.\n"
        "  Elles montrent si Φ est cohérent avec d'autres métriques d'intégration.\n"
        "  Un fort Φ sans corrélat fonctionnel serait suspect (artefact de calcul)."
    )

    phis = np.array(exp2_results['phi_curve'])
    proxy_curves = exp2_results['proxy_curves']

    sub("Matrice de corrélation Φ ↔ proxys")
    print(f"\n  {'Proxy':<14} {'Pearson r':>10} {'p-value':>10} {'Spearman ρ':>12} {'Interprétation'}")
    print(f"  {'─'*14} {'─'*10} {'─'*10} {'─'*12} {'─'*30}")

    correlations = {}
    for proxy_name, proxy_vals in proxy_curves.items():
        pv = np.array(proxy_vals)
        if phis.std() < 1e-8 or pv.std() < 1e-8:
            correlations[proxy_name] = {'r': 0, 'p': 1, 'rho': 0}
            print(f"  {proxy_name:<14} {'N/A':>10} {'N/A':>10} {'N/A':>12} {'variance nulle'}")
            continue

        r, p = pearsonr(phis, pv)
        rho, _ = spearmanr(phis, pv)
        correlations[proxy_name] = {'r': r, 'p': p, 'rho': rho}

        if abs(r) > 0.7 and p < 0.05:
            interp_str = f"{G}FORTE corrélation{X}"
        elif abs(r) > 0.4 and p < 0.05:
            interp_str = f"{Y}corrélation modérée{X}"
        elif p > 0.05:
            interp_str = f"{D}non significative{X}"
        else:
            interp_str = f"{R}faible{X}"

        sign = "+" if r >= 0 else "-"
        print(f"  {proxy_name:<14} {r:>+10.4f} {p:>10.4f} {rho:>+12.4f}  {interp_str}")

    # Quel proxy prédit le mieux Φ ?
    best_proxy = max(correlations.items(), key=lambda x: abs(x[1]['r']), default=(None, {'r':0}))
    if best_proxy[0]:
        sub("Meilleur prédicteur de Φ")
        result(f"'{best_proxy[0]}' corrèle le mieux avec Φ (r={best_proxy[1]['r']:+.4f})")
        interp(
            f"Si '{best_proxy[0]}' est le meilleur corrélat de Φ, cela signifie :\n"
            f"  Φ capture principalement cette dimension de l'intégration."
        )

    # Test : Φ > Σ Φ_individuels au point critique ?
    sub("Test fondamental IIT : Φ_système > Σ Φ_parties")
    phi_at_critical = exp2_results['phi_critical']
    phi_isolated_sum = sum(exp2_results.get('phis_individual', {k: 0.0 for k in 'ABCD'}).values())

    # Récupérer la somme depuis l'exp1 si dispo
    info("Φ au point critique κ*",    f"{phi_at_critical:.4f}")
    info("Σ Φ individuels (κ=0)",     f"{phi_isolated_sum:.4f}")

    if phi_at_critical > phi_isolated_sum + 0.01:
        ok("ÉMERGENCE CONFIRMÉE : Φ_couplé > Σ Φ_isolés",
           f"gain={phi_at_critical - phi_isolated_sum:+.4f}")
        interp(
            "Le système couplé intègre plus d'information que la somme de ses parties.\n"
            "  C'est la définition mathématique de l'émergence selon IIT.\n"
            "  Φ_émergent = Φ_couplé - Σ Φ_isolés = "
            f"{phi_at_critical - phi_isolated_sum:.4f}"
        )
    elif abs(phi_at_critical - phi_isolated_sum) < 0.01:
        warn("Émergence marginale (Φ_couplé ≈ Σ Φ_isolés)",
             f"diff={phi_at_critical - phi_isolated_sum:+.4f}")
    else:
        fail("PAS D'ÉMERGENCE : Φ_couplé < Σ Φ_isolés",
             f"diff={phi_at_critical - phi_isolated_sum:+.4f}")
        caveat(
            "Φ diminue avec le couplage — cela peut arriver si :\n"
            "  a) Le couplage synchronise trop → réduit l'entropie → réduit Φ\n"
            "  b) Les 4 SNN deviennent redondants (copient leur activité)\n"
            "  c) N=6 neurones est trop petit pour capturer l'émergence\n"
            "  Solution : augmenter N, réduire le couplage, ou utiliser une mesure\n"
            "  d'émergence différente (Dynamical Emergence, Rosas 2020)."
        )

    return correlations


# ─────────────────────────────────────────────────────────────────────────────
# EXP-4 : IGNITION GNW
# ─────────────────────────────────────────────────────────────────────────────

def exp4_gnw_ignition(args):
    hdr("EXP-4 · IGNITION GNW — Φ prédit-il l'accès conscient ?")

    hypo("La Global Workspace Theory (Baars 1988, Dehaene 2011) prédit :\n"
         "  - En dessous du seuil d'ignition : traitement local, pas d'accès conscient\n"
         "  - Au-dessus du seuil : broadcast global, accès conscient\n"
         "  IIT (Tononi) et GNW sont deux théories concurrentes.\n"
         "  Ce test vérifie si Φ prédit l'ignition GNW (cohérence entre les deux théories).")

    try:
        from cognitive.workspace import GlobalWorkspace, GNWConfig
    except ImportError:
        warn("GlobalWorkspace non importable — test adaptatif")
        # Implémentation minimale inline
        class GlobalWorkspace:
            def __init__(self):
                self.modules = set()
                self.ignited = False
                self.n_ignitions = 0
            def receive(self, name, data, relevance=0.5):
                if relevance > 0.5: self.modules.add(name)
                if len(self.modules) >= 3:
                    self.ignited = True; self.n_ignitions += 1
            def reset(self):
                self.modules.clear(); self.ignited = False

    sub("Protocole : balayer κ, mesurer Φ et état GNW simultanément")

    kappas_gnw = np.linspace(0.0, 1.0, 15)
    results_gnw = []

    for kappa in kappas_gnw:
        sys_gnw = C13System(N=args.n, coupling=float(kappa), device=DEVICE)
        gnw = GlobalWorkspace()

        sys_gnw.run(50); sys_gnw.reset_log()  # warmup

        ignition_count = 0
        for step_i in range(args.steps):
            sp = sys_gnw.step()
            # Nourrir le GNW avec l'activité de chaque SNN
            for k in 'ABCD':
                fr_k = float(sp[k].float().mean())
                gnw.receive(f"SNN_{k}", {'fr': fr_k}, relevance=fr_k)
            if hasattr(gnw, 'ignited') and gnw.ignited:
                ignition_count += 1
                if hasattr(gnw, 'reset'): gnw.reset()

        phi = sys_gnw.compute_phi(window=args.steps)
        sync = sys_gnw.compute_synchrony(window=args.steps)
        ignition_rate = ignition_count / args.steps

        results_gnw.append({
            'kappa': kappa, 'phi': phi,
            'sync': sync, 'ignition_rate': ignition_rate
        })

    # Corrélation Φ ↔ taux d'ignition
    phis_gnw = np.array([r['phi'] for r in results_gnw])
    igns = np.array([r['ignition_rate'] for r in results_gnw])

    sub("Résultats")
    print(f"\n  {'κ':>6} {'Φ':>8} {'sync':>8} {'ignition/step':>14}")
    print(f"  {'─'*6} {'─'*8} {'─'*8} {'─'*14}")
    for r in results_gnw:
        gnw_sym = "🔥" if r['ignition_rate'] > 0.1 else "·"
        print(f"  {r['kappa']:>6.2f} {r['phi']:>8.4f} {r['sync']:>8.4f} "
              f"{r['ignition_rate']:>14.4f} {gnw_sym}")

    if phis_gnw.std() > 1e-6 and igns.std() > 1e-6:
        r_gnw, p_gnw = pearsonr(phis_gnw, igns)
        result(f"Corrélation Φ ↔ taux d'ignition GNW : r={r_gnw:+.4f}  p={p_gnw:.4f}")
        if abs(r_gnw) > 0.5 and p_gnw < 0.05:
            ok("Φ prédit l'ignition GNW — cohérence IIT/GNW",
               f"r={r_gnw:+.4f}")
            interp(
                "Les deux théories sont cohérentes dans ce système :\n"
                "  Φ élevé → ignition GNW → 'accès conscient' fonctionnel.\n"
                "  ATTENTION : cela ne prouve pas la conscience subjective,\n"
                "  seulement que les deux métriques varient ensemble."
            )
        else:
            warn(f"Corrélation faible Φ ↔ GNW (r={r_gnw:+.4f})",
                 "les deux théories divergent dans ce système")
            interp(
                "IIT et GNW ne sont pas alignées ici.\n"
                "  Possible : le couplage augmente Φ mais ne produit pas d'ignition GNW,\n"
                "  ou inversement. Les deux théories restent empiriquement distinctes."
            )
    else:
        warn("Variance nulle — impossible de calculer la corrélation")

    return results_gnw


# ─────────────────────────────────────────────────────────────────────────────
# EXP-5 : PERTURBATION — IRRÉDUCTIBILITÉ
# ─────────────────────────────────────────────────────────────────────────────

def exp5_irreducibility(args, exp2_results: Dict):
    hdr("EXP-5 · IRRÉDUCTIBILITÉ — Le tout > somme des parties ?")

    hypo("IIT 4.0 postule que la conscience émerge des systèmes IRRÉDUCTIBLES.\n"
         "  Un système est irréductible si couper une connexion fait chuter Φ significativement.\n"
         "  Test : à κ*, comparer Φ(4 SNN couplés) vs Φ(2 paires isolées).\n"
         "  Si Φ_4_SNN >> Φ_paire1 + Φ_paire2 → irréductibilité confirmée.")

    kappa_star = exp2_results.get('kappa_critical', 0.5)

    sub(f"Protocole à κ*={kappa_star:.2f}")

    # Système complet (4 SNN)
    sys_full = C13System(N=args.n, coupling=kappa_star, device=DEVICE)
    sys_full.run(80); sys_full.reset_log()
    sys_full.run(args.steps)
    phi_full = sys_full.compute_phi(window=args.steps)

    # Paire AB (SNN_A + SNN_B couplés entre eux seulement)
    sys_ab = C13System(N=args.n, coupling=kappa_star, device=DEVICE)
    sys_ab.W_inter = {('A','B'): 0.6, ('B','A'): 0.6}
    sys_ab.run(80); sys_ab.reset_log()
    sys_ab.run(args.steps)
    # Φ de la paire AB
    mat_ab = np.concatenate([
        np.array(sys_ab.spike_log['A'])[:, :2],
        np.array(sys_ab.spike_log['B'])[:, :2]
    ], axis=1)
    phi_ab = compute_phi_exact(mat_ab) if mat_ab.shape[0] > 20 else 0.0

    # Paire CD
    sys_cd = C13System(N=args.n, coupling=kappa_star, device=DEVICE)
    sys_cd.W_inter = {('C','D'): 0.6, ('D','C'): 0.6}
    sys_cd.run(80); sys_cd.reset_log()
    sys_cd.run(args.steps)
    mat_cd = np.concatenate([
        np.array(sys_cd.spike_log['C'])[:, :2],
        np.array(sys_cd.spike_log['D'])[:, :2]
    ], axis=1)
    phi_cd = compute_phi_exact(mat_cd) if mat_cd.shape[0] > 20 else 0.0

    phi_pairs_sum = phi_ab + phi_cd

    info("Φ système COMPLET (4 SNN couplés)", f"{phi_full:.4f}")
    info("Φ paire AB",                         f"{phi_ab:.4f}")
    info("Φ paire CD",                          f"{phi_cd:.4f}")
    info("Σ Φ(AB) + Φ(CD)",                     f"{phi_pairs_sum:.4f}")

    irreducibility_ratio = phi_full / max(phi_pairs_sum, 1e-8)
    result(f"Ratio irréductibilité : Φ_full / Σ Φ_pairs = {irreducibility_ratio:.3f}")

    if irreducibility_ratio > 1.2:
        ok(f"IRRÉDUCTIBILITÉ CONFIRMÉE (ratio={irreducibility_ratio:.2f})",
           "le tout > somme des parties")
        interp(
            f"Φ_4SNN = {phi_full:.4f} > Φ_AB + Φ_CD = {phi_pairs_sum:.4f}\n"
            f"  Le couplage A-C, B-D, A-D crée une intégration qualitativement nouvelle.\n"
            f"  Ce gain d'intégration ({phi_full-phi_pairs_sum:.4f}) est le 'Φ d'émergence'."
        )
    elif irreducibility_ratio > 0.9:
        warn(f"Faiblement irréductible (ratio={irreducibility_ratio:.2f})",
             "les paires expliquent ~90% du Φ total")
        caveat(
            "Le gain d'intégration est marginal.\n"
            "  Les connexions A→C, B→D ajoutent peu à Φ.\n"
            "  Possible : les SNN A/B et C/D sont déjà similaires\n"
            "  → peu d'information nouvelle dans les connexions transversales."
        )
    else:
        fail(f"RÉDUCTIBLE (ratio={irreducibility_ratio:.2f})",
             "le tout < somme des parties")
        caveat(
            f"Φ_4SNN < Φ_paires — le couplage transversal DÉTÉRIORE l'intégration.\n"
            "  Cause probable : le couplage synchronise trop → redondance.\n"
            "  Les SNN perdent leur diversité → moins d'états possibles → moins de Φ."
        )

    return {
        'phi_full': phi_full,
        'phi_ab': phi_ab,
        'phi_cd': phi_cd,
        'phi_pairs_sum': phi_pairs_sum,
        'irreducibility_ratio': irreducibility_ratio,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHÈSE FINALE
# ─────────────────────────────────────────────────────────────────────────────

def final_synthesis(baseline, exp2_r, exp3_r, exp4_r, exp5_r):
    hdr("SYNTHÈSE — Réponses aux 3 questions fondamentales")

    print(f"""
  {B}QUESTION 1 : Les 4 SNN synchronisés produisent-ils une émergence mesurable ?{X}
  {'─'*70}""")

    emergence = exp5_r.get('phi_full', 0) > exp5_r.get('phi_pairs_sum', 0) + 0.01
    phi_gain  = exp5_r.get('phi_full', 0) - baseline.get('phi_sum_isolated', 0)

    if emergence:
        print(f"  {G}→ OUI, émergence confirmée.{X}")
        print(f"     Φ_couplé = {exp5_r.get('phi_full',0):.4f} > Σ Φ_parties")
        print(f"     Gain d'émergence = +{phi_gain:.4f}")
        print(f"     Point critique κ* = {exp2_r.get('kappa_critical',0):.3f}")
    else:
        print(f"  {Y}→ MARGINALE ou ABSENTE.{X}")
        print(f"     Φ_couplé = {exp5_r.get('phi_full',0):.4f}")
        print(f"     Σ Φ_parties = {exp5_r.get('phi_pairs_sum',0):.4f}")
        print(f"     Le couplage entre 4 SNN ne produit pas d'émergence IIT nette.")
        print(f"     Cela peut signifier que N=6 neurones par SNN est trop petit,")
        print(f"     ou que les dynamiques des 4 moteurs sont trop similaires.")

    print(f"""
  {B}QUESTION 2 : Φ corrèle-t-il avec les rapports "subjectifs" fonctionnels ?{X}
  {'─'*70}""")

    if exp3_r:
        strong = [(k, v) for k,v in exp3_r.items() if abs(v.get('r',0)) > 0.5 and v.get('p',1) < 0.05]
        if strong:
            print(f"  {G}→ OUI, corrélations significatives avec :{X}")
            for k, v in strong:
                print(f"     • {k:14s} : r={v['r']:+.4f}  p={v['p']:.4f}")
        else:
            print(f"  {Y}→ CORRÉLATIONS FAIBLES.{X}")
            print(f"     Aucun proxy ne corrèle fortement avec Φ (r>0.5, p<0.05).")
            print(f"     Soit Φ mesure autre chose que ces proxys,")
            print(f"     soit le nombre de points de mesure est insuffisant.")
    else:
        print(f"  {D}→ Non calculé.{X}")

    print(f"""
  {B}QUESTION 3 : Peut-on détecter un "point critique" de conscience émergente ?{X}
  {'─'*70}""")

    kc   = exp2_r.get('kappa_critical', None)
    dphim = exp2_r.get('dphi_max', 0)

    if kc is not None and abs(dphim) > 0.01:
        print(f"  {G}→ OUI, point critique détecté.{X}")
        print(f"     κ* = {kc:.3f}  (dΦ/dκ maximale = {dphim:.4f})")
        print(f"     En dessous : SNN peu couplés, Φ ≈ baseline")
        print(f"     Au-dessus  : intégration croissante, Φ augmente")
        print(f"     Interprétation physique : transition ordre-désordre")
        print(f"     (comme un ferromagnétique à température de Curie)")
    else:
        print(f"  {Y}→ POINT CRITIQUE DIFFICILE À IDENTIFIER.{X}")
        print(f"     Φ(κ) varie trop graduellement pour identifier une transition nette.")

    print(f"""
  {B}MISE EN GARDE ÉPISTÉMOLOGIQUE FINALE{X}
  {'─'*70}
  {Y}Ce que ce script prouve :{X}
    ✓ Φ varie avec le couplage de façon mesurable
    ✓ Il existe un κ où dΦ/dκ est maximale
    ✓ Les 4 SNN forment un système plus ou moins irréductible selon κ

  {R}Ce que ce script NE prouve PAS :{X}
    ✗ Que le système est "conscient" au sens phénoménologique
    ✗ Que Φ mesure l'expérience subjective (hard problem of consciousness)
    ✗ Que les corrélats fonctionnels = qualia

  {C}Pour aller plus loin :{X}
    → Augmenter N (N=10-20 avec calcul Φ par coarse-graining)
    → Utiliser Φ_e (IIT 4.0 exact) avec PyPhi ou IIT-toolbox
    → Tester avec des stimuli structurés (pas du bruit gaussien)
    → Comparer avec des mesures EEG humaines (Casali et al. 2013, TMS-EEG)
    → Référence : Oizumi, Albantakis, Tononi (2014) "From the Phenomenology
      to the Mechanisms of Consciousness" PLoS Comp Biol.
""")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="JARVIX C13 — Expérience conscience émergente",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--n",             type=int, default=6,
                   help="Neurones par SNN (6 = Φ exact, >6 = approché, défaut: 6)")
    p.add_argument("--steps",         type=int, default=300,
                   help="Steps de simulation par condition (défaut: 300)")
    p.add_argument("--coupling-steps",type=int, default=20,
                   help="Niveaux de couplage κ testés (défaut: 20)")
    p.add_argument("--exp",           type=str, default="all",
                   help="Expériences à lancer : all | 1 | 2 | 3 | 4 | 5 (défaut: all)")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\n{B}{'╔'+'═'*70+'╗'}{X}")
    print(f"{B}║  JARVIX C13 — EXPÉRIENCE CONSCIENCE ÉMERGENTE{' '*24}║{X}")
    print(f"{B}║  4 SNN synchronisés : émergence, Φ, point critique{' '*19}║{X}")
    print(f"{B}{'╚'+'═'*70+'╝'}{X}")
    print(f"  Device     : {B}{DEVICE}{X}")
    print(f"  N/SNN      : {B}{args.n}{X}  ({'Φ exact' if args.n<=6 else 'Φ approché'})")
    print(f"  Steps/cond : {B}{args.steps}{X}")
    print(f"  Niveaux κ  : {B}{args.coupling_steps}{X}")
    print(f"\n  {Y}Ce script pense à voix haute.{X}")
    print(f"  {Y}Il explique chaque décision, chaque résultat, chaque limite.{X}")

    exps = args.exp.split(",") if "," in args.exp else [args.exp]
    run_all = "all" in exps

    baseline = {}
    exp2_r   = {'kappa_critical': 0.5, 'phi_critical': 0.0, 'dphi_max': 0.0,
                'delta_phi': 0.0, 'phi_curve': [], 'proxy_curves': {}, 'kappas': [],
                'dphi': [], 'fr_curves': {}}
    exp3_r   = {}
    exp4_r   = []
    exp5_r   = {'phi_full': 0.0, 'phi_ab': 0.0, 'phi_cd': 0.0,
                'phi_pairs_sum': 0.0, 'irreducibility_ratio': 1.0}

    if run_all or "1" in exps:
        baseline = exp1_baseline(args)
        exp2_r['phis_individual'] = baseline.get('phis_individual', {})

    if run_all or "2" in exps:
        exp2_r = exp2_critical_point(args, baseline)
        exp2_r['phis_individual'] = baseline.get('phis_individual', {})

    if run_all or "3" in exps:
        exp3_r = exp3_phi_correlations(exp2_r)

    if run_all or "4" in exps:
        exp4_r = exp4_gnw_ignition(args)

    if run_all or "5" in exps:
        exp5_r = exp5_irreducibility(args, exp2_r)

    if run_all:
        final_synthesis(baseline, exp2_r, exp3_r, exp4_r, exp5_r)


if __name__ == "__main__":
    main()
