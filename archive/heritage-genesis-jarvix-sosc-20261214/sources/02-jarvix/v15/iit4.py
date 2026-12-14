#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — IIT 4.0 (Integrated Information Theory)                            ║
║  Calcul de Φ (Phi) — Information Intégrée                                    ║
║                                                                              ║
║  Référence : Oizumi et al. (2023), PLOS Computational Biology               ║
║              Albantakis et al. (2022), arXiv:2212.14787                     ║
║                                                                              ║
║  Métriques :                                                                 ║
║    • Φ (Phi) : Information intégrée totale                                   ║
║    • MIP : Minimum Information Partition                                     ║
║    • TPM : Transition Probability Matrix                                     ║
║    • JSD : Jensen-Shannon Divergence (IIT 4.0)                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
from scipy.special import entr
from scipy.stats import entropy

from config import IIT4Config


class IIT4Calculator:
    """
    Calculateur IIT 4.0 (Integrated Information Theory).
    
    Implémente le calcul de Φ (Phi) selon IIT 4.0 :
      • TPM (Transition Probability Matrix)
      • JSD (Jensen-Shannon Divergence)
      • MIP (Minimum Information Partition)
      • Φ total et Φ local
    """
    
    def __init__(self, config: Optional[IIT4Config] = None):
        self.config = config or IIT4Config()
        self.N = self.config.N
        
        # TPM (2^N × 2^N, mais on utilise des approximations pour N > 6)
        self.tpm: Optional[np.ndarray] = None
        
        # Résultats
        self.phi_total: float = 0.0
        self.phi_local: Dict[int, float] = {}
        self.mip: Optional[Tuple] = None
        
        # Niveaux de conscience
        self.phi_minimal = self.config.phi_minimal
        self.phi_moyen = self.config.phi_moyen
        self.phi_eleve = self.config.phi_eleve
    
    def compute_tpm(self, spike_history: np.ndarray,
                    n_states: int = None) -> np.ndarray:
        """
        Calcule la TPM (Transition Probability Matrix).

        TPM[s', s] = P(état_t+1 = s' | état_t = s)

        Pour N > 10, utilise coarse-graining (Hoel et al. 2013).
        Pour 6 < N <= 10, utilise approximation par échantillonnage.
        Pour N <= 6, calcul exact (2^N états).

        Args :
            spike_history : (T, N) binaire
            n_states : Nombre d'états (2^N max)

        Returns :
            TPM : (n_states, n_states)
        """
        T, N = spike_history.shape

        # Pour N > 10, on utilise coarse-graining (Hoel et al. 2013)
        if N > 10:
            # Calculer TPM avec coarse-graining (n_groups=6)
            tpm = self._compute_tpm_approx(spike_history, n_groups=6)
            self.coarse_graining_labels = getattr(self, 'coarse_graining_labels', None)
            return tpm
        
        # Pour 6 < N <= 10, approximation par échantillonnage
        elif N > 6:
            # Échantillonnage de transitions (pas coarse-graining)
            return self._compute_tpm_sampling(spike_history, n_samples=10000)

        # N <= 6 : calcul exact
        n_states = n_states or (2 ** N)
        tpm = np.zeros((n_states, n_states))

        # Convertir les spikes en états (binaire → entier)
        states = (spike_history @ (1 << np.arange(N))).astype(int)
        states = np.clip(states, 0, n_states - 1)

        # Compter les transitions
        for t in range(T - 1):
            s = states[t]
            s_next = states[t + 1]
            tpm[s_next, s] += 1

        # Normaliser (probabilités conditionnelles)
        col_sum = tpm.sum(axis=0, keepdims=True)
        col_sum[col_sum == 0] = 1  # Éviter division par zéro
        tpm = tpm / col_sum

        self.tpm = tpm
        return tpm
    
    def _compute_tpm_sampling(self, spike_history: np.ndarray,
                               n_samples: int = 10000) -> np.ndarray:
        """
        Approximation de TPM pour 6 < N <= 10 par échantillonnage.
        
        Alternative au coarse-graining pour N moyen.
        """
        T, N = spike_history.shape
        n_states = min(2 ** N, n_samples)
        tpm = np.zeros((n_states, n_states))
        
        # Échantillonner transitions
        indices = np.random.choice(T - 1, size=min(n_samples, T-1), replace=True)
        
        for idx in indices:
            s = int(spike_history[idx] @ (1 << np.arange(N)))
            s_next = int(spike_history[idx + 1] @ (1 << np.arange(N)))
            s = np.clip(s, 0, n_states - 1)
            s_next = np.clip(s_next, 0, n_states - 1)
            tpm[s_next, s] += 1
        
        # Normaliser
        col_sum = tpm.sum(axis=0, keepdims=True)
        col_sum[col_sum == 0] = 1
        tpm = tpm / col_sum
        
        self.tpm = tpm
        return tpm
    
    def _compute_tpm_approx(self, spike_history: np.ndarray,
                            n_groups: int = 6) -> np.ndarray:
        """
        Approximation de TPM pour N > 6 par COARSE-GRAINING.
        
        CORRECTION : Remplace l'indépendance des neurones (FAUX → Φ→0)
        par le coarse-graining par groupes corrélés.
        
        Référence : Hoel et al. (2013), PNAS 110:9349
        "Quantifying causal emergence shows that macro can beat micro"
        
        Méthode :
          1. Grouper les neurones par corrélation (k-means)
          2. Créer des macro-états (moyenne par groupe)
          3. Calculer TPM sur macro-états (2^n_groups états)
        
        Args:
            spike_history : (T, N) binaire
            n_groups : Nombre de groupes (≤6 pour calcul exact, défaut=6)
        
        Returns:
            TPM : (2^n_groups, 2^n_groups) sur macro-états
        """
        T, N = spike_history.shape
        
        # 1. Grouper les neurones par corrélation (k-means)
        try:
            from sklearn.cluster import KMeans
            
            # Matrice de corrélation (N × N)
            corr = np.corrcoef(spike_history.T)
            corr = np.nan_to_num(corr)  # Gérer NaN (colonnes constantes)
            
            # K-means sur matrice de corrélation
            km = KMeans(n_clusters=n_groups, n_init=10, random_state=42)
            labels = km.fit_predict(corr)
            
        except ImportError:
            # Fallback : groupes consécutifs si sklearn absent
            labels = np.array([i * n_groups // N for i in range(N)])
        
        # 2. Créer macro-états (moyenne par groupe)
        macro = np.zeros((T, n_groups))
        for g in range(n_groups):
            mask = labels == g
            if mask.sum() > 0:
                macro[:, g] = spike_history[:, mask].mean(axis=1)
        
        # 3. Binariser les macro-états (seuil=0.5)
        macro_binary = (macro > 0.5).astype(int)
        
        # 4. Calculer TPM sur macro-états
        n_states = 2 ** n_groups
        tpm = np.zeros((n_states, n_states))
        
        # Convertir macro-états en états (binaire → entier)
        states = macro_binary @ (1 << np.arange(n_groups))
        states = np.clip(states.astype(int), 0, n_states - 1)
        
        # Compter les transitions
        for t in range(T - 1):
            s = states[t]
            s_next = states[t + 1]
            tpm[s_next, s] += 1
        
        # Normaliser (probabilités conditionnelles)
        col_sum = tpm.sum(axis=0, keepdims=True)
        col_sum[col_sum == 0] = 1  # Éviter division par zéro
        tpm = tpm / col_sum
        
        self.tpm = tpm
        self.coarse_graining_labels = labels  # Sauvegarder pour analyse
        
        return tpm
    
    def compute_jsd(self, p: np.ndarray, q: np.ndarray) -> float:
        """
        Calcule la JSD (Jensen-Shannon Divergence).
        
        JSD(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
        où M = 0.5 * (P + Q)
        
        IIT 4.0 utilise JSD au lieu de KL pour la symétrie.
        """
        # Distribution moyenne
        m = 0.5 * (p + q)
        
        # KL divergences
        kl_pm = entropy(p, m, base=2)
        kl_qm = entropy(q, m, base=2)
        
        # JSD
        jsd = 0.5 * (kl_pm + kl_qm)
        
        return jsd
    
    def compute_phi_mip(self, tpm: np.ndarray = None,
                        partition: Tuple[List[int], List[int]] = None) -> float:
        """
        Calcule Φ pour une partition MIP donnée.

        Φ = min_partitions JSD(P_intégrée || P_partitionnée)

        Args :
            tpm : Transition Probability Matrix
            partition : (S1, S2) où S1 ∪ S2 = {0, ..., N-1}

        Returns :
            phi : Information intégrée pour cette partition
        """
        if tpm is None:
            tpm = self.tpm

        if tpm is None:
            raise ValueError("TPM non initialisée")

        # Si pas de partition, utiliser la partition complète
        if partition is None:
            half = self.N // 2
            partition = (list(range(half)), list(range(half, self.N)))

        S1, S2 = partition
        n1, n2 = len(S1), len(S2)
        n_states = tpm.shape[0]  # 2^N
        N = int(np.log2(n_states))
        
        # CORRECTION : Marginalisation correcte sur les états combinés
        # Distribution stationnaire (moyenne sur les colonnes)
        p_integrated = tpm.mean(axis=1)
        p_integrated = p_integrated / p_integrated.sum()
        
        # Marginalisation correcte
        p1 = np.zeros(2**n1)
        p2 = np.zeros(2**n2)
        
        for state in range(n_states):
            bits = [(state >> i) & 1 for i in range(N)]
            s1_idx = sum(bits[i] << j for j, i in enumerate(S1))
            s2_idx = sum(bits[i] << j for j, i in enumerate(S2))
            p1[s1_idx] += p_integrated[state]
            p2[s2_idx] += p_integrated[state]
        
        # Produit tensoriel des marginales (hypothèse d'indépendance)
        p_partitioned = np.outer(p1, p2).flatten()
        
        # Aligner les dimensions
        min_len = min(len(p_integrated), len(p_partitioned))
        return self.compute_jsd(p_integrated[:min_len], p_partitioned[:min_len])
    
    def _compute_phi_approx(self, tpm: np.ndarray,
                            partition: Tuple[List[int], List[int]]) -> float:
        """
        Approximation de Φ pour N > 6.
        
        Utilise la corrélation entre les partitions.
        """
        S1, S2 = partition
        
        # Corrélation croisée entre partitions
        # Φ ≈ 1 - (indépendance)
        
        # Activité moyenne par partition
        activity_S1 = tpm[S1, :, 1].mean() if tpm.ndim == 3 else 0.5
        activity_S2 = tpm[S2, :, 1].mean() if tpm.ndim == 3 else 0.5
        
        # Φ ≈ différence entre activité conjointe et produit
        phi = abs(activity_S1 - activity_S2)
        
        return phi
    
    def find_mip(self, spike_history: np.ndarray) -> Tuple[Tuple, float]:
        """
        Trouve le MIP (Minimum Information Partition).

        Le MIP est la partition qui minimise Φ.

        Pour N > 10, utilise une approximation (coarse-graining + partitions partielles).
        Pour N <= 10, teste toutes les partitions.
        """
        T, N = spike_history.shape

        # Pour N <= 10, calcul exact
        if N <= 10:
            # Calculer TPM exacte
            tpm = self.compute_tpm(spike_history)
            return self._find_mip_exact(tpm)
        
        # Pour N > 10, approximation avec coarse-graining
        else:
            # Calculer TPM avec coarse-graining (n_groups=6)
            tpm = self._compute_tpm_approx(spike_history, n_groups=6)
            return self._find_mip_coarse_grained(tpm, N, n_groups=6)
    
    def _find_mip_coarse_grained(self, tpm: np.ndarray, N: int, 
                                  n_groups: int = 6) -> Tuple[Tuple, float]:
        """
        Trouve MIP approximatif avec coarse-graining (N > 10).
        
        Référence : Hoel et al. (2013), PNAS 110:9349
        
        Le coarse-graining réduit N neurones à n_groups macro-neurones.
        On cherche le MIP sur les macro-neurones (2^n_groups partitions max).
        
        Args:
            tpm : TPM sur macro-états (2^n_groups × 2^n_groups)
            N : Nombre original de neurones
            n_groups : Nombre de groupes (défaut=6)
        
        Returns:
            MIP approximatif, Φ estimé
        """
        # Sur macro-états, on peut tester toutes les partitions
        min_phi = float('inf')
        best_partition = None
        
        # Tester partitions sur macro-groupes
        for mask in range(1, 2**n_groups):
            G1 = [g for g in range(n_groups) if mask & (1 << g)]
            G2 = [g for g in range(n_groups) if not (mask & (1 << g))]
            
            if len(G1) == 0 or len(G2) == 0:
                continue
            
            # Calculer Φ pour cette partition macro
            phi = self._compute_phi_macro(tpm, G1, G2, n_groups)
            
            if phi < min_phi:
                min_phi = phi
                best_partition = (G1, G2)
        
        # Mapper macro-groupes vers neurones originaux
        if hasattr(self, 'coarse_graining_labels') and best_partition:
            G1, G2 = best_partition
            # Neurones dans chaque macro-groupe
            S1 = [i for i in range(N) if self.coarse_graining_labels[i] in G1]
            S2 = [i for i in range(N) if self.coarse_graining_labels[i] in G2]
            best_partition = (S1, S2)
        else:
            # Fallback : partition arbitraire
            best_partition = (list(range(N//2)), list(range(N//2, N)))
        
        self.mip = best_partition
        self.phi_total = min_phi
        
        return best_partition, min_phi
    
    def _compute_phi_macro(self, tpm: np.ndarray, G1: List[int], 
                           G2: List[int], n_groups: int) -> float:
        """
        Calcule Φ pour une partition macro.
        
        Args:
            tpm : TPM sur macro-états
            G1, G2 : Groupes de macro-neurones
            n_groups : Nombre total de groupes
        
        Returns:
            Φ pour cette partition
        """
        n1, n2 = len(G1), len(G2)
        n_states = 2 ** n_groups
        
        # Distributions effectives (conditionnelles)
        p_eff_1 = np.zeros(n_states)
        p_eff_2 = np.zeros(n_states)
        
        # Calculer p_eff pour chaque sous-système
        for s in range(n_states):
            # État s décomposé en bits
            bits = [(s >> j) & 1 for j in range(n_groups)]
            
            # Indices pour G1 et G2
            s1_idx = sum(bits[i] << j for j, i in enumerate(G1))
            s2_idx = sum(bits[i] << j for j, i in enumerate(G2))
            
            # Marginales
            p_eff_1[s] = tpm[s1_idx, s1_idx] if s1_idx < tpm.shape[0] else 0
            p_eff_2[s] = tpm[s2_idx, s2_idx] if s2_idx < tpm.shape[0] else 0
        
        # Distribution produit (partitionnée)
        p_prod = np.outer(p_eff_1, p_eff_2).flatten()[:n_states]
        p_prod = p_prod / (p_prod.sum() + 1e-10)
        
        # JSD entre TPM et produit
        jsd = self.compute_jsd(tpm[:, 0], p_prod)
        
        return max(0.0, jsd)

    def _find_mip_exact(self, tpm: np.ndarray) -> Tuple[Tuple, float]:
        """Trouve MIP exact (N <= 10)."""
        min_phi = float('inf')
        best_partition = None
        
        # Tester toutes les partitions non-triviales
        for mask in range(1, 2**(self.N-1)):
            S1 = [i for i in range(self.N) if mask & (1 << i)]
            S2 = [i for i in range(self.N) if not (mask & (1 << i))]
            
            if len(S1) == 0 or len(S2) == 0:
                continue
            
            phi = self.compute_phi_mip(tpm, (S1, S2))
            
            if phi < min_phi:
                min_phi = phi
                best_partition = (S1, S2)
        
        self.mip = best_partition
        self.phi_total = min_phi
        
        return best_partition, min_phi
    
    def _find_mip_approx(self, tpm: np.ndarray, 
                         spike_history: np.ndarray,
                         n_partitions: int = 100) -> Tuple[Tuple, float]:
        """Trouve MIP approximatif (N > 10)."""
        T, N = spike_history.shape
        min_phi = float('inf')
        best_partition = None
        
        # Échantillonner des partitions aléatoires
        for _ in range(n_partitions):
            # Partition aléatoire
            indices = np.random.permutation(N)
            split = np.random.randint(1, N)
            S1 = indices[:split].tolist()
            S2 = indices[split:].tolist()
            
            phi = self.compute_phi_mip(tpm, (S1, S2))
            
            if phi < min_phi:
                min_phi = phi
                best_partition = (S1, S2)
        
        self.mip = best_partition
        self.phi_total = min_phi
        
        return best_partition, min_phi
    
    def compute_phi_total(self, spike_history: np.ndarray) -> float:
        """
        Calcule Φ total (information intégrée totale).
        
        Φ = Φ(MIP) = minimum sur toutes les partitions
        """
        mip, phi = self.find_mip(spike_history)
        return phi
    
    def compute_phi_local(self, spike_history: np.ndarray) -> Dict[int, float]:
        """
        Calcule Φ local pour chaque neurone.
        
        Φ_i = contribution du neurone i à Φ total
        """
        T, N = spike_history.shape
        phi_local = {}
        
        # Φ total de référence
        phi_total = self.compute_phi_total(spike_history)
        
        # Pour chaque neurone, calculer Φ sans ce neurone
        for n in range(N):
            # Exclure le neurone n
            mask = np.ones(N, dtype=bool)
            mask[n] = False
            
            spike_excl = spike_history[:, mask]
            
            # Φ sans le neurone n
            phi_without_n = self.compute_phi_total(spike_excl)
            
            # Contribution
            phi_local[n] = phi_total - phi_without_n
        
        self.phi_local = phi_local
        return phi_local
    
    def get_consciousness_level(self, phi: float = None) -> str:
        """
        Détermine le niveau de conscience basé sur Φ.
        
        Returns :
            level : "NON_CONSCIENT", "CONSCIENT_MINIMAL", 
                    "CONSCIENT_MOYEN", "CONSCIENT_ELEVE"
        """
        if phi is None:
            phi = self.phi_total
        
        if phi < self.phi_minimal:
            return "NON_CONSCIENT"
        elif phi < self.phi_moyen:
            return "CONSCIENT_MINIMAL"
        elif phi < self.phi_eleve:
            return "CONSCIENT_MOYEN"
        else:
            return "CONSCIENT_ELEVE"
    
    def get_statistics(self) -> Dict[str, float]:
        """Retourne les statistiques IIT 4.0."""
        return {
            'phi_total': self.phi_total,
            'phi_local_mean': np.mean(list(self.phi_local.values())) if self.phi_local else 0.0,
            'phi_local_std': np.std(list(self.phi_local.values())) if self.phi_local else 0.0,
            'phi_local_max': max(self.phi_local.values()) if self.phi_local else 0.0,
            'consciousness_level': self.get_consciousness_level()
        }
    
    def reset(self):
        """Réinitialise les résultats."""
        self.tpm = None
        self.phi_total = 0.0
        self.phi_local = {}
        self.mip = None


# ============================================================================
# TESTS
# ============================================================================

def run_tests():
    """Tests IIT 4.0."""
    print("\n" + "="*70)
    print("  JARVIX — Tests IIT 4.0")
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
        iit4 = IIT4Calculator(IIT4Config(N=8))
        test("T1 Création IIT4", True)
    except Exception as e:
        test("T1 Création IIT4", False, str(e))
        return p == t
    
    # T2 : Paramètres
    test("T2 phi_minimal", iit4.phi_minimal == 0.05)
    test("T3 phi_moyen", iit4.phi_moyen == 0.15)
    
    # T3 : Génération données test
    np.random.seed(42)
    spike_history = np.random.binomial(1, 0.1, size=(100, 8)).astype(float)
    
    # T4 : TPM
    try:
        tpm = iit4.compute_tpm(spike_history)
        test("T4 TPM calculée", tpm is not None)
        test("T5 TPM shape", tpm.shape == (256, 256))  # 2^8
    except Exception as e:
        test("T4-T5 TPM", False, str(e))
    
    # T5 : JSD
    try:
        p = np.random.rand(256)
        p = p / p.sum()
        q = np.random.rand(256)
        q = q / q.sum()
        jsd = iit4.compute_jsd(p, q)
        test("T6 JSD calculée", 0 <= jsd <= 1)
    except Exception as e:
        test("T6 JSD", False, str(e))
    
    # T6 : Phi
    try:
        phi = iit4.compute_phi_total(spike_history)
        test("T7 Phi calculé", phi >= 0)
    except Exception as e:
        test("T7 Phi", False, str(e))
    
    # T7 : Niveau de conscience
    try:
        level = iit4.get_consciousness_level(phi)
        test("T8 Niveau conscience", level in ["NON_CONSCIENT", "CONSCIENT_MINIMAL", 
                                                "CONSCIENT_MOYEN", "CONSCIENT_ELEVE"])
    except Exception as e:
        test("T8 Niveau", False, str(e))
    
    # T8 : Phi local (N petit)
    try:
        phi_local = iit4.compute_phi_local(spike_history)
        test("T9 Phi local", len(phi_local) == 8)
    except Exception as e:
        test("T9 Phi local", False, str(e))
    
    # T9 : Approximation pour N > 6
    try:
        iit4_large = IIT4Calculator(IIT4Config(N=16))
        spike_large = np.random.binomial(1, 0.1, size=(100, 16))
        tpm_large = iit4_large.compute_tpm(spike_large)
        test("T10 TPM approx (N>6)", tpm_large is not None)
    except Exception as e:
        test("T10 TPM approx", False, str(e))
    
    print(f"\n  {p}/{t} tests passés\n")
    return p == t


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
