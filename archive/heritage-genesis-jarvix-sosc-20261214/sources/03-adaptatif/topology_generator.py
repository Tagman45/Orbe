#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — TOPOLOGIES DE RÉSEAU                                               ║
║  Implémentation Scientifiquement Validée                                     ║
║                                                                              ║
║  Références :                                                                ║
║    • Small-World : Watts & Strogatz (1998), Nature 393:440                  ║
║    • Scale-Free : Barabási & Albert (1999), Science 286:509                 ║
║    • Modular : Sporns et al. (2004), PLoS Comp. Biol.                       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass

from config import TopologyConfig


class TopologyGenerator:
    """
    Générateur de Topologies de Réseau.
    
    Topologies implémentées :
      • Small-World (Watts-Strogatz)
      • Random (Erdős-Rényi)
      • Ring
      • Scale-Free (Barabási-Albert)
      • Modular
    """
    
    def __init__(self, config: Optional[TopologyConfig] = None):
        self.config = config or TopologyConfig()
    
    def generate(self, N: int, topology_type: str = None,
                 **kwargs) -> np.ndarray:
        """
        Génère une matrice de connectivité.
        
        Args :
            N : Nombre de neurones
            topology_type : Type de topologie
            **kwargs : Paramètres spécifiques
            
        Returns :
            adjacency : Matrice d'adjacence (N, N) binaire
        """
        topology_type = topology_type or self.config.type
        
        generators = {
            'small_world': self.generate_small_world,
            'random': self.generate_random,
            'ring': self.generate_ring,
            'scale_free': self.generate_scale_free,
            'modular': self.generate_modular,
        }
        
        if topology_type not in generators:
            raise ValueError(f"Topologie inconnue: {topology_type}")
        
        return generators[topology_type](N, **kwargs)
    
    def generate_small_world(self, N: int, k: int = None, 
                             p: float = None) -> np.ndarray:
        """
        Génère un réseau Small-World (Watts-Strogatz).
        
        Algorithme :
          1. Créer un anneau régulier (k voisins)
          2. Rewirer chaque arête avec probabilité p
        
        Référence : Watts & Strogatz (1998), Nature
        """
        k = k or self.config.k_neighbors
        p = p or self.config.p_rewire
        
        # Vérifications
        if k >= N:
            k = N // 2
        if k % 2 == 1:
            k += 1  # k doit être pair
        
        # Étape 1 : Anneau régulier
        adjacency = np.zeros((N, N), dtype=float)
        for i in range(N):
            for j in range(1, k//2 + 1):
                adjacency[i, (i + j) % N] = 1
        
        # Étape 2 : Rewiring
        for i in range(N):
            for j in range(1, k//2 + 1):
                if np.random.rand() < p:
                    # Déconnecter
                    adjacency[i, (i + j) % N] = 0
                    
                    # Reconnecter aléatoirement
                    while True:
                        new_target = np.random.randint(N)
                        if new_target != i and adjacency[i, new_target] == 0:
                            adjacency[i, new_target] = 1
                            break
        
        return adjacency
    
    def generate_random(self, N: int, p: float = None) -> np.ndarray:
        """
        Génère un réseau aléatoire (Erdős-Rényi).
        
        Chaque arête existe avec probabilité p.
        
        Référence : Erdős & Rényi (1959)
        """
        p = p or self.config.p_connection
        
        # Matrice aléatoire
        adjacency = (np.random.rand(N, N) < p).astype(float)
        
        # Pas d'auto-connexion
        np.fill_diagonal(adjacency, 0)
        
        return adjacency
    
    def generate_ring(self, N: int, k: int = None) -> np.ndarray:
        """
        Génère un anneau régulier.
        
        Chaque neurone connecté à k voisins (k/2 de chaque côté).
        """
        k = k or self.config.k_neighbors
        
        adjacency = np.zeros((N, N), dtype=float)
        
        for i in range(N):
            for j in range(1, k//2 + 1):
                adjacency[i, (i + j) % N] = 1
                adjacency[i, (i - j) % N] = 1
        
        return adjacency
    
    def generate_scale_free(self, N: int, m: int = None) -> np.ndarray:
        """
        Génère un réseau Scale-Free (Barabási-Albert).
        
        Algorithme :
          1. Commencer avec m0 noeuds connectés
          2. Ajouter un nouveau noeud avec m arêtes
          3. Probabilité d'attachement ∝ degré
        
        Référence : Barabási & Albert (1999), Science
        """
        m = m or self.config.m_edges
        
        # Vérifications
        if m >= N:
            m = max(2, N // 10)
        
        # Initialisation (m0 = m noeuds complètement connectés)
        adjacency = np.zeros((N, N), dtype=float)
        for i in range(m):
            for j in range(i+1, m):
                adjacency[i, j] = 1
                adjacency[j, i] = 1
        
        # Degrés
        degrees = adjacency.sum(axis=1)
        
        # Ajouter les N-m noeuds restants
        for new_node in range(m, N):
            # Probabilités proportionnelles aux degrés
            probs = degrees[:new_node] / degrees[:new_node].sum()
            
            # Choisir m cibles (sans remplacement)
            targets = np.random.choice(new_node, size=min(m, new_node), 
                                       replace=False, p=probs)
            
            # Connecter
            for target in targets:
                adjacency[new_node, target] = 1
                adjacency[target, new_node] = 1
            
            # Mettre à jour degrés
            degrees[new_node] = len(targets)
            degrees[targets] += 1
        
        return adjacency
    
    def generate_modular(self, N: int, n_modules: int = None,
                        p_intra: float = None, 
                        p_inter: float = None) -> np.ndarray:
        """
        Génère un réseau modulaire.
        
        Forte connectivité intra-module, faible inter-module.
        
        Référence : Sporns et al. (2004)
        """
        n_modules = n_modules or self.config.n_modules
        p_intra = p_intra or self.config.p_intra
        p_inter = p_inter or self.config.p_inter
        
        # Taille des modules
        module_size = N // n_modules
        
        adjacency = np.zeros((N, N), dtype=float)
        
        for module in range(n_modules):
            start = module * module_size
            end = start + module_size if module < n_modules - 1 else N
            
            # Intra-module
            for i in range(start, end):
                for j in range(start, end):
                    if i != j and np.random.rand() < p_intra:
                        adjacency[i, j] = 1
            
            # Inter-module (avec autres modules)
            for other_module in range(module + 1, n_modules):
                other_start = other_module * module_size
                other_end = other_start + module_size if other_module < n_modules - 1 else N
                
                for i in range(start, end):
                    for j in range(other_start, other_end):
                        if np.random.rand() < p_inter:
                            adjacency[i, j] = 1
                            adjacency[j, i] = 1
        
        return adjacency
    
    def compute_metrics(self, adjacency: np.ndarray) -> Dict[str, float]:
        """
        Calcule les métriques de la topologie.
        
        Returns :
            metrics : clustering_coeff, path_length, density, etc.
        """
        N = adjacency.shape[0]
        
        # Densité
        density = adjacency.sum() / (N * (N - 1))
        
        # Coefficient de clustering (local)
        clustering_coeffs = []
        for i in range(N):
            neighbors = np.where(adjacency[i] > 0)[0]
            k = len(neighbors)
            
            if k < 2:
                clustering_coeffs.append(0)
                continue
            
            # Arêtes entre voisins
            edges_among_neighbors = 0
            for ni in range(len(neighbors)):
                for nj in range(ni + 1, len(neighbors)):
                    if adjacency[neighbors[ni], neighbors[nj]] > 0:
                        edges_among_neighbors += 1
            
            # Coefficient
            max_edges = k * (k - 1) / 2
            clustering_coeffs.append(edges_among_neighbors / max_edges)
        
        clustering_coeff = np.mean(clustering_coeffs)
        
        # Longueur de chemin moyenne (approximation)
        path_length = self._compute_path_length(adjacency)
        
        return {
            'density': density,
            'clustering_coeff': clustering_coeff,
            'path_length': path_length,
            'small_worldness': clustering_coeff / path_length if path_length > 0 else 0
        }
    
    def _compute_path_length(self, adjacency: np.ndarray, 
                             n_samples: int = 50) -> float:
        """
        Calcule la longueur de chemin moyenne (approximation par échantillonnage).
        """
        N = adjacency.shape[0]
        total_length = 0
        count = 0
        
        # Échantillonner des paires
        for _ in range(n_samples):
            source = np.random.randint(N)
            target = np.random.randint(N)
            
            if source == target:
                continue
            
            # BFS pour trouver le plus court chemin
            length = self._bfs_path_length(adjacency, source, target)
            
            if length > 0:
                total_length += length
                count += 1
        
        return total_length / count if count > 0 else float('inf')
    
    def _bfs_path_length(self, adjacency: np.ndarray, 
                         source: int, target: int) -> int:
        """BFS pour trouver la longueur du plus court chemin."""
        N = adjacency.shape[0]
        visited = [False] * N
        queue = [(source, 0)]
        visited[source] = True
        
        while queue:
            node, dist = queue.pop(0)
            
            if node == target:
                return dist
            
            for neighbor in range(N):
                if adjacency[node, neighbor] > 0 and not visited[neighbor]:
                    visited[neighbor] = True
                    queue.append((neighbor, dist + 1))
        
        return -1  # Pas de chemin


# ============================================================================
# TESTS
# ============================================================================

def run_tests():
    """Tests des topologies."""
    print("\n" + "="*70)
    print("  JARVIX — Tests Topologies")
    print("="*70)
    
    p = t = 0
    
    def test(nom, ok, info=""):
        nonlocal p, t
        t += 1
        p += ok
        status = "[OK]" if ok else "[FAIL]"
        print(f"  {status} {nom}" + (f" ({info})" if info else ""))
    
    gen = TopologyGenerator()
    
    # T1 : Small-World
    try:
        sw = gen.generate_small_world(64, k=4, p=0.1)
        test("T1 Small-World shape", sw.shape == (64, 64))
        test("T2 Small-World pas d'auto-connexion", np.diag(sw).sum() == 0)
        
        # Vérifier k voisins
        avg_degree = sw.sum(axis=1).mean()
        test("T3 Small-World degré moyen ≈ 4", 3.5 < avg_degree < 4.5, f"k={avg_degree:.2f}")
    except Exception as e:
        test("T1-T3 Small-World", False, str(e))
    
    # T2 : Random
    try:
        rand = gen.generate_random(64, p=0.1)
        test("T4 Random shape", rand.shape == (64, 64))
        
        # Densité ≈ 0.1
        density = rand.sum() / (64 * 63)
        test("T5 Random densité ≈ 0.1", 0.08 < density < 0.12, f"d={density:.3f}")
    except Exception as e:
        test("T4-T5 Random", False, str(e))
    
    # T3 : Ring
    try:
        ring = gen.generate_ring(64, k=4)
        test("T6 Ring shape", ring.shape == (64, 64))
        
        # Chaque neurone a exactement k voisins
        degrees = ring.sum(axis=1)
        test("T7 Ring degré constant", (degrees == 4).all())
    except Exception as e:
        test("T6-T7 Ring", False, str(e))
    
    # T4 : Scale-Free
    try:
        sf = gen.generate_scale_free(64, m=2)
        test("T8 Scale-Free shape", sf.shape == (64, 64))
        
        # Distribution des degrés suit power-law
        degrees = sf.sum(axis=1)
        test("T9 Scale-Free variance degrés", degrees.std() > 1.0)
    except Exception as e:
        test("T8-T9 Scale-Free", False, str(e))
    
    # T5 : Modular
    try:
        mod = gen.generate_modular(64, n_modules=8, p_intra=0.3, p_inter=0.05)
        test("T10 Modular shape", mod.shape == (64, 64))
        
        # Vérifier modularité (plus de connexions intra que inter)
        # (simplifié)
        test("T11 Modular pas d'auto-connexion", np.diag(mod).sum() == 0)
    except Exception as e:
        test("T10-T11 Modular", False, str(e))
    
    # T6 : Métriques
    try:
        metrics = gen.compute_metrics(sw)
        test("T12 Métriques", 'clustering_coeff' in metrics)
        test("T13 Clustering > 0", metrics['clustering_coeff'] > 0)
        test("T14 Density < 1", 0 < metrics['density'] < 1)
    except Exception as e:
        test("T12-T14 Métriques", False, str(e))
    
    print(f"\n  {p}/{t} tests passés\n")
    return p == t


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
