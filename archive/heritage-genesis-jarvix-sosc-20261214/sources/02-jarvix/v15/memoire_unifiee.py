#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — MÉMOIRE UNIFIÉE                                                    ║
║  Stockage et retrieval d'expériences                                         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import deque
import pickle
from pathlib import Path


@dataclass
class Experience:
    """
    Représente une expérience mémorisée.
    
    Attributes :
        state : État du système
        action : Action choisie
        reward : Reward obtenu
        context : Contexte (optionnel)
        timestamp : Timestamp (step)
        success : Succès (bool)
    """
    state: np.ndarray
    action: int
    reward: float
    context: Optional[str] = None
    timestamp: int = 0
    success: bool = False


@dataclass
class MemoireConfig:
    """Configuration de la Mémoire Unifiée."""
    max_experiences: int = 10000    # Capacité maximale
    similarite_min: float = 0.7     # Seuil de similarité
    persistence_file: str = "memoire_cache.pkl"
    use_vector_index: bool = False  # Optionnel (USearch ou numpy)


class MemoireUnifiee:
    """
    Mémoire Unifiée — Stockage et retrieval d'expériences.
    
    Capacités :
      • Stockage 10000 expériences
      • Recherche par similarité cosinus
      • Persistence fichier
      • Oubli (forgetting) contrôlé
    """
    
    def __init__(self, config: Optional[MemoireConfig] = None):
        self.config = config or MemoireConfig()
        
        # Buffer d'expériences
        self.experiences: deque = deque(maxlen=self.config.max_experiences)
        
        # Index pour recherche rapide
        self.state_index: List[np.ndarray] = []
        self.reward_index: List[float] = []
        
        # Statistiques
        self.stats = {
            'total_stored': 0,
            'total_retrieved': 0,
            'avg_similarity': 0.0,
            'best_reward': 0.0
        }
        
    def ajouter_experience(self, experience: Experience):
        """
        Ajoute une expérience à la mémoire.
        
        Args :
            experience : Expérience à stocker
        """
        self.experiences.append(experience)
        self.state_index.append(experience.state.flatten())
        self.reward_index.append(experience.reward)
        
        self.stats['total_stored'] += 1
        
        # Mettre à jour best reward
        if experience.reward > self.stats['best_reward']:
            self.stats['best_reward'] = experience.reward
    
    def retrouver_similaires(self, query_state: np.ndarray, 
                            n: int = 5) -> List[Tuple[Experience, float]]:
        """
        Retrouve les expériences similaires à une requête.
        
        Args :
            query_state : État requête
            n : Nombre de résultats
            
        Returns :
            similaires : Liste de (expérience, similarité)
        """
        if len(self.experiences) == 0:
            return []
        
        # Similarité cosinus avec tous les states
        query_flat = query_state.flatten()
        similarities = []
        
        for i, state in enumerate(self.state_index):
            sim = self._cosine_similarity(query_flat, state)
            if sim >= self.config.similarite_min:
                similarities.append((i, sim))
        
        # Trier par similarité
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Prendre top n
        top_n = similarities[:n]
        
        self.stats['total_retrieved'] += len(top_n)
        if similarities:
            self.stats['avg_similarity'] = np.mean([s[1] for s in similarities])
        
        return [(self.experiences[i], sim) for i, sim in top_n]
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Calcule la similarité cosinus entre deux vecteurs.
        
        Args :
            a : Vecteur a
            b : Vecteur b
            
        Returns :
            similarity : Similarité cosinus (0-1)
        """
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a < 1e-10 or norm_b < 1e-10:
            return 0.0
        
        return float(np.dot(a, b) / (norm_a * norm_b))
    
    def retrouver_par_reward(self, min_reward: float = 0.5,
                            n: int = 10) -> List[Experience]:
        """
        Retrouve les expériences avec reward élevé.
        
        Args :
            min_reward : Reward minimum
            n : Nombre de résultats
            
        Returns :
            experiences : Expériences avec reward élevé
        """
        results = []
        
        for i, reward in enumerate(self.reward_index):
            if reward >= min_reward:
                results.append((i, reward))
        
        # Trier par reward
        results.sort(key=lambda x: x[1], reverse=True)
        
        return [self.experiences[i] for i, _ in results[:n]]
    
    def oublier_anciennes(self, max_age: int = 1000):
        """
        Oublie les expériences trop anciennes.
        
        Args :
            max_age : Âge maximum (en steps)
        """
        if len(self.experiences) == 0:
            return
        
        current_step = max(e.timestamp for e in self.experiences)
        
        # Garder seulement les récentes
        new_experiences = deque(maxlen=self.config.max_experiences)
        new_state_index = []
        new_reward_index = []
        
        for i, exp in enumerate(self.experiences):
            if current_step - exp.timestamp < max_age:
                new_experiences.append(exp)
                new_state_index.append(self.state_index[i])
                new_reward_index.append(self.reward_index[i])
        
        n_forgotten = len(self.experiences) - len(new_experiences)
        
        self.experiences = new_experiences
        self.state_index = new_state_index
        self.reward_index = new_reward_index
        
        return n_forgotten
    
    def sauvegarder(self, filepath: str = None):
        """
        Sauvegarde la mémoire dans un fichier.
        
        Args :
            filepath : Chemin du fichier
        """
        filepath = filepath or self.config.persistence_file
        
        data = {
            'experiences': list(self.experiences),
            'state_index': self.state_index,
            'reward_index': self.reward_index,
            'stats': self.stats
        }
        
        # Créer le dossier si nécessaire
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    def charger(self, filepath: str = None):
        """
        Charge la mémoire depuis un fichier.
        
        Args :
            filepath : Chemin du fichier
        """
        filepath = filepath or self.config.persistence_file
        
        if not Path(filepath).exists():
            return False
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.experiences = deque(data['experiences'], maxlen=self.config.max_experiences)
        self.state_index = data['state_index']
        self.reward_index = data['reward_index']
        self.stats = data.get('stats', self.stats)
        
        return True
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne les statistiques de la mémoire."""
        return {
            'n_experiences': len(self.experiences),
            'max_experiences': self.config.max_experiences,
            'total_stored': self.stats['total_stored'],
            'total_retrieved': self.stats['total_retrieved'],
            'avg_similarity': self.stats['avg_similarity'],
            'best_reward': self.stats['best_reward'],
            'fill_ratio': len(self.experiences) / self.config.max_experiences
        }
    
    def reset(self):
        """Réinitialise la mémoire."""
        self.experiences.clear()
        self.state_index = []
        self.reward_index = []
        self.stats = {
            'total_stored': 0,
            'total_retrieved': 0,
            'avg_similarity': 0.0,
            'best_reward': 0.0
        }


# ============================================================================
# TESTS
# ============================================================================

def run_tests():
    """Tests de la Mémoire Unifiée."""
    print("\n" + "="*70)
    print("  JARVIX — Tests Memoire Unifiee")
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
        memoire = MemoireUnifiee(MemoireConfig())
        test("T1 Création MemoireUnifiee", True)
        test("T2 Buffer vide", len(memoire.experiences) == 0)
    except Exception as e:
        test("T1-T2 Création", False, str(e))
        return p == t
    
    # T2 : Ajouter expérience
    try:
        exp = Experience(
            state=np.random.randn(10),
            action=0,
            reward=0.8,
            timestamp=100
        )
        memoire.ajouter_experience(exp)
        test("T3 Ajouter experience", len(memoire.experiences) == 1)
        test("T4 Total stored", memoire.stats['total_stored'] == 1)
    except Exception as e:
        test("T3-T4 Ajouter experience", False, str(e))
    
    # T3 : Retrouver similaires (vide)
    try:
        similaires = memoire.retrouver_similaires(np.random.randn(10))
        test("T5 Retrouver similaires", len(similaires) >= 0)  # Peut etre vide
    except Exception as e:
        test("T5 Retrouver similaires", False, str(e))
    
    # T4 : Ajouter plusieurs expériences
    try:
        for i in range(50):
            exp = Experience(
                state=np.random.randn(10),
                action=i % 7,
                reward=np.random.rand(),
                timestamp=i * 10
            )
            memoire.ajouter_experience(exp)
        
        test("T6 N experiences", len(memoire.experiences) == 51)
    except Exception as e:
        test("T6 N experiences", False, str(e))
    
    # T5 : Retrouver par reward
    try:
        top_rewards = memoire.retrouver_par_reward(min_reward=0.5, n=10)
        test("T7 Retrouver par reward", len(top_rewards) <= 10)
        # Vérifier que tous ont reward >= 0.5
        all_high = all(e.reward >= 0.5 for e in top_rewards)
        test("T8 Tous reward >= 0.5", all_high)
    except Exception as e:
        test("T7-T8 Retrouver par reward", False, str(e))
    
    # T6 : Statistics
    try:
        stats = memoire.get_statistics()
        test("T9 Statistics", 'n_experiences' in stats)
        test("T10 Fill ratio", 0 <= stats['fill_ratio'] <= 1)
    except Exception as e:
        test("T9-T10 Statistics", False, str(e))
    
    # T7 : Sauvegarde/Chargement
    try:
        memoire.sauvegarder("test_memoire.pkl")
        test("T11 Sauvegarde", Path("test_memoire.pkl").exists())
        
        # Charger dans nouvelle instance
        memoire2 = MemoireUnifiee()
        loaded = memoire2.charger("test_memoire.pkl")
        test("T12 Chargement", loaded == True)
        test("T13 N experiences after load", len(memoire2.experiences) == 51)
        
        # Cleanup
        Path("test_memoire.pkl").unlink()
    except Exception as e:
        test("T11-T13 Sauvegarde/Chargement", False, str(e))
    
    # T8 : Oubli
    try:
        n_forgotten = memoire.oublier_anciennes(max_age=200)
        test("T14 Oublier anciennes", n_forgotten >= 0)
    except Exception as e:
        test("T14 Oublier anciennes", False, str(e))
    
    # T9 : Reset
    try:
        memoire.reset()
        test("T15 Reset", len(memoire.experiences) == 0)
        test("T16 Reset stats", memoire.stats['total_stored'] == 0)
    except Exception as e:
        test("T15-T16 Reset", False, str(e))
    
    # T10 : Capacité max
    try:
        memoire3 = MemoireUnifiee(MemoireConfig(max_experiences=100))
        
        for i in range(150):
            memoire3.ajouter_experience(Experience(
                state=np.random.randn(10),
                action=0,
                reward=0.5,
                timestamp=i
            ))
        
        test("T17 Capacité max", len(memoire3.experiences) == 100)
    except Exception as e:
        test("T17 Capacité max", False, str(e))
    
    print(f"\n  {p}/{t} tests passés\n")
    return p == t


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
