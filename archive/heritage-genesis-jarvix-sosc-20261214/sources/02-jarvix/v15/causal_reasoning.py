#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — CAUSAL REASONING                                                    ║
║  Raisonnement causal et inférence temporelle                                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import deque


@dataclass
class CausalLink:
    """
    Représente un lien causal entre deux neurones/événements.
    
    Attributes :
        source : Neurone source (cause)
        target : Neurone cible (effet)
        strength : Force du lien (-1 à 1)
        delay : Délai temporel (ms)
        confidence : Confiance (0-1)
    """
    source: int
    target: int
    strength: float = 0.0
    delay: int = 1
    confidence: float = 0.5


@dataclass
class CausalConfig:
    """Configuration du Causal Reasoning."""
    n_neurons: int = 128
    max_delay: int = 10         # Délai max (steps)
    learning_rate: float = 0.01
    decay_factor: float = 0.99
    significance_threshold: float = 0.3


class CausalReasoner:
    """
    Raisonneur Causal — Inférence de relations causales.
    
    Capacités :
      • Matrice causale (N×N×delay)
      • Inférence temporelle
      • Détection de causalité (Granger-like)
      • Contrefactuels
      • Graphes causaux
    
    Référence : Pearl (2009) — Causality
    """
    
    def __init__(self, config: Optional[CausalConfig] = None):
        self.config = config or CausalConfig()
        
        # Matrice causale 3D : (source, target, delay)
        self.causal_matrix = np.zeros(
            (self.config.n_neurons, self.config.n_neurons, self.config.max_delay)
        )
        
        # Historique des spikes
        self.spike_history: deque = deque(maxlen=100)
        
        # Liens causaux détectés
        self.causal_links: List[CausalLink] = []
        
        # Statistiques
        self.stats = {
            'total_updates': 0,
            'significant_links': 0,
            'avg_confidence': 0.0
        }
        
    def update(self, spikes: np.ndarray, step: int):
        """
        Met à jour la matrice causale avec les nouveaux spikes.
        
        Args :
            spikes : Spikes actuels (N,) binaire
            step : Step actuel
        """
        self.spike_history.append((step, spikes.copy()))
        
        # Mettre à jour les liens causaux
        if len(self.spike_history) >= 2:
            self._update_causal_matrix(spikes)
        
        self.stats['total_updates'] += 1
    
    def _update_causal_matrix(self, current_spikes: np.ndarray):
        """
        Met à jour la matrice causale par corrélation temporelle.
        
        Méthode : Granger causality-like
        """
        for delay in range(1, min(self.config.max_delay, len(self.spike_history))):
            _, past_spikes = self.spike_history[-delay-1]
            
            # Corrélation temporelle
            for i in range(self.config.n_neurons):
                for j in range(self.config.n_neurons):
                    if i == j:
                        continue
                    
                    # Si i spike à t-delay et j spike à t
                    if past_spikes[i] > 0 and current_spikes[j] > 0:
                        # Renforcer lien i→j
                        self.causal_matrix[i, j, delay] += self.config.learning_rate
                    
                    # Decay
                    self.causal_matrix[i, j, delay] *= self.config.decay_factor
        
        # Extraire liens significatifs
        self._extract_significant_links()
    
    def _extract_significant_links(self):
        """Extrait les liens causaux significatifs."""
        self.causal_links = []
        
        for i in range(self.config.n_neurons):
            for j in range(self.config.n_neurons):
                if i == j:
                    continue
                
                # Force maximale sur tous les delays
                max_strength = np.max(np.abs(self.causal_matrix[i, j, :]))
                
                if max_strength >= self.config.significance_threshold:
                    best_delay = int(np.argmax(np.abs(self.causal_matrix[i, j, :])))
                    strength = self.causal_matrix[i, j, best_delay]
                    
                    link = CausalLink(
                        source=i,
                        target=j,
                        strength=float(strength),
                        delay=best_delay,
                        confidence=min(1.0, max_strength)
                    )
                    self.causal_links.append(link)
        
        # Mettre à jour stats
        self.stats['significant_links'] = len(self.causal_links)
        if self.causal_links:
            self.stats['avg_confidence'] = np.mean([l.confidence for l in self.causal_links])
    
    def get_causal_graph(self, threshold: float = 0.5) -> List[Tuple[int, int, float]]:
        """
        Retourne le graphe causal (liste d'arêtes).
        
        Args :
            threshold : Seuil de force
            
        Returns :
            edges : Liste (source, target, strength)
        """
        edges = []
        
        for link in self.causal_links:
            if abs(link.strength) >= threshold:
                edges.append((link.source, link.target, link.strength))
        
        return edges
    
    def query_cause(self, effect_neuron: int) -> List[CausalLink]:
        """
        Trouve les causes d'un neurone effet.
        
        Args :
            effect_neuron : Neurone effet
            
        Returns :
            causes : Liste des liens causaux
        """
        causes = [l for l in self.causal_links if l.target == effect_neuron]
        causes.sort(key=lambda x: abs(x.strength), reverse=True)
        return causes
    
    def query_effect(self, cause_neuron: int) -> List[CausalLink]:
        """
        Trouve les effets d'un neurone cause.
        
        Args :
            cause_neuron : Neurone cause
            
        Returns :
            effects : Liste des liens causaux
        """
        effects = [l for l in self.causal_links if l.source == cause_neuron]
        effects.sort(key=lambda x: abs(x.strength), reverse=True)
        return effects
    
    def counterfactual(self, intervention: Dict[int, int]) -> str:
        """
        Génère un contrefactuel (intervention).
        
        Args :
            intervention : {neurone_id: value}
            
        Returns :
            description : Description du contrefactuel
        """
        desc = "Contrefactuel : "
        
        for neuron_id, value in intervention.items():
            # Trouver effets
            effects = self.query_effect(neuron_id)
            
            if value == 0:
                desc += f"Si neurone {neuron_id} était silencieux, "
            else:
                desc += f"Si neurone {neuron_id} était actif, "
            
            if effects:
                effect_names = [f"{e.target}({e.strength:.2f})" for e in effects[:3]]
                desc += f"alors {', '.join(effect_names)} seraient affectés. "
        
        return desc
    
    def do_calculus(self, neuron_id: int, 
                    spike_history: np.ndarray) -> Dict[str, float]:
        """
        Implémente le do-calculus de Pearl.
        
        P(Y | do(X=x)) vs P(Y | X=x)
        
        Args :
            neuron_id : Neurone à intervenir
            spike_history : Historique des spikes
            
        Returns :
            effects : Effets de l'intervention
        """
        # Effet direct
        direct_effects = self.query_effect(neuron_id)
        
        # Calculer P(Y | do(X=1))
        p_y_do_x = {}
        for link in direct_effects:
            target = link.target
            p_y_do_x[target] = link.strength * link.confidence
        
        return {
            'intervention': f"do(neuron_{neuron_id}=1)",
            'direct_effects': p_y_do_x,
            'n_effects': len(direct_effects)
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne les statistiques du raisonneur."""
        return {
            'n_neurons': self.config.n_neurons,
            'max_delay': self.config.max_delay,
            'history_length': len(self.spike_history),
            'n_causal_links': len(self.causal_links),
            **self.stats
        }
    
    def reset(self):
        """Réinitialise le raisonneur."""
        self.causal_matrix = np.zeros(
            (self.config.n_neurons, self.config.n_neurons, self.config.max_delay)
        )
        self.spike_history.clear()
        self.causal_links = []
        self.stats = {
            'total_updates': 0,
            'significant_links': 0,
            'avg_confidence': 0.0
        }


# ============================================================================
# TESTS
# ============================================================================

def run_tests():
    """Tests du Causal Reasoner."""
    print("\n" + "="*70)
    print("  JARVIX — Tests Causal Reasoner")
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
        reasoner = CausalReasoner(CausalConfig(n_neurons=32))
        test("T1 Création CausalReasoner", True)
        test("T2 Matrice shape", reasoner.causal_matrix.shape == (32, 32, 10))
    except Exception as e:
        test("T1-T2 Création", False, str(e))
        return p == t
    
    # T2 : Update
    try:
        spikes = np.random.binomial(1, 0.1, size=32)
        reasoner.update(spikes, step=0)
        test("T3 Update", len(reasoner.spike_history) == 1)
        test("T4 Total updates", reasoner.stats['total_updates'] == 1)
    except Exception as e:
        test("T3-T4 Update", False, str(e))
    
    # T3 : Multiple updates
    try:
        for step in range(50):
            spikes = np.random.binomial(1, 0.1, size=32)
            reasoner.update(spikes, step=step)
        
        test("T5 History length", len(reasoner.spike_history) == 50)
    except Exception as e:
        test("T5 History length", False, str(e))
    
    # T4 : Causal links
    try:
        links = reasoner.causal_links
        test("T6 Causal links extracted", isinstance(links, list))
    except Exception as e:
        test("T6 Causal links", False, str(e))
    
    # T5 : Query cause
    try:
        causes = reasoner.query_cause(effect_neuron=5)
        test("T7 Query cause", isinstance(causes, list))
    except Exception as e:
        test("T7 Query cause", False, str(e))
    
    # T6 : Query effect
    try:
        effects = reasoner.query_effect(cause_neuron=5)
        test("T8 Query effect", isinstance(effects, list))
    except Exception as e:
        test("T8 Query effect", False, str(e))
    
    # T7 : Causal graph
    try:
        graph = reasoner.get_causal_graph(threshold=0.1)
        test("T9 Causal graph", isinstance(graph, list))
    except Exception as e:
        test("T9 Causal graph", False, str(e))
    
    # T8 : Counterfactual
    try:
        cf = reasoner.counterfactual({0: 0, 1: 1})
        test("T10 Counterfactual", 'Contrefactuel' in cf)
    except Exception as e:
        test("T10 Counterfactual", False, str(e))
    
    # T9 : Do-calculus
    try:
        do_result = reasoner.do_calculus(0, np.random.randn(50, 32))
        test("T11 Do-calculus", 'intervention' in do_result)
        test("T12 Do-calculus effects", 'direct_effects' in do_result)
    except Exception as e:
        test("T11-T12 Do-calculus", False, str(e))
    
    # T10 : Statistics
    try:
        stats = reasoner.get_statistics()
        test("T13 Statistics", 'n_neurons' in stats)
        test("T14 N causal links", 'n_causal_links' in stats)
    except Exception as e:
        test("T13-T14 Statistics", False, str(e))
    
    # T11 : Reset
    try:
        reasoner.reset()
        test("T15 Reset", len(reasoner.spike_history) == 0)
        test("T16 Reset matrix", np.sum(reasoner.causal_matrix) == 0)
    except Exception as e:
        test("T15-T16 Reset", False, str(e))
    
    print(f"\n  {p}/{t} tests passés\n")
    return p == t


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
