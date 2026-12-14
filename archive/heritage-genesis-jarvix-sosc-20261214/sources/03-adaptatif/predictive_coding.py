#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX v5.0 — PREDICTIVE CODING HIERARCHY                                   ║
║  Codage prédictif hiérarchique (Friston 2024, Jiang 2024)                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class HierarchyLevel(Enum):
    """Niveaux hiérarchiques."""
    LOW = "low"       # Niveau 1 : sensory/moteur
    MID = "mid"       # Niveau 2 : intégration
    HIGH = "high"     # Niveau 3 : cognition


@dataclass
class PCConfig:
    """Configuration du Predictive Coding."""
    learning_rate: float = 0.01      # Taux d'apprentissage
    prediction_weight: float = 0.7   # Poids des prédictions
    error_weight: float = 0.3        # Poids des erreurs
    n_levels: int = 3                # Nombre de niveaux


class PredictiveCodingHierarchy:
    """
    Hiérarchie de Codage Prédictif.
    
    Références :
      - Friston (2024) : Hierarchical predictive processing
      - Jiang (2024) : Dynamic predictive coding
    
    Capacités :
      • 3 niveaux hiérarchiques
      • Prédictions descendantes (top-down)
      • Erreurs ascendantes (bottom-up)
      • Apprentissage des prédictions
    """
    
    def __init__(self, config: Optional[PCConfig] = None):
        self.config = config or PCConfig()
        
        # Niveaux hiérarchiques
        self.levels = {
            HierarchyLevel.LOW: {},    # Niveau 1 : spikes, moteurs
            HierarchyLevel.MID: {},    # Niveau 2 : plasticity, metrics
            HierarchyLevel.HIGH: {}    # Niveau 3 : cognitive, memory
        }
        
        # Prédictions par niveau
        self.predictions = {
            HierarchyLevel.LOW: None,
            HierarchyLevel.MID: None,
            HierarchyLevel.HIGH: None
        }
        
        # Erreurs de prédiction
        self.prediction_errors = {
            HierarchyLevel.LOW: [],
            HierarchyLevel.MID: [],
            HierarchyLevel.HIGH: []
        }
        
        # Statistiques
        self.stats = {
            'n_predictions': 0,
            'n_errors': 0,
            'avg_error': 0.0,
            'learning_updates': 0
        }
        
    def register_level(self, level: HierarchyLevel, data: Dict[str, Any]):
        """
        Enregistre des données à un niveau hiérarchique.
        
        Args :
            level : Niveau hiérarchique
            data : Données à enregistrer
        """
        self.levels[level] = data
        
    def bottom_up(self, data: Dict[str, Any], 
                  level: HierarchyLevel) -> Dict[str, Any]:
        """
        Remontée des erreurs de prédiction (bottom-up).
        
        Args :
            data : Données ascendantes
            level : Niveau de provenance
            
        Returns :
            error : Erreur de prédiction
        """
        # Obtenir la prédiction du niveau supérieur
        prediction = self._generate_prediction(level, data)
        
        # Calculer l'erreur
        error = self._compute_error(data, prediction)
        
        # Stocker l'erreur
        self.prediction_errors[level].append(error)
        self.stats['n_errors'] += 1
        
        # Mettre à jour moyenne
        errors = [e['magnitude'] for e in self.prediction_errors[level]]
        self.stats['avg_error'] = np.mean(errors) if errors else 0.0
        
        # Apprendre de l'erreur
        self._learn_from_error(level, error)
        
        return error
        
    def top_down(self, level: HierarchyLevel) -> Dict[str, Any]:
        """
        Descente des prédictions (top-down).
        
        Args :
            level : Niveau cible
            
        Returns :
            prediction : Prédiction descendante
        """
        # Générer prédiction basée sur le niveau supérieur
        prediction = self._generate_prediction(level)
        
        self.predictions[level] = prediction
        self.stats['n_predictions'] += 1
        
        return prediction
        
    def _generate_prediction(self, target_level: HierarchyLevel,
                            data: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Génère une prédiction pour un niveau cible.
        
        Args :
            target_level : Niveau cible
            data : Données optionnelles
            
        Returns :
            prediction : Prédiction générée
        """
        # Obtenir le niveau supérieur
        higher_level = self._get_higher_level(target_level)
        
        if higher_level is None:
            # Niveau le plus haut : pas de prédiction externe
            return {'type': 'prior', 'content': None}
        
        # Prédiction basée sur le niveau supérieur
        higher_data = self.levels.get(higher_level, {})
        
        prediction = {
            'type': 'top_down',
            'source': higher_level.value,
            'target': target_level.value,
            'content': self._predict_from_higher(higher_data, target_level),
            'confidence': 0.8  # Confiance a priori
        }
        
        return prediction
        
    def _get_higher_level(self, level: HierarchyLevel) -> Optional[HierarchyLevel]:
        """Retourne le niveau supérieur."""
        if level == HierarchyLevel.HIGH:
            return None
        elif level == HierarchyLevel.MID:
            return HierarchyLevel.HIGH
        else:  # LOW
            return HierarchyLevel.MID
            
    def _predict_from_higher(self, higher_data: Dict,
                             target_level: HierarchyLevel) -> Dict[str, Any]:
        """
        Prédit les données du niveau cible basées sur le niveau supérieur.
        CORRECTION : 'timestamp' utilisait len(self.stats) (dict, retourne 4)
        → remplacé par self.stats['n_predictions'] (entier de step réel).
        """
        prediction = {}

        for key, value in higher_data.items():
            if isinstance(value, (int, float)):
                prediction[key] = value * self.config.prediction_weight

        prediction['level']     = target_level.value
        prediction['timestamp'] = self.stats['n_predictions']  # CORRECTION

        return prediction
        
    def _compute_error(self, data: Dict[str, Any],
                       prediction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calcule l'erreur de prédiction.
        CORRECTION : prediction['content'] peut être None (prior) → guard ajouté.
        """
        error = {
            'type':      'prediction_error',
            'magnitude': 0.0,
            'details':   {},
        }

        # CORRECTION : prior (niveau le plus haut) → pas de contenu à comparer
        content = prediction.get('content')
        if content is None or not isinstance(content, dict):
            return error

        total_error = 0.0
        n_errors    = 0

        for key, value in data.items():
            if key in content:
                predicted = content[key]
                if isinstance(value, (int, float)) and isinstance(predicted, (int, float)):
                    diff = abs(value - predicted)
                    error['details'][key] = diff
                    total_error += diff
                    n_errors    += 1

        if n_errors > 0:
            error['magnitude'] = total_error / n_errors

        return error
        
    def _learn_from_error(self, level: HierarchyLevel, 
                          error: Dict[str, Any]):
        """
        Apprend de l'erreur pour améliorer les prédictions futures.
        
        Args :
            level : Niveau hiérarchique
            error : Erreur de prédiction
        """
        # Ajuster les poids de prédiction
        if error['magnitude'] > 0.5:  # Erreur importante
            # Réduire la confiance dans les prédictions
            self.config.prediction_weight *= 0.99
            self.config.error_weight *= 1.01
            self.stats['learning_updates'] += 1
            
    def integrate_prediction_error(self, bottom_up_data: Dict,
                                    top_down_prediction: Dict) -> Dict[str, Any]:
        """
        Intègre l'erreur bottom-up avec la prédiction top-down.

        Args :
            bottom_up_data : Données ascendantes
            top_down_prediction : Prédiction descendante

        Returns :
            integrated : État intégré
        """
        # Pondérer les contributions
        integrated = {}
        n_features = 0

        for key in bottom_up_data:
            if key in top_down_prediction.get('content', {}):
                # Combiner erreur et prédiction
                bottom_up = bottom_up_data[key]
                top_down = top_down_prediction['content'][key]

                integrated[key] = (
                    self.config.error_weight * bottom_up +
                    self.config.prediction_weight * top_down
                )
                n_features += 1

        integrated['type'] = 'integrated'
        integrated['n_features'] = n_features

        return integrated
        
    def get_hierarchy_state(self) -> Dict[str, Any]:
        """
        Retourne l'état de la hiérarchie.
        
        Returns :
            state : État hiérarchique
        """
        return {
            'n_levels': len(self.levels),
            'levels_active': sum(1 for l in self.levels.values() if l),
            'n_predictions': self.stats['n_predictions'],
            'n_errors': self.stats['n_errors'],
            'avg_error': self.stats['avg_error'],
            'prediction_weight': self.config.prediction_weight,
            'error_weight': self.config.error_weight
        }
        
    def reset(self):
        """Réinitialise la hiérarchie."""
        for level in self.levels:
            self.levels[level] = {}
            self.predictions[level] = None
            self.prediction_errors[level] = []
        
        self.stats = {
            'n_predictions': 0,
            'n_errors': 0,
            'avg_error': 0.0,
            'learning_updates': 0
        }
        
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne les statistiques."""
        return {
            **self.stats,
            'n_levels': self.config.n_levels,
            'learning_rate': self.config.learning_rate
        }


# ============================================================================
# TESTS
# ============================================================================

def run_tests():
    """Tests du Predictive Coding Hierarchy."""
    print("\n" + "="*70)
    print("  JARVIX v5.0 — Tests Predictive Coding Hierarchy")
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
        pc = PredictiveCodingHierarchy(PCConfig())
        test("T1 Création PC Hierarchy", True)
        test("T2 N levels", pc.config.n_levels == 3)
    except Exception as e:
        test("T1-T2 Création", False, str(e))
        return p == t
    
    # T2 : Register level
    try:
        pc.register_level(HierarchyLevel.LOW, {'spikes': 10, 'fr': 0.1})
        test("T3 Register LOW", len(pc.levels[HierarchyLevel.LOW]) == 2)
        
        pc.register_level(HierarchyLevel.MID, {'sigma': 1.04, 'phi': 0.15})
        test("T4 Register MID", len(pc.levels[HierarchyLevel.MID]) == 2)
    except Exception as e:
        test("T3-T4 Register level", False, str(e))
    
    # T3 : Bottom-up
    try:
        error = pc.bottom_up({'spikes': 12, 'fr': 0.12}, HierarchyLevel.LOW)
        test("T5 Bottom-up", error['type'] == 'prediction_error')
        test("T6 Error magnitude", 'magnitude' in error)
        test("T7 N errors", pc.stats['n_errors'] == 1)
    except Exception as e:
        test("T5-T7 Bottom-up", False, str(e))
    
    # T4 : Top-down
    try:
        prediction = pc.top_down(HierarchyLevel.LOW)
        test("T8 Top-down", prediction['type'] == 'top_down')
        test("T9 Prediction source", prediction['source'] == 'mid')
        test("T10 N predictions", pc.stats['n_predictions'] >= 1)
    except Exception as e:
        test("T8-T10 Top-down", False, str(e))
    
    # T5 : Integrate
    try:
        integrated = pc.integrate_prediction_error(
            {'spikes': 12, 'fr': 0.12},
            {'content': {'spikes': 10, 'fr': 0.1}}
        )
        test("T11 Integrate", integrated['type'] == 'integrated')
        test("T12 N features", integrated['n_features'] == 2)
    except Exception as e:
        test("T11-T12 Integrate", False, str(e))
    
    # T6 : Hierarchy state
    try:
        state = pc.get_hierarchy_state()
        test("T13 Hierarchy state", 'n_levels' in state)
        test("T14 Levels active", 'levels_active' in state)
        test("T15 Avg error", 'avg_error' in state)
    except Exception as e:
        test("T13-T15 Hierarchy state", False, str(e))
    
    # T7 : Statistics
    try:
        stats = pc.get_statistics()
        test("T16 Statistics", 'n_predictions' in stats)
        test("T17 Learning rate", 'learning_rate' in stats)
    except Exception as e:
        test("T16-T17 Statistics", False, str(e))
    
    # T8 : Reset
    try:
        pc.reset()
        test("T18 Reset", pc.stats['n_predictions'] == 0)
        test("T19 Reset errors", pc.stats['n_errors'] == 0)
    except Exception as e:
        test("T18-T19 Reset", False, str(e))
    
    print(f"\n  {p}/{t} tests passés\n")
    return p == t


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
