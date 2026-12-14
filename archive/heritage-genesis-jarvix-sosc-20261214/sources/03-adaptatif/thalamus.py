#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX v5.0 — THALAMUS HUB                                                  ║
║  Hub intégratif thalamique (Hamker 2025, Senden 2024)                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import torch
from typing import Dict, List, Any, Optional
from dataclasses import dataclass


@dataclass
class ThalamusConfig:
    """Configuration du Thalamus Hub."""
    threshold: float          = 0.5   # Seuil d'activation
    lateral_inhibition: float = 0.8   # Force inhibition latérale
    # CORRECTION : inhibition_latérale → lateral_inhibition (accent invalide en Python 2)
    gain: float               = 1.0   # Gain de sortie
    n_channels: int           = 11    # Nombre de modules connectés


class ThalamusHub:
    """
    Hub intégratif thalamique.
    
    Références :
      - Hamker (2025) : Corticobasal ganglia-thalamocortical loops
      - Senden (2024) : Modular-integrative modeling
    
    Capacités :
      • Reçoit de TOUS les modules
      • Intégration multi-modale
      • Winner-take-all global
      • Broadcast à TOUS les modules
    """
    
    def __init__(self, config: Optional[ThalamusConfig] = None):
        self.config = config or ThalamusConfig()
        
        # Entrées de tous les modules
        self.inputs: Dict[str, Dict[str, Any]] = {}
        
        # Sorties vers tous les modules
        self.outputs: Dict[str, Any] = {}
        
        # État d'activation
        self.active = False
        self.winner = None
        
        # Statistiques
        self.stats = {
            'n_integrations': 0,
            'n_broadcasts': 0,
            'modules_connected': 0
        }
        
    def receive(self, module_name: str, data: Dict[str, Any],
                strength: float = 1.0):
        """
        Reçoit des données d'un module.

        Args :
            module_name : Nom du module émetteur
            data : Données à intégrer
            strength : Force du signal (0-1)
        """
        self.inputs[module_name] = {
            'data':      data,
            'strength':  strength,
            # CORRECTION : était len(self.stats) → retourne toujours 3 (nb clés du dict)
            'timestamp': self.stats['n_integrations'],
        }
        self.stats['modules_connected'] = len(self.inputs)
        
    def integrate(self) -> Dict[str, Any]:
        """
        Intègre toutes les entrées (multi-modale).
        
        Returns :
            integrated : Données intégrées
        """
        if not self.inputs:
            return {'type': 'empty', 'content': None}
        
        # Pondérer par la force
        weighted_sum = {}
        total_weight = 0
        
        for module_name, input_data in self.inputs.items():
            weight = input_data['strength']
            total_weight += weight
            
            # Additionner les données
            for key, value in input_data['data'].items():
                if key not in weighted_sum:
                    weighted_sum[key] = 0
                if isinstance(value, (int, float)):
                    weighted_sum[key] += value * weight
        
        # Normaliser
        if total_weight > 0:
            for key in weighted_sum:
                weighted_sum[key] /= total_weight
        
        self.stats['n_integrations'] += 1
        
        return {
            'type': 'integrated',
            'content': weighted_sum,
            'n_modules': len(self.inputs),
            'total_weight': total_weight
        }
        
    def winner_take_all(self) -> Optional[str]:
        """
        Sélectionne le module gagnant (winner-take-all).
        
        Returns :
            winner : Nom du module gagnant
        """
        if not self.inputs:
            return None
        
        # Trouver le plus fort
        best_module = max(
            self.inputs.keys(),
            key=lambda k: self.inputs[k]['strength']
        )
        
        # Inhibition latérale des autres
        for module_name in self.inputs:
            if module_name != best_module:
                # CORRECTION : lateral_inhibition (était inhibition_latérale avec accent)
                self.inputs[module_name]['strength'] *= self.config.lateral_inhibition
        
        self.winner = best_module
        self.active = True
        
        return best_module
        
    def broadcast(self) -> Dict[str, Any]:
        """
        Broadcast l'information intégrée à TOUS les modules.
        
        Returns :
            broadcast : Données à broadcaster
        """
        # Intégrer d'abord
        integrated = self.integrate()
        
        # Winner-take-all
        winner = self.winner_take_all()
        
        # Créer le message de broadcast
        broadcast = {
            'type': 'broadcast',
            'integrated': integrated,
            'winner': winner,
            'active': self.active,
            'gain': self.config.gain
        }
        
        self.stats['n_broadcasts'] += 1
        
        return broadcast
        
    def relay(self, source: str, target: str, 
              data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Relay l'information d'un module à un autre.
        
        Args :
            source : Module source
            target : Module cible
            data : Données à relayer
            
        Returns :
            relayed : Données relayées (éventuellement modulées)
        """
        # Modulation thalamique
        modulated = {
            'source': source,
            'target': target,
            'data': data,
            'gain': self.config.gain,
            'thalamus_active': self.active
        }
        
        return modulated
        
    def reset(self):
        """Réinitialise le thalamus."""
        self.inputs = {}
        self.outputs = {}
        self.active = False
        self.winner = None
        
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne les statistiques du thalamus."""
        return {
            **self.stats,
            'active': self.active,
            'winner': self.winner,
            'n_inputs': len(self.inputs),
            'threshold': self.config.threshold
        }


# ============================================================================
# TESTS
# ============================================================================

def run_tests():
    """Tests du Thalamus Hub."""
    print("\n" + "="*70)
    print("  JARVIX v5.0 — Tests Thalamus Hub")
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
        thalamus = ThalamusHub(ThalamusConfig())
        test("T1 Création ThalamusHub", True)
        test("T2 Inputs vides", len(thalamus.inputs) == 0)
    except Exception as e:
        test("T1-T2 Création", False, str(e))
        return p == t
    
    # T2 : Receive
    try:
        thalamus.receive('core', {'spikes': 10, 'fr': 0.1}, strength=0.8)
        test("T3 Receive", len(thalamus.inputs) == 1)
        test("T4 Strength", thalamus.inputs['core']['strength'] == 0.8)
    except Exception as e:
        test("T3-T4 Receive", False, str(e))
    
    # T3 : Multiple receives
    try:
        thalamus.receive('memory', {'n_exp': 20}, strength=0.6)
        thalamus.receive('cognitive', {'decision': 'STABLE'}, strength=0.9)
        test("T5 Multiple receives", len(thalamus.inputs) == 3)
    except Exception as e:
        test("T5 Multiple receives", False, str(e))
    
    # T4 : Integrate
    try:
        integrated = thalamus.integrate()
        test("T6 Integrate", integrated['type'] == 'integrated')
        test("T7 N modules", integrated['n_modules'] == 3)
    except Exception as e:
        test("T6-T7 Integrate", False, str(e))
    
    # T5 : Winner-take-all
    try:
        winner = thalamus.winner_take_all()
        test("T8 Winner-take-all", winner == 'cognitive')  # Plus fort (0.9)
        test("T9 Active", thalamus.active == True)
    except Exception as e:
        test("T8-T9 Winner-take-all", False, str(e))
    
    # T6 : Broadcast
    try:
        broadcast = thalamus.broadcast()
        test("T10 Broadcast", broadcast['type'] == 'broadcast')
        test("T11 Winner included", broadcast['winner'] == 'cognitive')
        test("T12 Integrated included", 'integrated' in broadcast)
    except Exception as e:
        test("T10-T12 Broadcast", False, str(e))
    
    # T7 : Relay
    try:
        relayed = thalamus.relay('core', 'memory', {'spikes': 5})
        test("T13 Relay", relayed['source'] == 'core')
        test("T14 Relay target", relayed['target'] == 'memory')
        test("T15 Relay gain", 'gain' in relayed)
    except Exception as e:
        test("T13-T15 Relay", False, str(e))
    
    # T8 : Statistics
    try:
        stats = thalamus.get_statistics()
        test("T16 Statistics", 'n_integrations' in stats)
        test("T17 N broadcasts", 'n_broadcasts' in stats)
        test("T18 Modules connected", stats['modules_connected'] == 3)
    except Exception as e:
        test("T16-T18 Statistics", False, str(e))
    
    # T9 : Reset
    try:
        thalamus.reset()
        test("T19 Reset", len(thalamus.inputs) == 0)
        test("T20 Reset active", thalamus.active == False)
    except Exception as e:
        test("T19-T20 Reset", False, str(e))
    
    print(f"\n  {p}/{t} tests passés\n")
    return p == t


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
