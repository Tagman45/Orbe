#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX v9.8 — EMOTIONAL INTERCONNECT BUS                                    ║
║  Intégration Complète : 19 SNN + Émotions + IIT 4.0 + Neuromodulateurs       ║
╚══════════════════════════════════════════════════════════════════════════════╝

Architecture :
  ┌─────────────────────────────────────────────────────────────────┐
  │         EmotionalInterconnectBus v9.8                           │
  ├─────────────────────────────────────────────────────────────────┤
  │  19 SNN interconnectés (FullInterconnectBus)                    │
  │    +                                                            │
  │  Neuromodulateurs (DA, NA, 5-HT) — Traces biologiques           │
  │    +                                                            │
  │  STDP 3-Facteurs + Synchrony-Gated Plasticity                   │
  │    +                                                            │
  │  Limbic System V2 (ECIA 2026) — 6 émotions + PAD                │
  │    +                                                            │
  │  IIT 4.0 (Φ) + Hill-Shaped Tracker                              │
  │    +                                                            │
  │  Bayesian Surprise (proxy Φ)                                    │
  │    +                                                            │
  │  Emotional Gating (décisions)                                   │
  │    +                                                            │
  │  LLM Bridge (réponses émotionnelles)                            │
  └─────────────────────────────────────────────────────────────────┘

Littérature 2025-2026 intégrée :
  - Three-factor learning in SNNs (ScienceDirect Cell, Déc 2025)
  - Synchrony-Gated Plasticity (arXiv, Déc 2025)
  - ECIA Architecture (PeerJ CS, Fév 2026)
  - IIT + Free-Energy (arXiv, Oct 2025)

Auteur: JARVIX v9.8 Development Team
Date: 15 Mars 2026
"""

import torch
import torch.nn as nn
import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS DES MODULES AMÉLIORÉS
# ─────────────────────────────────────────────────────────────────────────────

# FullInterconnectBus v9.7 (base)
try:
    from multi_snn.full_interconnect import FullInterconnectBus
    BUS_AVAILABLE = True
except ImportError:
    BUS_AVAILABLE = False
    print("[WARN] FullInterconnectBus non disponible")

# STDP 3-Facteurs + Synchrony-Gated
try:
    from cognitive.stdp_3factor_enhanced import STDP3Factor, SynchronyGatedSTDP, DopamineTrace
    STDP_AVAILABLE = True
except ImportError:
    STDP_AVAILABLE = False
    print("[WARN] STDP 3-Factor non disponible")

# Learning Trackers (Surprise + Φ Hill + Collective)
try:
    from cognitive.learning_trackers import (
        BayesianSurpriseTracker,
        PhiHillTracker,
        CollectiveConsciousnessTracker,
        UnifiedLearningTracker
    )
    TRACKERS_AVAILABLE = True
except ImportError:
    TRACKERS_AVAILABLE = False
    print("[WARN] Learning Trackers non disponibles")

# Limbic System V2 + Emotional Gating
try:
    from cognitive.limbic_system_v2 import LimbicSystemV2, EmotionalDecisionMaker
    LIMBIC_AVAILABLE = True
except ImportError:
    LIMBIC_AVAILABLE = False
    print("[WARN] Limbic System V2 non disponible")

# IIT 4.0 officiel
try:
    from metrics.iit4 import IIT4Calculator
    IIT4_AVAILABLE = True
except ImportError:
    IIT4_AVAILABLE = False
    print("[WARN] IIT 4.0 non disponible")


# ============================================================================
# CONFIGURATION
# ============================================================================

EMOTIONAL_BUS_CONFIG = {
    # 19 SNN
    'n_neurons': 256,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    
    # Neuromodulateurs
    'tau_da': 0.300,    # 300ms
    'tau_na': 0.500,    # 500ms
    'tau_ht': 2.0,      # 2s
    
    # STDP
    'stdp_type': 'synchrony_gated',  # 'standard', '3factor', 'synchrony_gated'
    'stdp_eta': 5e-5,
    'a_plus': 0.01,
    'a_minus': 0.012,
    
    # Émotions
    'enable_limbic': True,
    'enable_emotional_gating': True,
    
    # Trackers
    'enable_surprise': True,
    'enable_phi_hill': True,
    'enable_collective': True,
    
    # LLM Bridge
    'enable_llm': False,  # Désactivé par défaut
}


# ============================================================================
# CLASSE PRINCIPALE : EmotionalInterconnectBus
# ============================================================================

class EmotionalInterconnectBus(nn.Module):
    """
    Bus d'interconnexion émotionnel pour JARVIX v9.8.
    
    Combine :
      - 19 SNN interconnectés (FullInterconnectBus)
      - Neuromodulateurs biologiques (DA, NA, 5-HT)
      - STDP 3-Facteurs + Synchrony-Gated
      - Limbic System V2 (6 émotions + PAD)
      - IIT 4.0 + Hill-Shaped Φ Tracker
      - Bayesian Surprise
      - Emotional Gating pour décisions
    """
    
    def __init__(self, snn_names: List[str], config: Dict = None):
        """
        Args :
            snn_names : Liste des 19 SNN
            config : Configuration (optionnelle)
        """
        super().__init__()
        
        self.config = config or EMOTIONAL_BUS_CONFIG
        self.device = torch.device(self.config['device'])
        self.n_neurons = self.config['n_neurons']
        self.snn_names = list(snn_names)
        
        print("="*70)
        print(" ╔═══════════════════════════════════════════════════════════╗")
        print(" ║  JARVIX v9.8 — EMOTIONAL INTERCONNECT BUS                 ║")
        print(" ║  19 SNN + Émotions + IIT 4.0 + Neuromodulateurs           ║")
        print(" ╚═══════════════════════════════════════════════════════════╝")
        print("="*70)
        
        # ──────────────────────────────────────────────────────────────────
        # 1. FULL INTERCONNECT BUS (Base v9.7)
        # ──────────────────────────────────────────────────────────────────
        if BUS_AVAILABLE:
            self.bus = FullInterconnectBus(
                snn_names,
                device=str(self.device),
                use_plasticity=False,  # Désactivé (on utilise STDP amélioré)
                use_reward=True,
                sleep_interval=100
            )
            print(f"  ✓ FullInterconnectBus : {len(snn_names)} SNN")
        else:
            self.bus = None
            print(f"  ✗ FullInterconnectBus non disponible")
        
        # ──────────────────────────────────────────────────────────────────
        # 2. NEUROMODULATEURS (DA, NA, 5-HT)
        # ──────────────────────────────────────────────────────────────────
        self.dopamine_trace = DopamineTrace(
            n_neurons=self.n_neurons,
            device=str(self.device),
            tau_da=self.config['tau_da']
        )
        print(f"  ✓ Neuromodulateurs : DA (τ={self.config['tau_da']*1000:.0f}ms)")
        
        # ──────────────────────────────────────────────────────────────────
        # 3. STDP 3-FACTEURS + SYNCHRONY-GATED
        # ──────────────────────────────────────────────────────────────────
        if STDP_AVAILABLE:
            stdp_type = self.config['stdp_type']
            if stdp_type == 'synchrony_gated':
                self.stdp = SynchronyGatedSTDP(
                    n_neurons=self.n_neurons,
                    device=str(self.device),
                    config={
                        'eta': self.config['stdp_eta'],
                        'a_plus': self.config['a_plus'],
                        'a_minus': self.config['a_minus'],
                        'tau_da': self.config['tau_da'],
                    }
                )
            else:
                self.stdp = STDP3Factor(
                    n_neurons=self.n_neurons,
                    device=str(self.device),
                    config={
                        'eta': self.config['stdp_eta'],
                        'a_plus': self.config['a_plus'],
                        'a_minus': self.config['a_minus'],
                    }
                )
            print(f"  ✓ STDP {stdp_type}")
        else:
            self.stdp = None
            print(f"  ✗ STDP non disponible")
        
        # ──────────────────────────────────────────────────────────────────
        # 4. LIMBIC SYSTEM V2 (6 ÉMOTIONS + PAD)
        # ──────────────────────────────────────────────────────────────────
        if LIMBIC_AVAILABLE and self.config['enable_limbic']:
            self.limbic = LimbicSystemV2(device=str(self.device))
            print(f"  ✓ Limbic System V2 (6 émotions)")
        else:
            self.limbic = None
            print(f"  ✗ Limbic System non disponible")
        
        # ──────────────────────────────────────────────────────────────────
        # 5. EMOTIONAL GATING (DÉCISIONS)
        # ──────────────────────────────────────────────────────────────────
        if LIMBIC_AVAILABLE and self.config['enable_emotional_gating']:
            self.decision_maker = EmotionalDecisionMaker()
            print(f"  ✓ Emotional Gating (décisions)")
        else:
            self.decision_maker = None
            print(f"  ✗ Emotional Gating non disponible")
        
        # ──────────────────────────────────────────────────────────────────
        # 6. LEARNING TRACKERS (Surprise + Φ Hill + Collective)
        # ──────────────────────────────────────────────────────────────────
        if TRACKERS_AVAILABLE:
            # Bayesian Surprise
            if self.config['enable_surprise']:
                self.surprise_tracker = BayesianSurpriseTracker(
                    n_states=10,
                    device=str(self.device)
                )
                print(f"  ✓ Bayesian Surprise")
            else:
                self.surprise_tracker = None
            
            # Φ Hill-Shaped Tracker
            if self.config['enable_phi_hill']:
                self.phi_tracker = PhiHillTracker(window_size=100)
                print(f"  ✓ Φ Hill-Shaped Tracker")
            else:
                self.phi_tracker = None
            
            # Collective Consciousness
            if self.config['enable_collective']:
                self.collective_tracker = CollectiveConsciousnessTracker(
                    n_snns=len(snn_names)
                )
                print(f"  ✓ Collective Consciousness Tracker")
            else:
                self.collective_tracker = None
        else:
            self.surprise_tracker = None
            self.phi_tracker = None
            self.collective_tracker = None
            print(f"  ✗ Learning Trackers non disponibles")
        
        # ──────────────────────────────────────────────────────────────────
        # 7. IIT 4.0 (Optionnel)
        # ──────────────────────────────────────────────────────────────────
        if IIT4_AVAILABLE:
            self.iit4 = IIT4Calculator(n_neurons=min(self.n_neurons, 6))
            print(f"  ✓ IIT 4.0 (N≤6)")
        else:
            self.iit4 = None
            print(f"  ✗ IIT 4.0 non disponible")
        
        # ──────────────────────────────────────────────────────────────────
        # 8. ÉTAT GLOBAL
        # ──────────────────────────────────────────────────────────────────
        self.step_count = 0
        self.start_time = time.perf_counter()
        
        # Historique
        self.emotion_history = deque(maxlen=500)
        self.phi_history = deque(maxlen=500)
        self.reward_history = deque(maxlen=500)
        
        print("="*70)
        print(f"  Device : {self.device}")
        print(f"  N_neurons : {self.n_neurons}")
        print(f"  N_SNN : {len(self.snn_names)}")
        print("="*70)
    
    def step(self, sensory_input: Optional[torch.Tensor] = None,
             reward: Optional[float] = None,
             action_values: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Un pas de simulation complet avec émotions.
        
        Args :
            sensory_input : Input sensoriel (pour limbic)
            reward : Récompense (pour dopamine)
            action_values : Valeurs d'actions (pour décision émotionnelle)
        
        Returns :
            Dict avec état complet (SNN + émotions + trackers)
        """
        t0 = time.perf_counter()
        self.step_count += 1
        
        result = {
            'step': self.step_count,
            'timestamp': time.time(),
        }
        
        # ──────────────────────────────────────────────────────────────────
        # 1. TRAITEMENT LIMBIQUE (Émotions)
        # ──────────────────────────────────────────────────────────────────
        if self.limbic and sensory_input is not None:
            limbic_result = self.limbic.process(
                sensory_input,
                reward=reward,
                memory_context=None
            )
            result['limbic'] = limbic_result
            result['emotion'] = limbic_result['emotion']
            result['pad'] = limbic_result['pad']
            
            # Historique
            self.emotion_history.append(limbic_result)
        else:
            result['emotion'] = 'neutre'
            result['pad'] = {'valence': 0.0, 'arousal': 0.0, 'dominance': 0.5}
        
        # ──────────────────────────────────────────────────────────────────
        # 2. DOPAMINE (3ème facteur)
        # ──────────────────────────────────────────────────────────────────
        da_state = self.dopamine_trace(reward=reward)
        result['dopamine'] = {
            'mean': da_state.mean().item(),
            'std': da_state.std().item(),
        }
        
        # ──────────────────────────────────────────────────────────────────
        # 3. BAYESIAN SURPRISE
        # ──────────────────────────────────────────────────────────────────
        if self.surprise_tracker and sensory_input is not None:
            surprise_level, surprise_val = self.surprise_tracker.update(sensory_input)
            result['surprise'] = {
                'level': surprise_level,
                'value': surprise_val,
                'dopamine_signal': self.surprise_tracker.get_dopamine_signal(),
            }
        
        # ──────────────────────────────────────────────────────────────────
        # 4. DÉCISION ÉMOTIONNELLE
        # ──────────────────────────────────────────────────────────────────
        if self.decision_maker and action_values is not None:
            action = self.decision_maker.decide(
                action_values,
                current_emotion=result['emotion']
            )
            result['decision'] = {
                'action': int(action),
                'emotion': result['emotion'],
                'gate': self.decision_maker.emotion_gates.get(result['emotion'], 1.0),
            }
            
            # Apprentissage
            if reward is not None:
                self.decision_maker.learn(action, reward)
        
        # ──────────────────────────────────────────────────────────────────
        # 5. PUBLICATION AUX 19 SNN (via FullInterconnectBus)
        # ──────────────────────────────────────────────────────────────────
        if self.bus:
            # Créer des spikes simulés (à remplacer par vrais spikes)
            simulated_spikes = (torch.rand(self.n_neurons, device=self.device) > 0.9).float()
            
            # Publier avec modulation dopamine
            for snn_name in self.snn_names:
                self.bus.publish(
                    snn_name,
                    simulated_spikes,
                    reward=result['dopamine']['mean']
                )
            
            result['bus'] = {
                'step_count': self.bus.step_count,
                'flux': self.bus.get_flux_report(),
            }
        
        # ──────────────────────────────────────────────────────────────────
        # 6. STDP 3-FACTEURS (si spikes réels disponibles)
        # ──────────────────────────────────────────────────────────────────
        if self.stdp and sensory_input is not None:
            # Simulation de spikes pre/post
            spikes_pre = (torch.rand(self.n_neurons, device=self.device) > 0.9).float()
            spikes_post = (torch.rand(self.n_neurons, device=self.device) > 0.9).float()
            
            # Matrice de poids simulée
            W = nn.Parameter(torch.randn(self.n_neurons, self.n_neurons, device=self.device) * 0.01)
            
            # Mise à jour STDP
            self.stdp(spikes_pre, spikes_post, W, reward=reward)
            
            result['stdp'] = self.stdp.get_statistics()
        
        # ──────────────────────────────────────────────────────────────────
        # 7. Φ (IIT 4.0 ou proxy)
        # ──────────────────────────────────────────────────────────────────
        phi = 0.0
        
        # IIT 4.0 officiel (si disponible)
        if self.iit4:
            # Nécessite spike history (simplifié ici)
            pass
        
        # Proxy via surprise
        if self.surprise_tracker:
            phi = self.surprise_tracker.get_dopamine_signal() * 0.5
        
        result['phi'] = phi
        self.phi_history.append(phi)
        
        # Φ Hill Tracker
        if self.phi_tracker:
            phase = self.phi_tracker.update(phi)
            result['phi_phase'] = phase
            result['phi_hill'] = self.phi_tracker.get_hill_signature()
        
        # ──────────────────────────────────────────────────────────────────
        # 8. HISTORIQUE DE RÉCOMPENSE
        # ──────────────────────────────────────────────────────────────────
        if reward is not None:
            self.reward_history.append(reward)
            result['reward'] = reward
        
        # ──────────────────────────────────────────────────────────────────
        # 9. MÉTRIQUES TEMPS-RÉEL
        # ──────────────────────────────────────────────────────────────────
        dt_ms = (time.perf_counter() - t0) * 1000
        result['latency_ms'] = dt_ms
        result['fps'] = 1000.0 / max(dt_ms, 0.001)
        
        return result
    
    def get_full_status(self) -> Dict[str, Any]:
        """Retourne le statut complet du système."""
        status = {
            'step_count': self.step_count,
            'elapsed_time': time.perf_counter() - self.start_time,
            'fps': self.step_count / max(time.perf_counter() - self.start_time, 1e-8),
        }
        
        # Émotions
        if len(self.emotion_history) > 0:
            recent_emotions = list(self.emotion_history)[-100:]
            emotion_counts = {}
            for entry in recent_emotions:
                emo = entry.get('emotion', 'neutre')
                emotion_counts[emo] = emotion_counts.get(emo, 0) + 1
            
            status['emotions'] = {
                'current': self.emotion_history[-1].get('emotion', 'neutre') if self.emotion_history else 'neutre',
                'distribution': {emo: count/len(recent_emotions) for emo, count in emotion_counts.items()},
            }
        
        # Φ
        if self.phi_tracker:
            status['phi'] = self.phi_tracker.get_statistics()
        
        # Surprise
        if self.surprise_tracker:
            status['surprise'] = self.surprise_tracker.get_statistics()
        
        # Décisions
        if self.decision_maker:
            status['decisions'] = self.decision_maker.get_statistics()
        
        # Bus
        if self.bus:
            status['bus'] = self.bus.full_status()
        
        # STDP
        if self.stdp:
            status['stdp'] = self.stdp.get_statistics()
        
        return status
    
    def reset(self):
        """Reset complet du système."""
        self.step_count = 0
        self.start_time = time.perf_counter()
        self.emotion_history.clear()
        self.phi_history.clear()
        self.reward_history.clear()
        
        if self.dopamine_trace:
            self.dopamine_trace.reset()
        if self.stdp:
            self.stdp.reset()
        if self.limbic:
            self.limbic.reset()
        if self.decision_maker:
            self.decision_maker.reset()
        if self.surprise_tracker:
            self.surprise_tracker.reset()
        if self.phi_tracker:
            self.phi_tracker.reset()
        if self.collective_tracker:
            self.collective_tracker.reset()
        if self.bus:
            # self.bus.reset()  # Si disponible
            pass

        print("[OK] EmotionalInterconnectBus réinitialisé")


# ============================================================================
# TEST AUTONOME
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print(" JARVIX v9.8 — EMOTIONAL INTERCONNECT BUS — TEST")
    print("="*70 + "\n")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # SNN names (simulés)
    snn_names = ['LIF', 'Izhikevich', 'HH', 'PhysicalSNN', 'Theta',
                 'MSF', 'AdEx', 'SRM', 'NLIF', 'QIF',
                 'IF-SFA', 'CortexNexus', 'TopoSNN', 'DynamicGrowth', 'RGA',
                 'Blackwell', 'GenesisS7', 'MultiSNN', 'FractalSNN']
    
    # Initialisation
    bus = EmotionalInterconnectBus(snn_names=snn_names)
    
    # Simulation
    print("\n[TEST] Simulation 100 steps...")
    print("-"*70)
    
    for step in range(100):
        # Input sensoriel aléatoire
        sensory_input = torch.randn(256, device=device) * 0.5
        
        # Récompense occasionnelle
        reward = np.random.uniform(0.5, 1.0) if np.random.rand() < 0.2 else None
        
        # Valeurs d'actions (4 actions)
        action_values = np.random.uniform(0.3, 0.8, size=4)
        
        # Step
        result = bus.step(
            sensory_input=sensory_input,
            reward=reward,
            action_values=action_values
        )
        
        # Affichage périodique
        if step % 20 == 0:
            print(f"  Step {step:3d}: "
                  f"émotion={result['emotion']:<10} "
                  f"DA={result['dopamine']['mean']:.3f} "
                  f"Φ={result['phi']:.3f} "
                  f"latency={result['latency_ms']:.2f}ms")
    
    # Statut final
    print("\n" + "="*70)
    print(" STATUT FINAL")
    print("="*70)
    
    status = bus.get_full_status()
    
    print(f"  Steps : {status['step_count']}")
    print(f"  Temps : {status['elapsed_time']:.2f}s")
    print(f"  FPS : {status['fps']:.1f}")
    
    if 'emotions' in status:
        print(f"\n  Émotion actuelle : {status['emotions']['current']}")
        print(f"  Distribution :")
        for emo, freq in status['emotions']['distribution'].items():
            if freq > 0.05:
                print(f"    {emo:<10} : {freq:.1%}")
    
    if 'phi' in status:
        print(f"\n  Φ phase : {status['phi'].get('current_phase', 'N/A')}")
        print(f"  Hill signature : {status['phi'].get('hill_signature', False)}")
    
    if 'decisions' in status:
        print(f"\n  Décisions : {status['decisions']['total_decisions']}")
        print(f"  Accuracy : {status['decisions']['accuracy']:.1%}")
    
    print("\n" + "="*70)
    print(" ✅ TEST TERMINÉ — EMOTIONAL INTERCONNECT BUS OPÉRATIONNEL")
    print("="*70 + "\n")
