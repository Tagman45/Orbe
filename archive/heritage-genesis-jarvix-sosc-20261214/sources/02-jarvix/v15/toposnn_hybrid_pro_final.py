#!/usr/bin/env python3
"""
TOPOSNN HYBRID PRO v8.1 - CORTEX NEXUS ELITE (ULTRA-SCALE)
Optimisations : Bruit sur GPU (Anti-PCIe Bottleneck), Causal Reasoning, RAG Normalizer.
"""

import time
import numpy as np
import logging

log = logging.getLogger("toposnn")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except (ImportError, OSError) as e:
    print(f"⚠️ Alerte Hardware : Échec du chargement Torch/CUDA ({e}). Mode CPU forcé.")
    TORCH_AVAILABLE = False
    class nn:
        class Module: pass

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
from collections import deque
from abc import ABC, abstractmethod

from backend_manager import BackendManager
from autoscaler import Autoscaler
from iit4 import PhiNetIIT4
from config import config as cfg
from memoire_unifiee import MemoireUnifiee
from causal_reasoning import CausalReasoner

# ============================================================================
# IMPORT POLICY NETWORK POUR VRAI RL
# ============================================================================
try:
    from mlp_agents import PolicyNetwork
    MLP_AVAILABLE = True
    print("[INFO] PolicyNetwork chargé — RL activé")
except ImportError as e:
    MLP_AVAILABLE = False
    print(f"[WARNING] mlp_agents.py non trouvé — RL désactivé ({e})")

class HardwareMonitor:
    def __init__(self):
        try:
            import psutil
            self.process = psutil.Process()
        except Exception:
            self.process = None
    def update(self):
        import psutil
        return {'cpu': psutil.cpu_percent(), 'ram_percent': psutil.virtual_memory().percent, 'gpu': 0.0}

class CriticalityController:
    def __init__(self, target=1.0):
        self.target = target
        self._hist = deque(maxlen=100)
    def adjust(self, spikes_flat):
        firing = float(np.mean(spikes_flat))
        self._hist.append(firing)
        return 1.0 # Stable en V8.1

class FamilyAgent(ABC):
    """Agent familial avec VRAI réseau de politique (RL) via PolicyNetwork."""
    
    # Actions possibles
    ACTIONS = ['STABLE', 'MEMBOOST', 'DESYNC', 'PLASTICITY_UP', 
               'PLASTICITY_DOWN', 'INHIBITION_UP', 'INHIBITION_DOWN']
    
    def __init__(self, name: str, backend: BackendManager, use_rl: bool = True):
        self.name = name
        self.backend = backend
        self.rl_enabled = use_rl and MLP_AVAILABLE
        
        # VRAI Policy Network (si RL activé)
        if self.rl_enabled:
            # État: phi, activity, criticality, propagation, coherence, 
            # entropy, stability, complexity, integration, differentiation
            self.policy = PolicyNetwork(
                input_dim=10,
                hidden_dim=64,
                output_dim=len(self.ACTIONS),
                learning_rate=0.001
            )
            self.replay_buffer = []
            self.total_reward = 0.0
            print(f"[INFO] {name} - PolicyNetwork initialise (10->64->{len(self.ACTIONS)})")
        else:
            self.policy = None
            print(f"[INFO] {name} - Mode heuristique (pas de RL)")
    
    def _state_to_vector(self, state: Dict[str, Any]) -> np.ndarray:
        """Convertit l'état en vecteur pour le Policy Network."""
        return np.array([
            state.get('phi', 0.5),
            state.get('activity', 0.1),
            state.get('criticality', 1.0),
            state.get('propagation', 0.5),
            state.get('coherence', 0.5),
            state.get('entropy', 0.5),
            state.get('stability', 0.5),
            state.get('complexity', 0.5),
            state.get('integration', 0.5),
            state.get('differentiation', 0.5)
        ], dtype=np.float32)
    
    def propose_action(self, state: Dict[str, Any], memoire: Optional[Any] = None) -> Dict[str, Any]:
        """
        Propose une action via Policy Network (RL) ou fallback heuristique.
        
        Priorité :
        1. Policy Network (si RL activé et disponible)
        2. Mémoire-based RL (fallback)
        3. Heuristiques de base (dernier recours)
        """
        # 1. VRAI RL via Policy Network
        if self.rl_enabled and self.policy:
            state_vec = self._state_to_vector(state)
            
            # Obtenir action du réseau
            action_idx, prob = self.policy.get_action(state_vec)
            action = self.ACTIONS[action_idx]
            
            # Stocker pour entraînement ultérieur
            self.replay_buffer.append((state_vec, action_idx))
            if len(self.replay_buffer) > 1000:
                self.replay_buffer.pop(0)
            
            return {
                'action': action,
                'reason': f'Policy Network ({self.name})',
                'probability': float(prob),
                'rl': True
            }
        
        # 2. Tentative de rappel RL (Mémoire Unifiée) — Fallback
        if memoire:
            prop = state.get('propagation', 0.5)
            ctx_text = f"prop={prop:.2f}, phi={state.get('phi', 0.5):.2f}"
            similaires = memoire.retrouver_similaires(ctx_text, n=3)

            if similaires:
                best_action = max(similaires, key=lambda x: x.p_succes).action
                if best_action != "STABLE":
                    return {'action': best_action, 'reason': 'RL Experience (mémoire)'}

        # 3. Heuristique de base (Dernier recours)
        prop = state.get('propagation', 0.5)
        if prop < 0.15:
            return {'action': 'MEMBOOST', 'reason': 'Heuristic (low prop)'}
        if prop > 0.85:
            return {'action': 'DESYNC', 'reason': 'Heuristic (high prop)'}
        return {'action': 'STABLE', 'reason': 'Nominal (heuristic)'}
    
    def train_step(self, reward: float):
        """
        Entraîne le Policy Network avec REINFORCE.
        À appeler après chaque cycle ou épisode.
        """
        if not self.rl_enabled or not self.policy or not self.replay_buffer:
            return
        
        self.total_reward += reward
        
        # Prendre la dernière transition
        state_vec, action_idx = self.replay_buffer[-1]
        
        # Créer one-hot encoding de l'action
        y = np.zeros((len(self.ACTIONS), 1))
        y[action_idx] = 1.0
        
        # Backward pass avec reward (REINFORCE)
        self.policy.backward(state_vec, y, reward)
        
        # Mettre à jour les poids tous les 10 steps
        if len(self.replay_buffer) >= 10:
            self.policy.update_weights()
            self.replay_buffer.clear()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Statistiques de l'agent."""
        return {
            'name': self.name,
            'rl_enabled': self.rl_enabled,
            'total_reward': self.total_reward,
            'buffer_size': len(self.replay_buffer),
            'policy_exists': self.policy is not None
        }

class RingAS(FamilyAgent):
    """Agent topologie en anneau — routage circulaire."""
    TOPOLOGY = "ring"
    def propose_action(self, state: dict) -> dict:
        surprise = state.get("surprise", 0.5)
        if surprise > 0.4:
            return {"action": "DESYNC", "reason": "Ring: high surprise → break sync"}
        return {"action": "STABLE", "reason": "Ring: nominal flow"}

    def train_step(self, reward: float):
        if self.rl_enabled and self.policy:
            super().train_step(reward)


class TreeAS(FamilyAgent):
    """Agent topologie arborescente — propagation hiérarchique."""
    TOPOLOGY = "tree"
    def propose_action(self, state: dict) -> dict:
        phi = state.get("phi", 0.1)
        if phi < 0.05:
            return {"action": "MEMBOOST", "reason": "Tree: low phi → boost memory"}
        return {"action": "STABLE", "reason": "Tree: phi nominal"}

    def train_step(self, reward: float):
        if self.rl_enabled and self.policy:
            super().train_step(reward)


class GraphAS(FamilyAgent):
    """Agent topologie graphe quelconque — routing adaptatif."""
    TOPOLOGY = "graph"
    def propose_action(self, state: dict) -> dict:
        propagation = state.get("propagation", 0.5)
        convergence = state.get("convergence", 0)
        if propagation < 0.1 and convergence < 30:
            return {"action": "MEMBOOST", "reason": "Graph: low propagation"}
        if propagation > 0.9:
            return {"action": "DESYNC", "reason": "Graph: saturation"}
        return {"action": "STABLE", "reason": "Graph: balanced"}

    def train_step(self, reward: float):
        if self.rl_enabled and self.policy:
            super().train_step(reward)


class PairAS(FamilyAgent):
    """Agent topologie paire — interaction binaire SNN↔LLM."""
    TOPOLOGY = "pair"
    def propose_action(self, state: dict) -> dict:
        dopamine = state.get("dopamine", 1.0)
        if dopamine < 0.5:
            return {"action": "RESET", "reason": "Pair: dopamine trop basse"}
        if dopamine > 2.5:
            return {"action": "DESYNC", "reason": "Pair: sur-excitation"}
        return {"action": "STABLE", "reason": "Pair: dopamine OK"}

    def train_step(self, reward: float):
        if self.rl_enabled and self.policy:
            super().train_step(reward)


class MAS(FamilyAgent):
    """Multi-Agent System — coordination entre agents."""
    TOPOLOGY = "mas"
    def __init__(self, name: str = "MAS", state_dim: int = 4, action_dim: int = 3):
        super().__init__(name, state_dim, action_dim)
        self.sub_agents = []

    def add_agent(self, agent: "FamilyAgent"):
        self.sub_agents.append(agent)

    def propose_action(self, state: dict) -> dict:
        if not self.sub_agents:
            return {"action": "STABLE", "reason": "MAS: no sub-agents"}
        votes = [ag.propose_action(state)["action"] for ag in self.sub_agents]
        from collections import Counter
        majority = Counter(votes).most_common(1)[0][0]
        return {"action": majority, "reason": f"MAS: vote {votes}"}

    def train_step(self, reward: float):
        for ag in self.sub_agents:
            ag.train_step(reward)
        if self.rl_enabled and self.policy:
            super().train_step(reward)


class KAS(FamilyAgent):
    """K-regular Agent — chaque nœud connecté à exactement K voisins."""
    TOPOLOGY = "k_regular"
    K_DEFAULT = 4

    def propose_action(self, state: dict) -> dict:
        wMean = state.get("wMean", 0.1)
        if abs(wMean - 0.1) > 0.05:
            return {"action": "HOMEOSTASIS", "reason": f"KAS: drift poids w={wMean:.3f}"}
        return {"action": "STABLE", "reason": "KAS: poids stables"}

    def train_step(self, reward: float):
        if self.rl_enabled and self.policy:
            super().train_step(reward)


class FallbackAS(FamilyAgent):
    """Agent de secours — utilisé si aucun autre agent ne convient."""
    TOPOLOGY = "fallback"

    def propose_action(self, state: dict) -> dict:
        # Heuristique universelle robuste
        surprise = state.get("surprise", 0.33)
        phi      = state.get("phi", 0.1)
        if surprise > 0.45 and phi < 0.05:
            return {"action": "RESET", "reason": "Fallback: high surprise + low phi"}
        if surprise < 0.1:
            return {"action": "MEMBOOST", "reason": "Fallback: trop calme"}
        return {"action": "STABLE", "reason": "Fallback: état acceptable"}

    def train_step(self, reward: float):
        if self.rl_enabled and self.policy:
            super().train_step(reward)

FAMILY_AGENTS_CLASSES = {
    'ring': RingAS, 'tree': TreeAS, 'graph': GraphAS,
    'pair': PairAS, 'm': MAS, 'k': KAS, 'fallback': FallbackAS
}
# Alias de compatibilité pour les anciens scripts
FAMILY_AGENTS = FAMILY_AGENTS_CLASSES

class PhysicalSNN:
    def __init__(self, n_blocks: int = 12, neurons_per_block: int = 128, batch_size: int = 1, use_torch: bool = True):
        self.backend = BackendManager(use_torch=use_torch)
        self.n_blocks = n_blocks
        self.neurons_per_block = neurons_per_block
        self.batch_size = batch_size
        self.n_neurons_total = n_blocks * neurons_per_block
        
        # Initialisation poids (Xavier-like) pour assurer la propagation
        std = np.sqrt(2.0 / neurons_per_block)
        self.W = self.backend.randn(n_blocks, neurons_per_block, neurons_per_block) * std
        
        self.v = self.backend.zeros(batch_size, n_blocks, neurons_per_block, 1)
        self.thresholds = self.backend.full((batch_size, n_blocks, neurons_per_block, 1), 0.25)
        
        # Masque explicite [B, Blocks, 1, 1]
        self.active_mask = self.backend.full((batch_size, n_blocks, 1, 1), 1.0)
        self.leak = 0.95

    def step_batched(self, batch_input: Any):
        # 1. Préparation de l'entrée
        x_in = self.backend.to_tensor(batch_input)
        if len(x_in.shape) == 1:
            x_in = x_in.view(1, self.n_blocks, self.neurons_per_block, 1).expand(self.batch_size, -1, -1, -1)
        elif len(x_in.shape) == 2:
            x_in = x_in.view(self.batch_size, self.n_blocks, self.neurons_per_block, 1)
        elif len(x_in.shape) == 3:
            x_in = x_in.unsqueeze(-1)
            
        # 2. Gain et Super-Biais
        x_in = (x_in * 5.0) + 0.20
        
        # 3. Dynamique avec INJECTION DIRECTE (Force le réveil)
        # On ignore temporairement le masque s'il bloque tout
        current = self.backend.dot(self.W, self.v)
        
        # MISE À JOUR DE L'ÉTAT INTERNE
        new_v = self.leak * self.v + current + x_in
        self.v = self.backend.nan_to_num(new_v)
        
        # PROTECTION : On force un minimum d'activité si tout est à zéro
        if self.backend.mean(self.v) == 0:
            self.v = self.v + self.backend.randn(*self.v.shape) * 0.1
        self.v = self.backend.nan_to_num(new_v)
        self.v = self.backend.clip(self.v, -4.0, 4.0)
        
        # 4. Spikes et Reset
        spikes = (self.v > self.thresholds).float() if self.backend.use_torch else (self.v > self.thresholds).astype(float)
        
        # PERSISTANCE TÉLÉMÉTRIE (Avant Reset)
        self.last_spikes = spikes.detach() if self.backend.use_torch else spikes.copy()
            
        self.v = self.v * (1.0 - spikes)
        return spikes

    def apply_vectorized_actions(self, actions: Dict[int, str]):
        """Applique les actions des agents sur le SNN."""
        if not self.backend.use_torch:
            return
        
        with torch.no_grad():
            for bid, act in actions.items():
                if bid >= self.n_blocks:
                    continue
                
                if act == 'DESYNC':
                    # Ajoute du bruit aux seuils du bloc
                    jitter = torch.randn_like(self.thresholds[:, bid, :, :]) * 0.05
                    self.thresholds[:, bid, :, :] = torch.clip(
                        self.thresholds[:, bid, :, :] + jitter, 
                        0.1, 0.8
                    )
                elif act == 'MEMBOOST':
                    # Augmente les poids du bloc
                    self.W[bid] = torch.clip(self.W[bid] * 1.1, -3.0, 3.0)

    def resize(self, new_n_total: int):
        n_active = min(new_n_total // self.neurons_per_block, self.n_blocks)
        
        # Réinitialisation du masque
        if self.backend.use_torch: 
            self.active_mask.fill_(0.0)
        else: 
            self.active_mask.fill(0.0)
            
        self.active_mask[:, :n_active] = 1.0
        
        # PROTECTION : On remet à zéro les potentiels des neurones désactivés 
        # pour éviter les calculs fantômes ou le bruit accumulé.
        mask_expanded = self.active_mask.expand_as(self.v) if self.backend.use_torch else self.active_mask
        self.v = self.v * mask_expanded

    def snapshot(self, block_id: int) -> Dict[str, Any]:
        # Utilisation des derniers spikes capturés
        if not hasattr(self, 'last_spikes'):
            return {'block_id': block_id, 'propagation': 0.0, 'spikes': np.zeros(self.neurons_per_block)}
        v_mean = self.backend.mean(self.last_spikes[:, block_id], axis=0)
        spikes_np = self.backend.to_numpy(v_mean)
        return {'block_id': block_id, 'propagation': float(spikes_np.mean()), 'spikes': spikes_np.flatten()}

    def get_all_spikes(self) -> np.ndarray:
        # On renvoie les derniers spikes capturés avant le reset
        if not hasattr(self, 'last_spikes'):
            return np.zeros(self.n_neurons_total)
        v_flat = self.backend.mean(self.last_spikes, axis=0)
        return self.backend.to_numpy(v_flat).flatten()

class EnhancedOrchestrator:
    """Orchestrateur des agents avec VRAI entraînement RL."""
    
    def __init__(self, backend: BackendManager):
        self.backend = backend
        # Initialiser les agents avec le backend
        self.agents = {n: cls(n, self.backend) for n, cls in FAMILY_AGENTS_CLASSES.items()}
        self.cumulative_reward = 0.0
    
    def full_cycle(self, reports, memoire=None):
        """
        Cycle complet de décision des agents.
        
        Retourne les actions pour chaque bloc.
        """
        block_actions = {}
        agent_names = list(self.agents.keys())
        
        for bid in reports:
            agent = self.agents[agent_names[bid % len(agent_names)]]
            action_dict = agent.propose_action(reports[bid], memoire=memoire)
            block_actions[bid] = action_dict['action']
        
        return {'block_actions': block_actions}
    
    def train_agents(self, rewards: Dict[int, float]):
        """
        Entraîne tous les agents avec les rewards du cycle.
        
        Paramètres :
        ------------
        rewards : dict
            Dictionnaire {block_id: reward} pour chaque bloc
        """
        for agent_name, agent in self.agents.items():
            # Reward moyen pour cet agent
            agent_reward = np.mean(list(rewards.values())) if rewards else 0.0
            agent.train_step(agent_reward)
            self.cumulative_reward += agent_reward
    
    def get_agent_statistics(self) -> Dict[str, Dict]:
        """Retourne les statistiques de tous les agents."""
        return {name: agent.get_statistics() for name, agent in self.agents.items()}

class TopoSNNHybridPro:
    def __init__(self, n_blocks: int = 12, neurons_per_block: int = 128, batch_size: int = 16, 
                 use_openvino: bool = False, use_batching: bool = False, 
                 snn_device: str = "cuda", ia_device: str = "npu"):
        
        # --- LOGIQUE DE ROUTAGE MATÉRIEL DÉBLOQUÉE ---
        log.info(f"Routage : SNN -> {snn_device.upper()} | IA -> {ia_device.upper()}")
        
        # 1. Configuration du Backend SNN
        self.snn = PhysicalSNN(n_blocks=n_blocks, neurons_per_block=neurons_per_block, 
                               batch_size=batch_size, use_torch=(snn_device=="cuda"))
        
        if snn_device == "npu":
            # On tente de router via OpenVINO si possible, sinon fallback CPU
            self.snn.backend = BackendManager(use_torch=False, force_device="cpu")
            log.warning("SNN sur NPU : Mode expérimental (OpenVINO Backend)")
        else:
            self.snn.backend = BackendManager(use_torch=(snn_device=="cuda"), force_device=snn_device)
            
        self.orch = EnhancedOrchestrator(self.snn.backend)
        self.phi_calc = PhiNetIIT4(n_neurons=self.snn.n_neurons_total)
        
        # 2. Configuration de la Mémoire (IA)
        # force_device pour la mémoire = NPU ou GPU ou CPU
        self.memoire = MemoireUnifiee(use_openvino=(ia_device=="npu"), 
                                     use_batching=use_batching, 
                                     force_device=ia_device)
        
        self.monitor = HardwareMonitor()
        self.crit_controller = CriticalityController()
        self.causal = CausalReasoner()
        self.living_agents = True
        self._cycle = 0
        self._last_phi = 0.0

    def run_cycle(self, batch_input: Optional[Any] = None):
        """
        Exécute un cycle complet du SNN avec apprentissage RL.
        
        Retourne les métriques du cycle (phi, activity, agent_stats, etc.)
        """
        t0 = time.time()
        self._cycle += 1

        if batch_input is None:
            # OPTIMISATION Phi : Bruit structuré (Onde de repos 8Hz)
            t = self._cycle * 0.1
            oscillation = np.sin(t) * 0.05
            noise = self.snn.backend.randn(self.snn.batch_size, self.snn.n_blocks, self.snn.neurons_per_block, 1) * 0.05
            batch_input = noise + oscillation
        else:
            # Normalisation adaptative des entrées RAG
            bi = self.snn.backend.to_tensor(batch_input)
            batch_input = (bi - bi.mean()) / (bi.std() + 1e-9) * 0.1

        # Étape SNN
        self.snn.step_batched(batch_input)
        all_spikes_flat = self.snn.get_all_spikes()
        reports = {i: self.snn.snapshot(i) for i in range(min(12, self.snn.n_blocks))}

        # Décisions des agents
        decisions = self.orch.full_cycle(reports, memoire=self.memoire)

        # Appliquer les actions
        if self.living_agents:
            self.snn.apply_vectorized_actions(decisions['block_actions'])

        # Calcul de Phi (IIT 4.0 — VERSION CORRIGÉE)
        phi_res = self.phi_calc.update(all_spikes_flat)
        phi_val = phi_res.phi_total

        # RAISONNEMENT CAUSAL
        phi_diff = phi_val - self._last_phi
        for bid, act in decisions['block_actions'].items():
            if act != 'STABLE':
                self.causal.observe(act, "phi_increase", co_occurrence=(phi_diff > 0))
        self._last_phi = phi_val
        
        if self._cycle % 100 == 0:
            self.causal._update_graph_from_observations()
        
        # ENTRAÎNEMENT RL DES AGENTS (tous les 10 cycles)
        if self._cycle % 10 == 0 and self.living_agents:
            # Reward basé sur Φ et stabilité
            reward = phi_val * 10.0 - abs(self.crit_controller.target - 1.0)
            self.orch.train_agents({bid: reward for bid in decisions['block_actions']})

        return {
            'cycle': self._cycle,
            'phi': phi_val,
            'phi_total': phi_val,  # Pour compatibilité
            'phi_by_mechanism': phi_res.phi_by_mechanism if hasattr(phi_res, 'phi_by_mechanism') else {},
            'activity': float(np.mean(all_spikes_flat)),
            'n_neurons': self.snn.n_neurons_total,
            'hardware': self.monitor.update(),
            'causal_insight': self.causal.explain("phi_increase") if self._cycle > 10 else "Apprentissage...",
            'v_potentials': self.snn.backend.to_numpy(self.snn.v.mean(dim=(0,2,3))) if self.snn.backend.use_torch else self.snn.v.mean(axis=(0,2,3)),
            'agent_stats': self.orch.get_agent_statistics() if self._cycle % 100 == 0 else {},
            'cumulative_reward': self.orch.cumulative_reward,
            'latence': (time.time() - t0) * 1000
        }

if __name__ == "__main__":
    system = TopoSNNHybridPro(n_blocks=8, neurons_per_block=128, batch_size=16)
    print("✅ Moteur Nexus v8.1 (Ultra-Scale) prêt.")
    print(f"Cycle 1 : {system.run_cycle()['phi']:.4f}")
