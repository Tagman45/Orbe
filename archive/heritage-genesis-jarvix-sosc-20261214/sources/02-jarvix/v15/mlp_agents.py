#!/usr/bin/env python3
"""
MOTEUR N - AGENTS MLP (PHASE 4)
Réseaux de neurones pour agents apprenants (RL)
Implémentation NumPy pure pour compatibilité maximale
"""

import numpy as np
import pickle
import os
from typing import Dict, Any, List, Tuple, Union

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

class PolicyNetwork:
    """Réseau de neurones simple (MLP) pour la politique d'un agent."""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, learning_rate: float = 0.01):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.lr = learning_rate
        
        # Initialisation Xavier/He
        self.W1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2 / input_dim)
        self.b1 = np.zeros((hidden_dim, 1))
        self.W2 = np.random.randn(output_dim, hidden_dim) * np.sqrt(2 / hidden_dim)
        self.b2 = np.zeros((output_dim, 1))
        
        self.reset_gradients()
        self.training_mode = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Passe avant : calcule les probabilités des actions."""
        if x.ndim == 1:
            x = x.reshape(-1, 1)
            
        # Couche cachée (ReLU)
        self.z1 = np.dot(self.W1, x) + self.b1
        self.a1 = relu(self.z1)
        
        # Couche de sortie (Softmax)
        self.z2 = np.dot(self.W2, self.a1) + self.b2
        self.probs = softmax(self.z2)
        
        return self.probs

    def get_action(self, state: np.ndarray) -> Tuple[int, float]:
        """Choisit une action selon la politique."""
        probs = self.forward(state).flatten()
        
        if self.training_mode:
            # Échantillonnage stochastique
            action = np.random.choice(len(probs), p=probs)
        else:
            # Choix déterministe (argmax)
            action = np.argmax(probs)
            
        return action, probs[action]

    def store_transition(self, state: np.ndarray, action: int, reward: float):
        """Stocke une transition pour l'entraînement (REINFORCE)."""
        # Calcul du gradient du log-probabilité : ∇ln π(a|s)
        # Pour softmax, c'est simplement (1 - p) si a est choisi, -p sinon
        # Ici on prépare juste les données pour backward
        
        # One-hot encoding de l'action
        y = np.zeros((self.output_dim, 1))
        y[action] = 1
        
        # Stockage
        self.transitions.append((state, y, reward))

    def backward(self, state: np.ndarray, y: np.ndarray, reward: float):
        """Passe arrière : accumule les gradients pondérés par le reward."""
        if state.ndim == 1:
            state = state.reshape(-1, 1)
            
        # Forward pour récupérer les activations intermédiaires si nécessaire
        # (supposons qu'elles sont à jour via forward appelé juste avant)
        
        # Erreur de sortie : (probs - y) * reward
        # C'est l'astuce REINFORCE : on veut maximiser log_prob * reward
        # Gradient de la loss = - gradient de l'objectif
        # dL/dz2 = (probs - y) * (-reward) = (y - probs) * reward
        
        dz2 = (y - self.probs) * reward
        
        # Gradients couche 2
        dW2 = np.dot(dz2, self.a1.T)
        db2 = dz2
        
        # Erreur couche cachée
        da1 = np.dot(self.W2.T, dz2)
        dz1 = da1 * (self.z1 > 0)  # Dérivée ReLU
        
        # Gradients couche 1
        dW1 = np.dot(dz1, state.T)
        db1 = dz1
        
        # Accumulation
        self.grads['W1'] += dW1
        self.grads['b1'] += db1
        self.grads['W2'] += dW2
        self.grads['b2'] += db2

    def update(self):
        """Met à jour les poids avec les gradients accumulés."""
        # Descente de gradient (Montée de gradient pour maximiser reward)
        self.W1 += self.lr * self.grads['W1']
        self.b1 += self.lr * self.grads['b1']
        self.W2 += self.lr * self.grads['W2']
        self.b2 += self.lr * self.grads['b2']

        self.reset_gradients()
    
    def update_weights(self):
        """
        Alias pour update() — utilisé par toposnn_hybrid_pro_final.py.
        Met à jour les poids avec les gradients accumulés.
        """
        self.update()

    def reset_gradients(self):
        self.grads = {
            'W1': np.zeros_like(self.W1),
            'b1': np.zeros_like(self.b1),
            'W2': np.zeros_like(self.W2),
            'b2': np.zeros_like(self.b2)
        }
        self.transitions = []

    def train_episode(self, episode_transitions: List[Tuple]):
        """Entraîne sur un épisode complet (Monte Carlo)."""
        # Calcul des rewards cumulés (Return Gt)
        returns = []
        G = 0
        gamma = 0.99  # Facteur d'actualisation
        
        for (state, y), r in reversed(episode_transitions):
            G = r + gamma * G
            returns.insert(0, G)
            
        # Normalisation des returns pour stabilité
        returns = np.array(returns)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)
            
        # Backward pass pour chaque pas de temps
        for ((state, action_one_hot), _), Gt in zip(episode_transitions, returns):
            # Re-forward pour s'assurer que l'état interne correspond (simplifié ici)
            self.forward(state) 
            self.backward(state, action_one_hot, Gt)
            
        self.update()

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({
                'W1': self.W1, 'b1': self.b1,
                'W2': self.W2, 'b2': self.b2
            }, f)

    def load(self, path: str):
        if os.path.exists(path):
            with open(path, 'rb') as f:
                params = pickle.load(f)
                self.W1 = params['W1']
                self.b1 = params['b1']
                self.W2 = params['W2']
                self.b2 = params['b2']
            return True
        return False


class RLAgentAdapter:
    """Adaptateur pour intégrer PolicyNetwork dans les FamilyAgents."""
    
    def __init__(self, name: str, state_dim: int = 4, action_dim: int = 3):
        self.name = name
        self.policy = PolicyNetwork(state_dim, 8, action_dim)
        self.actions_map = ['MEMBOOST', 'DESYNC', 'STABLE']
        self.current_episode = []
        
    def propose_action(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        # Conversion état dict -> vecteur
        # Etat : [propagation, criticality, phi, erreur_recente]
        s = np.array([
            state_dict.get('propagation', 0.5),
            state_dict.get('criticality', 1.0),
            state_dict.get('phi', 0.0),
            1.0 if state_dict.get('last_success', True) else -1.0
        ])
        
        action_idx, prob = self.policy.get_action(s)
        action_str = self.actions_map[action_idx]
        
        # Stocker pour l'entraînement futur
        # On ne connait pas encore le reward, on le stockera plus tard
        self.last_state = s
        self.last_action_idx = action_idx
        
        return {'action': action_str, 'poids': float(prob)}

    def receive_reward(self, reward: float):
        """Reçoit le reward de l'action précédente."""
        # One-hot action
        y = np.zeros((3, 1))
        y[self.last_action_idx] = 1
        
        self.current_episode.append(((self.last_state, y), reward))
        
    def end_episode(self):
        """Fin de l'épisode : mise à jour des poids."""
        self.policy.train_episode(self.current_episode)
        self.current_episode = []
