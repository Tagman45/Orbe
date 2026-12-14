import numpy as np
import scipy.sparse as sp
import time
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

# --- DÉFINITIONS DES TOPOLOGIES ---

def _create_matrix(n: int):
    if n > 5000: return sp.lil_matrix((n, n), dtype=np.float32)
    return np.zeros((n, n), dtype=np.float32)

def _finalize(W):
    return W.tocsr() if hasattr(W, "tocsr") else W

def build_ring_matrix(n: int, k: int = 6, **kwargs) -> Any:
    W = _create_matrix(n)
    for i in range(n):
        for j in range(1, k // 2 + 1):
            val = np.random.randn() * 0.3
            W[i, (i + j) % n] = val
            W[i, (i - j) % n] = val
    return _finalize(W)

def build_k_regular_matrix(n: int, k: int = 8, **kwargs) -> Any:
    W = _create_matrix(n)
    for i in range(n):
        targets = np.random.choice([x for x in range(n) if x != i], size=min(k, n-1), replace=False)
        for t in targets: W[i, t] = np.random.randn() * 0.3
    return _finalize(W)

def build_small_world_matrix(n: int, k: int = 6, beta: float = 0.3, **kwargs) -> Any:
    W = build_ring_matrix(n, k)
    if hasattr(W, "tolil"): W = W.tolil()
    for i in range(n):
        if np.random.rand() < beta:
            new_target = np.random.randint(0, n)
            W[i, new_target] = np.random.randn() * 0.3
    return _finalize(W)

def build_hybrid_top_matrix(n: int, n_levels: int = 3, **kwargs) -> Any:
    W = _create_matrix(n)
    level_size = n // n_levels
    for lvl in range(n_levels):
        start, end = lvl * level_size, min((lvl + 1) * level_size, n)
        for i in range(start, end):
            targets = np.random.choice(range(start, end), size=min(10, end-start), replace=False)
            for t in targets: W[i, t] = np.random.randn() * 0.4
    return _finalize(W)

def build_clustered_matrix(n: int, n_clusters: int = 10, **kwargs) -> Any:
    W = _create_matrix(n)
    c_size = n // n_clusters
    for c in range(n_clusters):
        s, e = c * c_size, (c+1) * c_size
        for i in range(s, e):
            targets = np.random.choice(range(s, e), size=min(15, e-s), replace=False)
            for t in targets: W[i, t] = np.random.randn() * 0.5
    return _finalize(W)

def build_random_sparse_matrix(n: int, density: float = 0.01, **kwargs) -> Any:
    W = _create_matrix(n)
    n_links = int(n * n * density)
    for _ in range(min(n_links, n * 100)): # Sécurité
        i, j = np.random.randint(0, n, 2)
        W[i, j] = np.random.randn() * 0.3
    return _finalize(W)

def build_burst_enabled_matrix(n: int, **kwargs) -> Any:
    # Small-world + Hubs à forte intensité
    W = build_small_world_matrix(n, k=8, beta=0.4)
    if hasattr(W, "tolil"): W = W.tolil()
    hubs = np.random.choice(n, size=min(n // 20, 100), replace=False)
    for h in hubs:
        W[h, :] *= 2.5 # Amplification du hub
    return _finalize(W)

TOPOLOGY_BUILDERS = {
    "Ring": build_ring_matrix,
    "K-Regular": build_k_regular_matrix,
    "Small-World": build_small_world_matrix,
    "Hybrid_Top": build_hybrid_top_matrix,
    "Clustered": build_clustered_matrix,
    "Random_Sparse": build_random_sparse_matrix,
    "Burst_Enabled": build_burst_enabled_matrix
}

# --- LIF NETWORK ---

class LIFNetwork:
    def __init__(self, W, threshold=1.0, decay=0.85, refractory=3):
        self.W = W
        self.n = W.shape[0]
        self.v = np.zeros(self.n)
        self.ref = np.zeros(self.n)
        self.spikes = np.zeros(self.n)
        self.spike_history = []

    def step(self, I_ext):
        I_syn = self.W.dot(self.spikes) if hasattr(self.W, "dot") else self.W @ self.spikes
        self.v = (self.v * 0.85 + I_ext + I_syn) * (self.ref <= 0)
        fired = self.v > 1.0
        self.spikes = fired.astype(np.float32)
        self.v[fired] = 0
        self.ref[fired] = 3
        self.ref = np.maximum(0, self.ref - 1)
        self.spike_history.append(self.spikes.copy())
        if len(self.spike_history) > 100: self.spike_history.pop(0)
        return self.spikes

    def run(self, T=100, input_scale=2.0):
        spike_counts = np.zeros(self.n)
        for _ in range(T):
            self.step(np.random.randn(self.n) * input_scale)
            spike_counts += self.spikes
        phi = float(np.mean(spike_counts) * np.std(spike_counts) * 10)
        cv = float(spike_counts.std() / (spike_counts.mean() + 1e-9))
        return {"phi": phi, "cv": cv, "firing_rate": float(spike_counts.mean() / T)}
