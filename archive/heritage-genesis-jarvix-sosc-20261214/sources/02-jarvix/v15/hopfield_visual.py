#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — HOPFIELD VISUAL                                                    ║
║  Mémoire associative visuelle — recall de souvenirs JPEG                    ║
║                                                                              ║
║  Le SNN encode une frame en vecteur → Hopfield recall → souvenir visuel     ║
║  "Je vois quelque chose de flou → je me souviens de la scène complète"      ║
║                                                                              ║
║  Basé sur : Blessing et al. (arXiv 2603.08730) — Spiking Hopfield Networks  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from typing import Optional, List, Tuple, Dict, Any
from dataclasses import dataclass

TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    pass


@dataclass
class HopfieldVisualConfig:
    embed_dim:      int   = 64      # dimension des embeddings visuels
    n_patterns:     int   = 100     # max patterns mémorisés
    beta:           float = 8.0     # inverse température (netteté du recall)
    n_iterations:   int   = 3       # itérations de recall
    device:         str   = "cpu"
    use_sparse:     bool  = True    # représentation sparse (bio-inspiré)
    sparse_k:       int   = 8       # nombre de dimensions actives (sparse)


class VisualEncoder:
    """
    Encode une frame (H,W,3) uint8 en vecteur d'embedding (embed_dim,).
    Pipeline : frame → patches → PCA-like projection → embedding normalisé
    """

    def __init__(self, embed_dim: int = 64, patch_size: int = 8):
        self.embed_dim  = embed_dim
        self.patch_size = patch_size
        # Projecteur aléatoire fixe (Random Kitchen Sinks / LSH)
        np.random.seed(42)
        self._proj = np.random.randn(embed_dim, patch_size * patch_size * 3).astype(np.float32)
        self._proj /= np.linalg.norm(self._proj, axis=1, keepdims=True) + 1e-8

    def encode(self, frame: np.ndarray) -> np.ndarray:
        """
        frame: (H, W, 3) uint8
        retourne: (embed_dim,) float32 normalisé
        """
        # Redimensionner en patch_size x patch_size
        h, w = frame.shape[:2]
        ps   = self.patch_size

        # Sous-échantillonnage simple (stride)
        sy = max(1, h // ps); sx = max(1, w // ps)
        patch = frame[::sy, ::sx][:ps, :ps]  # (ps, ps, 3)

        # Compléter si besoin
        if patch.shape[0] < ps or patch.shape[1] < ps:
            pad = np.zeros((ps, ps, 3), dtype=np.uint8)
            pad[:patch.shape[0], :patch.shape[1]] = patch
            patch = pad

        # Aplatir et normaliser
        flat = patch.flatten().astype(np.float32) / 255.0  # (ps*ps*3,)

        # Projection aléatoire → embedding
        emb = self._proj @ flat  # (embed_dim,)
        norm = np.linalg.norm(emb) + 1e-8
        return emb / norm

    def encode_batch(self, frames: List[np.ndarray]) -> np.ndarray:
        """Encode une liste de frames. Retourne (N, embed_dim)."""
        return np.stack([self.encode(f) for f in frames])


class HopfieldVisual:
    """
    Réseau de Hopfield pour la mémoire visuelle associative.

    Fonctionnement :
    1. learn(frame, uid) → mémorise le pattern visuel
    2. recall(partial_frame) → retrouve le souvenir le plus proche
    3. recall_top_k(query) → top-K souvenirs similaires

    Mécanisme (Modern Hopfield Networks — Ramsauer et al. 2020) :
        xi = softmax(beta * W^T * query) @ W
        itéré N fois → convergence vers le pattern mémorisé
    """

    def __init__(self, config: Optional[HopfieldVisualConfig] = None):
        self.config  = config or HopfieldVisualConfig()
        self.encoder = VisualEncoder(embed_dim=self.config.embed_dim)

        # Matrice des patterns mémorisés : (embed_dim, n_stored)
        self._patterns: np.ndarray = np.zeros((self.config.embed_dim, 0), dtype=np.float32)
        self._uids:     List[str]  = []  # UID des frames correspondantes
        self._rewards:  List[float]= []

        if TORCH_AVAILABLE:
            self._device = torch.device(self.config.device)

    # ── Mémorisation ─────────────────────────────────────────────────────────

    def learn(self, frame: np.ndarray, uid: str, reward: float = 0.0) -> int:
        """
        Mémorise un pattern visuel.
        Retourne l'index du pattern.
        """
        emb = self.encoder.encode(frame)
        return self.learn_embedding(emb, uid, reward)

    def learn_embedding(self, embedding: np.ndarray, uid: str,
                        reward: float = 0.0) -> int:
        """Mémorise directement un embedding."""
        emb = embedding.astype(np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-8)

        if len(self._uids) >= self.config.n_patterns:
            # Supprimer le pattern avec la plus faible récompense
            worst_idx = int(np.argmin(self._rewards))
            self._patterns = np.delete(self._patterns, worst_idx, axis=1)
            self._uids.pop(worst_idx)
            self._rewards.pop(worst_idx)

        self._patterns = np.column_stack([self._patterns, emb]) if self._patterns.shape[1] > 0 else emb.reshape(-1, 1)
        self._uids.append(uid)
        self._rewards.append(reward)
        return len(self._uids) - 1

    # ── Recall ────────────────────────────────────────────────────────────────

    def recall(self, query_frame: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Recall associatif depuis une frame partielle ou bruitée.
        Retourne (uid_du_souvenir, score_de_confiance).
        """
        if self._patterns.shape[1] == 0:
            return None, 0.0
        query_emb = self.encoder.encode(query_frame)
        return self.recall_from_embedding(query_emb)

    def recall_from_embedding(self, query: np.ndarray) -> Tuple[Optional[str], float]:
        """Recall depuis un embedding SNN."""
        if self._patterns.shape[1] == 0:
            return None, 0.0

        q = query.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)

        # Modern Hopfield recall
        retrieved = self._hopfield_iterate(q)

        # Trouver le pattern le plus proche du résultat
        sims = self._patterns.T @ retrieved  # (n_stored,)
        best_idx = int(np.argmax(sims))
        confidence = float(sims[best_idx])

        return self._uids[best_idx], confidence

    def recall_top_k(self, query_frame: np.ndarray,
                     k: int = 5) -> List[Tuple[float, str]]:
        """Retourne les K souvenirs les plus similaires."""
        if self._patterns.shape[1] == 0:
            return []

        query_emb = self.encoder.encode(query_frame)
        q = query_emb / (np.linalg.norm(query_emb) + 1e-8)
        sims = self._patterns.T @ q  # (n_stored,)

        top_k = min(k, len(self._uids))
        indices = np.argsort(sims)[-top_k:][::-1]
        return [(float(sims[i]), self._uids[i]) for i in indices]

    def recall_by_reward(self, query_frame: np.ndarray,
                          reward_weight: float = 0.3,
                          k: int = 5) -> List[Tuple[float, str]]:
        """
        Recall pondéré par similarité + récompense associée.
        'Je préfère me souvenir de mes meilleures expériences'
        """
        if self._patterns.shape[1] == 0:
            return []

        emb = self.encoder.encode(query_frame)
        q   = emb / (np.linalg.norm(emb) + 1e-8)
        sims = self._patterns.T @ q
        rewards = np.array(self._rewards, dtype=np.float32)

        # Score combiné
        scores = (1 - reward_weight) * sims + reward_weight * (rewards / (max(rewards.max(), 1e-8)))
        top_k  = min(k, len(self._uids))
        indices = np.argsort(scores)[-top_k:][::-1]
        return [(float(scores[i]), self._uids[i]) for i in indices]

    # ── Surprise visuelle ─────────────────────────────────────────────────────

    def compute_visual_surprise(self, frame: np.ndarray) -> float:
        """
        Mesure la surprise visuelle : 1 - max_similarité_avec_patterns_connus.
        0 = déjà vu · 1 = jamais vu
        """
        if self._patterns.shape[1] == 0:
            return 1.0
        emb = self.encoder.encode(frame)
        q   = emb / (np.linalg.norm(emb) + 1e-8)
        sims = self._patterns.T @ q
        return float(1.0 - sims.max())

    # ── Interpolation entre souvenirs ─────────────────────────────────────────

    def interpolate_embeddings(self, uid_a: str, uid_b: str,
                                alpha: float = 0.5) -> Optional[np.ndarray]:
        """
        Interpole entre deux embeddings mémorisés.
        alpha=0 → souvenir A · alpha=1 → souvenir B
        Retourne l'embedding intermédiaire (pour recherche ou génération).
        """
        if uid_a not in self._uids or uid_b not in self._uids:
            return None
        idx_a = self._uids.index(uid_a)
        idx_b = self._uids.index(uid_b)
        emb_a = self._patterns[:, idx_a]
        emb_b = self._patterns[:, idx_b]
        interp = (1 - alpha) * emb_a + alpha * emb_b
        return interp / (np.linalg.norm(interp) + 1e-8)

    def find_midpoint_memory(self, uid_a: str, uid_b: str) -> Optional[str]:
        """
        Trouve le souvenir qui correspond au 'mi-chemin' entre deux souvenirs.
        Utile pour l'imagination : "quelle scène est entre A et B ?"
        """
        mid_emb = self.interpolate_embeddings(uid_a, uid_b, alpha=0.5)
        if mid_emb is None:
            return None
        sims = self._patterns.T @ mid_emb
        # Exclure A et B eux-mêmes
        idx_a = self._uids.index(uid_a)
        idx_b = self._uids.index(uid_b)
        sims[idx_a] = -1; sims[idx_b] = -1
        if len(sims) > 2:
            best = int(np.argmax(sims))
            return self._uids[best]
        return None

    # ── Statistiques ─────────────────────────────────────────────────────────

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "n_patterns":   len(self._uids),
            "max_patterns": self.config.n_patterns,
            "embed_dim":    self.config.embed_dim,
            "mean_reward":  float(np.mean(self._rewards)) if self._rewards else 0.0,
            "capacity_pct": round(100 * len(self._uids) / self.config.n_patterns, 1),
        }

    def reset(self):
        self._patterns = np.zeros((self.config.embed_dim, 0), dtype=np.float32)
        self._uids.clear()
        self._rewards.clear()

    # ── Implémentation Hopfield ────────────────────────────────────────────────

    def _hopfield_iterate(self, query: np.ndarray) -> np.ndarray:
        """
        Itérations Modern Hopfield Network (Ramsauer 2020).
        xi_{t+1} = W * softmax(beta * W^T * xi_t)
        """
        xi = query.copy()
        W  = self._patterns  # (embed_dim, n_stored)
        beta = self.config.beta

        for _ in range(self.config.n_iterations):
            # Similarités
            scores = beta * (W.T @ xi)  # (n_stored,)
            # Softmax stable
            scores -= scores.max()
            weights = np.exp(scores)
            weights /= weights.sum() + 1e-8
            # Mise à jour
            xi = W @ weights  # (embed_dim,)
            xi /= (np.linalg.norm(xi) + 1e-8)

        return xi


# ── Tests ─────────────────────────────────────────────────────────────────────

def run_tests():
    p, t = 0, 0
    def test(nom, ok, info=""):
        nonlocal p, t; t += 1
        if ok: p += 1
        print(f"  {'✅' if ok else '❌'} {nom}" + (f" — {info}" if info else ""))

    print("\n=== HopfieldVisual Tests ===")
    cfg = HopfieldVisualConfig(embed_dim=32, n_patterns=20, beta=4.0, n_iterations=3)
    hv  = HopfieldVisual(cfg)
    test("Instanciation", hv is not None)

    # Encoder une frame
    enc = VisualEncoder(embed_dim=32)
    frame = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    emb = enc.encode(frame)
    test("Encoder shape", emb.shape == (32,))
    test("Encoder normalisé", abs(np.linalg.norm(emb) - 1.0) < 0.01)

    # Mémoriser 5 patterns
    uids = []
    for i in range(5):
        f = np.random.randint(0, 255, (32,32,3), dtype=np.uint8)
        f[10:20, 10:20] = [i*50, 0, 0]  # couleur distincte
        uid = f"scene_{i:03d}"
        hv.learn(f, uid, reward=float(i)/5.0)
        uids.append(uid)
    test("5 patterns mémorisés", len(hv._uids) == 5)

    # Recall
    uid_rec, conf = hv.recall(frame)
    test("Recall retourne uid", uid_rec in uids)
    test("Confidence [0,1]", 0.0 <= conf <= 1.0, f"conf={conf:.3f}")

    # Top-K recall
    top = hv.recall_top_k(frame, k=3)
    test("Top-3 recall", len(top) == 3)

    # Surprise visuelle
    s = hv.compute_visual_surprise(frame)
    test("Surprise [0,1]", 0.0 <= s <= 1.0, f"s={s:.3f}")

    # Interpolation
    interp = hv.interpolate_embeddings(uids[0], uids[4], alpha=0.5)
    test("Interpolation", interp is not None and interp.shape == (32,))

    # Reward-weighted recall
    rr = hv.recall_by_reward(frame, k=3)
    test("Reward recall", len(rr) > 0)

    # Stats
    stats = hv.get_statistics()
    test("Statistics", stats["n_patterns"] == 5)

    print(f"\n  {p}/{t} tests passés")

if __name__ == "__main__":
    run_tests()
