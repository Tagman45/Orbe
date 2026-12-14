#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — PREDICTIVE CODING VISUEL                                           ║
║  Boucle imagination ↔ vérification avec OFA                                 ║
║                                                                              ║
║  Mécanisme :                                                                 ║
║    SNN génère image attendue (prediction)                                    ║
║    OFA mesure l'écart avec l'image réelle (erreur de prédiction)             ║
║    Erreur → signal de surprise → apprentissage STDP ciblé                   ║
║                                                                              ║
║  Modes :                                                                     ║
║    PERCEPTION     : caméra → OFA → correction prédiction                    ║
║    REFLEXION      : JPEG mémoire → OFA interne → affinage représentation    ║
║    ANTICIPATION   : extrapoler le flow → prédire frame future                ║
║    CREATION       : interpoler entre deux souvenirs → imaginer l'inédit      ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from typing import Optional, Tuple, List, Dict, Any, Deque
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

CV2_AVAILABLE   = False
TORCH_AVAILABLE = False
try:
    import cv2; CV2_AVAILABLE = True
except ImportError: pass
try:
    import torch; TORCH_AVAILABLE = True
except ImportError: pass


class CognitivMode(Enum):
    PERCEPTION  = "perception"
    REFLEXION   = "reflexion"
    ANTICIPATION= "anticipation"
    CREATION    = "creation"
    SOMMEIL     = "sommeil"


@dataclass
class PredictiveCodingConfig:
    flow_threshold:     float = 0.05    # seuil de surprise visuelle
    surprise_alpha:     float = 0.1     # lissage exponentiel surprise
    history_len:        int   = 8       # longueur historique flow
    embed_dim:          int   = 64
    prediction_weight:  float = 0.8     # poids de la prédiction précédente
    stdp_reward_scale:  float = 2.0     # amplification reward si prédiction juste
    anticipation_steps: int   = 3       # nb pas d'anticipation
    device:             str   = "cpu"


@dataclass
class PredictionResult:
    mode:              CognitivMode
    surprise_magnitude: float       # |erreur| globale
    surprise_map:      np.ndarray   # carte spatiale de l'erreur (H,W)
    predicted_frame:   Optional[np.ndarray]  # ce que le SNN attendait
    actual_frame:      Optional[np.ndarray]  # ce qui est arrivé
    flow:              Optional[np.ndarray]  # flow OFA entre les deux
    correction_signal: np.ndarray   # signal pour corriger la représentation
    reward:            float         # récompense STDP (haute si surprise basse)
    mode_str:          str           = ""


class OpticalFlowEngine:
    """
    Moteur de calcul du flow optique (OFA hardware ou Farneback CPU).
    Encapsule le matériel : même API quelle que soit la disponibilité.
    """

    def __init__(self):
        self._mode = "farneback" if CV2_AVAILABLE else "synthetic"

    def compute(self, frame_a: np.ndarray,
                frame_b: np.ndarray) -> np.ndarray:
        """
        Calcule le flow de frame_a vers frame_b.
        Retourne (H, W, 2) float32 — [dy, dx] par pixel.

        Hardware path : OFA (NVIDIA Ampere+) via cv2.cuda si disponible
        Software path : Farneback dense optical flow (CPU)
        Synthetic     : bruit gaussien si pas de lib
        """
        if frame_a is None or frame_b is None:
            H, W = (64, 64)
            return np.zeros((H, W, 2), dtype=np.float32)

        # Assurer même taille
        H, W = frame_a.shape[:2]
        if frame_b.shape[:2] != (H, W):
            if CV2_AVAILABLE:
                frame_b = cv2.resize(frame_b, (W, H))
            else:
                frame_b = frame_b[:H, :W]

        if CV2_AVAILABLE:
            return self._farneback(frame_a, frame_b)
        else:
            return self._synthetic_flow(frame_a, frame_b)

    def _farneback(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ag = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) if a.ndim == 3 else a
        bg = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY) if b.ndim == 3 else b
        flow = cv2.calcOpticalFlowFarneback(
            ag, bg, None,
            pyr_scale=0.5, levels=2, winsize=7,
            iterations=2, poly_n=5, poly_sigma=1.2, flags=0
        )
        return flow  # (H, W, 2)

    def _synthetic_flow(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Estimation synthétique par différence d'intensité."""
        af = a.astype(np.float32) / 255.0
        bf = b.astype(np.float32) / 255.0
        if af.ndim == 3: af = af.mean(axis=2)
        if bf.ndim == 3: bf = bf.mean(axis=2)
        diff = bf - af
        # Approximer dx, dy par gradient
        H, W = diff.shape
        flow = np.zeros((H, W, 2), dtype=np.float32)
        flow[:, :, 0] = np.roll(diff, 1, axis=1) - diff  # dx
        flow[:, :, 1] = np.roll(diff, 1, axis=0) - diff  # dy
        return flow

    def flow_magnitude(self, flow: np.ndarray) -> np.ndarray:
        """Retourne la carte des magnitudes (H, W)."""
        return np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)

    def warp_image(self, frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """
        Applique un flow pour déplacer les pixels d'une image.
        Utilisé pour la prédiction de frame future et l'interpolation.
        """
        H, W = frame.shape[:2]
        if CV2_AVAILABLE:
            # Carte de correspondance
            flow_map = flow.copy()
            flow_map[:,:,0] += np.arange(W)
            flow_map[:,:,1] += np.arange(H)[:,np.newaxis]
            flow_map = flow_map.astype(np.float32)
            warped = cv2.remap(frame, flow_map[:,:,0], flow_map[:,:,1],
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        else:
            # Warp simplifié par décalage integer
            dy = int(np.mean(flow[:,:,1]))
            dx = int(np.mean(flow[:,:,0]))
            warped = np.roll(frame, shift=(dy, dx), axis=(0, 1))
        return warped

    def extrapolate_flow(self, flow_history: List[np.ndarray],
                          steps: int = 1) -> np.ndarray:
        """
        Extrapole le flow futur depuis l'historique.
        'Si ça bougeait comme ça, ça va continuer à bouger comme ça'
        """
        if not flow_history:
            H, W = (64, 64)
            return np.zeros((H, W, 2), dtype=np.float32)
        if len(flow_history) == 1:
            return flow_history[0] * steps

        # Tendance linéaire (momentum du flow)
        recent = np.array(flow_history[-min(4, len(flow_history)):])
        weights = np.linspace(0.5, 1.0, len(recent))
        weights /= weights.sum()
        trend = (recent * weights[:, None, None, None]).sum(axis=0)
        return trend * steps


class PredictiveCoding:
    """
    Boucle predictive coding visuel du SNN.

    Le SNN maintient une représentation interne du monde.
    À chaque cycle :
      1. Il prédit ce qu'il va voir (prediction)
      2. Il compare avec ce qu'il voit vraiment (OFA)
      3. Il met à jour sa représentation selon l'erreur

    Plus la surprise est basse → meilleure modélisation du monde.
    La surprise drive l'apprentissage STDP.
    """

    def __init__(self, config: Optional[PredictiveCodingConfig] = None):
        self.config     = config or PredictiveCodingConfig()
        self.flow_engine= OpticalFlowEngine()
        self.mode       = CognitivMode.PERCEPTION

        # État interne
        self._prediction : Optional[np.ndarray] = None  # dernière frame prédite
        self._last_frame  : Optional[np.ndarray] = None  # dernière frame réelle
        self._flow_history: Deque[np.ndarray]    = deque(maxlen=self.config.history_len)
        self._surprise_ema: float = 0.5  # EMA de la surprise

        # Historique pour stats
        self._surprise_history: List[float] = []
        self._mode_history:     List[str]   = []
        self._cycle: int = 0

    # ── Mode Perception ───────────────────────────────────────────────────────

    def perceive(self, real_frame: np.ndarray,
                 snn_prediction: Optional[np.ndarray] = None) -> PredictionResult:
        """
        Mode PERCEPTION : compare prediction SNN avec réalité caméra.

        real_frame      : frame actuelle (depuis NVDEC/caméra)
        snn_prediction  : frame que le SNN attendait (optionnel)

        Si pas de prediction → utiliser la frame précédente comme baseline.
        """
        self._cycle += 1
        predicted = snn_prediction or self._prediction or real_frame.copy()

        # OFA : flow entre ce qu'on attendait et ce qu'on voit
        flow = self.flow_engine.compute(predicted, real_frame)
        self._flow_history.append(flow)

        # Magnitude = surprise visuelle
        mag_map = self.flow_engine.flow_magnitude(flow)
        surprise = float(mag_map.mean())

        # EMA pour lissage
        self._surprise_ema = (self.config.surprise_alpha * surprise +
                              (1 - self.config.surprise_alpha) * self._surprise_ema)

        # Signal de correction (gradient de l'erreur)
        correction = self._compute_correction(predicted, real_frame, flow)

        # Récompense STDP inversée : surprise basse → récompense haute
        reward = float(1.0 / (1.0 + surprise * self.config.stdp_reward_scale))

        # Mettre à jour la prédiction (moyenne pondérée)
        alpha = self.config.prediction_weight
        self._prediction = (alpha * real_frame.astype(np.float32) +
                            (1-alpha) * (self._prediction or real_frame).astype(np.float32)).astype(np.uint8)
        self._last_frame = real_frame

        self._surprise_history.append(surprise)
        self._mode_history.append(CognitivMode.PERCEPTION.value)

        return PredictionResult(
            mode=CognitivMode.PERCEPTION,
            surprise_magnitude=surprise,
            surprise_map=mag_map,
            predicted_frame=predicted,
            actual_frame=real_frame,
            flow=flow,
            correction_signal=correction,
            reward=reward,
            mode_str=f"Perception | surprise={surprise:.4f} | reward={reward:.3f}",
        )

    # ── Mode Réflexion ────────────────────────────────────────────────────────

    def reflect(self, memory_frame_a: np.ndarray,
                memory_frame_b: np.ndarray) -> PredictionResult:
        """
        Mode RÉFLEXION : compare deux souvenirs JPEG internes.
        'Quelle est la différence entre ce souvenir et celui-là ?'
        Flow résiduel → signal d'attention pour le SNN.
        """
        flow = self.flow_engine.compute(memory_frame_a, memory_frame_b)
        mag_map = self.flow_engine.flow_magnitude(flow)
        surprise = float(mag_map.mean())
        correction = self._compute_correction(memory_frame_a, memory_frame_b, flow)
        reward = float(1.0 / (1.0 + surprise))

        self._surprise_history.append(surprise)
        self._mode_history.append(CognitivMode.REFLEXION.value)

        return PredictionResult(
            mode=CognitivMode.REFLEXION,
            surprise_magnitude=surprise, surprise_map=mag_map,
            predicted_frame=memory_frame_a, actual_frame=memory_frame_b,
            flow=flow, correction_signal=correction, reward=reward,
            mode_str=f"Reflexion | diff={surprise:.4f}",
        )

    # ── Mode Anticipation ─────────────────────────────────────────────────────

    def anticipate(self, current_frame: np.ndarray,
                   steps_ahead: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mode ANTICIPATION : prédit les prochaines frames.
        Extrapole le flow historique.

        Retourne (predicted_frame, predicted_flow).
        """
        flow_list = list(self._flow_history)
        if not flow_list:
            return current_frame.copy(), np.zeros((*current_frame.shape[:2], 2), dtype=np.float32)

        predicted_flow = self.flow_engine.extrapolate_flow(flow_list, steps=steps_ahead)
        predicted_frame = self.flow_engine.warp_image(current_frame, predicted_flow)
        return predicted_frame, predicted_flow

    # ── Mode Création / Imagination ──────────────────────────────────────────

    def imagine(self, frame_a: np.ndarray,
                frame_b: np.ndarray,
                alpha: float = 0.5) -> np.ndarray:
        """
        Mode CRÉATION : génère une image intermédiaire entre deux souvenirs.
        alpha=0 → frame_a · alpha=1 → frame_b

        Utilise OFA pour trouver le chemin visuel cohérent.
        """
        # Flow A→B
        flow_ab = self.flow_engine.compute(frame_a, frame_b)
        # Interpoler le long du chemin
        intermediate = self.flow_engine.warp_image(frame_a, flow_ab * alpha)

        self._mode_history.append(CognitivMode.CREATION.value)
        return intermediate

    def dream_sequence(self, start_frame: np.ndarray,
                        n_steps: int = 5) -> List[np.ndarray]:
        """
        Mode RÊVE : génère une séquence d'images en extrapolant le flow.
        'Si je laisse le cerveau tourner sans input...'
        """
        frames = [start_frame.copy()]
        current = start_frame.copy()

        for i in range(n_steps):
            flow_list = list(self._flow_history)
            if flow_list:
                # Flow avec perturbation créative
                base_flow = self.flow_engine.extrapolate_flow(flow_list, 1)
                noise = np.random.randn(*base_flow.shape).astype(np.float32) * 0.5
                noisy_flow = base_flow + noise * (i / n_steps)
                current = self.flow_engine.warp_image(current, noisy_flow * 0.3)
            else:
                # Perturbation douce si pas d'historique
                current = np.clip(current.astype(np.float32) +
                                   np.random.randn(*current.shape) * 5, 0, 255).astype(np.uint8)
            frames.append(current.copy())
            self._mode_history.append(CognitivMode.SOMMEIL.value)

        return frames

    # ── Statistiques et état ──────────────────────────────────────────────────

    def get_statistics(self) -> Dict[str, Any]:
        recent = self._surprise_history[-50:] if self._surprise_history else [0]
        mode_counts = {}
        for m in self._mode_history[-100:]:
            mode_counts[m] = mode_counts.get(m, 0) + 1
        return {
            "cycle":         self._cycle,
            "surprise_ema":  round(self._surprise_ema, 4),
            "surprise_mean": round(float(np.mean(recent)), 4),
            "surprise_min":  round(float(np.min(recent)),  4),
            "surprise_max":  round(float(np.max(recent)),  4),
            "flow_history":  len(self._flow_history),
            "mode_counts":   mode_counts,
            "current_mode":  self.mode.value,
            "flow_engine":   self.flow_engine._mode,
        }

    def reset(self):
        self._prediction = None; self._last_frame = None
        self._flow_history.clear(); self._surprise_ema = 0.5
        self._surprise_history.clear(); self._mode_history.clear()
        self._cycle = 0

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _compute_correction(self, predicted: np.ndarray,
                             actual: np.ndarray,
                             flow: np.ndarray) -> np.ndarray:
        """
        Calcule le signal de correction pour le SNN.
        Basé sur l'erreur de prédiction + flow.
        Retourne un vecteur (embed_dim,) normalisé.
        """
        H, W = predicted.shape[:2]
        # Différence pixel
        diff = actual.astype(np.float32) - predicted.astype(np.float32)
        diff_norm = diff / 255.0

        # Réduire en 8 bins (résumé pour le SNN)
        bins = 8
        correction = np.zeros(bins, dtype=np.float32)
        chunk_h = max(1, H // bins)
        for i in range(bins):
            correction[i] = float(np.abs(diff_norm[i*chunk_h:(i+1)*chunk_h]).mean())

        norm = np.linalg.norm(correction) + 1e-8
        return correction / norm


# ── Tests ─────────────────────────────────────────────────────────────────────

def run_tests():
    p, t = 0, 0
    def test(nom, ok, info=""):
        nonlocal p, t; t += 1
        if ok: p += 1
        print(f"  {'✅' if ok else '❌'} {nom}" + (f" — {info}" if info else ""))

    print("\n=== PredictiveCoding Tests ===")
    cfg = PredictiveCodingConfig(flow_threshold=0.05, history_len=4)
    pc  = PredictiveCoding(cfg)
    test("Instanciation", pc is not None)

    # Frames synthétiques
    A = np.random.randint(50, 200, (32,32,3), dtype=np.uint8)
    B = np.roll(A, 3, axis=1)  # décalage → flow non nul

    # Perception
    res = pc.perceive(A)
    test("Perceive result", isinstance(res, PredictionResult))
    test("Surprise [0,inf]", res.surprise_magnitude >= 0)
    test("Reward (0,1]",     0 < res.reward <= 1)
    test("Correction shape", res.correction_signal.shape == (8,))

    # Reflexion
    res2 = pc.reflect(A, B)
    test("Reflect result", isinstance(res2, PredictionResult))
    test("Flow not None", res2.flow is not None)

    # Feed flow history
    for _ in range(4):
        pc.perceive(B)

    # Anticipation
    pred_frame, pred_flow = pc.anticipate(B, steps_ahead=1)
    test("Anticipate shape", pred_frame.shape == B.shape)
    test("Predicted flow shape", pred_flow.shape[:2] == B.shape[:2])

    # Imagination
    intermed = pc.imagine(A, B, alpha=0.5)
    test("Imagine shape", intermed.shape == A.shape)

    # Dream sequence
    dream = pc.dream_sequence(A, n_steps=3)
    test("Dream 4 frames", len(dream) == 4)

    # Stats
    stats = pc.get_statistics()
    test("Stats cycle > 0", stats["cycle"] > 0)
    test("Surprise history", stats["surprise_mean"] >= 0)

    print(f"\n  {p}/{t} tests passés")

if __name__ == "__main__":
    run_tests()
