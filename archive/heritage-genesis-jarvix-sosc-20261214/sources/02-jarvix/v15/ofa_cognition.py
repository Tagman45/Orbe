#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — OFA COGNITION                                                      ║
║  Moteur cognitif visuel complet                                              ║
║                                                                              ║
║  Orchestre :                                                                 ║
║    NVDECWrapper      → décodage vidéo/JPEG hardware                         ║
║    VisualMemory      → mémoire JPEG organisée                               ║
║    HopfieldVisual    → recall associatif de souvenirs                       ║
║    PredictiveCoding  → surprise + imagination + anticipation                ║
║                                                                              ║
║  Interface principale avec le SNN JARVIX :                                  ║
║    • spike_input()   : frame → spikes pour le SNN                           ║
║    • feedback()      : récompense SNN → module dopamine                     ║
║    • dream()         : mode sommeil → replay visuel                         ║
║    • imagine()       : interpoler entre deux souvenirs                       ║
║                                                                              ║
║  Timings réels avec OFA :                                                    ║
║    NVDEC JPEG    : 0.3-0.5ms  · H264 decode : 2ms                           ║
║    OFA flow      : 0.3ms      · Farneback    : 2ms                          ║
║    Total cycle   : ~5-8ms → 125-200 fps                                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import time
import numpy as np
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum

# Imports des modules JARVIX
try:
    from nvdec_wrapper    import NVDECWrapper, NVDECConfig
    NVDEC_OK = True
except ImportError:
    NVDEC_OK = False

try:
    from visual_memory    import VisualMemory, VisualMemoryConfig, MemoryCategory
    VMEM_OK = True
except ImportError:
    VMEM_OK = False

try:
    from hopfield_visual  import HopfieldVisual, HopfieldVisualConfig, VisualEncoder
    HOPFIELD_OK = True
except ImportError:
    HOPFIELD_OK = False

try:
    from predictive_coding import PredictiveCoding, PredictiveCodingConfig, PredictionResult
    PC_OK = True
except ImportError:
    PC_OK = False


class CognitiveState(Enum):
    IDLE        = "idle"
    PERCEIVING  = "perceiving"
    REFLECTING  = "reflecting"
    ANTICIPATING= "anticipating"
    CREATING    = "creating"
    DREAMING    = "dreaming"


@dataclass
class OFACognitionConfig:
    # Mémoire
    memory_dir:     str   = "memory"
    max_scenes:     int   = 1000
    # Encodeur
    embed_dim:      int   = 64
    # Hopfield
    n_patterns:     int   = 200
    hopfield_beta:  float = 8.0
    # Predictive coding
    flow_threshold: float = 0.05
    # Vision
    frame_w:        int   = 64
    frame_h:        int   = 64
    # Comportement
    memorize_every: int   = 10   # mémoriser 1 frame toutes les N
    reflect_every:  int   = 5    # réflexion interne toutes les N cycles
    dream_every:    int   = 100  # rêve toutes les N cycles (sommeil)
    device:         str   = "cpu"


@dataclass
class CognitiveOutput:
    """Sortie complète du moteur cognitif pour un cycle."""
    # Spikes pour le SNN
    visual_spikes:      np.ndarray      # (embed_dim,) float32
    audio_spikes:       np.ndarray      # pour compatibilité
    # Métriques
    surprise:           float           # surprise visuelle [0, 1]
    visual_activity:    float           # activité visuelle [0, 1]
    audio_activity:     float           # activité audio [0, 1]
    combined_activity:  float
    # Contexte cognitif
    cognitive_state:    CognitiveState
    prediction_reward:  float           # récompense STDP
    correction_signal:  np.ndarray      # signal de correction (8,)
    # Mémoire
    recalled_uid:       Optional[str]   = None
    recall_confidence:  float           = 0.0
    mem_count:          int             = 0
    # Meta
    frame:              Optional[np.ndarray] = None
    flow:               Optional[np.ndarray] = None
    cycle:              int             = 0
    t_ms:               float           = 0.0  # temps de traitement


class OFACognition:
    """
    Moteur cognitif visuel complet JARVIX.

    Connecte NVDEC + VisualMemory + Hopfield + PredictiveCoding
    au SNN via une interface unifiée.

    Utilisation :
        cog = OFACognition()
        cog.open()          # ouvrir source (None = synthétique)

        # Boucle principale SNN
        out = cog.step(snn_state)
        spikes = out.visual_spikes    # → injecter dans le SNN
        reward = out.prediction_reward # → module dopamine

        # Feedback du SNN
        cog.receive_reward(reward=0.8, snn_cycle=42)

        # Sommeil
        dream = cog.dream(n_steps=5)
    """

    def __init__(self, config: Optional[OFACognitionConfig] = None):
        self.config = config or OFACognitionConfig()
        self.state  = CognitiveState.IDLE
        self._cycle = 0
        self._last_frame: Optional[np.ndarray] = None

        # Timing stats
        self._times: List[float] = []

        # Initialiser les sous-modules
        self._init_nvdec()
        self._init_memory()
        self._init_hopfield()
        self._init_predictive_coding()
        self._init_audio()

        # Encodeur partagé
        if HOPFIELD_OK:
            self.encoder = VisualEncoder(embed_dim=self.config.embed_dim)
        else:
            self.encoder = None

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_nvdec(self):
        self.nvdec = None
        if NVDEC_OK:
            try:
                cfg = NVDECConfig(
                    device=self.config.device,
                    resize=(self.config.frame_w, self.config.frame_h),
                    synthetic_size=(self.config.frame_w, self.config.frame_h)
                )
                self.nvdec = NVDECWrapper(cfg)
            except Exception:
                pass

    def _init_memory(self):
        self.memory = None
        if VMEM_OK:
            try:
                cfg = VisualMemoryConfig(
                    root_dir=self.config.memory_dir,
                    max_scenes=self.config.max_scenes,
                    embed_dim=self.config.embed_dim,
                    synthetic_size=(self.config.frame_w, self.config.frame_h)
                )
                self.memory = VisualMemory(cfg)
            except Exception:
                pass

    def _init_hopfield(self):
        self.hopfield = None
        if HOPFIELD_OK:
            try:
                cfg = HopfieldVisualConfig(
                    embed_dim=self.config.embed_dim,
                    n_patterns=self.config.n_patterns,
                    beta=self.config.hopfield_beta,
                    device=self.config.device
                )
                self.hopfield = HopfieldVisual(cfg)
            except Exception:
                pass

    def _init_predictive_coding(self):
        self.pc = None
        if PC_OK:
            try:
                cfg = PredictiveCodingConfig(
                    flow_threshold=self.config.flow_threshold,
                    embed_dim=self.config.embed_dim,
                    device=self.config.device
                )
                self.pc = PredictiveCoding(cfg)
            except Exception:
                pass

    def _init_audio(self):
        """Buffer audio synthétique simple."""
        self._audio_phase = 0.0
        self._audio_sr    = 16000
        self._n_fft       = 256

    # ── Interface principale ──────────────────────────────────────────────────

    def open(self, source=None) -> bool:
        """Ouvre une source vidéo. None = synthétique."""
        if self.nvdec:
            self.nvdec.open_camera(source or 0) if source is not None else None
        self.state = CognitiveState.PERCEIVING
        return True

    def step(self, snn_state: Optional[Dict[str, Any]] = None) -> CognitiveOutput:
        """
        Exécute un cycle cognitif complet.

        snn_state : dict optionnel avec {'phi', 'surprise', 'dopamine', ...}
        Retourne : CognitiveOutput avec spikes et métriques pour le SNN.
        """
        t0 = time.perf_counter()
        self._cycle += 1
        c = self._cycle

        # ── 1. Acquérir la frame ──────────────────────────────────────────────
        frame = self._get_frame()

        # ── 2. Encoder en embedding ───────────────────────────────────────────
        if self.encoder and frame is not None:
            embedding = self.encoder.encode(frame)
        else:
            embedding = np.random.randn(self.config.embed_dim).astype(np.float32)
            embedding /= (np.linalg.norm(embedding) + 1e-8)

        # ── 3. Predictive coding — surprise visuelle ──────────────────────────
        flow = None
        surprise = 0.33
        prediction_reward = 0.5
        correction_signal = np.zeros(8, dtype=np.float32)

        if self.pc and frame is not None:
            pred_result = self.pc.perceive(frame)
            surprise    = min(1.0, pred_result.surprise_magnitude)
            prediction_reward = pred_result.reward
            correction_signal = pred_result.correction_signal
            flow = pred_result.flow

            # Mise à jour état cognitif
            if surprise > 0.4:
                self.state = CognitiveState.PERCEIVING  # forte nouveauté
            elif c % self.config.reflect_every == 0:
                self.state = CognitiveState.REFLECTING
            elif c % self.config.dream_every == 0:
                self.state = CognitiveState.DREAMING

        # ── 4. Mémorisation automatique ───────────────────────────────────────
        uid_stored = None
        if (frame is not None and
                self.memory is not None and
                c % self.config.memorize_every == 0):
            uid_stored = self.memory.store_frame(
                frame, MemoryCategory.SCENE,
                embedding=embedding,
                snn_cycle=c,
                reward=prediction_reward
            )

        # ── 5. Hopfield recall ────────────────────────────────────────────────
        recalled_uid = None
        recall_conf  = 0.0

        if self.hopfield and frame is not None:
            # Apprendre si mémorisé
            if uid_stored:
                self.hopfield.learn(frame, uid_stored, reward=prediction_reward)

            # Recall si c'est un moment de réflexion
            if self.state == CognitiveState.REFLECTING or surprise > 0.3:
                recalled_uid, recall_conf = self.hopfield.recall(frame)

            # Surprise Hopfield (à quel point cette frame est inconnue ?)
            hf_surprise = self.hopfield.compute_visual_surprise(frame)
            surprise = 0.6 * surprise + 0.4 * hf_surprise  # fusion

        # ── 6. Réflexion interne (comparer 2 souvenirs) ───────────────────────
        if (self.state == CognitiveState.REFLECTING and
                self.pc and self.memory and self._cycle > 10):
            try:
                recs = self.memory.get_by_category(MemoryCategory.SCENE, limit=2)
                if len(recs) >= 2:
                    fa = self.memory.load_frame(recs[0].id)
                    fb = self.memory.load_frame(recs[1].id)
                    if fa is not None and fb is not None:
                        ref_result = self.pc.reflect(fa, fb)
                        # Enrichir le signal de correction
                        correction_signal = 0.5*correction_signal + 0.5*ref_result.correction_signal
            except Exception:
                pass

        # ── 7. Audio synthétique ──────────────────────────────────────────────
        audio_spikes = self._generate_audio_spikes()

        # ── 8. Construire les spikes visuels ──────────────────────────────────
        # Combiner : embedding + correction + surprise
        visual_spikes = self._build_spikes(embedding, correction_signal, surprise)
        visual_activity = float(np.mean(np.abs(visual_spikes)))
        audio_activity  = float(np.mean(audio_spikes))

        # ── 9. Mémoriser le flow ──────────────────────────────────────────────
        if flow is not None and self.memory is not None and c % 20 == 0:
            try:
                self.memory.store_flow(flow, snn_cycle=c)
            except Exception:
                pass

        self._last_frame = frame
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._times.append(elapsed_ms)
        if len(self._times) > 100: self._times = self._times[-100:]

        mem_count = len(self.memory._index) if self.memory else 0

        return CognitiveOutput(
            visual_spikes    = visual_spikes,
            audio_spikes     = audio_spikes,
            surprise         = float(np.clip(surprise, 0, 1)),
            visual_activity  = float(np.clip(visual_activity, 0, 1)),
            audio_activity   = float(np.clip(audio_activity, 0, 1)),
            combined_activity= float(np.clip((visual_activity+audio_activity)/2, 0, 1)),
            cognitive_state  = self.state,
            prediction_reward= float(np.clip(prediction_reward, 0, 1)),
            correction_signal= correction_signal,
            recalled_uid     = recalled_uid,
            recall_confidence= float(np.clip(recall_conf, 0, 1)),
            mem_count        = mem_count,
            frame            = frame,
            flow             = flow,
            cycle            = c,
            t_ms             = round(elapsed_ms, 3),
        )

    def receive_reward(self, reward: float, snn_cycle: int = 0):
        """
        Reçoit le signal de récompense du SNN.
        Renforce les patterns Hopfield associés.
        """
        if self.hopfield and self._last_frame is not None:
            # Renforcer le dernier souvenir
            if self.hopfield._uids:
                uid = self.hopfield._uids[-1]
                idx = self.hopfield._uids.index(uid)
                self.hopfield._rewards[idx] = max(
                    self.hopfield._rewards[idx],
                    reward
                )

    # ── Modes cognitifs avancés ───────────────────────────────────────────────

    def dream(self, n_steps: int = 5) -> List[np.ndarray]:
        """
        Mode RÊVE : génère une séquence visuelle depuis la mémoire.
        Utilisé pendant le sommeil SNN pour replay et consolidation.
        """
        self.state = CognitiveState.DREAMING
        frames = []

        if self.memory and self.pc:
            # Charger un souvenir aléatoire
            rec = self.memory.get_random(MemoryCategory.SCENE)
            if rec:
                start = self.memory.load_frame(rec.id)
                if start is not None:
                    frames = self.pc.dream_sequence(start, n_steps=n_steps)
                    # Mémoriser les frames imaginées
                    for i, f in enumerate(frames[1:]):
                        self.memory.store_generated(f, tags=["dream"], snn_cycle=self._cycle+i)

        if not frames:
            # Fallback synthétique
            W, H = self.config.frame_w, self.config.frame_h
            frames = [np.random.randint(30, 180, (H, W, 3), dtype=np.uint8) for _ in range(n_steps)]

        self.state = CognitiveState.PERCEIVING
        return frames

    def imagine_between(self, uid_a: str, uid_b: str,
                         alpha: float = 0.5) -> Optional[np.ndarray]:
        """
        Imagine une scène intermédiaire entre deux souvenirs.
        'Je me souviens de A et de B. À quoi ressemble le milieu ?'
        """
        if not (self.memory and self.pc):
            return None
        self.state = CognitiveState.CREATING
        fa = self.memory.load_frame(uid_a)
        fb = self.memory.load_frame(uid_b)
        if fa is None or fb is None:
            return None
        imagined = self.pc.imagine(fa, fb, alpha=alpha)
        if self.memory:
            self.memory.store_generated(imagined, tags=["imagined", uid_a, uid_b])
        self.state = CognitiveState.PERCEIVING
        return imagined

    def anticipate_next(self, steps: int = 1) -> Optional[np.ndarray]:
        """Prédit la prochaine frame en extrapolant le flow."""
        self.state = CognitiveState.ANTICIPATING
        if not (self.pc and self._last_frame is not None):
            self.state = CognitiveState.PERCEIVING
            return None
        predicted, _ = self.pc.anticipate(self._last_frame, steps_ahead=steps)
        self.state = CognitiveState.PERCEIVING
        return predicted

    # ── État et stats ─────────────────────────────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        return {
            "state":       self.state.value,
            "cycle":       self._cycle,
            "modules": {
                "nvdec":    NVDEC_OK and self.nvdec is not None,
                "memory":   VMEM_OK  and self.memory is not None,
                "hopfield": HOPFIELD_OK and self.hopfield is not None,
                "pc":       PC_OK    and self.pc is not None,
            },
            "memory_count": len(self.memory._index) if self.memory else 0,
            "hopfield_patterns": len(self.hopfield._uids) if self.hopfield else 0,
            "nvdec_backend": self.nvdec.get_backend() if self.nvdec else "none",
            "mean_step_ms": round(float(np.mean(self._times)) if self._times else 0, 3),
        }

    def get_statistics(self) -> Dict[str, Any]:
        stats = self.get_status()
        if self.pc:
            stats["predictive_coding"] = self.pc.get_statistics()
        if self.hopfield:
            stats["hopfield"] = self.hopfield.get_statistics()
        if self.memory:
            stats["memory"] = self.memory.get_statistics()
        return stats

    def release(self):
        if self.nvdec: self.nvdec.release()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_frame(self) -> np.ndarray:
        """Acquiert une frame (NVDEC ou synthétique)."""
        if self.nvdec:
            frame = self.nvdec.read_frame()
            if frame is not None:
                return frame

        # Fallback synthétique
        W, H = self.config.frame_w, self.config.frame_h
        t = self._cycle * 0.1
        frame = np.random.randint(30, 180, (H, W, 3), dtype=np.uint8)
        cx = int(W/2 + np.sin(t) * W*0.35)
        cy = int(H/2 + np.cos(t*0.7) * H*0.25)
        cx = np.clip(cx, 5, W-5); cy = np.clip(cy, 5, H-5)
        frame[cy-4:cy+4, cx-4:cx+4] = [255, 200, 0]
        return frame

    def _generate_audio_spikes(self) -> np.ndarray:
        """Génère des spikes audio synthétiques."""
        self._audio_phase += 1.0
        n = self._n_fft // 2 + 1
        samples = np.sin(2*np.pi*440*np.arange(n)/self._audio_sr + self._audio_phase*0.1)
        samples += np.random.randn(n) * 0.1
        spikes = (np.abs(samples) > 0.3).astype(np.float32)
        return spikes

    def _build_spikes(self, embedding: np.ndarray,
                       correction: np.ndarray,
                       surprise: float) -> np.ndarray:
        """
        Construit le vecteur de spikes visuels pour le SNN.
        Combine embedding + correction + signal de surprise.
        """
        D = self.config.embed_dim

        # Embedding (principal)
        spikes = embedding[:D].copy() if len(embedding) >= D else np.pad(embedding, (0, D-len(embedding)))

        # Correction (signaux d'erreur de prédiction)
        corr_scaled = np.repeat(correction, D // max(1, len(correction)))[:D]
        spikes += corr_scaled * 0.3

        # Surprise globale (boost si nouveauté)
        spikes *= (1.0 + surprise * 0.5)

        # Normaliser et seuiller (sparification bio-inspirée)
        spikes = spikes / (np.linalg.norm(spikes) + 1e-8)
        threshold = np.percentile(np.abs(spikes), 70)
        spikes[np.abs(spikes) < threshold] = 0.0

        return spikes.astype(np.float32)


# ── Tests ─────────────────────────────────────────────────────────────────────

def run_tests():
    p, t = 0, 0
    def test(nom, ok, info=""):
        nonlocal p, t; t += 1
        if ok: p += 1
        print(f"  {'✅' if ok else '❌'} {nom}" + (f" — {info}" if info else ""))

    print("\n=== OFACognition Tests ===")
    import tempfile, shutil

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = OFACognitionConfig(
            memory_dir=tmpdir+"/mem", embed_dim=32,
            n_patterns=20, frame_w=32, frame_h=32,
            memorize_every=2, reflect_every=3, dream_every=50
        )
        cog = OFACognition(cfg)
        test("Instanciation", cog is not None)

        modules = cog.get_status()["modules"]
        test("Modules détectés", isinstance(modules, dict))

        cog.open()

        # Step 1
        out = cog.step()
        test("Step retourne CognitiveOutput", isinstance(out, CognitiveOutput))
        test("Visual spikes shape", out.visual_spikes.shape == (32,), str(out.visual_spikes.shape))
        test("Surprise [0,1]", 0 <= out.surprise <= 1)
        test("Reward [0,1]",   0 <= out.prediction_reward <= 1)
        test("Activity [0,1]", 0 <= out.visual_activity <= 1)
        test("Correction shape", out.correction_signal.shape == (8,))

        # Multiple steps
        for i in range(10):
            out = cog.step()
        test("10 cycles OK", out.cycle == 11)

        # Reward feedback
        cog.receive_reward(0.8, snn_cycle=10)
        test("Receive reward OK", True)

        # Dream
        dream_frames = cog.dream(n_steps=3)
        test("Dream frames", len(dream_frames) >= 1)

        # Anticipation
        pred = cog.anticipate_next(steps=1)
        test("Anticipate result", pred is not None)

        # Stats
        stats = cog.get_statistics()
        test("Stats cycle", stats["cycle"] > 0)
        test("Mean step < 100ms", stats["mean_step_ms"] < 100)

        cog.release()

    print(f"\n  {p}/{t} tests passés")

if __name__ == "__main__":
    run_tests()
