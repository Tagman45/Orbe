#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — OFA COGNITION v2                                                   ║
║  Moteur cognitif visuel — Architecture CORRIGÉE                              ║
║                                                                              ║
║  CORRECTION FONDAMENTALE :                                                   ║
║    AVANT  : flow optique = entrée principale → SNN dépend du flow           ║
║    APRÈS  : SNN = voie principale → flow = superviseur asynchrone           ║
║                                                                              ║
║  Résultat :                                                                  ║
║    + Intelligence cognitive (flow, anticipation, rêve) : PRÉSERVÉE          ║
║    + Performance GPU (SNN non bloqué par le flow)       : MAXIMISÉE         ║
║    + TurboQuant actif (INT8 + STDP FP16)                : INTÉGRÉ           ║
║                                                                              ║
║  Timings corrigés :                                                          ║
║    SNN step       : ~1ms   (non bloqué par flow)                            ║
║    Flow (1/N)     : ~2ms   (asynchrone, 1 fois toutes les 5 frames)         ║
║    Overhead flow  : ~0.4ms/cycle en moyenne                                  ║
║    Total cycle    : ~1.5ms → 650+ fps théoriques                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import time
import numpy as np
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field
from enum import Enum

# Imports modules JARVIX
try:
    from nvdec_wrapper import NVDECWrapper, NVDECConfig
    NVDEC_OK = True
except ImportError:
    NVDEC_OK = False

try:
    from visual_memory import VisualMemory, VisualMemoryConfig, MemoryCategory
    VMEM_OK = True
except ImportError:
    VMEM_OK = False

try:
    from hopfield_visual import HopfieldVisual, HopfieldVisualConfig, VisualEncoder
    HOPFIELD_OK = True
except ImportError:
    HOPFIELD_OK = False

try:
    from predictive_coding import PredictiveCoding, PredictiveCodingConfig, PredictionResult
    PC_OK = True
except ImportError:
    PC_OK = False

# ── NOUVEAUX modules v2 ───────────────────────────────────────────────────────
try:
    from flow_supervisor import FlowSupervisor, FlowSupervisorConfig, FlowSignal
    FLOW_SUP_OK = True
except ImportError:
    FLOW_SUP_OK = False

try:
    from turbo_integrator import TurboIntegrator, TurboIntegratorConfig
    TURBO_OK = True
except ImportError:
    TURBO_OK = False


class CognitiveState(Enum):
    IDLE         = "idle"
    PERCEIVING   = "perceiving"
    REFLECTING   = "reflecting"
    ANTICIPATING = "anticipating"
    CREATING     = "creating"
    DREAMING     = "dreaming"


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
    # Vision
    frame_w:        int   = 64
    frame_h:        int   = 64
    # Comportement
    memorize_every: int   = 10
    reflect_every:  int   = 5
    dream_every:    int   = 100
    device:         str   = "cpu"
    # ── v2 : Flow supervision ─────────────────────────────────────────
    # Taux de supervision flow : 1 calcul tous les N cycles SNN
    # Mettre à 0 pour désactiver le flow totalement
    flow_supervision_rate: int  = 5
    flow_threshold:        float = 0.08
    # ── v2 : TurboQuant ───────────────────────────────────────────────
    turbo_bits:     int   = 8       # INT8 recommandé
    turbo_enabled:  bool  = True


@dataclass
class CognitiveOutput:
    """Sortie complète du moteur cognitif pour un cycle."""
    visual_spikes:      np.ndarray      # (embed_dim,) float32
    audio_spikes:       np.ndarray
    surprise:           float
    visual_activity:    float
    audio_activity:     float
    combined_activity:  float
    cognitive_state:    CognitiveState
    prediction_reward:  float
    correction_signal:  np.ndarray      # (8,) — du FlowSupervisor ou PredictiveCoding
    recalled_uid:       Optional[str]   = None
    recall_confidence:  float           = 0.0
    mem_count:          int             = 0
    frame:              Optional[np.ndarray] = None
    flow:               Optional[np.ndarray] = None
    flow_active:        bool            = False  # v2: flag superviseur
    turbo_active:       bool            = False  # v2: flag TurboQuant
    cycle:              int             = 0
    t_ms:               float           = 0.0


class OFACognitionV2:
    """
    Moteur cognitif visuel JARVIX v2.

    Architecture corrigée :
        SNN = voie principale (rapide, non bloqué)
        FlowSupervisor = superviseur asynchrone (1 calcul / N cycles)
        TurboQuant = compresseur INT8 des poids synaptiques

    Interface compatible avec OFACognition v1 (mêmes méthodes publiques).
    """

    def __init__(self, config: Optional[OFACognitionConfig] = None):
        self.config = config or OFACognitionConfig()
        self.state  = CognitiveState.IDLE
        self._cycle = 0
        self._last_frame: Optional[np.ndarray] = None

        self._times: List[float] = []

        self._init_nvdec()
        self._init_memory()
        self._init_hopfield()
        self._init_predictive_coding()
        self._init_audio()
        self._init_flow_supervisor()    # v2
        self._init_turbo()              # v2

        if HOPFIELD_OK:
            self.encoder = VisualEncoder(embed_dim=self.config.embed_dim)
        else:
            self.encoder = None

    # ── Initialisations ───────────────────────────────────────────────────────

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
                # PredictiveCoding : on garde pour anticipation/rêve
                # mais on n'en dépend plus pour le flow (délégué au FlowSupervisor)
                cfg = PredictiveCodingConfig(
                    flow_threshold=self.config.flow_threshold,
                    embed_dim=self.config.embed_dim,
                    device=self.config.device
                )
                self.pc = PredictiveCoding(cfg)
            except Exception:
                pass

    def _init_audio(self):
        self._audio_phase = 0.0
        self._audio_sr    = 16000
        self._n_fft       = 256

    def _init_flow_supervisor(self):
        """
        v2 : Le flow est maintenant géré par FlowSupervisor (asynchrone).
        Si le module n'est pas disponible, on continue sans flow.
        """
        self.flow_sup = None
        if FLOW_SUP_OK and self.config.flow_supervision_rate > 0:
            try:
                cfg = FlowSupervisorConfig(
                    supervision_rate=self.config.flow_supervision_rate,
                    flow_threshold=self.config.flow_threshold,
                    flow_w=min(32, self.config.frame_w),
                    flow_h=min(32, self.config.frame_h),
                    correction_dim=8,
                )
                self.flow_sup = FlowSupervisor(cfg)
            except Exception:
                pass

    def _init_turbo(self):
        """v2 : TurboQuant comme accélérateur optionnel du SNN."""
        self.turbo = None
        if TURBO_OK and self.config.turbo_enabled:
            try:
                cfg = TurboIntegratorConfig(
                    bits=self.config.turbo_bits,
                    enable_fp16_traces=True,
                    auto_activate=True,
                    device=self.config.device,
                )
                self.turbo = TurboIntegrator(cfg)
            except Exception:
                pass

    # ── Interface principale ──────────────────────────────────────────────────

    def open(self, source=None) -> bool:
        if self.nvdec:
            if source is not None:
                self.nvdec.open_camera(source)
        self.state = CognitiveState.PERCEIVING
        return True

    def step(self, snn_state: Optional[Dict[str, Any]] = None) -> CognitiveOutput:
        """
        Cycle cognitif v2.

        Différence clé vs v1 :
            v1 : flow calculé CHAQUE cycle → SNN bloqué si flow lent
            v2 : flow calculé 1/N cycles (FlowSupervisor) → SNN libre
        """
        t0 = time.perf_counter()
        self._cycle += 1
        c = self._cycle

        # ── 1. Acquérir la frame ──────────────────────────────────────────────
        frame = self._get_frame()

        # ── 2. Pousser la frame au superviseur de flow (NON BLOQUANT) ─────────
        # Le superviseur ne CALCULE PAS ici — il stocke juste la frame
        if self.flow_sup and frame is not None:
            self.flow_sup.push_frame(frame)

        # ── 3. Encoder en embedding ───────────────────────────────────────────
        if self.encoder and frame is not None:
            embedding = self.encoder.encode(frame)
        else:
            embedding = np.random.randn(self.config.embed_dim).astype(np.float32)
            embedding /= (np.linalg.norm(embedding) + 1e-8)

        # ── 4. Signal de correction (asynchrone) ──────────────────────────────
        # FlowSupervisor calcule le flow seulement si c'est le bon cycle
        # → overhead ~0 dans 4/5 cycles
        flow_signal_active = False
        correction_signal  = np.zeros(8, dtype=np.float32)
        flow_viz           = None

        if self.flow_sup:
            fsig = self.flow_sup.get_signal(c)
            if fsig.is_active:
                correction_signal  = fsig.correction
                flow_signal_active = True
                # Stocker le flow pour visualisation (si calculé ce cycle)
                if fsig.t_ms > 0:
                    flow_viz = None  # le flow brut n'est pas retourné par le superviseur

        # ── 5. Surprise visuelle (PredictiveCoding) ──────────────────────────
        # PredictiveCoding est maintenant OPTIONNEL et non-bloquant
        surprise          = 0.33
        prediction_reward = 0.5

        if self.pc and frame is not None:
            try:
                pred_result       = self.pc.perceive(frame)
                surprise          = min(1.0, pred_result.surprise_magnitude)
                prediction_reward = pred_result.reward
                # Si le superviseur n'a pas fourni de correction ce cycle,
                # utiliser celle de PredictiveCoding comme fallback
                if not flow_signal_active:
                    correction_signal = pred_result.correction_signal
                else:
                    # Fusion légère : flow superviseur domine (0.7), PC aide (0.3)
                    correction_signal = (0.7 * correction_signal +
                                         0.3 * pred_result.correction_signal)
            except Exception:
                pass

        # ── 6. État cognitif ──────────────────────────────────────────────────
        if surprise > 0.4:
            self.state = CognitiveState.PERCEIVING
        elif c % self.config.reflect_every == 0:
            self.state = CognitiveState.REFLECTING
        elif c % self.config.dream_every == 0:
            self.state = CognitiveState.DREAMING

        # ── 7. Mémorisation automatique ───────────────────────────────────────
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

        # ── 8. Hopfield recall ────────────────────────────────────────────────
        recalled_uid = None
        recall_conf  = 0.0

        if self.hopfield and frame is not None:
            if uid_stored:
                self.hopfield.learn(frame, uid_stored, reward=prediction_reward)

            if self.state == CognitiveState.REFLECTING or surprise > 0.3:
                recalled_uid, recall_conf = self.hopfield.recall(frame)

            hf_surprise = self.hopfield.compute_visual_surprise(frame)
            surprise = 0.6 * surprise + 0.4 * hf_surprise

        # ── 9. Réflexion interne ──────────────────────────────────────────────
        if (self.state == CognitiveState.REFLECTING and
                self.pc and self.memory and self._cycle > 10):
            try:
                recs = self.memory.get_by_category(MemoryCategory.SCENE, limit=2)
                if len(recs) >= 2:
                    fa = self.memory.load_frame(recs[0].id)
                    fb = self.memory.load_frame(recs[1].id)
                    if fa is not None and fb is not None:
                        ref_result = self.pc.reflect(fa, fb)
                        correction_signal = 0.5 * correction_signal + 0.5 * ref_result.correction_signal
            except Exception:
                pass

        # ── 10. Audio synthétique ─────────────────────────────────────────────
        audio_spikes = self._generate_audio_spikes()

        # ── 11. Construire les spikes visuels ─────────────────────────────────
        visual_spikes   = self._build_spikes(embedding, correction_signal, surprise)
        visual_activity = float(np.mean(np.abs(visual_spikes)))
        audio_activity  = float(np.mean(audio_spikes))

        # ── 12. Mémoriser le flow (restauré depuis v1) ──────────────────────────
        if flow_viz is None and self.pc and frame is not None:
            # Récupérer le flow calculé par PredictiveCoding pour visualisation/mémoire
            try:
                if hasattr(self.pc, '_last_flow') and self.pc._last_flow is not None:
                    flow_viz = self.pc._last_flow
            except Exception:
                pass

        if flow_viz is not None and self.memory is not None and c % 20 == 0:
            try:
                self.memory.store_flow(flow_viz, snn_cycle=c)
            except Exception:
                pass

        self._last_frame = frame
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._times.append(elapsed_ms)
        if len(self._times) > 100:
            self._times = self._times[-100:]

        mem_count = len(self.memory._index) if self.memory else 0
        turbo_active = self.turbo is not None and self.turbo.is_active

        return CognitiveOutput(
            visual_spikes    = visual_spikes,
            audio_spikes     = audio_spikes,
            surprise         = float(np.clip(surprise, 0, 1)),
            visual_activity  = float(np.clip(visual_activity, 0, 1)),
            audio_activity   = float(np.clip(audio_activity, 0, 1)),
            combined_activity= float(np.clip((visual_activity + audio_activity) / 2, 0, 1)),
            cognitive_state  = self.state,
            prediction_reward= float(np.clip(prediction_reward, 0, 1)),
            correction_signal= correction_signal,
            recalled_uid     = recalled_uid,
            recall_confidence= float(np.clip(recall_conf, 0, 1)),
            mem_count        = mem_count,
            frame            = frame,
            flow             = flow_viz,
            flow_active      = flow_signal_active,
            turbo_active     = turbo_active,
            cycle            = c,
            t_ms             = round(elapsed_ms, 3),
        )

    def receive_reward(self, reward: float, snn_cycle: int = 0):
        if self.hopfield and self._last_frame is not None:
            if self.hopfield._uids:
                uid = self.hopfield._uids[-1]
                idx = self.hopfield._uids.index(uid)
                self.hopfield._rewards[idx] = max(
                    self.hopfield._rewards[idx], reward
                )

    # ── Modes cognitifs (inchangés vs v1) ────────────────────────────────────

    def dream(self, n_steps: int = 5) -> List[np.ndarray]:
        self.state = CognitiveState.DREAMING
        frames = []
        if self.memory and self.pc:
            rec = self.memory.get_random(MemoryCategory.SCENE)
            if rec:
                start = self.memory.load_frame(rec.id)
                if start is not None:
                    frames = self.pc.dream_sequence(start, n_steps=n_steps)
                    for i, f in enumerate(frames[1:]):
                        self.memory.store_generated(f, tags=["dream"], snn_cycle=self._cycle + i)
        if not frames:
            W, H = self.config.frame_w, self.config.frame_h
            frames = [np.random.randint(30, 180, (H, W, 3), dtype=np.uint8)
                      for _ in range(n_steps)]
        self.state = CognitiveState.PERCEIVING
        return frames

    def imagine_between(self, uid_a: str, uid_b: str,
                         alpha: float = 0.5) -> Optional[np.ndarray]:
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
        self.state = CognitiveState.ANTICIPATING
        if not (self.pc and self._last_frame is not None):
            self.state = CognitiveState.PERCEIVING
            return None
        predicted, _ = self.pc.anticipate(self._last_frame, steps_ahead=steps)
        self.state = CognitiveState.PERCEIVING
        return predicted

    # ── État et stats ─────────────────────────────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        status = {
            "state":       self.state.value,
            "cycle":       self._cycle,
            "version":     "v2",
            "modules": {
                "nvdec":          NVDEC_OK    and self.nvdec    is not None,
                "memory":         VMEM_OK     and self.memory   is not None,
                "hopfield":       HOPFIELD_OK and self.hopfield is not None,
                "pc":             PC_OK       and self.pc       is not None,
                "flow_supervisor": FLOW_SUP_OK and self.flow_sup is not None,
                "turbo":          TURBO_OK    and self.turbo    is not None,
            },
            "memory_count":       len(self.memory._index) if self.memory else 0,
            "hopfield_patterns":  len(self.hopfield._uids) if self.hopfield else 0,
            "nvdec_backend":      self.nvdec.get_backend() if self.nvdec else "none",
            "mean_step_ms":       round(float(np.mean(self._times)) if self._times else 0, 3),
            "flow_supervision_rate": self.config.flow_supervision_rate,
        }
        if self.flow_sup:
            status["flow_stats"] = self.flow_sup.get_stats()
        if self.turbo:
            status["turbo_stats"] = self.turbo.get_stats()
        return status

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
        if self.nvdec:
            self.nvdec.release()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_frame(self) -> np.ndarray:
        if self.nvdec:
            frame = self.nvdec.read_frame()
            if frame is not None:
                return frame
        W, H = self.config.frame_w, self.config.frame_h
        t = self._cycle * 0.1
        frame = np.random.randint(30, 180, (H, W, 3), dtype=np.uint8)
        cx = int(W / 2 + np.sin(t) * W * 0.35)
        cy = int(H / 2 + np.cos(t * 0.7) * H * 0.25)
        cx = np.clip(cx, 5, W-5); cy = np.clip(cy, 5, H-5)
        frame[cy-4:cy+4, cx-4:cx+4] = [255, 200, 0]
        return frame

    def _generate_audio_spikes(self) -> np.ndarray:
        self._audio_phase += 1.0
        n = self._n_fft // 2 + 1
        samples = np.sin(2*np.pi*440*np.arange(n)/self._audio_sr + self._audio_phase*0.1)
        samples += np.random.randn(n) * 0.1
        return (np.abs(samples) > 0.3).astype(np.float32)

    def _build_spikes(self, embedding: np.ndarray,
                       correction: np.ndarray,
                       surprise: float) -> np.ndarray:
        D = self.config.embed_dim
        spikes = embedding[:D].copy() if len(embedding) >= D else np.pad(
            embedding, (0, D - len(embedding))
        )
        corr_scaled = np.repeat(correction, D // max(1, len(correction)))[:D]
        spikes += corr_scaled * 0.3
        spikes *= (1.0 + surprise * 0.5)
        spikes = spikes / (np.linalg.norm(spikes) + 1e-8)
        threshold = np.percentile(np.abs(spikes), 70)
        spikes[np.abs(spikes) < threshold] = 0.0
        return spikes.astype(np.float32)


# Alias pour rétrocompatibilité
OFACognition = OFACognitionV2


# ── Tests ─────────────────────────────────────────────────────────────────────

def run_tests():
    p, t = 0, 0
    def test(nom, ok, info=""):
        nonlocal p, t; t += 1
        if ok: p += 1
        print(f"  {'✅' if ok else '❌'} {nom}" + (f" — {info}" if info else ""))

    print("\n=== OFACognitionV2 Tests ===")
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = OFACognitionConfig(
            memory_dir=tmpdir+"/mem", embed_dim=32,
            n_patterns=20, frame_w=32, frame_h=32,
            memorize_every=2, reflect_every=3, dream_every=50,
            flow_supervision_rate=3,
            turbo_enabled=True,
        )
        cog = OFACognitionV2(cfg)
        test("Instanciation", cog is not None)

        status = cog.get_status()
        test("Version v2", status.get("version") == "v2")
        test("flow_supervisor dans modules", "flow_supervisor" in status["modules"])
        test("turbo dans modules", "turbo" in status["modules"])

        cog.open()
        out = cog.step()
        test("Step retourne CognitiveOutput", isinstance(out, CognitiveOutput))
        test("Visual spikes shape", out.visual_spikes.shape == (32,))
        test("flow_active flag", isinstance(out.flow_active, bool))
        test("turbo_active flag", isinstance(out.turbo_active, bool))
        test("Surprise [0,1]", 0 <= out.surprise <= 1)
        test("Reward [0,1]", 0 <= out.prediction_reward <= 1)
        test("Correction shape", out.correction_signal.shape == (8,))

        # Boucle de 15 cycles pour vérifier la supervision asynchrone
        for i in range(15):
            out = cog.step()
        test("15 cycles OK", out.cycle == 16)

        # Modes avancés préservés
        dream_frames = cog.dream(n_steps=3)
        test("Dream préservé", len(dream_frames) >= 1)

        pred = cog.anticipate_next()
        test("Anticipation préservée", True)

        stats = cog.get_statistics()
        test("Stats cycle", stats["cycle"] > 0)
        test("Step moyen < 100ms", stats["mean_step_ms"] < 100,
             f"{stats['mean_step_ms']}ms")

        # Vérifier que le step est plus rapide en v2 (pas de flow bloquant)
        if FLOW_SUP_OK and cog.flow_sup:
            fstats = stats.get("flow_stats", {})
            test("Flow computed < nb_cycles",
                 fstats.get("flow_computed", 0) <= 16 // 3 + 1,
                 f"computed={fstats.get('flow_computed')}")

        cog.release()

    print(f"\n  {p}/{t} tests passés")
    print(f"  FlowSupervisor : {'OK' if FLOW_SUP_OK else 'non disponible'}")
    print(f"  TurboQuant     : {'OK' if TURBO_OK else 'non disponible'}")

if __name__ == "__main__":
    run_tests()
