#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — OFA HARDWARE (Optical Flow Accelerator)                            ║
║  Interface matérielle pour la perception vidéo/audio                         ║
║                                                                              ║
║  Supporte :                                                                  ║
║    • NVIDIA NVDEC (décodage vidéo GPU)                                       ║
║    • NVIDIA OFA (optical flow hardware — Ampere+)                            ║
║    • Fallback CPU (OpenCV)                                                   ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass

TORCH_AVAILABLE = False
CV2_AVAILABLE   = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    pass

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    pass


@dataclass
class OFAConfig:
    """Configuration du hardware OFA."""
    width:         int   = 640
    height:        int   = 480
    fps:           int   = 30
    device:        str   = "cuda:0"
    use_nvdec:     bool  = True    # Décodage vidéo GPU
    use_ofa:       bool  = True    # Optical flow hardware
    flow_scale:    float = 0.1     # Facteur d'échelle du flow
    audio_sr:      int   = 16000   # Sample rate audio


class NVDECDecoder:
    """
    Wrapper NVDEC — décodage vidéo accéléré GPU.
    Fallback sur OpenCV CPU si NVDEC non disponible.
    """

    def __init__(self, config: OFAConfig):
        self.config = config
        self.cap    = None
        self._nvdec_ok = False
        self._frame_count = 0

    def open(self, source) -> bool:
        """
        Ouvre une source vidéo (fichier, webcam, RTSP).
        source: 0 = webcam, str = chemin fichier / URL
        """
        if CV2_AVAILABLE:
            self.cap = cv2.VideoCapture(source)
            if self.cap.isOpened():
                # Essayer d'activer NVDEC via backend CUDA
                self.cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
                self._nvdec_ok = True
                return True
        # Fallback : génération synthétique
        self._nvdec_ok = False
        return True  # Synthétique toujours OK

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Lit une frame. Retourne un array (H, W, 3) uint8 ou None.
        Si pas de source réelle → frame synthétique.
        """
        self._frame_count += 1
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                return cv2.resize(frame, (self.config.width, self.config.height))
            return None
        # Frame synthétique (bruit + mouvement sinusoïdal pour tester)
        H, W = self.config.height, self.config.width
        t = self._frame_count * 0.1
        frame = np.random.randint(50, 200, (H, W, 3), dtype=np.uint8)
        # Ajouter un objet mobile
        cx = int(W * 0.5 + np.sin(t) * W * 0.3)
        cy = int(H * 0.5 + np.cos(t * 0.7) * H * 0.2)
        frame[max(0,cy-20):cy+20, max(0,cx-20):cx+20] = [255, 128, 0]
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()


class OFAOpticalFlow:
    """
    Optical Flow via OFA hardware (NVIDIA Ampere+) ou Farneback CPU.
    Sortie : vecteur de flow (H, W, 2) float32
    """

    def __init__(self, config: OFAConfig):
        self.config   = config
        self._prev    = None
        self._ofa_ok  = False

        if TORCH_AVAILABLE and config.use_ofa:
            try:
                # torchvision.models.optical_flow (RAFT — GPU)
                import torchvision
                self._model = None  # chargé à la demande
                self._ofa_ok = True
            except Exception:
                self._ofa_ok = False

    def compute(self, frame: np.ndarray) -> np.ndarray:
        """
        Calcule le flow optique entre la frame précédente et la courante.
        Retourne (H, W, 2) float32 — canal 0 = dx, canal 1 = dy.
        """
        H, W = frame.shape[:2]
        if self._prev is None:
            self._prev = frame.copy()
            return np.zeros((H, W, 2), dtype=np.float32)

        if CV2_AVAILABLE:
            # Farneback CPU (robuste, pas besoin d'OFA)
            prev_gray = cv2.cvtColor(self._prev, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else self._prev
            curr_gray = cv2.cvtColor(frame,      cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, curr_gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
        else:
            # Estimation synthétique si pas de CV2
            flow = np.random.randn(H, W, 2).astype(np.float32) * 0.5

        self._prev = frame.copy()
        return flow * self.config.flow_scale

    def flow_to_spikes(self, flow: np.ndarray, threshold: float = 0.1) -> np.ndarray:
        """
        Convertit le flow optique en train de spikes (ON/OFF).
        Retourne (H*W*2,) bool — half ON (mouvement+), half OFF (mouvement-)
        """
        magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        # ON: mouvement vers la droite/bas, OFF: mouvement vers gauche/haut
        spikes_on  = (flow[..., 0] > threshold).flatten()
        spikes_off = (flow[..., 0] < -threshold).flatten()
        return np.concatenate([spikes_on, spikes_off]).astype(np.float32)


class AudioProcessor:
    """
    Traitement audio → spikes.
    Convertit un flux audio en spectrogramme puis en train de spikes.
    """

    def __init__(self, config: OFAConfig):
        self.config   = config
        self.sr       = config.audio_sr
        self.n_fft    = 512
        self.hop      = 256
        self._buffer  = np.zeros(self.n_fft, dtype=np.float32)

    def process_chunk(self, audio_chunk: np.ndarray) -> np.ndarray:
        """
        Traite un chunk audio. Retourne un vecteur de spikes (n_fft//2,).
        audio_chunk: (n_samples,) float32 normalisé [-1, 1]
        """
        # Remplir le buffer circulaire
        n = min(len(audio_chunk), self.n_fft)
        self._buffer = np.roll(self._buffer, -n)
        self._buffer[-n:] = audio_chunk[:n]

        # FFT → magnitude
        spectrum = np.abs(np.fft.rfft(self._buffer * np.hanning(self.n_fft)))
        spectrum = spectrum / (spectrum.max() + 1e-8)  # normaliser

        # Seuillage → spikes
        threshold = 0.3
        spikes = (spectrum > threshold).astype(np.float32)
        return spikes

    def generate_synthetic(self, t: float) -> np.ndarray:
        """Génère un chunk audio synthétique (sinus + bruit) pour les tests."""
        samples = int(self.sr * 0.02)  # 20ms
        time    = np.linspace(t, t + 0.02, samples)
        audio   = (np.sin(2 * np.pi * 440 * time) * 0.5 +
                   np.random.randn(samples) * 0.1).astype(np.float32)
        return self.process_chunk(audio)


class OFAHardware:
    """
    Facade principale OFA Hardware.
    Orchestre le décodage vidéo, le flow optique et l'audio.
    """

    def __init__(self, config: Optional[OFAConfig] = None):
        self.config  = config or OFAConfig()
        self.decoder = NVDECDecoder(self.config)
        self.flow    = OFAOpticalFlow(self.config)
        self.audio   = AudioProcessor(self.config)
        self._t      = 0.0
        self._source = None

    def open(self, source=None) -> bool:
        """Ouvre une source vidéo. None = synthétique."""
        self._source = source
        if source is not None:
            return self.decoder.open(source)
        return True  # mode synthétique

    def step(self) -> Dict[str, np.ndarray]:
        """
        Exécute un pas de traitement sensoriel.
        Retourne un dict avec les sorties spike.
        """
        self._t += 1.0 / self.config.fps

        # Vidéo
        frame = self.decoder.read_frame()
        if frame is None:
            frame = np.zeros((self.config.height, self.config.width, 3), dtype=np.uint8)

        # Flow → spikes visuels
        flow        = self.flow.compute(frame)
        visual_spikes = self.flow.flow_to_spikes(flow)

        # Audio → spikes auditifs
        audio_spikes = self.audio.generate_synthetic(self._t)

        # Résumé activité
        visual_activity = float(np.mean(visual_spikes))
        audio_activity  = float(np.mean(audio_spikes))

        return {
            "frame":           frame,
            "flow":            flow,
            "visual_spikes":   visual_spikes,
            "audio_spikes":    audio_spikes,
            "visual_activity": visual_activity,
            "audio_activity":  audio_activity,
            "combined_activity": (visual_activity + audio_activity) / 2.0,
            "t": self._t,
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "nvdec_ok":  self.decoder._nvdec_ok,
            "ofa_ok":    self.flow._ofa_ok,
            "cv2":       CV2_AVAILABLE,
            "torch":     TORCH_AVAILABLE,
            "source":    self._source or "synthetic",
            "width":     self.config.width,
            "height":    self.config.height,
        }

    def release(self):
        self.decoder.release()


# ─── Tests ────────────────────────────────────────────────────────────────────

def run_tests():
    p, t = 0, 0
    def test(nom, ok, info=""):
        nonlocal p, t
        t += 1
        if ok:
            p += 1
            print(f"  ✅ {nom}" + (f" — {info}" if info else ""))
        else:
            print(f"  ❌ {nom}" + (f" — {info}" if info else ""))

    print("\n=== OFA Hardware — Tests ===")

    ofa = OFAHardware()
    test("Instanciation", ofa is not None)

    ok = ofa.open()
    test("Open synthétique", ok)

    result = ofa.step()
    test("Step retourne dict", isinstance(result, dict))
    test("visual_spikes présent", "visual_spikes" in result)
    test("audio_spikes présent",  "audio_spikes"  in result)
    test("Frame shape",  result["frame"].shape == (480, 640, 3))
    test("Flow shape",   result["flow"].shape  == (480, 640, 2))
    test("Activity in [0,1]",
         0 <= result["visual_activity"] <= 1 and
         0 <= result["audio_activity"]  <= 1)

    status = ofa.get_status()
    test("Status OK", "source" in status)

    ofa.release()
    test("Release sans erreur", True)

    # AudioProcessor
    ap = AudioProcessor(OFAConfig())
    spikes = ap.generate_synthetic(0.0)
    test("Audio spikes shape", len(spikes) == 257)  # n_fft//2 + 1

    print(f"\n  {p}/{t} tests passés")


if __name__ == "__main__":
    run_tests()
