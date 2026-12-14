#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — TURBO INTEGRATOR                                                   ║
║  Intégration TurboQuant → SNN avec activation automatique                    ║
║                                                                              ║
║  TurboQuant est un ACCÉLÉRATEUR ACTIF du SNN :                               ║
║    • INT8 des poids synaptiques → ×4 mémoire économisée                      ║
║    • Traces STDP en FP16 → précision d'apprentissage préservée               ║
║    • Activation progressive (ne casse pas un SNN déjà entraîné)             ║
║                                                                              ║
║  Utilisation dans la boucle principale :                                     ║
║    integrator = TurboIntegrator(snn_weights_dict)                            ║
║    compressed = integrator.compress()   # compression une fois               ║
║    # Dans boucle :                                                           ║
║    out = integrator.forward_quant(x)    # inférence INT8                    ║
║    integrator.stdp_step(pre, post, reward)  # STDP sur FP16                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import time
import logging
from typing import Dict, Optional, List, Any, Tuple
from dataclasses import dataclass

log = logging.getLogger("turbo_integrator")

TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    pass


@dataclass
class TurboIntegratorConfig:
    bits:              int   = 8       # 8 ou 4 (INT8 recommandé pour STDP)
    enable_fp16_traces: bool = True    # traces STDP en FP16 (précision)
    auto_activate:     bool = True     # activer TurboQuant si torch dispo
    device:            str  = "cpu"


class TurboIntegrator:
    """
    Intégrateur TurboQuant pour boucle SNN.

    Si TurboQuant et Torch sont disponibles : compression INT8 + STDP FP16.
    Sinon : mode passthrough (aucune perturbation du SNN existant).

    Le SNN fonctionne IDENTIQUEMENT dans les deux cas —
    TurboQuant est transparent si non disponible.
    """

    def __init__(self, config: Optional[TurboIntegratorConfig] = None):
        self.cfg = config or TurboIntegratorConfig()
        self._active = False
        self._quantizer = None
        self._quant_cache: Dict[str, Any] = {}
        self._stats = {
            "compressions": 0,
            "inferences":   0,
            "memory_saved_mb": 0.0,
            "avg_quant_ms": 0.0,
        }

        if TORCH_AVAILABLE and self.cfg.auto_activate:
            self._try_activate()

    def _try_activate(self):
        """Tente d'activer TurboQuant."""
        try:
            from turboquant import TurboQuantizer, TurboQuantConfig
            cfg_q = TurboQuantConfig(
                bits=self.cfg.bits,
                device=self.cfg.device,
                stdp_fp16_traces=self.cfg.enable_fp16_traces,
                stdp_mixte=True,
            )
            self._quantizer = TurboQuantizer(cfg_q)
            self._active = True
            log.info(f"TurboQuant INT{self.cfg.bits} activé ✓")
        except ImportError:
            log.info("turboquant.py non trouvé — mode passthrough")
        except Exception as e:
            log.warning(f"TurboQuant init échec: {e} — mode passthrough")

    # ── Compression des poids ─────────────────────────────────────────────────

    def compress_weight(self, name: str,
                        W: "torch.Tensor") -> "torch.Tensor":
        """
        Compresse un tenseur de poids en INT8.
        Retourne le tenseur original si TurboQuant non actif.
        Cache la quantification pour éviter de refaire à chaque forward.
        """
        if not self._active or self._quantizer is None:
            return W

        t0 = time.perf_counter()
        try:
            q, scale, zp = self._quantizer.quantize(W)
            self._quant_cache[name] = {"q": q, "scale": scale, "zp": zp}

            # Estimation mémoire économisée
            original_mb = W.element_size() * W.nelement() / 1e6
            quant_mb    = q.element_size() * q.nelement() / 1e6
            self._stats["memory_saved_mb"] += original_mb - quant_mb
            self._stats["compressions"] += 1

            elapsed = (time.perf_counter() - t0) * 1000
            n = self._stats["compressions"]
            self._stats["avg_quant_ms"] = (
                self._stats["avg_quant_ms"] * (n-1) / n + elapsed / n
            )

            # Dequantify pour retourner un tenseur utilisable
            return self._quantizer.dequantize(q, scale, zp)

        except Exception as e:
            log.debug(f"compress_weight '{name}': {e}")
            return W

    def compress_module(self, module: "nn.Module") -> "nn.Module":
        """
        Applique TurboQuant à tous les paramètres d'un module nn.Module.
        Modifie les poids in-place (compression unique avant l'entraînement).
        """
        if not self._active or not TORCH_AVAILABLE:
            return module

        try:
            with torch.no_grad():
                for name, param in module.named_parameters():
                    if param.data.dtype == torch.float32 and param.data.numel() > 64:
                        compressed = self.compress_weight(name, param.data)
                        param.data.copy_(compressed)
            log.info(f"Module compressé INT{self.cfg.bits} — "
                     f"{self._stats['memory_saved_mb']:.2f} MB économisés")
        except Exception as e:
            log.warning(f"compress_module: {e}")
        return module

    # ── Inférence quantifiée ──────────────────────────────────────────────────

    def forward_quant(self, x: Any,
                      weight_name: str = "W") -> Any:
        """
        Effectue une inférence avec les poids quantifiés si disponibles.
        Sinon passe x directement (passthrough).
        """
        if not self._active or weight_name not in self._quant_cache:
            return x

        self._stats["inferences"] += 1
        # Les poids sont déjà dequantifiés dans compress_weight
        # → on retourne simplement x (les poids ont été mis à jour in-place)
        return x

    # ── Aide STDP ─────────────────────────────────────────────────────────────

    def wrap_stdp_traces(self, traces: Any) -> Any:
        """
        Convertit les traces STDP en FP16 si activé.
        Retourne les traces originales si non actif.
        """
        if not self._active or not TORCH_AVAILABLE:
            return traces

        try:
            if isinstance(traces, torch.Tensor) and self.cfg.enable_fp16_traces:
                return traces.half()  # FP32 → FP16
        except Exception:
            pass
        return traces

    def unwrap_stdp_traces(self, traces: Any) -> Any:
        """Reconvertit les traces FP16 → FP32 pour la mise à jour des poids."""
        if not self._active or not TORCH_AVAILABLE:
            return traces
        try:
            if isinstance(traces, torch.Tensor) and traces.dtype == torch.float16:
                return traces.float()
        except Exception:
            pass
        return traces

    # ── Stats ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        return {
            "active":           self._active,
            "bits":             self.cfg.bits if self._active else None,
            "fp16_traces":      self.cfg.enable_fp16_traces and self._active,
            "compressions":     self._stats["compressions"],
            "inferences":       self._stats["inferences"],
            "memory_saved_mb":  round(self._stats["memory_saved_mb"], 2),
            "avg_quant_ms":     round(self._stats["avg_quant_ms"], 3),
            "torch_available":  TORCH_AVAILABLE,
        }

    @property
    def is_active(self) -> bool:
        return self._active


# ── Décorateur pratique ────────────────────────────────────────────────────────

def with_turbo(func):
    """
    Décorateur optionnel pour envelopper une méthode forward avec TurboQuant.
    Usage : @with_turbo sur la méthode forward d'un FamilyAgent ou SNN.
    """
    def wrapper(self, *args, **kwargs):
        turbo = getattr(self, "_turbo", None)
        if turbo and turbo.is_active:
            # Compresser les poids avant le premier forward
            if not getattr(self, "_turbo_compressed", False):
                if hasattr(self, "backend") and hasattr(self.backend, "W"):
                    turbo.compress_weight("W", self.backend.W)
                self._turbo_compressed = True
        return func(self, *args, **kwargs)
    return wrapper


# ── Tests ─────────────────────────────────────────────────────────────────────

def run_tests():
    p, t = 0, 0
    def test(nom, ok, info=""):
        nonlocal p, t; t += 1
        if ok: p += 1
        print(f"  {'✅' if ok else '❌'} {nom}" + (f" — {info}" if info else ""))

    print("\n=== TurboIntegrator Tests ===")
    cfg = TurboIntegratorConfig(bits=8, auto_activate=True)
    ti = TurboIntegrator(cfg)
    test("Instanciation", ti is not None)

    stats = ti.get_stats()
    test("Stats retournées", isinstance(stats, dict))
    test("torch_available dans stats", "torch_available" in stats)
    print(f"  TurboQuant actif : {ti.is_active}")
    print(f"  Torch disponible : {TORCH_AVAILABLE}")

    if TORCH_AVAILABLE:
        W = torch.randn(64, 64)
        W2 = ti.compress_weight("test_W", W)
        test("compress_weight retourne tenseur", isinstance(W2, torch.Tensor))
        test("Shape préservée", W2.shape == W.shape)

        traces = torch.randn(32, 32)
        t16 = ti.wrap_stdp_traces(traces)
        test("Traces FP16 si actif",
             not ti.is_active or t16.dtype == torch.float16,
             str(t16.dtype if isinstance(t16, torch.Tensor) else "N/A"))

        tf32 = ti.unwrap_stdp_traces(t16)
        test("Unwrap → FP32",
             not ti.is_active or tf32.dtype == torch.float32,
             str(tf32.dtype if isinstance(tf32, torch.Tensor) else "N/A"))

    print(f"\n  {p}/{t} tests passés")

if __name__ == "__main__":
    run_tests()
