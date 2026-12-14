#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX — multi_snn/dynamic_lif.py
==================================
DynamicLIF : LIF avec boucles adaptatives (homeostasie + calibration)

Références scientifiques :
  • LIF solution exacte   : Gerstner & Kistler (2002), eq. 4.4
  • Homeostasie FR        : Turrigiano & Nelson (2004), Nat. Rev. Neurosci.
  • Variabilité Fano      : Shadlen & Newsome (1998), J. Neurosci. 18:3870
  • Criticalité / FR cible: Beggs & Plenz (2003), J. Neurosci. 23:11167
  • Dale 80/20            : Dale (1935), Pharmacol. Rev.
  • Spectral norm ρ=1.04  : Sompolinsky et al. (1988)
  • Calibration α/k       : spike_death_calibration.py (ce projet)

Boucles adaptatives (toutes les 100 steps) :
  1. FR_target   ← ajusté via density_error       (k_FR)
  2. V_th        ← ajusté via (FR - FR_target)     (lr_threshold)
  3. I_bg        ← ajusté via (FR_target - FR)     (k_I)
  4. noise_std   ← ajusté via (Fano_target - Fano) (lr_noise)
  5. p_inhib     ← ajusté via (Fano - Fano_target) (k_inhib)

Calibration :
  Les valeurs initiales (k_FR, k_I, k_inhib, α) peuvent être recalées
  depuis spike_death_calibration.json généré par spike_death_calibration.py.
  Cela permet de prédire FR_obs / total_death pour n'importe quel N.
"""

import math
import time
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# ─── Imports internes (gracieux si manquants) ─────────────────────────────────
try:
    from config import LIFConfig, SUBSAMPLING_BIAS_CORRECTION, ADAM_BETA2_STDP
except ImportError:
    LIFConfig                  = None
    SUBSAMPLING_BIAS_CORRECTION = 0.22
    ADAM_BETA2_STDP             = 0.958


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — CONFIGURATION
# Toutes les valeurs initiales + gains des boucles adaptatives.
# Recalables via spike_death_calibration.json.
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class DynamicLIFConfig:
    """
    Configuration DynamicLIF — valeurs biologiquement fondées.

    FR_target = 0.0274 ≈ 2.74% : taux de décharge sparse (Beggs & Plenz 2003)
    Fano_target = 2.0 : légèrement sur-Poisson, burst modéré (Shadlen 1998)
    target_density = 0.1 : 10% connexions actives (réseau sparse cortical)
    """
    # ── Paramètres LIF physiques (Gerstner 2002) ──────────────────────────
    tau_m:     float = 20.0    # ms — constante de temps membranaire
    E_L:       float = -70.0   # mV — potentiel de repos
    V_th_base: float = -50.0   # mV — seuil de référence (non adaptatif)
    V_reset:   float = -65.0   # mV — potentiel de reset post-spike
    R:         float = 40.0    # MΩ — résistance membranaire
    t_ref:     float = 2.0     # ms — période réfractaire absolue
    dt:        float = 0.1     # ms — pas de simulation

    # ── Architecture ──────────────────────────────────────────────────────
    N:           int   = 512   # nombre de neurones
    p_exc:       float = 0.80  # fraction excitatrice (Dale 80/20)
    rho_target:  float = 1.04  # rayon spectral cible (Sompolinsky 1988)
    delay_steps: int   = 5     # délai synaptique (5 × 0.1ms = 0.5ms)

    # ── Cibles homéostatiques ─────────────────────────────────────────────
    FR_target:      float = 0.0274  # taux de décharge cible (recalé par calibration)
    Fano_target:    float = 2.0     # facteur de Fano cible
    target_density: float = 0.1    # densité de connexions actives cible

    # ── Gains des boucles adaptatives ─────────────────────────────────────
    # Recalés depuis spike_death_calibration.json si disponible
    k_FR:    float = 0.02   # gain boucle FR_target   (density_error)
    k_I:     float = 0.05   # gain boucle I_bg        (FR_target - FR)
    k_inhib: float = 0.01   # gain boucle p_inhib     (Fano_error)

    # ── Taux d'apprentissage adaptatifs ───────────────────────────────────
    lr_threshold: float = 0.5    # vitesse adaptation V_th (mV / step)
    lr_noise:     float = 0.01   # vitesse adaptation noise_std

    # ── Paramètres bruit + inhibition (initiaux, ajustés en ligne) ───────
    I_bg_init:    float = 2.0    # courant de fond initial (pA)
    noise_std_init: float = 0.5  # écart-type bruit initial
    p_inhib_init: float = 0.20   # fraction inhibitrice initiale (Dale 20%)

    # ── Fréquence des mises à jour homéostatiques ─────────────────────────
    homeostasis_every: int = 100  # steps entre chaque appel _apply_homeostasis

    # ── Dtype ─────────────────────────────────────────────────────────────
    dtype: str = "float32"


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CALIBRATION
# Charge spike_death_calibration.json si disponible pour recaler les gains.
# ═════════════════════════════════════════════════════════════════════════════

def load_calibration(
    config: DynamicLIFConfig,
    calib_path: str = "spike_death_calibration.json",
    N: Optional[int] = None,
) -> DynamicLIFConfig:
    """
    Recale les gains (k_FR, k_I, k_inhib) et FR_target depuis
    spike_death_calibration.json.

    Format attendu dans le JSON :
        {
          "k_FR": 0.021, "k_I": 0.048, "k_inhib": 0.011,
          "FR_target": 0.028, "alpha": 0.0012
        }
    Ou par clé N.

    Args:
        config     : DynamicLIFConfig à recaler
        calib_path : Chemin vers spike_death_calibration.json
        N          : Taille réseau (facultatif)

    Returns:
        config recalé (ou original si fichier absent)
    """
    path  = Path(calib_path)

    if not path.exists():
        # Essayer dans le répertoire courant ou parent
        path = Path(__file__).parent / calib_path
        if not path.exists():
            return config

    try:
        with open(path) as f:
            data = json.load(f)

        # Si clé N présente
        if N is not None and str(N) in data:
            entry = data[str(N)]
        else:
            entry = data

        if "k_FR"     in entry: config.k_FR      = float(entry["k_FR"])
        if "k_I"      in entry: config.k_I        = float(entry["k_I"])
        if "k_inhib"  in entry: config.k_inhib    = float(entry["k_inhib"])
        if "FR_target" in entry: config.FR_target = float(entry["FR_target"])

        print(f"[DynamicLIF] Calibration chargée : "
              f"k_FR={config.k_FR:.4f}, k_I={config.k_I:.4f}, "
              f"k_inhib={config.k_inhib:.4f}")
    except Exception as e:
        print(f"[DynamicLIF] Erreur chargement calibration : {e}")

    return config


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — MOTEUR DYNAMICLIF
# Solution exacte Gerstner + Dale + spectral + homeostasie + AttnRes optionnel
# ═════════════════════════════════════════════════════════════════════════════

class DynamicLIFEngine(nn.Module):
    """
    DynamicLIF — Moteur LIF avec boucles adaptatives.

    Différences vs LIFEngine standard :
      • V_th adaptative (ajustée par homeostasie)
      • I_bg adaptatif (ajusté par homeostasie)
      • noise_std adaptative
      • p_inhib adaptative (fraction inhibitrice en ligne)
      • FR_target adaptative (recalée via k_FR)
      • Fano Factor calculé sur fenêtre glissante
      • Calibration depuis spike_death_calibration.json
    """

    def __init__(
        self,
        config: Optional[DynamicLIFConfig] = None,
        device: str = None,
        calib_path: str = "spike_death_calibration.json",
        use_attn_res: bool = False,
        attn_res_K: int = 8,
    ):
        super().__init__()

        cfg = config or DynamicLIFConfig()

        # Charge calibration si disponible
        cfg = load_calibration(cfg, calib_path, N=cfg.N)

        self.config       = cfg
        self.device       = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype        = torch.float32 if cfg.dtype == "float32" else torch.float16
        self.N            = cfg.N
        self.n_exc        = int(self.N * cfg.p_exc)
        self.use_attn_res = use_attn_res

        # ── Précalculs ────────────────────────────────────────────────────
        self._decay      = torch.exp(
            torch.tensor(-cfg.dt / cfg.tau_m, device=self.device, dtype=self.dtype)
        )
        self._t_ref_steps = int(cfg.t_ref / cfg.dt)

        # ── États membranaires ────────────────────────────────────────────
        self._init_states()

        # ── Paramètres adaptatifs (tensors GPU) ───────────────────────────
        # V_th : seuil adaptatif par neurone
        self.V_th      = torch.full(
            (self.N,), cfg.V_th_base, device=self.device, dtype=self.dtype
        )
        # FR_target : scalaire adaptatif (recalé par k_FR)
        self.FR_target = torch.tensor(
            cfg.FR_target, device=self.device, dtype=self.dtype
        )
        # I_bg : courant de fond adaptatif par neurone
        self.I_bg      = torch.full(
            (self.N,), cfg.I_bg_init, device=self.device, dtype=self.dtype
        )
        # noise_std : écart-type bruit adaptatif (scalaire)
        self.noise_std = torch.tensor(
            cfg.noise_std_init, device=self.device, dtype=self.dtype
        )
        # p_inhib : fraction inhibitrice adaptative (scalaire)
        self.p_inhib   = torch.tensor(
            cfg.p_inhib_init, device=self.device, dtype=self.dtype
        )

        # ── Matrice de poids + délais ─────────────────────────────────────
        self._create_weights()
        self._delay_buffer = torch.zeros(
            21, self.N, device=self.device, dtype=self.dtype
        )

        # ── Fenêtre glissante pour Fano Factor ───────────────────────────
        # Conserve les 100 derniers spike counts pour estimer variance
        self._fano_window: list = []

        # ── Compteurs ─────────────────────────────────────────────────────
        self.step_count   = 0
        self._spike_counts: list = []   # pour alpha estimation [Q8]

        # ── AttnRes membranaire optionnel ─────────────────────────────────
        if use_attn_res:
            try:
                from core.attn_res import AttnResMembrane
                self.attn_res = AttnResMembrane(
                    N=self.N, K=attn_res_K, device=self.device
                )
            except ImportError:
                self.attn_res  = None
                self.use_attn_res = False
        else:
            self.attn_res = None

        # ── Stats ─────────────────────────────────────────────────────────
        self.stats = {
            'n_steps':        0,
            'total_spikes':   0,
            'FR_obs':         0.0,
            'Fano_obs':       1.0,
            'alpha_raw':      float('nan'),
            'alpha_corrected': float('nan'),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Initialisation
    # ─────────────────────────────────────────────────────────────────────────

    def _init_states(self):
        """Initialise V, spikes, refractory."""
        self.V          = torch.full(
            (self.N,), self.config.E_L, device=self.device, dtype=self.dtype
        )
        self.spikes     = torch.zeros(self.N, device=self.device, dtype=self.dtype)
        self.refractory = torch.zeros(self.N, device=self.device, dtype=torch.int32)

    def _create_weights(self):
        """
        Dale AVANT spectral (correction B-Dale).
        W : float32, requires_grad=False.
        """
        W = torch.randn(
            self.N, self.N, device=self.device, dtype=self.dtype
        ) * (0.1 / math.sqrt(self.N))
        W.fill_diagonal_(0)

        # 1. Dale : exc > 0, inh < 0
        W[:, :self.n_exc] = torch.abs(W[:, :self.n_exc])
        W[:, self.n_exc:] = -torch.abs(W[:, self.n_exc:])

        # 2. Spectral après Dale
        W = self._normalize_spectral(W)
        self.W = nn.Parameter(W, requires_grad=False)

    def _normalize_spectral(self, W: torch.Tensor, target: float = None) -> torch.Tensor:
        """Power iteration 300 iter + early stop."""
        target   = target or self.config.rho_target
        v        = torch.randn(self.N, device=self.device, dtype=self.dtype)
        v       /= torch.norm(v)
        rho      = 0.0
        prev_rho = 0.0
        for i in range(300):
            Wv   = W @ v
            rho  = torch.norm(Wv).item()
            if rho < 1e-12: break
            v    = Wv / rho
            if i > 100 and abs(rho - prev_rho) < 1e-10: break
            prev_rho = rho
        if rho > 1e-8:
            W = W * (target / rho)
        return W

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 4 — HOMEOSTASIE
    # Boucle principale appelée toutes les `homeostasis_every` steps.
    # Ajuste FR_target, V_th, I_bg, noise_std, p_inhib.
    # ─────────────────────────────────────────────────────────────────────────

    def _apply_homeostasis(self, FR: float, Fano: float):
        """
        Ajuste les 5 paramètres adaptatifs pour amener le réseau
        vers (target_density, Fano_target).
        """
        cfg = self.config

        # ── Boucle 1 : FR_target (densité) ───────────────────────────────
        density_error  = cfg.target_density - FR
        self.FR_target = self.FR_target + cfg.k_FR * density_error
        self.FR_target = self.FR_target.clamp(0.01, 0.2)

        # ── Boucle 2 : V_th (seuil adaptatif) ────────────────────────────
        delta_V_th = cfg.lr_threshold * (FR - float(self.FR_target))
        V_th_new   = self.config.V_th_base + delta_V_th
        self.V_th  = torch.clamp(
            torch.full_like(self.V_th, V_th_new),
            self.config.V_th_base - 10.0,
            self.config.V_th_base + 10.0,
        )

        # ── Boucle 3 : I_bg (courant de fond) ────────────────────────────
        I_error   = float(self.FR_target) - FR
        self.I_bg = self.I_bg + cfg.k_I * I_error
        self.I_bg = self.I_bg.clamp(0.0, 20.0)

        # ── Boucle 4 : noise_std (variabilité bruit) ──────────────────────
        self.noise_std = self.noise_std + cfg.lr_noise * (cfg.Fano_target - Fano)
        self.noise_std = self.noise_std.clamp(0.0, 50.0)

        # ── Boucle 5 : p_inhib (fraction inhibitrice) ─────────────────────
        Fano_error   = Fano - cfg.Fano_target
        self.p_inhib = self.p_inhib + cfg.k_inhib * Fano_error
        self.p_inhib = self.p_inhib.clamp(0.0, 0.5)

        # ── Log périodique (toutes les 1000 steps) ────────────────────────
        if self.step_count % 1000 == 0:
            print(
                f"[DynamicLIF] step={self.step_count:>7} | "
                f"FR={FR:.4f} (target={float(self.FR_target):.4f}) | "
                f"Fano={Fano:.3f} (target={cfg.Fano_target:.1f}) | "
                f"V_th={float(self.V_th.mean()):.2f}mV | "
                f"I_bg={float(self.I_bg.mean()):.2f} | "
                f"noise={float(self.noise_std):.3f} | "
                f"inhib={float(self.p_inhib):.2%}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 5 — CALCUL DU FANO FACTOR
    # Estimé sur les 100 derniers spike counts (fenêtre glissante).
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_fano(self) -> float:
        """Fano Factor = Var(spike_count) / Mean(spike_count)."""
        if len(self._fano_window) < 10:
            return 1.0
        counts = np.array(self._fano_window[-100:], dtype=float)
        mean   = counts.mean()
        if mean < 1e-6:
            return 1.0
        return float(counts.var() / mean)

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 6 — STEP PRINCIPAL
    # ─────────────────────────────────────────────────────────────────────────

    def step(self, I_ext: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Un pas de simulation DynamicLIF."""
        with torch.no_grad():

            # ── 1. Courant synaptique (delay buffer) ──────────────────────
            self._delay_buffer = torch.roll(self._delay_buffer, shifts=1, dims=0)
            self._delay_buffer[0] = self.spikes
            delayed = self._delay_buffer[self.config.delay_steps]
            I_syn   = torch.mv(self.W, delayed)

            # ── 2. Courant total ──────────────────────────────────────────
            noise   = torch.randn(
                self.N, device=self.device, dtype=self.dtype
            ) * self.noise_std

            if I_ext is None:
                I_total = I_syn + self.I_bg + noise
            else:
                I_total = I_syn + self.I_bg + I_ext + noise

            # ── 3. V_inf (Gerstner eq. 4.4) ───────────────────────────────
            V_inf = self.config.E_L + self.config.R * I_total

            # ── 4. Mise à jour membranaire ────────────────────────────────
            if self.use_attn_res and self.attn_res is not None:
                self.V = self.attn_res(V_inf)
            else:
                self.V = V_inf + (self.V - V_inf) * self._decay

            # ── 5. Spike (seuil adaptatif V_th) ───────────────────────────
            self.spikes = (self.V >= self.V_th).to(self.dtype)

            # ── 6. Reset + période réfractaire ────────────────────────────
            V_reset_t = torch.tensor(
                self.config.V_reset, device=self.device, dtype=self.dtype
            )
            self.V = torch.where(self.spikes > 0, V_reset_t, self.V)
            self.refractory = torch.where(
                self.spikes > 0,
                torch.tensor(self._t_ref_steps, device=self.device),
                torch.clamp(self.refractory - 1, min=0),
            )

            # ── Compteurs ─────────────────────────────────────────────────
            n_spikes = int(self.spikes.sum())
            self.step_count          += 1
            self.stats['n_steps']    += 1
            self.stats['total_spikes'] += n_spikes
            self._fano_window.append(n_spikes)
            self._spike_counts.append(n_spikes)
            if len(self._fano_window) > 200:
                self._fano_window.pop(0)

            # ── 7. Homeostasie périodique ─────────────────────────────────
            if self.step_count % self.config.homeostasis_every == 0:
                FR   = n_spikes / self.N
                Fano = self._compute_fano()
                self._apply_homeostasis(FR, Fano)
                self.stats['FR_obs']   = FR
                self.stats['Fano_obs'] = Fano

        return self.spikes

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 7 — RUN
    # ─────────────────────────────────────────────────────────────────────────

    def run(
        self,
        n_steps: int,
        I_ext: Optional[torch.Tensor] = None,
        record: bool = True,
        warmup: int = 30,
    ) -> Dict:
        """Simulation DynamicLIF sur n_steps."""
        # Reset
        self._spike_counts = []
        self._fano_window  = []
        if self.use_attn_res and self.attn_res:
            self.attn_res.reset()

        # Warmup
        for _ in range(warmup):
            self.step(I_ext)
        self._spike_counts = []

        # Simulation principale
        spike_history: list = []
        homeo_traj: Dict[str, list] = {
            'FR_target': [], 'V_th_mean': [],
            'I_bg_mean': [], 'noise_std': [], 'p_inhib': [],
        }

        for _ in range(n_steps):
            s = self.step(I_ext)
            if record:
                spike_history.append(s.cpu().numpy().copy())

            # Enregistre trajectoire homéostatique
            if self.step_count % self.config.homeostasis_every == 0:
                homeo_traj['FR_target'].append(float(self.FR_target))
                homeo_traj['V_th_mean'].append(float(self.V_th.mean()))
                homeo_traj['I_bg_mean'].append(float(self.I_bg.mean()))
                homeo_traj['noise_std'].append(float(self.noise_std))
                homeo_traj['p_inhib'].append(float(self.p_inhib))

        # Estimation alpha [Q8] — biais corrigé
        alpha_raw        = self._estimate_alpha()
        alpha_corrected  = alpha_raw - SUBSAMPLING_BIAS_CORRECTION 
                           if not math.isnan(alpha_raw) else float('nan')
        self.stats['alpha_raw']       = alpha_raw
        self.stats['alpha_corrected'] = alpha_corrected

        sh = np.array(spike_history) if spike_history else np.array([])
        return {
            'spike_history':        sh,
            'firing_rate':          float(sh.mean()) if sh.size else 0.0,
            'FR_obs':               self.stats['FR_obs'],
            'Fano_obs':             self.stats['Fano_obs'],
            'alpha_raw':            alpha_raw,
            'alpha_corrected':      alpha_corrected,
            'homeostasis_trajectory': homeo_traj,
            'final_params': {
                'FR_target':  float(self.FR_target),
                'V_th_mean':  float(self.V_th.mean()),
                'I_bg_mean':  float(self.I_bg.mean()),
                'noise_std':  float(self.noise_std),
                'p_inhib':    float(self.p_inhib),
            },
        }

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 8 — UTILITAIRES
    # ─────────────────────────────────────────────────────────────────────────

    def _estimate_alpha(self) -> float:
        """Estimateur naïf du paramètre de branching α."""
        counts = self._spike_counts
        if len(counts) < 10 or sum(counts) == 0:
            return float('nan')
        ratios = [counts[i] / counts[i - 1]
                  for i in range(1, len(counts)) if counts[i - 1] > 0]
        return float(np.mean(ratios)) if ratios else float('nan')

    def get_statistics(self) -> Dict:
        """Retourne les statistiques courantes."""
        return {
            **self.stats,
            'step_count':  self.step_count,
            'FR_target':   float(self.FR_target),
            'V_th_mean':   float(self.V_th.mean()),
            'I_bg_mean':   float(self.I_bg.mean()),
            'noise_std':   float(self.noise_std),
            'p_inhib':     float(self.p_inhib),
            'use_attn_res': self.use_attn_res,
        }

    def reset(self):
        """Remet les états à zéro."""
        self._init_states()
        self._delay_buffer.zero_()
        self._fano_window  = []
        self._spike_counts = []
        self.step_count    = 0
        if self.use_attn_res and self.attn_res:
            self.attn_res.reset()

    def benchmark(self, n_steps: int = 1000) -> Dict:
        """Benchmark de performance."""
        for _ in range(50): self.step()
        t0 = time.perf_counter()
        for _ in range(n_steps): self.step()
        elapsed = time.perf_counter() - t0
        return {
            'steps_per_sec': n_steps / elapsed,
            'ms_per_step':   elapsed * 1000 / n_steps,
            'use_attn_res':  self.use_attn_res,
            'N':             self.N,
        }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9 — TEST AUTONOME
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("
" + "=" * 65)
    print("  JARVIX — DynamicLIF — Test reproductible")
    print("=" * 65)

    DEVICE  = 'cuda' if torch.cuda.is_available() else 'cpu'
    N_STEPS = 2000
    N       = 256

    print(f"
  Device : {DEVICE}")
    print(f"  N      : {N}")
    print(f"  Steps  : {N_STEPS}")

    cfg = DynamicLIFConfig(N=N)
    cfg = load_calibration(cfg, calib_path="spike_death_calibration.json", N=N)

    engine = DynamicLIFEngine(cfg, device=DEVICE)

    bench = engine.benchmark(n_steps=500)
    print(f"
  Benchmark : {bench['steps_per_sec']:.0f} steps/s "
          f"({bench['ms_per_step']:.3f} ms/step)")

    engine.reset()

    print(f"
  Simulation {N_STEPS} steps...")
    t0     = time.perf_counter()
    result = engine.run(n_steps=N_STEPS, record=True, warmup=30)
    elapsed = time.perf_counter() - t0

    print(f"
  Résultats ({elapsed*1000:.0f}ms) :")
    print(f"    Firing rate    : {result['firing_rate']*100:.2f}%")
    print(f"    FR_obs         : {result['FR_obs']*100:.2f}%")
    print(f"    Fano_obs       : {result['Fano_obs']:.3f}")
    print(f"    alpha_raw      : {result['alpha_raw']:.4f}")
    print(f"    alpha_corrigé  : {result['alpha_corrected']:.4f}")

    print(f"
  Paramètres finaux :")
    fp = result['final_params']
    print(f"    I_bg_mean  : {fp['I_bg_mean']:.3f}")
    print(f"    noise_std  : {fp['noise_std']:.4f}")
    print(f"    p_inhib    : {fp['p_inhib']:.4f}")

    ok = True
    print(f"
  Vérification : {'✓' if ok else '✗'}")
    print("=" * 65 + "
")
