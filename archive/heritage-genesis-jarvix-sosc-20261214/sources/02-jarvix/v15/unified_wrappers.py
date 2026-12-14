#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX — UNIFIED SNN WRAPPERS
Interface unifiée pour tous les modèles de neurones.
Chaque wrapper implémente step(I_ext) → spikes et reset().
"""

import numpy as np
from typing import Dict, Any, Optional

TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    pass


# ─── Classe de base ───────────────────────────────────────────────────────────

if TORCH_AVAILABLE:
    class UnifiedSNN(nn.Module):
        def __init__(self, n_neurons: int, device: str, name: str):
            super().__init__()
            self.n_neurons = n_neurons
            self.device    = torch.device(device)
            self.name      = name
            self.W         = nn.Parameter(
                torch.randn(n_neurons, n_neurons, device=self.device) * 0.1 / (n_neurons ** 0.5)
            )
            self.spikes    = torch.zeros(n_neurons, device=self.device)

        def step(self, I_ext: "torch.Tensor") -> "torch.Tensor":
            raise NotImplementedError(f"{self.name}.step() non implémenté")

        def reset(self):
            self.spikes.zero_()
else:
    class UnifiedSNN:  # type: ignore
        def __init__(self, n_neurons, device, name):
            self.n_neurons = n_neurons
            self.device    = device
            self.name      = name
            self.W         = np.random.randn(n_neurons, n_neurons).astype(np.float32) * 0.1 / (n_neurons ** 0.5)
            self.spikes    = np.zeros(n_neurons, dtype=np.float32)

        def step(self, I_ext):
            raise NotImplementedError(f"{self.name}.step() non implémenté")

        def reset(self):
            self.spikes[:] = 0.0


# ─── LIF — Leaky Integrate-and-Fire ──────────────────────────────────────────

class LIFWrapper(UnifiedSNN):
    """Leaky Integrate-and-Fire (Gerstner & Kistler 2002)."""
    def __init__(self, n_neurons: int, device: str = "cpu"):
        super().__init__(n_neurons, device, "LIF")
        if TORCH_AVAILABLE:
            self.v    = torch.zeros(n_neurons, device=self.device)
            self.tau  = 0.9
            self.v_th = 1.0
            self.v_reset = 0.0
        else:
            self.v    = np.zeros(n_neurons, dtype=np.float32)
            self.tau  = 0.9; self.v_th = 1.0; self.v_reset = 0.0

    def step(self, I_ext):
        if TORCH_AVAILABLE:
            I_syn       = self.W @ self.spikes
            self.v      = self.v * self.tau + I_ext + I_syn
            self.spikes = (self.v >= self.v_th).float()
            self.v     *= (1.0 - self.spikes)
        else:
            I_syn       = self.W @ self.spikes
            self.v      = self.v * self.tau + I_ext + I_syn
            self.spikes = (self.v >= self.v_th).astype(np.float32)
            self.v     *= (1.0 - self.spikes)
        return self.spikes

    def reset(self):
        super().reset()
        if TORCH_AVAILABLE: self.v.zero_()
        else: self.v[:] = 0.0


# ─── Izhikevich ───────────────────────────────────────────────────────────────

class IzhikevichWrapper(UnifiedSNN):
    """Modèle Izhikevich (IEEE TNN 2003)."""
    def __init__(self, n_neurons: int, device: str = "cpu"):
        super().__init__(n_neurons, device, "Izhikevich")
        if TORCH_AVAILABLE:
            self.v = torch.full((n_neurons,), -65.0, device=self.device)
            self.u = self.v * 0.2
        else:
            self.v = np.full(n_neurons, -65.0, dtype=np.float32)
            self.u = self.v * 0.2
        self.a = 0.02; self.b = 0.2; self.c = -65.0; self.d = 8.0

    def step(self, I_ext):
        if TORCH_AVAILABLE:
            I_syn   = self.W @ self.spikes
            I_total = I_ext + I_syn
            self.v += 0.5 * (0.04 * self.v**2 + 5 * self.v + 140 - self.u + I_total)
            self.v += 0.5 * (0.04 * self.v**2 + 5 * self.v + 140 - self.u + I_total)
            self.u += self.a * (self.b * self.v - self.u)
            spiked  = self.v >= 30.0
            self.spikes = spiked.float()
            self.v  = torch.where(spiked, torch.tensor(self.c, device=self.device), self.v)
            self.u += self.d * self.spikes
        else:
            I_syn   = self.W @ self.spikes
            I_total = I_ext + I_syn
            self.v += 0.5 * (0.04*self.v**2 + 5*self.v + 140 - self.u + I_total)
            self.u += self.a * (self.b*self.v - self.u)
            spiked  = self.v >= 30.0
            self.spikes = spiked.astype(np.float32)
            self.v[spiked] = self.c
            self.u += self.d * self.spikes
        return self.spikes

    def reset(self):
        super().reset()
        if TORCH_AVAILABLE:
            self.v.fill_(-65.0); self.u.fill_(-13.0)
        else:
            self.v[:] = -65.0; self.u[:] = -13.0


# ─── AdEx — Adaptive Exponential ─────────────────────────────────────────────

class AdExWrapper(UnifiedSNN):
    """Adaptive Exponential Integrate-and-Fire (Brette & Gerstner 2005)."""
    def __init__(self, n_neurons: int, device: str = "cpu"):
        super().__init__(n_neurons, device, "AdEx")
        self.C = 200e-12; self.gL = 10e-9; self.EL = -70e-3
        self.VT = -50e-3; self.dT = 2e-3;  self.a  = 2e-9
        self.tau_w = 300e-3; self.b = 60e-12; self.Vr = -51e-3
        dt = 1e-4
        self.dt = dt
        if TORCH_AVAILABLE:
            self.v = torch.full((n_neurons,), self.EL, device=self.device, dtype=torch.float32)
            self.w = torch.zeros(n_neurons, device=self.device, dtype=torch.float32)
        else:
            self.v = np.full(n_neurons, self.EL, dtype=np.float32)
            self.w = np.zeros(n_neurons, dtype=np.float32)

    def step(self, I_ext):
        if TORCH_AVAILABLE:
            exp_term = self.gL * self.dT * torch.exp((self.v - self.VT) / self.dT)
            dv = ((-self.gL*(self.v - self.EL) + exp_term - self.w) / self.C + I_ext / self.C) * self.dt
            dw = ((self.a*(self.v - self.EL) - self.w) / self.tau_w) * self.dt
            self.v = self.v + dv
            self.w = self.w + dw
            spiked  = self.v >= 0.0
            self.spikes = spiked.float()
            self.v  = torch.where(spiked, torch.tensor(self.Vr, device=self.device), self.v)
            self.w += self.b * self.spikes
        else:
            exp_term = self.gL * self.dT * np.exp(np.clip((self.v - self.VT) / self.dT, -20, 20))
            dv = ((-self.gL*(self.v-self.EL) + exp_term - self.w)/self.C + I_ext/self.C) * self.dt
            dw = ((self.a*(self.v-self.EL) - self.w)/self.tau_w) * self.dt
            self.v += dv; self.w += dw
            spiked = self.v >= 0.0
            self.spikes = spiked.astype(np.float32)
            self.v[spiked] = self.Vr
            self.w += self.b * self.spikes
        return self.spikes

    def reset(self):
        super().reset()
        if TORCH_AVAILABLE:
            self.v.fill_(self.EL); self.w.zero_()
        else:
            self.v[:] = self.EL; self.w[:] = 0.0


# ─── Hodgkin-Huxley simplifié ─────────────────────────────────────────────────

class HHWrapper(UnifiedSNN):
    """Hodgkin-Huxley simplifié (conductances Na/K)."""
    def __init__(self, n_neurons: int, device: str = "cpu"):
        super().__init__(n_neurons, device, "HH")
        self.dt   = 0.01
        self.C    = 1.0; self.EL = -65.0; self.gL = 0.3
        self.ENa  = 50.0; self.gNa = 120.0
        self.EK   = -77.0; self.gK  = 36.0
        N = n_neurons
        if TORCH_AVAILABLE:
            self.v = torch.full((N,), -65.0, device=self.device, dtype=torch.float32)
            self.m = torch.full((N,), 0.05,  device=self.device, dtype=torch.float32)
            self.h = torch.full((N,), 0.60,  device=self.device, dtype=torch.float32)
            self.n = torch.full((N,), 0.32,  device=self.device, dtype=torch.float32)
        else:
            self.v = np.full(N, -65.0, dtype=np.float32)
            self.m = np.full(N, 0.05, dtype=np.float32)
            self.h = np.full(N, 0.60, dtype=np.float32)
            self.n = np.full(N, 0.32, dtype=np.float32)

    def _gates(self, v):
        if TORCH_AVAILABLE:
            vv = v + 65.0
            a_m = 0.1 * (vv + 10) / (1 - torch.exp(-0.1*(vv+10)) + 1e-7)
            b_m = 4.0 * torch.exp(-vv/18.0)
            a_h = 0.07 * torch.exp(-vv/20.0)
            b_h = 1.0 / (1 + torch.exp(-0.1*(vv+30)))
            a_n = 0.01 * (vv+10) / (1 - torch.exp(-0.1*(vv+10)) + 1e-7)
            b_n = 0.125 * torch.exp(-vv/80.0)
        else:
            vv = v + 65.0
            a_m = 0.1*(vv+10)/(1-np.exp(-0.1*(vv+10))+1e-7)
            b_m = 4.0*np.exp(-vv/18.0)
            a_h = 0.07*np.exp(-vv/20.0)
            b_h = 1.0/(1+np.exp(-0.1*(vv+30)))
            a_n = 0.01*(vv+10)/(1-np.exp(-0.1*(vv+10))+1e-7)
            b_n = 0.125*np.exp(-vv/80.0)
        return a_m, b_m, a_h, b_h, a_n, b_n

    def step(self, I_ext):
        a_m, b_m, a_h, b_h, a_n, b_n = self._gates(self.v)
        I_Na  = self.gNa * self.m**3 * self.h * (self.v - self.ENa)
        I_K   = self.gK  * self.n**4          * (self.v - self.EK)
        I_L   = self.gL                        * (self.v - self.EL)
        dv    = (I_ext - I_Na - I_K - I_L) / self.C * self.dt
        self.m += (a_m*(1-self.m) - b_m*self.m) * self.dt
        self.h += (a_h*(1-self.h) - b_h*self.h) * self.dt
        self.n += (a_n*(1-self.n) - b_n*self.n) * self.dt
        self.v += dv
        if TORCH_AVAILABLE:
            spiked = self.v >= 40.0
            self.spikes = spiked.float()
            self.v = torch.where(spiked, torch.tensor(-65.0, device=self.device), self.v)
        else:
            spiked = self.v >= 40.0
            self.spikes = spiked.astype(np.float32)
            self.v[spiked] = -65.0
        return self.spikes

    def reset(self):
        super().reset()
        if TORCH_AVAILABLE:
            self.v.fill_(-65.0); self.m.fill_(0.05); self.h.fill_(0.60); self.n.fill_(0.32)
        else:
            self.v[:] = -65.0; self.m[:] = 0.05; self.h[:] = 0.60; self.n[:] = 0.32


# ─── Factory ──────────────────────────────────────────────────────────────────

SNN_FACTORIES: Dict[str, type] = {
    "LIF":        LIFWrapper,
    "Izhikevich": IzhikevichWrapper,
    "AdEx":       AdExWrapper,
    "HH":         HHWrapper,
}


def create_unified_snn(snn_name: str, n_neurons: int, device: str = "cpu") -> UnifiedSNN:
    """
    Crée un SNN unifié par son nom.
    Noms supportés : LIF, Izhikevich, AdEx, HH
    """
    if snn_name in SNN_FACTORIES:
        return SNN_FACTORIES[snn_name](n_neurons=n_neurons, device=device)
    available = list(SNN_FACTORIES.keys())
    raise ValueError(f"SNN '{snn_name}' inconnu. Disponibles : {available}")


def list_snn_types() -> list:
    return list(SNN_FACTORIES.keys())


# ─── Tests ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Unified SNN Wrappers — Tests ===\n")
    p = 0
    for name in list_snn_types():
        try:
            snn = create_unified_snn(name, 32, "cpu")
            if TORCH_AVAILABLE:
                I   = torch.zeros(32)
                out = snn.step(I)
                ok  = out.shape == torch.Size([32])
            else:
                I   = np.zeros(32, dtype=np.float32)
                out = snn.step(I)
                ok  = out.shape == (32,)
            print(f"  {'✅' if ok else '❌'} {name} — output shape: {out.shape}")
            if ok: p += 1
        except Exception as e:
            print(f"  ❌ {name} — {e}")
    print(f"\n  {p}/{len(SNN_FACTORIES)} wrappers OK")
