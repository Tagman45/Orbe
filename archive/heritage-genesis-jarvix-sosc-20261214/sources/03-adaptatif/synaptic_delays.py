#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX — Synaptic Delay Buffer (fallback si manquant)

CORRECTION v9.14 : délai synaptique paramétrique (était hardcodé à 5).
Cohérent avec LIFConfig.delay_steps et la correction apportée à lif_engine.py.
"""

import torch
from typing import Optional


class SynapticDelayBuffer:
    """
    Buffer de délais synaptiques (fallback simple).

    Si le vrai fichier utils/synaptic_delays.py manque,
    celui-ci fournit une implémentation minimale.

    CORRECTION : delay_steps paramétrique (était hardcodé à 5 dans step()).
    Valeur par défaut : 5 steps × 0.1ms = 0.5ms (inchangé comportement).
    """

    def __init__(
        self,
        N: int,
        max_delay_steps: int = 20,
        device: str = 'cpu',
        delay_steps: int = 5,          # CORRECTION : était hardcodé dans step()
    ):
        self.N            = N
        self.max_delay    = max_delay_steps
        self.delay_steps  = min(delay_steps, max_delay_steps)  # guard
        self.device       = device
        self.buffer       = torch.zeros(max_delay_steps + 1, N, device=device)

    def step(self, spikes: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        Step avec délais paramétriques.

        Args:
            spikes  : Spikes actuels (N,)
            weights : Matrice de poids (N, N)

        Returns:
            I_syn   : Input synaptique (N,)
        """
        self.buffer    = torch.roll(self.buffer, shifts=1, dims=0)
        self.buffer[0] = spikes
        # CORRECTION : self.delay_steps au lieu de 5 hardcodé
        delayed_spikes = self.buffer[self.delay_steps]
        return torch.mv(weights, delayed_spikes)

    def reset(self):
        """Reset le buffer."""
        self.buffer.zero_()
