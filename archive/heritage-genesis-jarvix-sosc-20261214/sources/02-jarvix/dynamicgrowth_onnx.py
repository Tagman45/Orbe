#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX v9.5 — DYNAMIC GROWTH ONNX EXPORT VERSION
=================================================
Version simplifiée de DynamicGrowthWrapper pour export ONNX.
"""

import torch
import torch.nn as nn


class DynamicGrowth_ONNX(nn.Module):
    """
    Version ONNX-compatible de DynamicGrowth.
    
    Simplifications :
      - growth_factor comme buffer (pas de copy_ avec torch.min)
      - betweenness fixe (pas de calcul dynamique complexe)
      - Forward sans effets de bord non compatibles
    """
    
    def __init__(self, n_neurons: int, device: str = 'cpu',
                 sparsity: float = 0.10,
                 rho_target: float = 0.40,
                 exc_frac: float = 0.80):
        super().__init__()
        
        self.n_neurons = n_neurons
        self.device = torch.device(device)
        
        # États membranaires
        self.register_buffer('v', torch.zeros(n_neurons, device=self.device))
        self.register_buffer('spikes', torch.zeros(n_neurons, device=self.device))
        
        # Growth factor (apprenable mais clampé)
        self.register_buffer('growth_factor', 
                            torch.ones(n_neurons, device=self.device))
        
        # Betweenness (fixe pour ONNX)
        self.register_buffer('betweenness', 
                            torch.ones(n_neurons, device=self.device))
        
        # Poids synaptiques W
        W = self._init_weights(n_neurons, sparsity, rho_target, 
                               exc_frac, str(self.device))
        self.register_buffer('W', W)
        
        # Paramètres
        self.threshold = 0.6
        self.growth_max = 1.5
        self.growth_rate = 0.01
    
    def _init_weights(self, n: int, sparsity: float, 
                      rho_target: float, exc_frac: float,
                      device: str) -> torch.Tensor:
        """Initialisation des poids avec loi de Dale."""
        W = torch.zeros(n, n, device=device)
        
        # Mask sparse
        mask = torch.rand(n, n, device=device) < sparsity
        n_active = int(mask.sum().item())
        if n_active > 0:
            W[mask] = torch.randn(n_active, device=device) * 0.1
        
        # Normalisation spectrale
        with torch.no_grad():
            v = torch.randn(n, device=device)
            v = v / (v.norm() + 1e-12)
            rho = 0.0
            for _ in range(100):
                Wv = W @ v
                rho = Wv.norm().item()
                if rho < 1e-12:
                    break
                v = Wv / rho
            if rho > 1e-8:
                W = W * (rho_target / rho)
            
            # Loi de Dale
            n_exc = int(n * exc_frac)
            W[:, :n_exc] = torch.abs(W[:, :n_exc])
            W[:, n_exc:] = -torch.abs(W[:, n_exc:])
            W.fill_diagonal_(0.0)
        
        return W
    
    def forward(self, I_ext: torch.Tensor) -> torch.Tensor:
        """
        Forward compatible ONNX.
        
        Args:
            I_ext: Input current [n_neurons]
        
        Returns:
            spikes: Binary spikes [n_neurons]
        """
        # Input synaptique pondéré par betweenness
        bc_norm = self.betweenness / (self.betweenness.max() + 1e-8)
        W_weighted = self.W * bc_norm.view(-1, 1)
        I_syn = W_weighted @ self.spikes
        
        # Mise à jour membranaire avec growth_factor
        self.v = self.v * 0.85 + I_ext * self.growth_factor + I_syn
        self.v = torch.clamp(self.v, -100.0, 35.0)
        
        # Génération de spikes
        spiked = self.v > self.threshold
        spikes = spiked.float()
        
        # Reset membrane après spike
        self.v = self.v * (1.0 - spikes * 0.2)
        
        # Update growth_factor (version compatible ONNX)
        # Au lieu de copy_(torch.min(...)), on utilise clamp
        growth_update = self.growth_factor + spikes.mean() * self.growth_rate
        self.growth_factor = torch.clamp(growth_update, max=self.growth_max)
        
        return spikes
    
    def reset(self):
        """Réinitialise tous les états."""
        self.v.zero_()
        self.spikes.zero_()
        self.growth_factor.fill_(1.0)


def export_dynamicgrowth_to_onnx(n_neurons: int = 128,
                                  device: str = 'cpu',
                                  output_path: str = 'onnx_models/dynamicgrowth_n128.onnx'):
    """
    Exporte DynamicGrowth vers ONNX.
    """
    from pathlib import Path
    
    model = DynamicGrowth_ONNX(n_neurons, device)
    model.eval()
    
    dummy_input = torch.randn(n_neurons, device=device)
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['output'],
        opset_version=17
    )
    
    print(f"[OK] DynamicGrowth exporté vers {output_path}")
    return True


if __name__ == '__main__':
    print("=" * 70)
    print("  JARVIX v9.5 — DYNAMIC GROWTH ONNX EXPORT")
    print("=" * 70)
    
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test
    print("\n[1] Test du modèle DynamicGrowth_ONNX...")
    model = DynamicGrowth_ONNX(128, DEVICE)
    
    I = torch.randn(128, device=DEVICE) * 0.5
    spikes = model(I)
    
    print(f"  Input shape  : {I.shape}")
    print(f"  Output shape : {spikes.shape}")
    print(f"  Spikes rate  : {spikes.float().mean().item():.2%}")
    print(f"  Growth factor: {model.growth_factor.mean().item():.4f}")
    
    # Export
    print("\n[2] Export ONNX...")
    export_dynamicgrowth_to_onnx(128, DEVICE)
    
    print("\n" + "=" * 70)
    print("  TERMINÉ")
    print("=" * 70)
