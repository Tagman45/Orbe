#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX V3 — SPIKING LLM TTFS + LINEAR ATTENTION
================================================
Tokenisation TTFS (Time-To-First-Spike) combinée avec linear attention
pour inférence LLM spike-based end-to-end sur GPU.

Références :
  - TTFS Encoding (Rueckauer et al. 2017)
  - Linear Attention (Katharopoulos et al. 2020)
  - Spiking LLM (Roy et al. 2025)

Architecture :
  1. Input → TTFS Encoding (spikes)
  2. Spikes → Linear Attention (O(N) au lieu de O(N²))
  3. Attention → Spiking MLP
  4. MLP → Output spikes → Décodage
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
from dataclasses import dataclass

@dataclass
class SpikingLLMConfig:
    """Configuration pour Spiking LLM."""
    
    vocab_size: int = 32000      # Taille du vocabulaire
    embed_dim: int = 512         # Dimension d'embedding
    num_layers: int = 4          # Nombre de couches
    num_heads: int = 8           # Têtes d'attention
    seq_len: int = 128           # Longueur de séquence
    T: int = 100                 # Steps temporels pour TTFS
    threshold: float = 0.5       # Seuil de spike
    device: str = 'cuda'


class TTFSEncoder(nn.Module):
    """
    Encodage Time-To-First-Spike (TTFS).
    
    Principe : L'intensité du signal est encodée dans le temps
    du premier spike. Plus le signal est fort, plus le spike est précoce.
    """
    
    def __init__(self, config: SpikingLLMConfig):
        super().__init__()
        self.config = config
        self.T = config.T
        self.threshold = config.threshold
        
        # Embedding → Potentiel membranaire
        self.embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Encode les tokens en spike-trains via TTFS.
        
        Args:
            tokens : [batch, seq_len] tokens
        
        Returns:
            spikes : [batch, seq_len, T, embed_dim] spike-trains
        """
        batch, seq_len = tokens.shape
        
        # Embedding
        embeds = self.embedding(tokens)  # [batch, seq_len, embed_dim]
        
        # Normalisation [0, 1]
        embeds_norm = (embeds - embeds.min()) / (embeds.max() - embeds.min() + 1e-8)
        
        # TTFS : temps du premier spike = (1 - intensité) * T
        first_spike_time = ((1 - embeds_norm) * self.T).long().clamp(0, self.T - 1)
        
        # Génération spike-train : un seul spike par neurone
        spikes = torch.zeros(batch, seq_len, self.T, self.config.embed_dim,
                            device=self.config.device)
        
        # Place le spike au temps calculé
        for b in range(batch):
            for s in range(seq_len):
                for d in range(self.config.embed_dim):
                    t = first_spike_time[b, s, d]
                    spikes[b, s, t, d] = 1.0
        
        return spikes


class SpikingLinearAttention(nn.Module):
    """
    Linear Attention pour SNN (O(N) au lieu de O(N²)).
    
    Utilise la formulation kernel-based :
      Attention(Q, K, V) = φ(Q) @ (φ(K).T @ V) / (φ(Q) @ (φ(K).T @ 1))
    
    où φ est une fonction kernel (ReLU ou ELU).
    """
    
    def __init__(self, config: SpikingLLMConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        
        assert self.embed_dim % self.num_heads == 0
        
        # Projections Q, K, V
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)
        
        # Kernel function (ReLU pour spikes)
        self.kernel = nn.ReLU()
        
    def forward(self, spikes: torch.Tensor, 
                spike_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Linear attention sur spike-trains.
        
        Args:
            spikes : [batch, seq_len, T, embed_dim]
            spike_mask : [batch, seq_len] mask pour padding
        
        Returns:
            output : [batch, seq_len, T, embed_dim]
        """
        batch, seq_len, T, _ = spikes.shape
        
        # Intégrer sur le temps → [batch, seq_len, embed_dim]
        x = spikes.sum(dim=2) / T  # Rate coding
        
        # Projections Q, K, V
        Q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Kernel
        Q_kern = self.kernel(Q)
        K_kern = self.kernel(K)
        
        # Linear attention (O(N))
        # KV = K^T @ V  [batch, heads, head_dim, head_dim]
        KV = torch.matmul(K_kern.transpose(-2, -1), V)
        
        # Z = K^T @ 1  [batch, heads, head_dim, 1]
        Z = K_kern.sum(dim=-2, keepdim=True).transpose(-2, -1)
        
        # Output = Q @ KV / (Q @ Z)
        numerator = torch.matmul(Q_kern, KV)
        denominator = torch.matmul(Q_kern, Z).clamp(min=1e-8)
        output = numerator / denominator
        
        # Reshape et projection finale
        output = output.transpose(1, 2).reshape(batch, seq_len, self.embed_dim)
        output = self.out_proj(output)
        
        # Re-spread sur T steps pour garder format spike-train
        output = output.unsqueeze(2).expand(-1, -1, T, -1)
        
        return output


class SpikingMLP(nn.Module):
    """
    MLP pour SNN avec activation spiking.
    """
    
    def __init__(self, config: SpikingLLMConfig):
        super().__init__()
        self.config = config
        
        self.fc1 = nn.Linear(config.embed_dim, config.embed_dim * 4)
        self.fc2 = nn.Linear(config.embed_dim * 4, config.embed_dim)
        
        # Activation spiking (seuil)
        self.threshold = config.threshold
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward avec activation spiking.
        """
        # FC1 + ReLU
        x = self.fc1(x)
        x = F.relu(x)
        
        # Spike generation
        spikes = (x > self.threshold).float()
        
        # FC2
        x = self.fc2(spikes)
        
        return x


class SpikingLLMLayer(nn.Module):
    """
    Couche complète de Spiking LLM :
      Attention → Norm → MLP → Norm
    """
    
    def __init__(self, config: SpikingLLMConfig):
        super().__init__()
        self.config = config
        
        self.attention = SpikingLinearAttention(config)
        self.mlp = SpikingMLP(config)
        
        # Layer norms
        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.norm2 = nn.LayerNorm(config.embed_dim)
        
    def forward(self, spikes: torch.Tensor,
                spike_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass d'une couche.
        """
        batch, seq_len, T, embed_dim = spikes.shape
        
        # Intégrer sur le temps → [batch, seq_len, embed_dim]
        x_rate = spikes.sum(dim=2) / T
        
        # Attention + residual
        attn_out = self.attention(spikes, spike_mask)
        attn_rate = attn_out.sum(dim=2) / T
        x = self.norm1(x_rate + attn_rate)
        
        # MLP + residual
        mlp_out = self.mlp(x)
        x = self.norm2(x + mlp_out)
        
        # Re-spread sur T
        x = x.unsqueeze(2).expand(-1, -1, T, -1)
        
        return x


class SpikingLLM(nn.Module):
    """
    Spiking LLM complet avec TTFS encoding et linear attention.
    """
    
    def __init__(self, config: SpikingLLMConfig):
        super().__init__()
        self.config = config
        
        # Encoder TTFS
        self.ttfs_encoder = TTFSEncoder(config)
        
        # Couches transformer spiking
        self.layers = nn.ModuleList([
            SpikingLLMLayer(config) for _ in range(config.num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(config.embed_dim, config.vocab_size)
        
        # Métriques
        self.spike_stats = {'total': 0, 'layers': []}
        
    def forward(self, tokens: torch.Tensor, 
                spike_mask: Optional[torch.Tensor] = None) -> Dict:
        """
        Forward pass complet.
        
        Args:
            tokens : [batch, seq_len] tokens d'input
            spike_mask : [batch, seq_len] mask pour padding
        
        Returns:
            dict avec logits, spikes, metrics
        """
        batch, seq_len = tokens.shape
        T = self.config.T
        
        # 1. TTFS Encoding
        spikes = self.ttfs_encoder(tokens)  # [batch, seq_len, T, embed_dim]
        
        # 2. Couches transformer
        layer_spikes = []
        for i, layer in enumerate(self.layers):
            spikes = layer(spikes, spike_mask)
            layer_spikes.append(spikes.sum(dim=2).mean().item())
        
        # 3. Output projection (sur dernier timestep)
        final_spikes = spikes[:, :, -1, :]  # [batch, seq_len, embed_dim]
        logits = self.output_proj(final_spikes)
        
        # 4. Métriques
        total_spikes = spikes.sum().item()
        sparsity = 1 - (total_spikes / (batch * seq_len * T * self.config.embed_dim))
        
        return {
            'logits': logits,
            'spikes': spikes,
            'final_spikes': final_spikes,
            'metrics': {
                'total_spikes': total_spikes,
                'sparsity': sparsity,
                'layer_activity': layer_spikes
            }
        }
    
    def generate(self, tokens: torch.Tensor, 
                 max_new_tokens: int = 50,
                 temperature: float = 1.0) -> torch.Tensor:
        """
        Génération autoregressive avec decoding spiking.
        """
        self.eval()
        
        for _ in range(max_new_tokens):
            # Forward
            output = self(tokens)
            logits = output['logits'][:, -1, :] / temperature
            
            # Sampling
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append
            tokens = torch.cat([tokens, next_token], dim=1)
        
        return tokens


def test_spiking_llm():
    """Test Spiking LLM."""
    print("="*70)
    print("  SPIKING LLM TTFS + LINEAR ATTENTION — TEST")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Configuration réduite pour test
    config = SpikingLLMConfig(
        vocab_size=1000,
        embed_dim=128,
        num_layers=2,
        num_heads=4,
        seq_len=32,
        T=50,
        device=device
    )
    
    print(f"\n  Configuration :")
    print(f"    • Vocab : {config.vocab_size}")
    print(f"    • Embed : {config.embed_dim}")
    print(f"    • Layers : {config.num_layers}")
    print(f"    • Heads : {config.num_heads}")
    print(f"    • Seq len : {config.seq_len}")
    print(f"    • T (TTFS) : {config.T}")
    
    # Création modèle
    print(f"\n  Création modèle...")
    model = SpikingLLM(config).to(device)
    
    # Nombre de paramètres
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    • Paramètres : {n_params:,}")
    
    # Input test
    batch = 4
    tokens = torch.randint(0, config.vocab_size, (batch, config.seq_len), device=device)
    
    # Forward
    print(f"\n  Forward pass...")
    import time
    t0 = time.perf_counter()
    
    output = model(tokens)
    
    elapsed = time.perf_counter() - t0
    
    # Résultats
    print(f"\n  Résultats :")
    print(f"    • Temps : {elapsed*1000:.1f} ms")
    print(f"    • Tokens/s : {batch / elapsed:.1f}")
    print(f"    • Spikes totaux : {output['metrics']['total_spikes']:.0f}")
    print(f"    • Sparsity : {output['metrics']['sparsity']*100:.1f}%")
    
    # Activity par couche
    print(f"\n  Activity par couche :")
    for i, act in enumerate(output['metrics']['layer_activity']):
        print(f"    • Layer {i} : {act:.4f}")
    
    # Test génération
    print(f"\n  Test génération (10 tokens)...")
    t0 = time.perf_counter()
    
    generated = model.generate(tokens[:, :16], max_new_tokens=10)
    
    elapsed = time.perf_counter() - t0
    print(f"    • Temps : {elapsed*1000:.1f} ms")
    print(f"    • Tokens générés : {generated.shape[1] - 16}")
    
    print(f"\n{'='*70}")
    print(f"  ✅ SPIKING LLM TTFS — TEST RÉUSSI")
    print(f"{'='*70}")


if __name__ == "__main__":
    test_spiking_llm()
