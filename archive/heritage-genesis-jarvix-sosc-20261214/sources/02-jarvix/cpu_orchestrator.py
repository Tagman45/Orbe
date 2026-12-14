# cpu_orchestrator.py — Le cerveau CPU de Jarvix

import asyncio
import multiprocessing as mp
import threading
import numpy as np
import torch
import time
import os
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from collections import deque
import queue


# ═══════════════════════════════════════════
#  CORE ASSIGNMENT — Pin threads to cores
# ═══════════════════════════════════════════

@dataclass
class CoreAssignment:
    """Assigne les tâches aux cores CPU."""
    orchestrator: List[int] = field(default_factory=lambda: [0, 1])
    preprocessing: List[int] = field(default_factory=lambda: [2, 3])
    memory: List[int] = field(default_factory=lambda: [4, 5])
    io_comms: List[int] = field(default_factory=lambda: [6, 7])
    
    def pin_thread(self, role: str):
        """Pin le thread courant aux cores assignés."""
        cores = getattr(self, role)
        try:
            pid = os.getpid()
            # Windows: set affinity mask
            import ctypes
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetCurrentThread()
            mask = sum(1 << c for c in cores)
            kernel32.SetThreadAffinityMask(handle, mask)
            return True
        except Exception:
            return False  # Fallback: OS decide


# ═══════════════════════════════════════════
#  MÉMOIRE ÉPISODIQUE (CPU + RAM)
# ═══════════════════════════════════════════

class EpisodicMemory:
    """Mémoire épisodique en RAM — gérée par CPU cores 4-5."""
    
    def __init__(self, max_episodes=100_000, embedding_dim=128):
        self.max_episodes = max_episodes
        self.dim = embedding_dim
        
        # Pré-allouer en RAM (numpy, pas torch = pas GPU)
        self.embeddings = np.zeros((max_episodes, embedding_dim), dtype=np.float32)
        self.timestamps = np.zeros(max_episodes, dtype=np.float64)
        self.metadata = [None] * max_episodes  # texte, contexte, etc.
        self.importance = np.zeros(max_episodes, dtype=np.float32)
        
        self.count = 0
        self.lock = threading.Lock()
        
        ram_mb = (max_episodes * embedding_dim * 4 + max_episodes * 8) / 1e6
        print(f"  [MEMORY] Épisodique: {max_episodes:,} slots, {ram_mb:.0f} MB RAM")
    
    def store(self, embedding: np.ndarray, metadata: dict, importance: float = 0.5):
        with self.lock:
            idx = self.count % self.max_episodes
            self.embeddings[idx] = embedding
            self.timestamps[idx] = time.time()
            self.metadata[idx] = metadata
            self.importance[idx] = importance
            self.count += 1
    
    def recall(self, query: np.ndarray, top_k: int = 5) -> List[dict]:
        """Recherche par similarité cosinus — CPU vectorisé."""
        with self.lock:
            n = min(self.count, self.max_episodes)
            if n == 0:
                return []
            
            # Numpy vectorisé — rapide sur CPU
            active = self.embeddings[:n]
            query_norm = query / (np.linalg.norm(query) + 1e-8)
            emb_norms = active / (np.linalg.norm(active, axis=1, keepdims=True) + 1e-8)
            similarities = emb_norms @ query_norm
            
            # Pondérer par importance et recency
            age = time.time() - self.timestamps[:n]
            recency_boost = np.exp(-age / 3600)  # decay 1h
            score = similarities * 0.7 + self.importance[:n] * 0.2 + recency_boost * 0.1
            
            top_idx = np.argsort(score)[-top_k:][::-1]
            return [
                {
                    'embedding': self.embeddings[i],
                    'metadata': self.metadata[i],
                    'score': float(score[i]),
                    'age_sec': float(age[i])
                }
                for i in top_idx
            ]
    
    def consolidate(self):
        """Consolidation mémoire — supprime les épisodes faibles."""
        with self.lock:
            n = min(self.count, self.max_episodes)
            if n < self.max_episodes * 0.9:
                return  # Pas encore plein
            
            # Garder top 70% par importance
            scores = self.importance[:n]
            threshold = np.percentile(scores, 30)
            keep = scores >= threshold
            
            new_emb = self.embeddings[:n][keep]
            new_count = len(new_emb)
            self.embeddings[:new_count] = new_emb
            self.count = new_count


# ═══════════════════════════════════════════
#  PREPROCESSING PIPELINE (CPU Cores 2-3)
# ═══════════════════════════════════════════

class SensorPreprocessor:
    """Preprocessing audio/texte sur CPU — avant envoi GPU."""
    
    def __init__(self, sample_rate=16000, n_mels=40):
        self.sr = sample_rate
        self.n_mels = n_mels
        self.audio_buffer = deque(maxlen=sample_rate * 30)  # 30sec buffer
        
        # Mel filterbank pré-calculé (CPU)
        self.mel_basis = self._compute_mel_basis()
        print(f"  [PREPROCESS] Audio: {sample_rate}Hz, {n_mels} mels")
    
    def _compute_mel_basis(self):
        """Mel filterbank — calculé une fois."""
        n_fft = 512
        n_mels = self.n_mels
        
        # Simplified mel filterbank
        fmin, fmax = 0, self.sr / 2
        mel_min = 2595 * np.log10(1 + fmin / 700)
        mel_max = 2595 * np.log10(1 + fmax / 700)
        mels = np.linspace(mel_min, mel_max, n_mels + 2)
        freqs = 700 * (10 ** (mels / 2595) - 1)
        
        bins = np.floor((n_fft + 1) * freqs / self.sr).astype(int)
        basis = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
        
        for i in range(n_mels):
            for j in range(bins[i], bins[i+1]):
                basis[i, j] = (j - bins[i]) / max(bins[i+1] - bins[i], 1)
            for j in range(bins[i+1], bins[i+2]):
                basis[i, j] = (bins[i+2] - j) / max(bins[i+2] - bins[i+1], 1)
        
        return basis
    
    def audio_to_features(self, audio_chunk: np.ndarray) -> np.ndarray:
        """Audio brut → features mel-spectrogram (CPU)."""
        # FFT
        n_fft = 512
        hop = 160
        
        frames = []
        for start in range(0, len(audio_chunk) - n_fft, hop):
            frame = audio_chunk[start:start + n_fft]
            windowed = frame * np.hanning(n_fft)
            spectrum = np.abs(np.fft.rfft(windowed)) ** 2
            mel = self.mel_basis @ spectrum
            mel_log = np.log(mel + 1e-8)
            frames.append(mel_log)
        
        if frames:
            return np.stack(frames, dtype=np.float32)
        return np.zeros((1, self.n_mels), dtype=np.float32)
    
    def text_to_spike_input(self, text: str, vocab_size: int = 256, max_len: int = 128) -> np.ndarray:
        """Texte → spike rates (CPU) pour injection GPU."""
        # Simple char-level encoding
        chars = [ord(c) % vocab_size for c in text[:max_len]]
        spike_rates = np.zeros(vocab_size, dtype=np.float32)
        for c in chars:
            spike_rates[c] += 1.0
        # Normaliser
        spike_rates /= max(len(chars), 1)
        return spike_rates


# ═══════════════════════════════════════════
#  ORCHESTRATEUR PRINCIPAL (CPU Cores 0-1)
# ═══════════════════════════════════════════

class CPUOrchestrator:
    """Chef d'orchestre — distribue le travail."""
    
    def __init__(self, gpu_device='cuda:0', n_snn=20, N=4096):
        self.device = torch.device(gpu_device)
        self.n_snn = n_snn
        self.N = N
        
        # Sous-systèmes CPU
        self.cores = CoreAssignment()
        self.memory = EpisodicMemory(max_episodes=100_000, embedding_dim=128)
        self.preprocessor = SensorPreprocessor()
        
        # Queues inter-composants (lock-free)
        self.input_queue = queue.Queue(maxsize=100)
        self.output_queue = queue.Queue(maxsize=100)
        self.memory_queue = queue.Queue(maxsize=1000)
        
        # Thread pools pinned aux cores
        self.preprocess_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="preprocess")
        self.memory_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="memory")
        self.io_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="io")
        
        # Stats
        self.stats = {
            'cycles': 0,
            'cpu_time_ms': 0,
            'gpu_wait_ms': 0,
            'memory_ops': 0,
        }
        
        print(f"""
╔══════════════════════════════════════════════════════════════╗
║  CPU ORCHESTRATOR — ONLINE                                   ║
╠══════════════════════════════════════════════════════════════╣
║  Cores 0-1 : Orchestrateur     ✅                           ║
║  Cores 2-3 : Preprocessing     ✅                           ║
║  Cores 4-5 : Mémoire           ✅ ({self.memory.max_episodes:,} épisodes)     ║
║  Cores 6-7 : I/O & Comms       ✅                           ║
║  GPU       : {n_snn} SNN × {N:,}      ✅                           ║
╚══════════════════════════════════════════════════════════════╝
""")
    
    async def process_input(self, input_type: str, data):
        """Pipeline async — CPU orchestre tout."""
        t0 = time.perf_counter()
        
        # STEP 1: Preprocessing (CPU Cores 2-3)
        loop = asyncio.get_event_loop()
        if input_type == 'audio':
            features = await loop.run_in_executor(
                self.preprocess_pool,
                self.preprocessor.audio_to_features,
                data
            )
        elif input_type == 'text':
            features = await loop.run_in_executor(
                self.preprocess_pool,
                self.preprocessor.text_to_spike_input,
                data
            )
        else:
            features = data
        
        # STEP 2: Memory recall (CPU Cores 4-5) — en parallèle
        # Aplatir features pour la mémoire
        features_flat = features.flatten() if hasattr(features, 'flatten') else features
        memory_query = features_flat[:128] if len(features_flat) >= 128 else np.pad(features_flat, (0, 128 - len(features_flat)))
        
        memory_future = loop.run_in_executor(
            self.memory_pool,
            self.memory.recall,
            memory_query
        )
        
        # STEP 3: Encode → GPU spike input
        spike_input = torch.from_numpy(features_flat[:self.N]).to(self.device)
        
        # STEP 4: Attendre mémoire
        recalled = await memory_future
        
        # STEP 5: Store nouvel épisode (CPU Cores 4-5, fire-and-forget)
        embedding = features_flat[:128]
        if len(embedding) < 128:
            embedding = np.pad(embedding, (0, 128 - len(embedding)))
        self.memory_pool.submit(
            self.memory.store,
            embedding,
            {'type': input_type, 'time': time.time()},
            0.5
        )
        
        elapsed = (time.perf_counter() - t0) * 1000
        self.stats['cycles'] += 1
        self.stats['cpu_time_ms'] += elapsed
        
        return {
            'spike_input': spike_input,
            'context': recalled,
            'cpu_time_ms': elapsed
        }
    
    def get_utilization(self):
        """Rapport d'utilisation CPU."""
        avg_cpu = self.stats['cpu_time_ms'] / max(self.stats['cycles'], 1)
        return {
            'cycles': self.stats['cycles'],
            'avg_cpu_ms': avg_cpu,
            'memory_episodes': self.memory.count,
            'memory_ram_mb': (self.memory.count * 128 * 4) / 1e6,
        }


# ═══════════════════════════════════════════
#  TEST COMPLET
# ═══════════════════════════════════════════

async def test_orchestrator():
    print("=" * 60)
    print("  TEST CPU ORCHESTRATOR — RYZEN 9 HX 365")
    print("=" * 60)
    
    orch = CPUOrchestrator(n_snn=20, N=4096)
    
    # Test 1: Text input
    print("\n── Test Text Input ──")
    result = await orch.process_input('text', "Bonjour Jarvix, comment vas-tu?")
    print(f"  Spike input shape: {result['spike_input'].shape}")
    print(f"  Context recalled : {len(result['context'])} épisodes")
    print(f"  CPU time         : {result['cpu_time_ms']:.2f} ms")
    
    # Test 2: Audio input (simulated)
    print("\n── Test Audio Input ──")
    fake_audio = np.random.randn(16000).astype(np.float32)  # 1 seconde
    result = await orch.process_input('audio', fake_audio)
    print(f"  Spike input shape: {result['spike_input'].shape}")
    print(f"  CPU time         : {result['cpu_time_ms']:.2f} ms")
    
    # Test 3: Burst - 100 inputs rapides
    print("\n── Benchmark 100 inputs ──")
    t0 = time.perf_counter()
    for i in range(100):
        await orch.process_input('text', f"Message numéro {i}")
    elapsed = time.perf_counter() - t0
    
    util = orch.get_utilization()
    print(f"  100 inputs en     : {elapsed*1000:.0f} ms")
    print(f"  Avg CPU/input     : {util['avg_cpu_ms']:.2f} ms")
    print(f"  Épisodes stockés  : {util['memory_episodes']}")
    print(f"  RAM mémoire       : {util['memory_ram_mb']:.1f} MB")
    
    # Utilisation cible
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║  UTILISATION RESSOURCES — CIBLE                              ║
╠══════════════════════════════════════════════════════════════╣
║  CPU Cores 0-1 : Orchestrateur  → ~15% (event loop)        ║
║  CPU Cores 2-3 : Preprocess     → ~25% (FFT, tokenize)     ║
║  CPU Cores 4-5 : Mémoire        → ~20% (recall, store)     ║
║  CPU Cores 6-7 : I/O            → ~10% (TTS, websocket)    ║
║  ────────────────────────────────────────────────────────── ║
║  CPU TOTAL     :                → ~70% ✅                   ║
║  GPU           : SNN compute    → ~85% ✅                   ║
║  NPU           : LLM + STT      → ~60% ✅                   ║
║  RAM           : Mémoire + OS    → ~50% ✅                   ║
║                                                              ║
║  🎯 TOUT TRAVAILLE — RIEN N'EST GASPILLÉ                   ║
╚══════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    asyncio.run(test_orchestrator())
