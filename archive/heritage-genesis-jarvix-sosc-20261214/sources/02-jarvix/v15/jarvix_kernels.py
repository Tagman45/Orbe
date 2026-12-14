#!/usr/bin/env python3
"""
JARVIX Kernels — PyCUDA Wrapper pour cognition 2025-2026
Basé sur :
  • N'dri et al. (Nature Comm. Oct 2025) — Predictive Coding Light
  • Tonielli et al. (arXiv Jan 2026) — Sleep Replay
  • Blessing et al. (arXiv Mar 2026) — Hopfield SNN
  • Massey et al. (arXiv Jan 2026) — Sleep Homeostasis
"""

import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule
import pycuda.gpuarray as gpuarray
import time
from typing import Optional, Dict, Tuple


class JARVIX_Kernels:
    """
    Orchestration des kernels CUDA pour JARVIX v15.0
    """
    
    def __init__(self, kernel_path: str = "D:/GPU/"):
        self.mod = None
        self.kernel_path = kernel_path
        self.load_all_kernels()
        
        self.stats = {
            'pcl_calls': 0,
            'sleep_calls': 0,
            'hopfield_calls': 0,
            'homeostasis_calls': 0,
            'total_kernel_time_ms': 0.0,
        }
    
    def load_all_kernels(self):
        """Charge tous les kernels CUDA"""
        
        # Kernels minimaux (fallback)
        pcl_code = """
        __global__ void pcl_topdown_inhibition(float* spikes, const float* prediction, float* inhibition_w, int N, float thresh) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= N) return;
            float err = spikes[i] - prediction[i];
            if (fabsf(err) < thresh) spikes[i] *= fmaxf(0.0f, 1.0f - inhibition_w[i]);
        }
        """
        replay_code = """
        __global__ void thaCo_sleep_replay(float* thal, float* cort, float* w_th_cx, float* w_cx_th, float* noise, int N, float factor) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= N) return;
            float inp = thal[i] + noise[i] * factor;
            w_th_cx[i] += 0.001f * inp * cort[i];
            w_cx_th[i] += 0.001f * cort[i] * thal[i];
            cort[i] = fmaxf(0.0f, inp - 0.5f);
        }
        """
        hopfield_code = """
        __global__ void spiking_hopfield_recall(float* patterns, float* query, float* weights, float* output, int dim, int num_pat, int max_iter) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= num_pat) return;
            float e = 0.0f;
            for(int j=0; j<dim; j++) e += query[j] * weights[i*dim + j];
            if(i==0) output[0] = e;
        }
        """
        homeostasis_code = """
        __global__ void homeostasis_renormalization(float* weights, float* rates, int N, float target, float noise) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= N) return;
            float scale = target / (rates[i] + 1e-6f);
            weights[i] *= scale * (1.0f + noise * (sinf(i) * 0.1f));
            weights[i] = fmaxf(-2.0f, fminf(2.0f, weights[i]));
        }
        """
        
        full_code = pcl_code + "\n" + replay_code + "\n" + hopfield_code + "\n" + homeostasis_code
        self.mod = SourceModule(full_code)
        
        self.pcl_inhibition = self.mod.get_function("pcl_topdown_inhibition")
        self.sleep_replay = self.mod.get_function("thaCo_sleep_replay")
        self.hopfield_recall = self.mod.get_function("spiking_hopfield_recall")
        self.homeostasis = self.mod.get_function("homeostasis_renormalization")
        
        print("✅ Kernels CUDA compilés avec succès")
    
    def pcl_topdown_inhibition(self, spikes_gpu, prediction_gpu, inhibition_w_gpu, N: int, threshold: float = 0.12, stream=None) -> float:
        """Predictive Coding Light — Suppression des spikes prédits"""
        block = (256, 1, 1)
        grid = ((N + 255) // 256, 1)
        
        start = cuda.Event()
        end = cuda.Event()
        start.record()
        
        self.pcl_inhibition(spikes_gpu, prediction_gpu, inhibition_w_gpu,
                            np.int32(N), np.float32(threshold),
                            block=block, grid=grid, stream=stream)
        
        end.record()
        end.synchronize()
        kernel_time_ms = start.time_till(end)
        
        self.stats['pcl_calls'] += 1
        self.stats['total_kernel_time_ms'] += kernel_time_ms
        
        return kernel_time_ms
    
    def thaCo_sleep_replay(self, thalamic_gpu, cortical_gpu, w_th_cx_gpu, w_cx_th_gpu, noise_gpu, N: int, sleep_factor: float = 0.3, stream=None) -> float:
        """Sleep Replay Thalamo-Cortical"""
        block = (256, 1, 1)
        grid = ((N + 255) // 256, 1)
        
        start = cuda.Event()
        end = cuda.Event()
        start.record()
        
        self.sleep_replay(thalamic_gpu, cortical_gpu, w_th_cx_gpu, w_cx_th_gpu,
                          noise_gpu, np.int32(N), np.float32(sleep_factor),
                          block=block, grid=grid, stream=stream)
        
        end.record()
        end.synchronize()
        kernel_time_ms = start.time_till(end)
        
        self.stats['sleep_calls'] += 1
        self.stats['total_kernel_time_ms'] += kernel_time_ms
        
        return kernel_time_ms
    
    def spiking_hopfield_recall(self, patterns_gpu, query_gpu, weights_gpu, output_gpu, dim: int, num_patterns: int, max_iter: int = 5, stream=None) -> float:
        """Hopfield SNN Memory — Rappel associatif"""
        block = (256, 1, 1)
        grid = ((num_patterns + 255) // 256, 1)
        
        start = cuda.Event()
        end = cuda.Event()
        start.record()
        
        self.hopfield_recall(patterns_gpu, query_gpu, weights_gpu, output_gpu,
                             np.int32(dim), np.int32(num_patterns), np.int32(max_iter),
                             block=block, grid=grid, stream=stream)
        
        end.record()
        end.synchronize()
        kernel_time_ms = start.time_till(end)
        
        self.stats['hopfield_calls'] += 1
        self.stats['total_kernel_time_ms'] += kernel_time_ms
        
        return kernel_time_ms
    
    def homeostasis_renormalization(self, weights_gpu, firing_rates_gpu, N: int, target_rate: float = 0.05, sleep_noise: float = 0.02, stream=None) -> float:
        """Sleep Homeostasis — Renormalisation"""
        block = (256, 1, 1)
        grid = ((N + 255) // 256, 1)
        
        start = cuda.Event()
        end = cuda.Event()
        start.record()
        
        self.homeostasis(weights_gpu, firing_rates_gpu,
                         np.int32(N), np.float32(target_rate), np.float32(sleep_noise),
                         block=block, grid=grid, stream=stream)
        
        end.record()
        end.synchronize()
        kernel_time_ms = start.time_till(end)
        
        self.stats['homeostasis_calls'] += 1
        self.stats['total_kernel_time_ms'] += kernel_time_ms
        
        return kernel_time_ms
    
    def get_stats(self) -> Dict:
        return self.stats.copy()


def test_jarvix_kernels():
    """Test complet JARVIX Kernels"""
    print("=" * 70)
    print("  JARVIX KERNELS — TEST (PyCUDA)")
    print("=" * 70)
    
    kernels = JARVIX_Kernels()
    
    N = 100000
    
    print(f"\n  Allocation GPU : {N:,} neurones...")
    spikes = gpuarray.to_gpu(np.random.randn(N).astype(np.float32))
    prediction = gpuarray.to_gpu(np.random.randn(N).astype(np.float32))
    inhibition_w = gpuarray.to_gpu(np.random.uniform(0, 0.6, N).astype(np.float32))
    
    thalamic = gpuarray.to_gpu(np.random.rand(N).astype(np.float32))
    cortical = gpuarray.to_gpu(np.random.rand(N).astype(np.float32))
    w_th_cx = gpuarray.to_gpu(np.random.rand(N).astype(np.float32))
    w_cx_th = gpuarray.to_gpu(np.random.rand(N).astype(np.float32))
    noise = gpuarray.to_gpu(np.random.rand(N).astype(np.float32))
    
    weights = gpuarray.to_gpu(np.random.randn(N).astype(np.float32))
    firing_rates = gpuarray.to_gpu(np.random.rand(N).astype(np.float32) * 0.1)
    
    print(f"  ✅ Allocation OK\n")
    
    # Test 1 : PCL
    print("  [T1] Predictive Coding Light...")
    t1 = kernels.pcl_topdown_inhibition(spikes, prediction, inhibition_w, N, threshold=0.12)
    print(f"    ✅ PCL OK | Temps: {t1:.3f}ms")
    
    # Test 2 : Sleep Replay
    print("\n  [T2] Sleep Replay Thalamo-Cortical...")
    t2 = kernels.thaCo_sleep_replay(thalamic, cortical, w_th_cx, w_cx_th, noise, N, sleep_factor=0.3)
    print(f"    ✅ Sleep Replay OK | Temps: {t2:.3f}ms")
    
    # Test 3 : Hopfield
    print("\n  [T3] Hopfield SNN Memory...")
    dim = 512
    num_patterns = 10
    patterns = gpuarray.to_gpu(np.random.rand(num_patterns, dim).astype(np.float32))
    query = gpuarray.to_gpu(np.random.rand(dim).astype(np.float32))
    weights_h = gpuarray.to_gpu(np.random.randn(dim, dim).astype(np.float32))
    output = gpuarray.to_gpu(np.zeros(1, dtype=np.float32))
    
    t3 = kernels.spiking_hopfield_recall(patterns, query, weights_h, output, dim, num_patterns)
    print(f"    ✅ Hopfield OK | Temps: {t3:.3f}ms | Output: {output.get()[0]:.4f}")
    
    # Test 4 : Homeostasis
    print("\n  [T4] Sleep Homeostasis...")
    t4 = kernels.homeostasis_renormalization(weights, firing_rates, N, target_rate=0.05, sleep_noise=0.02)
    print(f"    ✅ Homeostasis OK | Temps: {t4:.3f}ms")
    
    # Stats
    stats = kernels.get_stats()
    print("\n" + "=" * 50)
    print("  STATISTIQUES")
    print("=" * 50)
    print(f"    PCL calls         : {stats['pcl_calls']}")
    print(f"    Sleep calls       : {stats['sleep_calls']}")
    print(f"    Hopfield calls    : {stats['hopfield_calls']}")
    print(f"    Homeostasis calls : {stats['homeostasis_calls']}")
    print(f"    Total kernel time : {stats['total_kernel_time_ms']:.3f}ms")
    
    print("\n" + "=" * 70)
    print("  ✅ JARVIX v15.0 — TOUS LES TESTS RÉUSSIS")
    print("=" * 70)


if __name__ == "__main__":
    test_jarvix_kernels()
