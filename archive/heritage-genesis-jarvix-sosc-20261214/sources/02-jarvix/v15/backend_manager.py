#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — BACKEND MANAGER (CPU/GPU Auto)                                     ║
║  Gestion automatique des backends de calcul                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import torch
from typing import Dict, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum


class BackendType(Enum):
    """Types de backends supportés."""
    NUMPY = "numpy"
    TORCH_CPU = "torch_cpu"
    TORCH_CUDA = "torch_cuda"
    CUPY = "cupy"  # Optionnel


@dataclass
class BackendConfig:
    """Configuration du Backend Manager."""
    # Préférences
    preferred_backend: BackendType = BackendType.TORCH_CUDA
    
    # Seuils de bascule
    numpy_max_neurons: int = 256      # Au-delà → GPU
    gpu_min_neurons: int = 128        # En-dessous → CPU
    
    # Performance targets
    target_latency_ms: float = 10.0
    latency_tolerance: float = 5.0
    
    # Hardware
    use_cuda_if_available: bool = True
    cuda_device_id: int = 0
    
    # Fallback
    fallback_chain: bool = True       # CUDA → CPU → NumPy


class BackendManager:
    """
    Gestionnaire automatique de backends (CPU/GPU).
    
    Caractéristiques :
      • Détection automatique du hardware
      • Bascule CPU ↔ GPU selon la taille
      • Fallback chain en cas d'erreur
      • Monitoring des performances
    """
    
    def __init__(self, config: Optional[BackendConfig] = None):
        self.config = config or BackendConfig()
        
        # Backend actuel
        self.current_backend = self._detect_best_backend()
        
        # Statistiques de performance
        self.perf_stats = {
            'total_operations': 0,
            'gpu_operations': 0,
            'cpu_operations': 0,
            'fallback_count': 0,
            'avg_latency_ms': 0.0
        }
        
        # Cache des devices
        self._cuda_available = None
        self._cupy_available = None
        
    def _detect_best_backend(self) -> BackendType:
        """Détecte le meilleur backend disponible."""
        # Vérifier CUDA
        if self.config.use_cuda_if_available and torch.cuda.is_available():
            try:
                # Test rapide
                torch.cuda.device(self.config.cuda_device_id)
                torch.ones(1).cuda()
                return BackendType.TORCH_CUDA
            except Exception:
                pass
        
        # Fallback CPU
        return BackendType.TORCH_CPU
    
    @property
    def device(self) -> str:
        """Retourne le device actuel."""
        if self.current_backend == BackendType.TORCH_CUDA:
            return f'cuda:{self.config.cuda_device_id}'
        return 'cpu'
    
    @property
    def is_gpu(self) -> bool:
        """Vérifie si on utilise le GPU."""
        return self.current_backend == BackendType.TORCH_CUDA
    
    def should_use_gpu(self, n_neurons: int) -> bool:
        """
        Décide si on doit utiliser le GPU.
        
        Args :
            n_neurons : Nombre de neurones
            
        Returns :
            use_gpu : True si GPU recommandé
        """
        if n_neurons >= self.config.numpy_max_neurons:
            return True
        if n_neurons < self.config.gpu_min_neurons:
            return False
        return self.is_gpu
    
    def auto_backend(self, n_neurons: int) -> BackendType:
        """
        Sélectionne automatiquement le backend selon la taille.
        
        Args :
            n_neurons : Nombre de neurones
            
        Returns :
            backend : Backend recommandé
        """
        if self.should_use_gpu(n_neurons) and self.current_backend != BackendType.NUMPY:
            return self.current_backend
        return BackendType.NUMPY
    
    def to_tensor(self, array: np.ndarray, 
                  backend: BackendType = None) -> Any:
        """
        Convertit un array numpy vers le backend actuel.
        
        Args :
            array : Array numpy
            backend : Backend cible
            
        Returns :
            tensor : Tensor dans le backend cible
        """
        backend = backend or self.current_backend
        
        if backend == BackendType.TORCH_CUDA:
            return torch.tensor(array, device=self.device, dtype=torch.float32)
        elif backend == BackendType.TORCH_CPU:
            return torch.tensor(array, device='cpu', dtype=torch.float32)
        else:  # NUMPY
            return array
    
    def from_tensor(self, tensor: Any) -> np.ndarray:
        """
        Convertit un tensor vers numpy.
        
        Args :
            tensor : Tensor (torch ou cupy)
            
        Returns :
            array : Array numpy
        """
        if isinstance(tensor, torch.Tensor):
            if tensor.is_cuda:
                return tensor.cpu().numpy()
            return tensor.numpy()
        elif hasattr(tensor, 'get'):  # CuPy
            return tensor.get()
        else:  # Déjà numpy
            return tensor
    
    def matmul(self, A: Any, B: Any, 
               backend: BackendType = None) -> Any:
        """
        Multiplication matricielle avec fallback.
        
        Args :
            A : Matrice A
            B : Matrice B
            backend : Backend cible
            
        Returns :
            C = A @ B
        """
        backend = backend or self.current_backend
        self.perf_stats['total_operations'] += 1
        
        try:
            if backend == BackendType.TORCH_CUDA:
                self.perf_stats['gpu_operations'] += 1
                return torch.matmul(A, B)
            elif backend == BackendType.TORCH_CPU:
                self.perf_stats['cpu_operations'] += 1
                return torch.matmul(A, B)
            else:  # NUMPY
                self.perf_stats['cpu_operations'] += 1
                return np.matmul(A, B)
                
        except Exception as e:
            # Fallback chain
            if self.config.fallback_chain:
                self.perf_stats['fallback_count'] += 1
                return self._fallback_matmul(A, B)
            raise e
    
    def _fallback_matmul(self, A: Any, B: Any) -> Any:
        """Fallback en cas d'erreur."""
        # CUDA → CPU
        if self.current_backend == BackendType.TORCH_CUDA:
            try:
                A_cpu = A.cpu() if isinstance(A, torch.Tensor) else A
                B_cpu = B.cpu() if isinstance(B, torch.Tensor) else B
                return torch.matmul(A_cpu, B_cpu)
            except Exception:
                pass
        
        # Torch → NumPy
        try:
            A_np = self.from_tensor(A) if isinstance(A, torch.Tensor) else A
            B_np = self.from_tensor(B) if isinstance(B, torch.Tensor) else B
            return np.matmul(A_np, B_np)
        except Exception as e:
            raise RuntimeError(f"Matmul fallback failed: {e}")
    
    def eigenvalues(self, matrix: Any, k: int = None) -> Any:
        """
        Calcule les valeurs propres (top k).
        
        Args :
            matrix : Matrice carrée
            k : Nombre de valeurs propres (top k)
            
        Returns :
            eigenvalues : Valeurs propres
        """
        try:
            if isinstance(matrix, torch.Tensor):
                if matrix.is_cuda:
                    # GPU : power iteration pour top k
                    if k is None:
                        k = matrix.shape[0]
                    return self._power_iteration(matrix, k)
                else:
                    # CPU : numpy via torch
                    eigvals = torch.linalg.eigvals(matrix)
                    if k is not None:
                        eigvals = eigvals[:k]
                    return eigvals
            else:  # NumPy
                eigvals = np.linalg.eigvals(matrix)
                if k is not None:
                    eigvals = eigvals[:k]
                return eigvals
        except Exception:
            # Fallback numpy
            matrix_np = self.from_tensor(matrix) if isinstance(matrix, torch.Tensor) else matrix
            return np.linalg.eigvals(matrix_np)
    
    def _power_iteration(self, matrix: torch.Tensor, 
                         k: int = 1, n_iter: int = 100) -> torch.Tensor:
        """
        Power iteration pour top k valeurs propres (GPU-friendly).
        
        Args :
            matrix : Matrice carrée
            k : Nombre de valeurs propres
            n_iter : Nombre d'itérations
            
        Returns :
            eigenvalues : Top k valeurs propres
        """
        n = matrix.shape[0]
        eigenvalues = []
        
        A = matrix.clone()
        
        for _ in range(k):
            # Vecteur aléatoire
            v = torch.randn(n, 1, device=matrix.device)
            
            # Power iteration
            for _ in range(n_iter):
                v = A @ v
                v = v / (torch.norm(v) + 1e-10)
            
            # Valeur propre (Rayleigh quotient)
            Av = A @ v
            eigenvalue = torch.dot(v.flatten(), Av.flatten()) / torch.dot(v.flatten(), v.flatten())
            eigenvalues.append(eigenvalue)
            
            # Déflation
            A = A - eigenvalue * (v @ v.T)
        
        return torch.tensor(eigenvalues)
    
    def spectral_norm(self, matrix: Any) -> float:
        """
        Calcule la norme spectrale (rayon spectral).
        
        Args :
            matrix : Matrice
            
        Returns :
            rho : Rayon spectral
        """
        try:
            if isinstance(matrix, torch.Tensor):
                # Power iteration
                n = matrix.shape[0]
                v = torch.randn(n, 1, device=matrix.device)
                
                for _ in range(100):
                    v = matrix @ v
                    v = v / (torch.norm(v) + 1e-10)
                
                rho = torch.norm(matrix @ v).item()
                return rho
            else:  # NumPy
                n = matrix.shape[0]
                v = np.random.randn(n, 1)
                
                for _ in range(100):
                    v = matrix @ v
                    v = v / (np.linalg.norm(v) + 1e-10)
                
                return float(np.linalg.norm(matrix @ v))
        except Exception:
            # Fallback : valeurs propres
            eigvals = self.eigenvalues(matrix)
            if isinstance(eigvals, torch.Tensor):
                return float(torch.max(torch.abs(eigvals)))
            return float(np.max(np.abs(eigvals)))
    
    def normalize_spectral(self, matrix: Any, 
                           target: float = 1.04) -> Any:
        """
        Normalisation spectrale.
        
        Args :
            matrix : Matrice à normaliser
            target : Rayon spectral cible
            
        Returns :
            matrix_normalized : Matrice normalisée
        """
        rho = self.spectral_norm(matrix)
        
        if rho > 1e-8:
            if isinstance(matrix, torch.Tensor):
                return matrix * (target / rho)
            else:
                return matrix * (target / rho)
        return matrix
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne les statistiques du backend."""
        return {
            'current_backend': self.current_backend.value,
            'device': self.device,
            'is_gpu': self.is_gpu,
            'cuda_available': torch.cuda.is_available(),
            'perf_stats': self.perf_stats
        }
    
    def benchmark_matmul(self, N: int = 1024, 
                         iterations: int = 100) -> Dict[str, float]:
        """
        Benchmark de multiplication matricielle.
        
        Args :
            N : Taille de matrice
            iterations : Nombre d'itérations
            
        Returns :
            results : Résultats du benchmark
        """
        import time
        
        results = {}
        
        # CPU (NumPy)
        A_np = np.random.randn(N, N)
        B_np = np.random.randn(N, N)
        
        start = time.perf_counter()
        for _ in range(iterations):
            C_np = np.matmul(A_np, B_np)
        elapsed_np = (time.perf_counter() - start) / iterations * 1000
        
        results['numpy_ms'] = elapsed_np
        
        # CPU (PyTorch)
        A_torch = torch.randn(N, N)
        B_torch = torch.randn(N, N)
        
        start = time.perf_counter()
        for _ in range(iterations):
            C_torch = torch.matmul(A_torch, B_torch)
        elapsed_torch = (time.perf_counter() - start) / iterations * 1000
        
        results['torch_cpu_ms'] = elapsed_torch
        
        # GPU (si disponible)
        if torch.cuda.is_available():
            A_cuda = A_torch.cuda()
            B_cuda = B_torch.cuda()
            
            # Warmup
            torch.matmul(A_cuda, B_cuda)
            
            start = time.perf_counter()
            for _ in range(iterations):
                C_cuda = torch.matmul(A_cuda, B_cuda)
            elapsed_cuda = (time.perf_counter() - start) / iterations * 1000
            
            results['torch_cuda_ms'] = elapsed_cuda
            results['gpu_speedup'] = elapsed_torch / elapsed_cuda if elapsed_cuda > 0 else 0
        else:
            results['torch_cuda_ms'] = None
            results['gpu_speedup'] = None
        
        return results
    
    def reset(self):
        """Réinitialise le backend."""
        self.current_backend = self._detect_best_backend()
        self.perf_stats = {
            'total_operations': 0,
            'gpu_operations': 0,
            'cpu_operations': 0,
            'fallback_count': 0,
            'avg_latency_ms': 0.0
        }


# ============================================================================
# TESTS
# ============================================================================

def run_tests():
    """Tests du Backend Manager."""
    print("\n" + "="*70)
    print("  JARVIX — Tests Backend Manager")
    print("="*70)
    
    p = t = 0
    
    def test(nom, ok, info=""):
        nonlocal p, t
        t += 1
        p += ok
        status = "[OK]" if ok else "[FAIL]"
        print(f"  {status} {nom}" + (f" ({info})" if info else ""))
    
    # T1 : Création
    try:
        backend = BackendManager(BackendConfig())
        test("T1 Création BackendManager", True)
        test("T2 Backend détecté", backend.current_backend is not None)
    except Exception as e:
        test("T1-T2 Création", False, str(e))
        return p == t
    
    # T2 : Device
    try:
        device = backend.device
        test("T3 Device", device in ['cpu', 'cuda:0'])
        test("T4 is_gpu", isinstance(backend.is_gpu, bool))
    except Exception as e:
        test("T3-T4 Device", False, str(e))
    
    # T3 : Should use GPU
    try:
        use_gpu_small = backend.should_use_gpu(64)
        use_gpu_large = backend.should_use_gpu(1024)
        test("T5 Should use GPU (small)", isinstance(use_gpu_small, bool))
        test("T6 Should use GPU (large)", isinstance(use_gpu_large, bool))
    except Exception as e:
        test("T5-T6 Should use GPU", False, str(e))
    
    # T4 : To/From tensor
    try:
        array = np.random.randn(10, 10)
        tensor = backend.to_tensor(array)
        test("T7 To tensor", tensor is not None)
        
        array_back = backend.from_tensor(tensor)
        test("T8 From tensor", array_back.shape == array.shape)
    except Exception as e:
        test("T7-T8 Tensor conversion", False, str(e))
    
    # T5 : Matmul
    try:
        A = np.random.randn(32, 32)
        B = np.random.randn(32, 32)
        C = backend.matmul(A, B)
        test("T9 Matmul", C.shape == (32, 32))
    except Exception as e:
        test("T9 Matmul", False, str(e))
    
    # T6 : Spectral norm
    try:
        M = np.random.randn(32, 32) * 0.1
        rho = backend.spectral_norm(M)
        test("T10 Spectral norm", rho > 0)
    except Exception as e:
        test("T10 Spectral norm", False, str(e))
    
    # T7 : Normalize spectral
    try:
        M_normalized = backend.normalize_spectral(M, target=1.04)
        rho_after = backend.spectral_norm(M_normalized)
        test("T11 Normalize spectral", 0.9 < rho_after < 1.2)
    except Exception as e:
        test("T11 Normalize spectral", False, str(e))
    
    # T8 : Statistics
    try:
        stats = backend.get_statistics()
        test("T12 Statistics", 'current_backend' in stats)
        test("T13 Total operations", stats['perf_stats']['total_operations'] > 0)
    except Exception as e:
        test("T12-T13 Statistics", False, str(e))
    
    # T9 : Reset
    try:
        backend.reset()
        test("T14 Reset", backend.perf_stats['total_operations'] == 0)
    except Exception as e:
        test("T14 Reset", False, str(e))
    
    # T10 : Benchmark (optionnel)
    try:
        results = backend.benchmark_matmul(N=256, iterations=10)
        test("T15 Benchmark", 'numpy_ms' in results)
        test("T16 Benchmark result", results['numpy_ms'] > 0)
    except Exception as e:
        test("T15-T16 Benchmark", False, str(e))
    
    print(f"\n  {p}/{t} tests passés\n")
    return p == t


if __name__ == "__main__":
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
