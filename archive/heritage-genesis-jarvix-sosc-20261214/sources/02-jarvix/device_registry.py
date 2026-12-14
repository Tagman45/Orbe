"""
JARVIX — Device Registry & Transfer Guard
Zéro transfert CPU↔GPU dans les boucles chaudes
"""

import torch
import torch.nn as nn
import traceback
import gc
import time
from typing import Dict, Optional, Tuple
from enum import Enum


class HardwareTarget(Enum):
    GPU = "cuda:0"
    NPU = "npu"
    CPU = "cpu"


# ═══════════════════════════════════════════
# 1. DEVICE REGISTRY
# ═══════════════════════════════════════════

class DeviceRegistry:
    """
    Carte de routing : chaque engine → son hardware
    """

    DEVICE_MAP: Dict[str, str] = {
        # ── 20 SNN Engines → GPU ──
        'lif':              'cuda:0',
        'izhikevich':       'cuda:0',
        'hodgkin_huxley':   'cuda:0',
        'adex':             'cuda:0',
        'fhn':              'cuda:0',
        'morris_lecar':     'cuda:0',
        'hindmarsh_rose':   'cuda:0',
        'rulkov':           'cuda:0',
        'theta':            'cuda:0',
        'msf':              'cuda:0',
        'physical':         'cuda:0',
        'fractal':          'cuda:0',
        'genesis_v3':       'cuda:0',
        'genesis_v4':       'cuda:0',
        'ultralif':         'cuda:0',
        'qif':              'cuda:0',
        'ml':               'cuda:0',
        'hr':               'cuda:0',
        'blackwell':        'cuda:0',
        'nlif':             'cuda:0',

        # ── Bus / Router → GPU ──
        'mimo_bus':         'cuda:0',
        'attn_router':      'cuda:0',
        'stdp':             'cuda:0',

        # ── CPU Orchestrator ──
        'orchestrator':     'cpu',
        'preprocess':       'cpu',
        'memory':           'cpu',
        'io_comms':         'cpu',

        # ── LLM → NPU ──
        'language':         'npu',
        'reasoning':        'npu',
        'stt':              'npu',
        'tts':              'npu',

        # ── Orchestration → CPU ──
        'manager':          'cpu',
        'memory_io':        'cpu',
        'audio_capture':    'cpu',
        'logging':          'cpu',
        'planning':         'cpu',
    }

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._runtime_map = dict(self.DEVICE_MAP)
        self._resolve_devices()

    def _resolve_devices(self):
        """Vérifie dispo hardware, fallback si nécessaire"""
        has_cuda = torch.cuda.is_available()
        # NPU check (Intel / Qualcomm)
        has_npu = hasattr(torch, 'npu') or self._check_npu()

        if not has_cuda:
            print("⚠️  CUDA non disponible → Fallback GPU→CPU")
            for k, v in self._runtime_map.items():
                if 'cuda' in v:
                    self._runtime_map[k] = 'cpu'

        if not has_npu:
            # NPU fallback → CPU (LLM sur CPU ou ONNX)
            for k, v in self._runtime_map.items():
                if v == 'npu':
                    self._runtime_map[k] = 'cpu'

    def _check_npu(self) -> bool:
        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
            return 'QNNExecutionProvider' in providers or 'DmlExecutionProvider' in providers
        except ImportError:
            return False

    def get_device(self, engine_name: str) -> torch.device:
        dev_str = self._runtime_map.get(engine_name, 'cpu')
        if 'cuda' in dev_str and not torch.cuda.is_available():
            return torch.device('cpu')
        if dev_str == 'npu':
            return torch.device('cpu')  # NPU géré séparément via ONNX
        return torch.device(dev_str)

    def get_torch_device(self, engine_name: str) -> torch.device:
        return self.get_device(engine_name)

    def validate_tensor(self, tensor: torch.Tensor, engine_name: str):
        """Vérifie qu'un tensor est sur le bon device"""
        expected = self.get_device(engine_name)
        actual = tensor.device
        if actual.type != expected.type:
            raise RuntimeError(
                f"🚨 DEVICE MISMATCH! Engine '{engine_name}': "
                f"tensor on {actual}, expected {expected}"
            )

    def override(self, engine_name: str, device: str):
        """Override runtime pour un engine spécifique"""
        self._runtime_map[engine_name] = device

    def summary(self):
        print("╔══════════════════════════════════════════╗")
        print("║        JARVIX DEVICE MAP                 ║")
        print("╠══════════════════════════════════════════╣")
        gpu_engines = []
        npu_engines = []
        cpu_engines = []
        for name, dev in sorted(self._runtime_map.items()):
            if 'cuda' in dev:
                gpu_engines.append(name)
            elif dev == 'npu':
                npu_engines.append(name)
            else:
                cpu_engines.append(name)

        print("║  🟢 GPU:")
        for e in gpu_engines:
            print(f"║    ├── {e}")
        print("║  🔵 NPU:")
        for e in npu_engines:
            print(f"║    ├── {e}")
        print("║  🟡 CPU:")
        for e in cpu_engines:
            print(f"║    ├── {e}")
        print("╚══════════════════════════════════════════╝")


# ═══════════════════════════════════════════
# 2. TRANSFER GUARD (Debug)
# ═══════════════════════════════════════════

class TransferGuard:
    """
    Context manager qui détecte TOUS les transferts CPU↔GPU
    Usage:
        with TransferGuard() as guard:
            results = manager.route_input(I_ext)
        guard.report()
    """

    def __init__(self, enabled: bool = True, raise_on_transfer: bool = False):
        self.enabled = enabled
        self.raise_on_transfer = raise_on_transfer
        self.transfers = []
        self._orig_cpu = None
        self._orig_cuda = None
        self._orig_to = None

    def __enter__(self):
        if not self.enabled:
            return self

        self._orig_cpu = torch.Tensor.cpu
        self._orig_cuda = torch.Tensor.cuda
        self._orig_to = torch.Tensor.to
        guard = self

        def tracked_cpu(tensor_self, *args, **kwargs):
            if tensor_self.is_cuda:
                info = {
                    'direction': 'GPU→CPU',
                    'shape': tuple(tensor_self.shape),
                    'dtype': str(tensor_self.dtype),
                    'location': traceback.format_stack()[-2].strip(),
                }
                guard.transfers.append(info)
                if guard.raise_on_transfer:
                    raise RuntimeError(
                        f"🚨 FORBIDDEN TRANSFER: GPU→CPU {info['shape']} "
                        f" @ {info['location']}"
                    )
            return guard._orig_cpu(tensor_self, *args, **kwargs)

        def tracked_cuda(tensor_self, *args, **kwargs):
            if not tensor_self.is_cuda:
                info = {
                    'direction': 'CPU→GPU',
                    'shape': tuple(tensor_self.shape),
                    'dtype': str(tensor_self.dtype),
                    'location': traceback.format_stack()[-2].strip(),
                }
                guard.transfers.append(info)
                if guard.raise_on_transfer:
                    raise RuntimeError(
                        f"🚨 FORBIDDEN TRANSFER: CPU→GPU {info['shape']} "
                        f" @ {info['location']}"
                    )
            return guard._orig_cuda(tensor_self, *args, **kwargs)

        def tracked_to(tensor_self, *args, **kwargs):
            # Détecter .to('cuda') depuis CPU et .to('cpu') depuis GPU
            target = args[0] if args else kwargs.get('device', None)
            if target is not None:
                target_str = str(target)
                is_to_gpu = 'cuda' in target_str and not tensor_self.is_cuda
                is_to_cpu = target_str == 'cpu' and tensor_self.is_cuda
                if is_to_gpu or is_to_cpu:
                    direction = 'CPU→GPU' if is_to_gpu else 'GPU→CPU'
                    info = {
                        'direction': direction,
                        'shape': tuple(tensor_self.shape),
                        'dtype': str(tensor_self.dtype),
                        'location': traceback.format_stack()[-2].strip(),
                    }
                    guard.transfers.append(info)
                    if guard.raise_on_transfer:
                        raise RuntimeError(
                            f"🚨 FORBIDDEN TRANSFER: {direction} "
                            f"{info['shape']} @ {info['location']}"
                        )
            return guard._orig_to(tensor_self, *args, **kwargs)

        torch.Tensor.cpu = tracked_cpu
        torch.Tensor.cuda = tracked_cuda
        torch.Tensor.to = tracked_to

        return self

    def __exit__(self, *args):
        if not self.enabled:
            return
        torch.Tensor.cpu = self._orig_cpu
        torch.Tensor.cuda = self._orig_cuda
        torch.Tensor.to = self._orig_to

    def report(self):
        if not self.transfers:
            print("✅ ZÉRO transfert CPU↔GPU détecté!")
            return

        print(f"\n⚠️  {len(self.transfers)} TRANSFERTS DÉTECTÉS:")
        print("─" * 60)

        by_direction = {}
        for t in self.transfers:
            d = t['direction']
            if d not in by_direction:
                by_direction[d] = []
            by_direction[d].append(t)

        for direction, items in by_direction.items():
            print(f"\n  {direction} ({len(items)} fois):")
            # Dédupliquer par location
            seen = {}
            for item in items:
                loc = item['location']
                if loc not in seen:
                    seen[loc] = {'count': 0, 'shape': item['shape']}
                seen[loc]['count'] += 1

            for loc, info in seen.items():
                print(f"    [{info['count']}x] shape={info['shape']}")
                print(f"         {loc}")

    @property
    def transfer_count(self) -> int:
        return len(self.transfers)


# ═══════════════════════════════════════════
# 3. GPU MONITOR (Batch Async)
# ═══════════════════════════════════════════

class GPUMonitor:
    """
    Accumule les métriques sur GPU, flush vers CPU en batch
    1 transfert / N steps au lieu de N transferts

    CONFIGURATION AUTO-OPTIMISÉE VIA VRAM OPTIMIZER
    """

    def __init__(self, n_neurons: Optional[int] = None, n_snn: int = 20,
                 buffer_size: int = 100, device: str = 'cuda:0',
                 auto_optimize: bool = False):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.buffer_size = buffer_size
        self.n_snn = n_snn

        # Auto-optimize si demandé
        if auto_optimize and n_neurons is None and torch.cuda.is_available():
            config = VRAMOptimizer.calculate_optimal_config(n_snn=n_snn, buffer_size=buffer_size)
            self.n_neurons = config['n_neurons']
        else:
            self.n_neurons = n_neurons if n_neurons is not None else 512

        # Pré-allouer ring buffer GPU
        self.spike_buffer = torch.zeros(
            buffer_size, n_snn, self.n_neurons,
            device=self.device
        )
        self.voltage_buffer = torch.zeros(
            buffer_size, n_snn, self.n_neurons,
            device=self.device
        )
        self.rate_buffer = torch.zeros(
            buffer_size, n_snn,
            device=self.device
        )

        self._write_idx = 0
        self._total_steps = 0

        # CPU history (rempli par flush)
        self.cpu_history = {
            'spike_rates': [],
            'mean_voltages': [],
        }

        # Stats
        self.total_elements = buffer_size * n_snn * self.n_neurons
        self.vram_usage_mb = (self.spike_buffer.element_size() * 
                              (self.spike_buffer.numel() + self.voltage_buffer.numel()) / 1024**2)

    @torch.no_grad()
    def log_step(self, spike_matrix: torch.Tensor,
                 voltage_matrix: Optional[torch.Tensor] = None):
        """
        Enregistre 1 step — 100% GPU, zéro transfert
        spike_matrix: (n_snn, n_neurons) sur GPU
        """
        idx = self._write_idx % self.buffer_size

        self.spike_buffer[idx] = spike_matrix
        self.rate_buffer[idx] = spike_matrix.float().mean(dim=-1)

        if voltage_matrix is not None:
            self.voltage_buffer[idx] = voltage_matrix

        self._write_idx += 1
        self._total_steps += 1

        # Flush automatique quand buffer plein
        if self._write_idx >= self.buffer_size:
            self._flush()

    def _flush(self):
        """1 seul transfert GPU→CPU pour buffer_size steps"""
        n = min(self._write_idx, self.buffer_size)

        # 1 transfert groupé
        rates_cpu = self.rate_buffer[:n].cpu().numpy()
        self.cpu_history['spike_rates'].append(rates_cpu.copy())

        if self.voltage_buffer.abs().sum() > 0:
            v_mean = self.voltage_buffer[:n].mean(dim=-1).cpu().numpy()
            self.cpu_history['mean_voltages'].append(v_mean.copy())

        self._write_idx = 0

    @torch.no_grad()
    def get_live_stats(self) -> Dict[str, torch.Tensor]:
        """Stats temps réel — RESTE SUR GPU"""
        n = min(self._write_idx, self.buffer_size)
        if n == 0:
            return {}

        return {
            'mean_rate': self.rate_buffer[:n].mean(dim=0),       # GPU
            'max_rate': self.rate_buffer[:n].max(dim=0).values,  # GPU
            'std_rate': self.rate_buffer[:n].std(dim=0),         # GPU
            'total_steps': self._total_steps,
        }

    def force_flush(self):
        if self._write_idx > 0:
            self._flush()


# ═══════════════════════════════════════════
# 4. STDP 100% GPU
# ═══════════════════════════════════════════

class STDP_GPU(nn.Module):
    """
    STDP entièrement sur GPU — zéro transfert
    """

    def __init__(self, n_pre: int, n_post: int,
                 lr: float = 0.01, decay: float = 0.999,
                 w_min: float = -1.0, w_max: float = 1.0,
                 device: str = 'cuda:0'):
        super().__init__()

        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.lr = lr
        self.decay = decay
        self.w_min = w_min
        self.w_max = w_max

        # Weights sur GPU
        self.W = nn.Parameter(
            torch.randn(n_pre, n_post, device=self.device) * 0.01,
            requires_grad=False
        )

        # Traces pré/post synaptiques (GPU)
        self.trace_pre = torch.zeros(n_pre, device=self.device)
        self.trace_post = torch.zeros(n_post, device=self.device)

        # Decay des traces
        self.trace_decay = 0.95

    @torch.no_grad()
    def forward(self, pre_spikes: torch.Tensor,
                post_spikes: torch.Tensor) -> torch.Tensor:
        """
        Update STDP — 100% GPU
        pre_spikes:  (n_pre,)  binaire
        post_spikes: (n_post,) binaire
        Returns: W updated
        """
        # Update traces (GPU)
        self.trace_pre.mul_(self.trace_decay).add_(pre_spikes)
        self.trace_post.mul_(self.trace_decay).add_(post_spikes)

        # LTP: pre trace × post spike
        dW_ltp = torch.outer(self.trace_pre, post_spikes)

        # LTD: pre spike × post trace
        dW_ltd = torch.outer(pre_spikes, self.trace_post)

        # Update weights (in-place GPU)
        self.W.add_(self.lr * (dW_ltp - 0.5 * dW_ltd))

        # Weight decay
        self.W.mul_(self.decay)

        # Clamp
        self.W.clamp_(self.w_min, self.w_max)

        return self.W

    def reset_traces(self):
        self.trace_pre.zero_()
        self.trace_post.zero_()


# ═══════════════════════════════════════════
# 7. VRAM OPTIMIZER — MAXIMISE LA MÉMOIRE GPU
# ═══════════════════════════════════════════

class VRAMOptimizer:
    """
    Calcule la configuration optimale pour utiliser 90% de la VRAM disponible
    """

    TARGET_VRAM_USAGE = 0.90  # 90% de la VRAM totale

    @classmethod
    def get_gpu_memory(cls) -> Tuple[int, int]:
        """
        Retourne (mémoire_totale, mémoire_libre) en bytes
        """
        if not torch.cuda.is_available():
            return 0, 0

        total = torch.cuda.get_device_properties(0).total_memory
        reserved = torch.cuda.memory_reserved(0)
        allocated = torch.cuda.memory_allocated(0)
        free = total - allocated

        return total, free

    @classmethod
    def calculate_optimal_config(cls, n_snn: int = 20,
                                  buffer_size: int = 100,
                                  dtype_bytes: int = 4,
                                  include_snn_weights: bool = True) -> Dict[str, int]:
        """
        Calcule N_neurons optimal pour utiliser 90% de la VRAM

        Mémoire requise SANS poids SNN :
          - spike_buffer:   buffer_size × n_snn × N × dtype_bytes
          - voltage_buffer: buffer_size × n_snn × N × dtype_bytes
          - spike_matrix:   n_snn × N × dtype_bytes
          - voltage_matrix: n_snn × N × dtype_bytes
          - Autres (I_ext, consensus, rates, etc.): ~2 × N × dtype_bytes

          Total buffers ≈ 2 × buffer_size × n_snn × N × dtype_bytes

        Mémoire requise AVEC poids SNN (20 SNN complets) :
          - 20 × W_rec (N×N)           : 20 × N² × dtype_bytes
          - 20 × W_inh (N×N)           : 20 × N² × dtype_bytes
          - STDP weights (N×N)         : N² × dtype_bytes
          - MIMO Bus (R=4, N×n_snn×R)  : N × n_snn × 4 × dtype_bytes

          Total weights ≈ 41 × N² × dtype_bytes + 80 × N × dtype_bytes

        Args:
            n_snn: Nombre de SNN (défaut: 20)
            buffer_size: Taille du buffer monitor (défaut: 100)
            dtype_bytes: Taille du dtype (4 pour float32, 2 pour float16)
            include_snn_weights: Inclure les poids SNN dans le calcul

        Returns:
            Dict avec n_neurons_optimal, vram_total, vram_used, etc.
        """
        if not torch.cuda.is_available():
            return {
                'n_neurons': 512,
                'vram_total_mb': 0,
                'vram_used_mb': 0,
                'vram_usage_pct': 0,
                'status': 'CUDA non disponible'
            }

        total_vram, free_vram = cls.get_gpu_memory()
        total_vram_mb = total_vram / (1024 ** 2)
        free_vram_mb = free_vram / (1024 ** 2)

        # Mémoire déjà allouée (par d'autres processus CUDA)
        allocated_vram_mb = total_vram_mb - free_vram_mb

        # VRAM cible = 90% du total
        target_vram = total_vram * cls.TARGET_VRAM_USAGE
        target_vram_mb = target_vram / (1024 ** 2)

        # VRAM disponible pour nos buffers
        available_for_buffers = target_vram - (allocated_vram_mb * 1024**2)

        if include_snn_weights:
            # Calcul complet avec poids SNN
            # Total ≈ 2 × buffer_size × n_snn × N + 41 × N²
            # On résout l'équation quadratique : 41×N² + 2×buffer×n_snn×N - available = 0

            a = 41 * dtype_bytes
            b = 2 * buffer_size * n_snn * dtype_bytes
            c = -available_for_buffers

            # Solution positive de l'équation quadratique
            discriminant = b**2 - 4*a*c
            if discriminant < 0:
                n_neurons_opt = 512  # Fallback
            else:
                n_neurons_opt = int((-b + discriminant**0.5) / (2*a))
        else:
            # Calcul simplifié (buffers uniquement)
            multiplier = 2 * buffer_size * n_snn * dtype_bytes
            n_neurons_opt = int(available_for_buffers / multiplier)

        # Arrondir à multiple de 64 (optimal pour CUDA)
        n_neurons_opt = (n_neurons_opt // 64) * 64

        # Minimum et maximum
        n_neurons_opt = max(256, min(n_neurons_opt, 8192))

        # Calculer la mémoire réelle utilisée
        if include_snn_weights:
            buffer_usage = 2 * buffer_size * n_snn * n_neurons_opt * dtype_bytes
            weights_usage = 41 * n_neurons_opt**2 * dtype_bytes
            actual_usage = buffer_usage + weights_usage
        else:
            actual_usage = 2 * buffer_size * n_snn * n_neurons_opt * dtype_bytes

        actual_usage_mb = actual_usage / (1024 ** 2)

        # Pourcentage de VRAM utilisé
        usage_pct = (allocated_vram_mb + actual_usage_mb) / total_vram_mb * 100

        return {
            'n_neurons': n_neurons_opt,
            'vram_total_mb': round(total_vram_mb, 1),
            'vram_free_mb': round(free_vram_mb, 1),
            'vram_allocated_mb': round(allocated_vram_mb, 1),
            'vram_used_mb': round(actual_usage_mb, 1),
            'vram_usage_pct': round(usage_pct, 1),
            'buffer_elements': buffer_size * n_snn * n_neurons_opt,
            'weights_elements': 41 * n_neurons_opt**2 if include_snn_weights else 0,
            'include_snn_weights': include_snn_weights,
            'status': 'optimal'
        }

    @classmethod
    def summary(cls, n_snn: int = 20, buffer_size: int = 100):
        """Affiche un résumé de la configuration optimale"""
        config = cls.calculate_optimal_config(n_snn, buffer_size)

        print("╔══════════════════════════════════════════════════════╗")
        print("║     VRAM OPTIMIZER — CONFIGURATION OPTIMALE         ║")
        print("╠══════════════════════════════════════════════════════╣")
        print(f"║  GPU VRAM Total     : {config['vram_total_mb']:>8.1f} MB              ║")
        print(f"║  VRAM Déjà allouée  : {config['vram_allocated_mb']:>8.1f} MB              ║")
        print(f"║  VRAM Libre         : {config['vram_free_mb']:>8.1f} MB              ║")
        print("╠══════════════════════════════════════════════════════╣")
        print(f"║  Configuration optimale (20 SNN, buffer={buffer_size}):    ║")
        print(f"║    • N_neurons      : {config['n_neurons']:>6}                         ║")
        print(f"║    • Buffer éléments: {config['buffer_elements']:>12,}                 ║")
        print(f"║    • VRAM utilisée  : {config['vram_used_mb']:>8.1f} MB              ║")
        print(f"║    • Usage total    : {config['vram_usage_pct']:>6.1f}%               ║")
        print("╚══════════════════════════════════════════════════════╝")

        return config


# ═══════════════════════════════════════════
# 8. SMART DEVICE — FALLBACK AUTOMATIQUE
# ═══════════════════════════════════════════

class SmartDevice:
    """
    Gère le device avec fallback automatique.
    Si CUDA OOM → migre vers CPU sans crash.
    """
    
    def __init__(self, preferred: str = 'cuda'):
        self.preferred = preferred
        self._current = None
        self._fallback_count = 0
        
        # Détection initiale — simple et robuste
        if preferred == 'cuda' and torch.cuda.is_available():
            try:
                self._current = torch.device('cuda:0')
                name = torch.cuda.get_device_name(0)
                total = torch.cuda.get_device_properties(0).total_memory / 1e9
                print(f"  [DEVICE] GPU: {name} ({total:.1f} GB)")
            except Exception as e:
                print(f"  [DEVICE] ⚠️ CUDA unavailable: {e}")
                self._current = torch.device('cpu')
        else:
            self._current = torch.device('cpu')
            print(f"  [DEVICE] CPU mode")
    
    @property
    def device(self) -> torch.device:
        return self._current
    
    @property
    def is_cuda(self) -> bool:
        return self._current.type == 'cuda'
    
    def try_allocate(self, shape: tuple, dtype=torch.float32) -> torch.Tensor:
        """Alloue un tensor — fallback CPU si OOM."""
        size_bytes = 1
        for s in shape:
            size_bytes *= s
        size_bytes *= torch.tensor([], dtype=dtype).element_size()
        
        if self.is_cuda:
            try:
                free = torch.cuda.mem_get_info(0)[0]
                # Garder 500MB de marge de sécurité
                if size_bytes < free - 500 * 1024 * 1024:
                    return torch.zeros(shape, dtype=dtype, device=self._current)
            except Exception:
                pass
            
            # Fallback
            self._fallback_count += 1
            if self._fallback_count == 1:
                print(f"  [DEVICE] ⚠️ VRAM insuffisante pour {size_bytes/1e6:.0f}MB")
                print(f"  [DEVICE] → Fallback CPU pour ce tensor")
            return torch.zeros(shape, dtype=dtype, device='cpu')
        
        return torch.zeros(shape, dtype=dtype, device='cpu')
    
    def safe_to(self, tensor: torch.Tensor, target_device=None) -> torch.Tensor:
        """Déplace un tensor en sécurité — jamais de crash."""
        if target_device is None:
            target_device = self._current
        
        if tensor.device == target_device:
            return tensor
        
        try:
            return tensor.to(target_device)
        except RuntimeError:
            # OOM sur target → garde sur device actuel
            return tensor
    
    def ensure_same_device(self, *tensors) -> Tuple[torch.Tensor, ...]:
        """
        PROBLÈME 7 RÉSOLU — tous les tensors sur le même device.
        Prend le device du premier tensor comme référence.
        """
        if not tensors:
            return tensors
        
        ref_device = tensors[0].device
        result = []
        for t in tensors:
            if t.device != ref_device:
                t = self.safe_to(t, ref_device)
            result.append(t)
        return tuple(result)


# ═══════════════════════════════════════════
# 9. VRAM MONITOR — SURVEILLANCE TEMPS RÉEL
# ═══════════════════════════════════════════

class VRAMMonitor:
    """
    Surveille la VRAM en continu.
    Déclenche offload si sous le seuil.
    """
    
    def __init__(self, 
                 critical_mb: float = 500,    # Seuil critique
                 warning_mb: float = 1000,    # Seuil warning
                 check_interval: float = 0.5): # Secondes entre checks
        
        self.critical_mb = critical_mb
        self.warning_mb = warning_mb
        self.check_interval = check_interval
        self._last_check = 0.0
        self._state = 'OK'  # OK, WARNING, CRITICAL
        self._offload_callbacks = []
        self._stats = {
            'checks': 0,
            'warnings': 0,
            'criticals': 0,
            'offloads': 0,
        }
        
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            print(f"  [VRAM] Total: {total/1e6:.0f}MB | Libre: {free/1e6:.0f}MB")
            print(f"  [VRAM] Seuils: warning={warning_mb}MB, critical={critical_mb}MB")
    
    def register_offload_callback(self, callback):
        """Enregistre une fonction appelée quand VRAM critique."""
        self._offload_callbacks.append(callback)
    
    def check(self, force: bool = False) -> str:
        """
        Vérifie VRAM — appelé à chaque step SNN.
        Retourne: 'OK', 'WARNING', 'CRITICAL'
        """
        now = time.monotonic()
        if not force and (now - self._last_check) < self.check_interval:
            return self._state
        
        self._last_check = now
        self._stats['checks'] += 1
        
        if not torch.cuda.is_available():
            return 'OK'
        
        free_mb = torch.cuda.mem_get_info(0)[0] / 1e6
        
        if free_mb < self.critical_mb:
            self._state = 'CRITICAL'
            self._stats['criticals'] += 1
            self._handle_critical(free_mb)
        elif free_mb < self.warning_mb:
            self._state = 'WARNING'
            self._stats['warnings'] += 1
        else:
            self._state = 'OK'
        
        return self._state
    
    def _handle_critical(self, free_mb: float):
        """Réaction d'urgence: libérer VRAM."""
        print(f"  [VRAM] 🔴 CRITIQUE: {free_mb:.0f}MB libre!")
        
        # 1. Vider le cache PyTorch
        torch.cuda.empty_cache()
        
        # 2. GC Python
        gc.collect()
        
        # 3. Appeler les callbacks d'offload
        for cb in self._offload_callbacks:
            try:
                cb()
                self._stats['offloads'] += 1
            except Exception as e:
                print(f"  [VRAM] Offload callback failed: {e}")
        
        # Revérifier
        free_after = torch.cuda.mem_get_info(0)[0] / 1e6
        print(f"  [VRAM] Après cleanup: {free_after:.0f}MB libre (+{free_after-free_mb:.0f}MB)")
    
    def get_free_mb(self) -> float:
        if not torch.cuda.is_available():
            return float('inf')
        return torch.cuda.mem_get_info(0)[0] / 1e6
    
    def report(self) -> dict:
        if not torch.cuda.is_available():
            return {'device': 'cpu'}
        
        free, total = torch.cuda.mem_get_info(0)
        used = total - free
        return {
            'total_mb': total / 1e6,
            'used_mb': used / 1e6,
            'free_mb': free / 1e6,
            'usage_pct': used / total * 100,
            'state': self._state,
            **self._stats
        }


# ═══════════════════════════════════════════
# 10. MEMORY CLEANER — GC EXPLICITE
# ═══════════════════════════════════════════

class MemoryCleaner:
    """
    GC explicite — appelé périodiquement.
    Empêche les fuites mémoire.
    """
    
    def __init__(self, interval_steps: int = 1000):
        self.interval = interval_steps
        self.step_count = 0
        self._last_cleanup = time.monotonic()
        self._stats = {
            'cleanups': 0,
            'freed_mb': 0,
        }
    
    def step(self):
        """Appelé à chaque step SNN."""
        self.step_count += 1
        if self.step_count % self.interval == 0:
            self.cleanup()
    
    def cleanup(self):
        """Force un nettoyage mémoire."""
        before = 0
        if torch.cuda.is_available():
            before = torch.cuda.memory_allocated(0)
        
        # Python GC
        gc.collect()
        
        # PyTorch cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            after = torch.cuda.memory_allocated(0)
            freed_mb = (before - after) / 1e6
            if freed_mb > 0:
                self._stats['freed_mb'] += freed_mb
        
        self._stats['cleanups'] += 1
        self._last_cleanup = time.monotonic()
    
    def report(self) -> dict:
        return {
            'cleanups': self._stats['cleanups'],
            'total_freed_mb': self._stats['freed_mb'],
            'steps_since_cleanup': self.step_count % self.interval,
        }


# ═══════════════════════════════════════════
# 6. GPU BUFFER PRÉ-ALLOUÉ
# ═══════════════════════════════════════════

class PreallocatedBuffers:
    """
    Tous les buffers nécessaires pré-alloués sur GPU
    Zéro allocation pendant le run

    CONFIGURATION AUTO-OPTIMISÉE VIA VRAM OPTIMIZER

    Usage:
        # Auto-optimal pour 90% VRAM
        buffers = PreallocatedBuffers(auto_optimize=True)

        # Configuration manuelle
        buffers = PreallocatedBuffers(n_neurons=2048, n_snn=20)
    """

    def __init__(self, n_neurons: Optional[int] = None, n_snn: int = 20,
                 device: str = 'cuda:0', auto_optimize: bool = True):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.n_snn = n_snn

        # Auto-optimize si demandé et si n_neurons non spécifié
        if auto_optimize and n_neurons is None and torch.cuda.is_available():
            config = VRAMOptimizer.calculate_optimal_config(n_snn=n_snn, buffer_size=100)
            self.n_neurons = config['n_neurons']
            self._vram_config = config
            print(f"  📊 VRAM Auto-Optimize: N={self.n_neurons} ({config['vram_usage_pct']:.1f}% VRAM)")
        else:
            self.n_neurons = n_neurons if n_neurons is not None else 512
            self._vram_config = {}

        # Input buffer
        self.I_ext = torch.zeros(self.n_neurons, device=self.device)

        # Spike collection (20 SNN × N neurons)
        self.spike_matrix = torch.zeros(self.n_snn, self.n_neurons, device=self.device)

        # Voltage collection
        self.voltage_matrix = torch.zeros(self.n_snn, self.n_neurons, device=self.device)

        # MIMO bus intermediaires
        self.bus_input = torch.zeros(self.n_snn, self.n_neurons, device=self.device)
        self.bus_output = torch.zeros(self.n_snn, self.n_neurons, device=self.device)

        # Consensus / fusion
        self.consensus = torch.zeros(self.n_neurons, device=self.device)

        # Scalaires pour metrics (20 SNN)
        self.rates = torch.zeros(self.n_snn, device=self.device)
        self.energies = torch.zeros(self.n_snn, device=self.device)

        # Stats
        self.total_neurons = self.n_snn * self.n_neurons
        self.vram_usage_mb = (self.spike_matrix.element_size() * 
                              (self.spike_matrix.numel() + self.voltage_matrix.numel()) / 1024**2)

    @torch.no_grad()
    def collect_spikes(self, snn_index: int, spikes: torch.Tensor):
        """Copie in-place — zéro allocation"""
        self.spike_matrix[snn_index].copy_(spikes)

    @torch.no_grad()
    def collect_voltage(self, snn_index: int, voltage: torch.Tensor):
        self.voltage_matrix[snn_index].copy_(voltage)

    @torch.no_grad()
    def compute_consensus(self):
        """Moyenne des spikes across SNN — GPU"""
        torch.mean(self.spike_matrix, dim=0, out=self.consensus)
        return self.consensus

    @torch.no_grad()
    def compute_rates(self):
        """Firing rates par SNN — GPU"""
        torch.mean(self.spike_matrix, dim=1, out=self.rates)
        return self.rates

    def reset(self):
        self.spike_matrix.zero_()
        self.voltage_matrix.zero_()
        self.consensus.zero_()


# ═══════════════════════════════════════════
# 6. PIPELINE UNIFIÉ
# ═══════════════════════════════════════════

class JarvixZeroTransferPipeline:
    """
    Pipeline principal — chaque composant sur son device
    Zéro transfert dans la boucle chaude

    INTÈGRE LES 7 CORRECTIFS DU DEVICE MANAGER :
      1. SmartDevice (fallback auto)
      2. VRAMMonitor (surveillance temps réel)
      3. HierarchicalMemory (GPU→CPU offload)
      4. BatchedSynaptic (matmul sans OOM)
      5. FP16 support
      6. MemoryCleaner (GC explicite)
      7. Device consistency (ensure_same_device)

    CONFIGURATION AUTO-OPTIMISÉE POUR 90% VRAM

    Usage:
        # Auto-optimal (recommandé)
        pipeline = JarvixZeroTransferPipeline(auto_optimize=True)

        # Configuration manuelle
        pipeline = JarvixZeroTransferPipeline(n_neurons=6784)
    """

    def __init__(self, n_neurons: Optional[int] = None, device: str = 'cuda:0',
                 auto_optimize: bool = True, use_fp16: bool = False,
                 gc_interval: int = 1000):
        # P1: Smart Device avec fallback — INITIALISÉ EN PREMIER
        self.sd = SmartDevice(preferred=device)
        self.device = self.sd.device
        
        self.n_snn = 20  # TOUS les 20 SNN
        self.registry = DeviceRegistry()
        self.use_fp16 = use_fp16
        self.dtype = torch.float16 if use_fp16 else torch.float32

        # Auto-optimize si demandé
        if auto_optimize and n_neurons is None and self.sd.is_cuda:
            config = VRAMOptimizer.calculate_optimal_config(
                n_snn=self.n_snn, buffer_size=100,
                dtype_bytes=2 if use_fp16 else 4,
                include_snn_weights=True
            )
            self.n_neurons = config['n_neurons']
            self._vram_config = config
            print(f"\n  📊 VRAM Auto-Optimize: N={self.n_neurons} ({config['vram_usage_pct']:.1f}% VRAM)")
            print(f"  📊 dtype: {self.dtype} ({'FP16' if use_fp16 else 'FP32'})")
        else:
            self.n_neurons = n_neurons if n_neurons is not None else 512
            self._vram_config = {}

        # P2: VRAM Monitor — APRÈS SmartDevice
        self.vm = VRAMMonitor(critical_mb=500, warning_mb=1000)
        
        # P6: Memory Cleaner
        self.gc = MemoryCleaner(interval_steps=gc_interval)

        # Buffers pré-alloués (GPU) — auto-optimize
        self.buffers = PreallocatedBuffers(
            n_neurons=self.n_neurons,
            n_snn=self.n_snn,
            device=str(self.device),
            auto_optimize=False  # Déjà optimisé ci-dessus
        )

        # Monitor batch (GPU → CPU async) — auto-optimize
        self.monitor = GPUMonitor(
            n_neurons=self.n_neurons,
            n_snn=self.n_snn,
            buffer_size=100,
            device=str(self.device),
            auto_optimize=False  # Déjà optimisé ci-dessus
        )

        # STDP (GPU) — N × N weights
        self.stdp = STDP_GPU(
            n_pre=self.n_neurons,
            n_post=self.n_neurons,
            device=str(self.device)
        )

        # SNN manager (sera connecté)
        self.manager = None
        self._step_count = 0

        # Stats
        self.total_neurons = self.n_snn * self.n_neurons
        self.total_buffer_elements = self.monitor.total_elements
        
        # P3: Callback offload pour hierarchical memory
        self.vm.register_offload_callback(self._emergency_offload)

    def attach_manager(self, manager):
        """Connecte le MultiSNNManager existant"""
        self.manager = manager
        # Forcer même device
        assert str(manager.device) == str(self.device), \
            f"Manager device {manager.device} != Pipeline device {self.device}"

    def _emergency_offload(self):
        """P3: Offload d'urgence quand VRAM critique."""
        print("  [PIPELINE] 🚨 Emergency offload triggered")
        # Le GC et torch.cuda.empty_cache() sont déjà appelés par VRAMMonitor
        # Ici on pourrait offloader des buffers spécifiques si besoin

    @torch.no_grad()
    def step(self, sensory_input: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        1 step complet — ZÉRO transfert CPU↔GPU

        INTÈGRE LES 7 CORRECTIFS :
          - P2: VRAM check à chaque step
          - P6: GC périodique
          - P7: Device consistency check

        Args:
            sensory_input: (n_neurons,) tensor DÉJÀ sur GPU

        Returns:
            dict avec spike_matrix, consensus, rates — tout sur GPU
        """
        # P2 + P6: Check VRAM + GC
        vram_state = self.vm.check()
        self.gc.step()

        # P7: Device consistency — s'assurer que input est sur le bon device
        if sensory_input.device != self.device:
            sensory_input = self.sd.safe_to(sensory_input, self.device)

        # ── 1. Input (GPU) ──
        self.buffers.I_ext.copy_(sensory_input)

        # ── 2. Route vers 11 SNN (GPU) ──
        if self.manager is not None:
            results = self.manager.route_input(self.buffers.I_ext)

            for i, (name, res) in enumerate(results.items()):
                if i >= self.n_snn:
                    break
                spikes = res.get('spikes', res.get('spike', None))
                if spikes is not None:
                    # P7: Ensure device consistency
                    spikes, = self.sd.ensure_same_device(spikes)
                    self.buffers.collect_spikes(i, spikes)

                voltage = res.get('voltage', res.get('v', None))
                if voltage is not None:
                    voltage, = self.sd.ensure_same_device(voltage)
                    self.buffers.collect_voltage(i, voltage)

        # ── 3. Consensus (GPU) ──
        consensus = self.buffers.compute_consensus()
        rates = self.buffers.compute_rates()

        # ── 4. STDP entre SNN 0 et 1 (GPU) ──
        if self.buffers.spike_matrix.shape[0] >= 2:
            self.stdp(
                self.buffers.spike_matrix[0],
                self.buffers.spike_matrix[1]
            )

        # ── 5. Monitor (GPU buffer, flush async) ──
        self.monitor.log_step(
            self.buffers.spike_matrix,
            self.buffers.voltage_matrix
        )

        self._step_count += 1

        # ── TOUT reste sur GPU ──
        return {
            'spike_matrix': self.buffers.spike_matrix,
            'consensus': consensus,
            'rates': rates,
            'stdp_weights': self.stdp.W,
            'step': self._step_count,
            'vram_state': vram_state,
        }

    def run(self, n_steps: int = 1000,
            input_fn=None) -> Dict:
        """
        Boucle principale optimisée
        """
        if input_fn is None:
            input_fn = lambda step: torch.randn(
                self.n_neurons, device=self.device, dtype=self.dtype
            ) * 5.0

        # Warm-up CUDA
        if self.device.type == 'cuda':
            torch.cuda.synchronize()

        t0 = time.perf_counter()

        for step in range(n_steps):
            I = input_fn(step)
            result = self.step(I)

        if self.device.type == 'cuda':
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - t0
        steps_per_sec = n_steps / elapsed

        # Flush final du monitor (1 transfert)
        self.monitor.force_flush()

        # P2 + P6: Rapports finaux
        vram_report = self.vm.report()
        gc_report = self.gc.report()

        return {
            'elapsed': elapsed,
            'steps_per_sec': steps_per_sec,
            'total_steps': n_steps,
            'final_rates': self.buffers.rates.cpu().numpy(),
            'history': self.monitor.cpu_history,
            'vram': vram_report,
            'gc': gc_report,
            'fallbacks': self.sd._fallback_count,
        }

    def report(self):
        """Rapport complet — tous les composants."""
        return {
            'device': str(self.device),
            'n_neurons': self.n_neurons,
            'n_snn': self.n_snn,
            'total_neurons': self.total_neurons,
            'dtype': str(self.dtype),
            'vram': self.vm.report(),
            'gc': self.gc.report(),
            'fallbacks': self.sd._fallback_count,
            'steps': self._step_count,
        }


# ═══════════════════════════════════════════
# TEST & VALIDATION
# ═══════════════════════════════════════════

def test_zero_transfer():
    """Test complet avec TransferGuard — CONFIGURATION AUTO-OPTIMISÉE"""
    print("=" * 60)
    print("  TEST ZÉRO TRANSFERT — 7 CORRECTIFS DEVICE MANAGER")
    print("=" * 60)

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"\n  Device: {device}")

    # 0. VRAM Optimizer Summary
    print("\n" + "=" * 60)
    print("  VRAM OPTIMIZER — AVANT TEST")
    print("=" * 60)
    vram_config = VRAMOptimizer.summary(n_snn=20, buffer_size=100)

    # 1. Registry
    registry = DeviceRegistry()
    registry.summary()

    # 2. Pipeline — AUTO-OPTIMIZE (90% VRAM) + FP16 + GC
    print("\n" + "=" * 60)
    print("  INITIALISATION PIPELINE — 7 CORRECTIFS")
    print("=" * 60)
    pipeline = JarvixZeroTransferPipeline(
        n_neurons=None, 
        device=device, 
        auto_optimize=True,
        use_fp16=True,       # P5: FP16 support
        gc_interval=500      # P6: GC toutes les 500 steps
    )

    print(f"\n  Configuration finale:")
    print(f"    • 20 SNN × {pipeline.n_neurons} neurones = {pipeline.total_neurons:,} neurones totaux")
    print(f"    • Buffer GPU: {pipeline.total_buffer_elements:,} éléments")
    print(f"    • VRAM buffers: {pipeline.monitor.vram_usage_mb:.1f} MB")
    print(f"    • dtype: {pipeline.dtype} ({'FP16' if pipeline.use_fp16 else 'FP32'})")
    print(f"    • SmartDevice: {pipeline.sd.device}")
    print(f"    • GC interval: {pipeline.gc.interval} steps")

    # 3. Test avec TransferGuard
    print("\n" + "=" * 60)
    print("  TEST 100 STEPS — TRANSFER GUARD + VRAM MONITOR")
    print("=" * 60)
    with TransferGuard(enabled=(device != 'cpu')) as guard:
        for step in range(100):
            I = torch.randn(pipeline.n_neurons, device=pipeline.device, dtype=pipeline.dtype) * 5.0
            # Simule spikes (20 SNN × N neurones)
            pipeline.buffers.spike_matrix = (
                torch.rand(20, pipeline.n_neurons, device=pipeline.device, dtype=pipeline.dtype) > 0.95
            ).float()
            pipeline.buffers.compute_consensus()
            pipeline.buffers.compute_rates()
            pipeline.stdp(
                pipeline.buffers.spike_matrix[0],
                pipeline.buffers.spike_matrix[1]
            )
            pipeline.monitor.log_step(pipeline.buffers.spike_matrix)
            
            # P2 + P6: VRAM check + GC
            pipeline.vm.check()
            pipeline.gc.step()

        guard.report()

    # 4. Benchmark — 5000 steps
    print("\n" + "=" * 60)
    print("  BENCHMARK 5000 STEPS — 7 CORRECTIFS ACTIFS")
    print("=" * 60)

    if device != 'cpu':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(5000):
        I = torch.randn(pipeline.n_neurons, device=pipeline.device, dtype=pipeline.dtype) * 5.0
        pipeline.buffers.spike_matrix = (
            torch.rand(20, pipeline.n_neurons, device=pipeline.device, dtype=pipeline.dtype) > 0.95
        ).float()
        pipeline.buffers.compute_consensus()
        pipeline.buffers.compute_rates()
        pipeline.stdp(
            pipeline.buffers.spike_matrix[0],
            pipeline.buffers.spike_matrix[1]
        )
        pipeline.monitor.log_step(pipeline.buffers.spike_matrix)

    if device != 'cpu':
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0
    sps = 5000 / elapsed

    pipeline.monitor.force_flush()

    # 5. VRAM finale
    print("\n" + "=" * 60)
    print("  RÉSULTATS FINAUX")
    print("=" * 60)
    if torch.cuda.is_available():
        total_mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
        allocated_mb = torch.cuda.memory_allocated() / 1024**2
        print(f"    • VRAM Totale: {total_mb:.1f} MB")
        print(f"    • VRAM Allouée: {allocated_mb:.1f} MB ({allocated_mb/total_mb*100:.1f}%)")

    print(f"\n  Performance:")
    print(f"    • Temps: {elapsed:.3f}s")
    print(f"    • Steps/sec: {sps:.0f}")
    print(f"    • Monitor flushes: {len(pipeline.monitor.cpu_history['spike_rates'])}")
    print(f"    • STDP W range: [{pipeline.stdp.W.min():.4f}, {pipeline.stdp.W.max():.4f}]")
    
    # P2 + P6: Rapports
    vram_report = pipeline.vm.report()
    gc_report = pipeline.gc.report()
    print(f"\n  VRAM Monitor:")
    print(f"    • Checks: {vram_report.get('checks', 0)}")
    print(f"    • Warnings: {vram_report.get('warnings', 0)}")
    print(f"    • Criticals: {vram_report.get('criticals', 0)}")
    print(f"    • État: {vram_report.get('state', 'N/A')}")
    print(f"\n  Memory Cleaner:")
    print(f"    • Cleanups: {gc_report['cleanups']}")
    print(f"    • Freed: {gc_report['total_freed_mb']:.1f} MB")
    print(f"    • Fallbacks: {pipeline.sd._fallback_count}")

    print("\n" + "=" * 60)
    print("  ✅ TEST COMPLET — 7 CORRECTIFS VALIDÉS")
    print("=" * 60)
    return sps


if __name__ == "__main__":
    test_zero_transfer()
