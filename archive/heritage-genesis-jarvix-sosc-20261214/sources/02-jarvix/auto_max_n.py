# JARVIX v9.2 — Auto-detection N max par SNN
# Chaque SNN detecte AUTOMATIQUEMENT son N maximum viable

import torch
import time
import psutil
from typing import Callable, Tuple, Any


# ============================================================================
# CONFIGURATION
# ============================================================================

VRAM_LIMIT_PCT = 0.88     # 88% max VRAM utilisee
STEP_TIME_LIMIT_MS = 80   # Si un step > 80 ms -> on arrete d'augmenter


# ============================================================================
# AUTO-DETECTION N MAX
# ============================================================================

class AutoMaxNModule:
    """
    Chaque SNN detecte AUTOMATIQUEMENT son N maximum viable
    
    Monte N progressivement jusqu'a la limite hardware :
    - Limite VRAM (88% max)
    - Limite temps de step (80ms)
    - OOM (Out Of Memory)
    """
    
    def __init__(self, name: str, model_factory: Callable[[int], Any], 
                 initial_n: int = 512, growth_step: int = 512,
                 device: str = 'cuda'):
        """
        Args:
            name: Nom du SNN
            model_factory: Fonction qui cree le modele avec n_neurons en parametre
            initial_n: N initial pour le test
            growth_step: Increment de N a chaque essai
            device: 'cuda' ou 'cpu'
        """
        self.name = name
        self.model_factory = model_factory
        self.n = initial_n
        self.max_n_found = initial_n
        self.growth_step = growth_step
        self.device = torch.device(device)
        self.vram_before = 0.0
        self.is_max_detected = False
        self.model = None
        
        print(f"[{name}] Initialisation a {initial_n} neurones")

    def _get_vram_usage_gb(self) -> float:
        """Retourne l'usage VRAM en GB"""
        if self.device.type != 'cuda':
            return 0.0
        try:
            import GPUtil
            GPUs = GPUtil.getGPUs()
            if GPUs:
                return GPUs[0].memoryUsed / 1024
        except:
            pass
        # Fallback torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated(self.device) / (1024**3)
        return 0.0

    def _get_step_time(self, I_ext: torch.Tensor) -> float:
        """Mesure le temps d'un step"""
        t0 = time.perf_counter()
        _ = self.model.step(I_ext)  # dry run
        return (time.perf_counter() - t0) * 1000

    def detect_max_n(self, input_shape: Tuple[int] = (1024,), max_attempts: int = 20) -> int:
        """
        Monte N progressivement jusqu'a la limite hardware
        
        Args:
            input_shape: Shape du tensor d'input pour le test
            max_attempts: Nombre max d'essais
            
        Returns:
            N maximum viable detecte
        """
        print(f"[{self.name}] Detection automatique du N max...")

        # Input test fixe
        I_test = torch.randn(input_shape, device=self.device) * 0.8

        attempt = 0
        while attempt < max_attempts:
            attempt += 1
            new_n = self.n + self.growth_step

            print(f"  Essai N = {new_n:,} ... ", end="")

            try:
                # Recreer le modele avec plus de neurones
                # model_factory peut prendre soit (n_neurons) soit (name, n_neurons)
                import inspect
                sig = inspect.signature(self.model_factory)
                params = list(sig.parameters.keys())
                
                if 'name' in params and 'n_neurons' in params:
                    self.model = self.model_factory(name=self.name, n_neurons=new_n)
                else:
                    self.model = self.model_factory(new_n)
                
                vram_now = self._get_vram_usage_gb()
                step_time = self._get_step_time(I_test)

                vram_delta = vram_now - self.vram_before
                print(f"VRAM +{vram_delta:.2f} GB | Step {step_time:.1f} ms")

                # Critere d'arret : Limite VRAM
                if torch.cuda.is_available():
                    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    if vram_now > VRAM_LIMIT_PCT * vram_total_gb:
                        print(" -> Limite VRAM atteinte")
                        break

                # Critere d'arret : Temps de step trop long
                if step_time > STEP_TIME_LIMIT_MS:
                    print(" -> Temps de step trop long")
                    break

                # OK -> on garde ce N
                self.n = new_n
                self.max_n_found = new_n
                self.vram_before = vram_now

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(" -> Out of Memory -> N max detecte !")
                    break
                else:
                    print(f" -> Erreur inattendue: {e}")
                    break
            except Exception as e:
                print(f" -> Erreur: {e}")
                break

        print(f"[{self.name}] N maximum viable detecte : {self.max_n_found:,} neurones")
        
        # Recreer le modele final au bon N
        import inspect
        sig = inspect.signature(self.model_factory)
        params = list(sig.parameters.keys())
        
        if 'name' in params and 'n_neurons' in params:
            self.model = self.model_factory(name=self.name, n_neurons=self.max_n_found)
        else:
            self.model = self.model_factory(self.max_n_found)
        return self.max_n_found
    
    def get_model(self):
        """Retourne le modele au N max detecte"""
        return self.model


# ============================================================================
# WRAPPERS DE TEST POUR DEMONSTRATION
# ============================================================================

class TestLIFWrapper:
    """Wrapper LIF simple pour test"""
    def __init__(self, name: str, n_neurons: int):
        self.name = name
        self.n_neurons = n_neurons
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.v = torch.zeros(n_neurons, device=self.device)
    
    def step(self, I_ext: torch.Tensor) -> torch.Tensor:
        # Adapter I_ext a la taille de self.v
        if len(I_ext) != self.n_neurons:
            I_ext = I_ext[:self.n_neurons]
            if len(I_ext) < self.n_neurons:
                I_ext = torch.cat([I_ext, torch.zeros(self.n_neurons - len(I_ext), device=self.device)])
        self.v = self.v * 0.9 + I_ext
        spikes = (self.v > 1.0).float()
        self.v = self.v * (1.0 - spikes)
        return spikes


class TestPhysicalSNNWrapper:
    """Wrapper PhysicalSNN simple pour test"""
    def __init__(self, name: str, n_neurons: int):
        self.name = name
        self.n_neurons = n_neurons
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.v = torch.zeros(n_neurons, device=self.device)
    
    def step(self, I_ext: torch.Tensor) -> torch.Tensor:
        # Adapter I_ext a la taille de self.v
        if len(I_ext) != self.n_neurons:
            I_ext = I_ext[:self.n_neurons]
            if len(I_ext) < self.n_neurons:
                I_ext = torch.cat([I_ext, torch.zeros(self.n_neurons - len(I_ext), device=self.device)])
        self.v = self.v * 0.85 + I_ext
        spikes = (self.v > 0.5).float()
        self.v = self.v * (1.0 - spikes)
        return spikes


# ============================================================================
# TEST
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("  JARVIX v9.2 — AUTO-DETECTION N MAX PAR SNN")
    print("="*70 + "\n")
    
    # Hardware info
    if torch.cuda.is_available():
        vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM totale: {vram_total:.1f} GB")
        print(f"  Limite VRAM: {VRAM_LIMIT_PCT * vram_total:.1f} GB ({VRAM_LIMIT_PCT * 100:.0f}%)")
        print(f"  Limite step: {STEP_TIME_LIMIT_MS} ms")
    else:
        print("  CPU only mode")
    
    print()
    
    # Modules a tester
    modules_to_test = [
        ("LIF", TestLIFWrapper),
        ("PhysicalSNN", TestPhysicalSNNWrapper),
    ]
    
    results = {}
    
    for name, cls in modules_to_test:
        print("-" * 70)
        detector = AutoMaxNModule(name, cls, initial_n=512, growth_step=1024, device='cuda')
        max_n = detector.detect_max_n(input_shape=(2048,))
        results[name] = max_n
        print(f"  RESULTAT: {name} -> {max_n:,} neurones\n")
    
    # Resume
    print("="*70)
    print("  RESUME — N MAX DETECTES")
    print("="*70)
    
    for name, max_n in results.items():
        print(f"  {name:<20} : {max_n:>10,} neurones")
    
    total_max = sum(results.values())
    print("-" * 70)
    print(f"  {'TOTAL':<20} : {total_max:>10,} neurones")
    print("="*70 + "\n")
    
    print("  [OK] Auto-detection N max completee !")
    print("  Chaque SNN connait maintenant sa limite hardware reelle.")
    print("="*70 + "\n")
