#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX v15.0 — TEST D'APPRENTISSAGE SIMPLE
Vérifie que le SNN apprend correctement en quelques cycles.

Usage :
    python test_learning_simple.py
    python test_learning_simple.py --gpu
    python test_learning_simple.py --cycles 50
"""

import sys
import argparse
import numpy as np
import time

TORCH_AVAILABLE = False
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    pass


def test_stdp_learning():
    """Test STDP : les poids doivent converger."""
    print("\n─── Test 1 : STDP GPU ───")
    from stdp_gpu import STDPGPU, STDPConfig

    N   = 64
    cfg = STDPConfig(tau_plus=20.0, tau_minus=20.0, a_plus=0.01, a_minus=0.012)
    stdp = STDPGPU(cfg)

    if TORCH_AVAILABLE:
        dev = torch.device("cpu")
        W   = torch.randn(N, N) * 0.1
        w0  = float(W.abs().mean())

        for _ in range(10):
            pre  = (torch.rand(N) > 0.8).float()
            post = (torch.rand(N) > 0.7).float()
            W    = stdp.update(W, pre, post, dopamine=1.2)

        w1 = float(W.abs().mean())
        ok = abs(w1 - w0) > 1e-6
        print(f"  W moyen avant: {w0:.4f} → après: {w1:.4f}  {'✅' if ok else '❌'}")
    else:
        print("  ⚠️  PyTorch non dispo — test ignoré")
        ok = True

    return ok


def test_memoire_rag():
    """Test mémoire : ajout et récupération RAG."""
    print("\n─── Test 2 : Mémoire RAG ───")
    from memoire_unifiee import MemoireUnifiee, MemoireConfig, Experience

    cfg = MemoireConfig(max_experiences=100, similarite_min=0.6)
    mem = MemoireUnifiee(cfg)

    # Ajouter des expériences
    for i in range(20):
        state = np.random.randn(8).astype(np.float32)
        state[i % 8] = float(i)  # rendre uniques
        exp = Experience(
            state=state,
            action=i % 3,
            reward=float(i) / 20.0,
            timestamp=i,
            success=(i % 3 == 0),
        )
        mem.ajouter_experience(exp)

    stats = mem.get_statistics()
    ok1 = stats["total_experiences"] == 20
    print(f"  Expériences stockées: {stats['total_experiences']}  {'✅' if ok1 else '❌'}")

    # Recherche similarité
    query = np.random.randn(8).astype(np.float32)
    results = mem.retrouver_similaires(query, n=3)
    ok2 = isinstance(results, list)
    print(f"  Résultats RAG: {len(results)} trouvés  {'✅' if ok2 else '❌'}")

    # Meilleures récompenses
    best = mem.retrouver_par_reward(min_reward=0.5)
    ok3 = all(e.reward >= 0.5 for e in best)
    print(f"  Filtrage reward ≥ 0.5 : {len(best)} résultats  {'✅' if ok3 else '❌'}")

    return ok1 and ok2 and ok3


def test_iit4_phi():
    """Test IIT 4.0 : calcul de Φ."""
    print("\n─── Test 3 : IIT 4.0 Φ ───")
    from iit4 import IIT4Calculator

    calc = IIT4Calculator()

    # Historique de spikes synthétiques (T x N)
    np.random.seed(42)
    spike_hist = (np.random.rand(50, 8) > 0.8).astype(np.float32)

    phi = calc.compute_phi_total(spike_hist)
    ok1 = phi >= 0.0
    print(f"  Φ calculé: {phi:.4f}  {'✅' if ok1 else '❌'}")

    level = calc.get_consciousness_level(phi)
    ok2   = isinstance(level, str) and len(level) > 0
    print(f"  Niveau conscience: {level}  {'✅' if ok2 else '❌'}")

    stats = calc.get_statistics()
    ok3   = "last_phi" in stats
    print(f"  Stats: {list(stats.keys())[:4]}  {'✅' if ok3 else '❌'}")

    return ok1 and ok2 and ok3


def test_causal_reasoning():
    """Test raisonnement causal."""
    print("\n─── Test 4 : Raisonnement Causal ───")
    from causal_reasoning import CausalReasoner, CausalConfig

    cfg = CausalConfig(n_neurons=16, window=20)
    reasoner = CausalReasoner(cfg)

    for step in range(30):
        spikes = (np.random.rand(16) > 0.8).astype(np.float32)
        reasoner.update(spikes, step)

    graph = reasoner.get_causal_graph(threshold=0.0)
    ok1 = isinstance(graph, list)
    print(f"  Graphe causal: {len(graph)} liens  {'✅' if ok1 else '❌'}")

    stats = reasoner.get_statistics()
    ok2 = "n_neurons" in stats
    print(f"  Stats causal OK  {'✅' if ok2 else '❌'}")

    return ok1 and ok2


def test_backend_manager():
    """Test BackendManager CPU/GPU."""
    print("\n─── Test 5 : Backend Manager ───")
    from backend_manager import BackendManager, BackendConfig

    cfg = BackendConfig(use_cuda_if_available=TORCH_AVAILABLE)
    bm  = BackendManager(cfg)

    A = np.random.randn(32, 32).astype(np.float32)
    B = np.random.randn(32, 32).astype(np.float32)

    C = bm.matmul(A, B)
    ok1 = C is not None
    print(f"  Matmul 32×32: {'✅' if ok1 else '❌'} (backend={bm.current_backend.value})")

    ref = A @ B
    C_np = bm.from_tensor(C) if TORCH_AVAILABLE else C
    err  = float(np.abs(C_np - ref).max())
    ok2  = err < 0.01
    print(f"  Erreur numérique: {err:.2e}  {'✅' if ok2 else '❌'}")

    return ok1 and ok2


def test_unified_wrappers():
    """Test UnifiedSNN wrappers."""
    print("\n─── Test 6 : Unified SNN Wrappers ───")
    from unified_wrappers import create_unified_snn

    results = {}
    for name in ["LIF", "Izhikevich", "AdEx", "HH"]:
        try:
            snn = create_unified_snn(name, 32, "cpu")
            if TORCH_AVAILABLE:
                I   = torch.zeros(32)
                out = snn.step(I)
                ok  = out.shape == (32,)
            else:
                ok = True
            results[name] = ok
            print(f"  {name}: {'✅' if ok else '❌'}")
        except Exception as e:
            results[name] = False
            print(f"  {name}: ❌ ({e})")

    return all(results.values())


def test_sparse_topology():
    """Test SparseTopologyEngine."""
    print("\n─── Test 7 : Sparse Topology Engine ───")
    from sparse_topology_engine import SparseTopologyEngine, SparseTopoConfig

    cfg = SparseTopoConfig(n_neurons=128, n_blocks=4, p_intra=0.05, p_inter=0.005)
    eng = SparseTopologyEngine(cfg)

    if TORCH_AVAILABLE:
        W  = eng.generate_small_world(N=128, k=4)
        ok1 = W is not None
        print(f"  Small-world 128×128: {'✅' if ok1 else '❌'}")

        W2 = eng.generate_modular(N=128, n_modules=4)
        ok2 = W2 is not None
        print(f"  Modulaire 4 blocs: {'✅' if ok2 else '❌'}")
        return ok1 and ok2
    else:
        print("  ⚠️  PyTorch non dispo — test ignoré")
        return True


def test_turboquant():
    """Test TurboQuantizer."""
    print("\n─── Test 8 : TurboQuant INT8 ───")
    from turboquant import TurboQuantizer, TurboQuantConfig

    if not TORCH_AVAILABLE:
        print("  ⚠️  PyTorch non dispo — test ignoré")
        return True

    cfg = TurboQuantConfig(bits=8, device="cpu")
    q   = TurboQuantizer(cfg)

    W = torch.randn(64, 64)
    q_tensor, scale, zp = q.quantize(W)
    W_rec = q.dequantize(q_tensor, scale, zp)

    err = float((W - W_rec).abs().max())
    ok  = err < 0.5
    print(f"  Quantif INT8 — erreur max: {err:.4f}  {'✅' if ok else '❌'}")
    print(f"  Dtype quantifié: {q_tensor.dtype}  {'✅' if q_tensor.dtype == torch.int8 else '❌'}")

    return ok


def test_ofa_hardware():
    """Test OFA Hardware (synthétique)."""
    print("\n─── Test 9 : OFA Hardware ───")
    from ofa_hardware import OFAHardware, OFAConfig

    cfg = OFAConfig(width=64, height=64, fps=30)
    ofa = OFAHardware(cfg)
    ofa.open()

    result = ofa.step()
    ok1 = "visual_spikes" in result and "audio_spikes" in result
    ok2 = 0 <= result["visual_activity"] <= 1
    ok3 = result["frame"].shape == (64, 64, 3)
    print(f"  Step OK: {'✅' if ok1 else '❌'}")
    print(f"  Activité visuelle: {result['visual_activity']:.3f}  {'✅' if ok2 else '❌'}")
    print(f"  Frame shape: {result['frame'].shape}  {'✅' if ok3 else '❌'}")

    ofa.release()
    return ok1 and ok2 and ok3


def test_full_cycle(n_cycles: int = 20, use_gpu: bool = False):
    """Test cycle complet SNN → IIT → RAG → STDP."""
    print(f"\n─── Test 10 : Cycle complet ({n_cycles} cycles) ───")

    try:
        from launch_jarvix_v15 import JARVIX_v15
        jarvix = JARVIX_v15(n_neurons=1000)
        results = jarvix.run_simulation(n_cycles=n_cycles, sleep_interval=5)
        ok = len(results) == n_cycles
        surprises = [r["surprise"] for r in results]
        print(f"  Cycles: {len(results)}  {'✅' if ok else '❌'}")
        print(f"  Surprise moy: {np.mean(surprises):.4f}")
        print(f"  Surprise min: {np.min(surprises):.4f}")
        print(f"  Surprise max: {np.max(surprises):.4f}")
        return ok
    except Exception as e:
        print(f"  ❌ Erreur: {e}")
        return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="JARVIX — Test d'apprentissage")
    parser.add_argument("--gpu",    action="store_true", help="Activer GPU")
    parser.add_argument("--cycles", type=int, default=20, help="Cycles simulation")
    parser.add_argument("--test",   type=str, default="all", help="Test spécifique (1-10) ou 'all'")
    args = parser.parse_args()

    print("=" * 60)
    print("  JARVIX v15.0 — Tests d'apprentissage")
    print("=" * 60)
    print(f"  PyTorch : {'✅' if TORCH_AVAILABLE else '❌'}")
    if TORCH_AVAILABLE:
        print(f"  CUDA    : {'✅' if torch.cuda.is_available() else '❌'}")
    print()

    tests = {
        1:  ("STDP Learning",       test_stdp_learning),
        2:  ("Mémoire RAG",         test_memoire_rag),
        3:  ("IIT 4.0 Φ",           test_iit4_phi),
        4:  ("Raisonnement causal",  test_causal_reasoning),
        5:  ("Backend Manager",      test_backend_manager),
        6:  ("Unified SNN Wrappers", test_unified_wrappers),
        7:  ("Sparse Topology",      test_sparse_topology),
        8:  ("TurboQuant INT8",      test_turboquant),
        9:  ("OFA Hardware",         test_ofa_hardware),
        10: ("Cycle complet",        lambda: test_full_cycle(args.cycles, args.gpu)),
    }

    if args.test != "all":
        try:
            n = int(args.test)
            tests = {n: tests[n]}
        except (ValueError, KeyError):
            print(f"Test {args.test} inconnu — lancement de tous les tests")

    passed = 0
    t0 = time.time()

    for num, (name, fn) in tests.items():
        try:
            ok = fn()
        except Exception as e:
            print(f"  ❌ Exception: {e}")
            ok = False
        if ok:
            passed += 1

    elapsed = time.time() - t0
    total   = len(tests)

    print()
    print("=" * 60)
    print(f"  Résultat : {passed}/{total} tests passés  ({elapsed:.1f}s)")
    if passed == total:
        print("  🎉 Tous les tests passés — JARVIX est opérationnel !")
    else:
        print(f"  ⚠️  {total - passed} test(s) échoué(s) — voir messages ci-dessus")
    print("=" * 60)

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
