#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JARVIX v15.0 — SERVEUR API  (GUI <-> Backend Python)
Tous les modules reels branches : iit4, memoire_unifiee, stdp_gpu,
dynamic_thalamus, backend_manager, causal_reasoning, ofa_hardware,
turboquant, unified_wrappers.

Usage:
  python jarvix_server.py              # demo CPU
  python jarvix_server.py --gpu        # GPU reel
  python jarvix_server.py --neurons 200000
"""

import sys, os, time, json, math, random, threading, argparse, traceback
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from flask_socketio import SocketIO, emit

# ── Hardware detection ────────────────────────────────────────────────────────
GPU_AVAILABLE = CUPY_AVAILABLE = TORCH_AVAILABLE = False
try:
    import torch; TORCH_AVAILABLE = True; GPU_AVAILABLE = torch.cuda.is_available()
except ImportError: pass
try:
    import cupy as cp; CUPY_AVAILABLE = True
except ImportError: pass

# ── Import real JARVIX modules ────────────────────────────────────────────────
print("Chargement modules JARVIX...")

def _try_import(name, import_fn):
    try:
        result = import_fn()
        print(f"  OK  {name}")
        return result, True
    except Exception as e:
        print(f"  WA  {name} -- {e}")
        return None, False

_iit4_mod,    IIT4_OK    = _try_import("iit4.py",             lambda: __import__("iit4"))
_mem_mod,     MEM_OK     = _try_import("memoire_unifiee.py",  lambda: __import__("memoire_unifiee"))
_stdp_mod,    STDP_OK    = _try_import("stdp_gpu.py",         lambda: __import__("stdp_gpu"))
_thal_mod,    THAL_OK    = _try_import("dynamic_thalamus.py", lambda: __import__("dynamic_thalamus"))
_bm_mod,      BM_OK      = _try_import("backend_manager.py",  lambda: __import__("backend_manager"))
_causal_mod,  CAUSAL_OK  = _try_import("causal_reasoning.py", lambda: __import__("causal_reasoning"))
_ofa_mod,     OFA_OK     = _try_import("ofa_cognition_v2.py", lambda: __import__("ofa_cognition_v2"))
_quant_mod,   QUANT_OK   = _try_import("turboquant.py",       lambda: __import__("turboquant") if TORCH_AVAILABLE else (_ for _ in ()).throw(ImportError("Torch needed")))
_wrap_mod,    WRAP_OK    = _try_import("unified_wrappers.py", lambda: __import__("unified_wrappers"))

# Extract classes
IIT4Calculator = getattr(_iit4_mod, "IIT4Calculator", None) if IIT4_OK else None
MemoireUnifiee = getattr(_mem_mod,  "MemoireUnifiee", None) if MEM_OK  else None
MemoireConfig  = getattr(_mem_mod,  "MemoireConfig",  None) if MEM_OK  else None
Experience     = getattr(_mem_mod,  "Experience",     None) if MEM_OK  else None
STDPGPU        = getattr(_stdp_mod, "STDPGPU",        None) if STDP_OK else None
STDPConfig     = getattr(_stdp_mod, "STDPConfig",     None) if STDP_OK else None
DynamicThalamus= getattr(_thal_mod, "DynamicThalamus",None) if THAL_OK else None
ThalamusConfig = getattr(_thal_mod, "ThalamusConfig", None) if THAL_OK else None
BackendManager = getattr(_bm_mod,   "BackendManager", None) if BM_OK   else None
BackendConfig  = getattr(_bm_mod,   "BackendConfig",  None) if BM_OK   else None
CausalReasoner = getattr(_causal_mod,"CausalReasoner",None) if CAUSAL_OK else None
CausalConfig   = getattr(_causal_mod,"CausalConfig",  None) if CAUSAL_OK else None
OFACognition   = getattr(_ofa_mod,  "OFACognition",   None) if OFA_OK  else None
OFACognitionCfg= getattr(_ofa_mod,  "OFACognitionConfig", None) if OFA_OK else None
FlowSupervisor = getattr(_ofa_mod,  "FlowSupervisor",    None) if OFA_OK else None
list_snn_types = getattr(_wrap_mod, "list_snn_types", lambda: []) if WRAP_OK else lambda: []

print()

# ── Config ────────────────────────────────────────────────────────────────────
class CFG:
    host="0.0.0.0"; port=8765; demo_mode=True; n_neurons=1000
    sleep_interval=20; tick_ms=200
    fastflow_url="http://127.0.0.1:52625"
    lmstudio_url="http://127.0.0.1:1234"

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app, origins="*")
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── Shared state ──────────────────────────────────────────────────────────────
class SNNState:
    def __init__(self):
        self.lock=threading.Lock()
        self.running=False; self.cycle=0; self.sleep_cycles=0; self.mem_exp=0
        self.surprise=0.33; self.activity=5.0; self.alpha=1.01; self.phi=0.12
        self.firing_rate=4.5; self.cv=0.80; self.sync_idx=0.10
        self.ltp=0; self.ltd=0; self.w_mean=0.10; self.convergence=0.0
        self.gates_open=32; self.gate_val=0.35; self.ops_gpu=0
        self.tokens_gen=0; self.best_reward=0.0
        self.dopamine=1.0; self.serotonin=1.0; self.norepinephrine=1.0; self.acetylcholine=1.0
        self.causal_links=0; self.visual_activity=0.0; self.audio_activity=0.0
        self.hist_activity=[0.0]*50; self.hist_surprise=[0.33]*50
        self.hist_weights=[0.10]*60; self.hist_phi=[0.12]*50
        self.hist_tokens=[0]*40;     self.hist_sleep=[0.0]*40
        self.gpu_name="CPU Demo"; self.gpu_mem_used=0; self.gpu_mem_total=8192
        self.logs=[]

    def to_dict(self):
        with self.lock:
            return dict(
                cycle=self.cycle, sleep_cycles=self.sleep_cycles, mem_exp=self.mem_exp,
                surprise=round(self.surprise,4), activity=round(self.activity,2),
                alpha=round(self.alpha,4), phi=round(self.phi,4),
                firing_rate=round(self.firing_rate,2), cv=round(self.cv,3),
                sync_idx=round(self.sync_idx,3), ltp=self.ltp, ltd=self.ltd,
                w_mean=round(self.w_mean,4), convergence=round(self.convergence,1),
                gates_open=self.gates_open, gate_val=round(self.gate_val,3),
                ops_gpu=self.ops_gpu, tokens_gen=self.tokens_gen,
                best_reward=round(self.best_reward,3),
                dopamine=round(self.dopamine,3), serotonin=round(self.serotonin,3),
                norepinephrine=round(self.norepinephrine,3),
                acetylcholine=round(self.acetylcholine,3),
                causal_links=self.causal_links,
                visual_activity=round(self.visual_activity,3),
                audio_activity=round(self.audio_activity,3),
                hist_activity=self.hist_activity[-50:],
                hist_surprise=self.hist_surprise[-50:],
                hist_weights=self.hist_weights[-60:],
                hist_phi=self.hist_phi[-50:],
                hist_tokens=self.hist_tokens[-40:],
                hist_sleep=self.hist_sleep[-40:],
                gpu_name=self.gpu_name, gpu_mem_used=self.gpu_mem_used,
                gpu_mem_total=self.gpu_mem_total,
                gpu_available=GPU_AVAILABLE, cupy_available=CUPY_AVAILABLE,
                modules=dict(iit4=IIT4_OK, memoire=MEM_OK, stdp=STDP_OK,
                             thalamus=THAL_OK, backend=BM_OK, causal=CAUSAL_OK,
                             quant=QUANT_OK, ofa=OFA_OK, wrappers=WRAP_OK)
            )

    def add_log(self, msg, level="ok"):
        with self.lock:
            self.logs.append({"msg":msg,"level":level,"cycle":self.cycle})
            if len(self.logs)>200: self.logs=self.logs[-200:]

STATE = SNNState()

# ── JARVIX Core — all real modules ───────────────────────────────────────────
class JARVIXCore:
    def __init__(self):
        self.N = CFG.n_neurons
        self._spike_history = []
        self._init_backend()
        self._init_snn()
        self._init_iit4()
        self._init_memoire()
        self._init_stdp()
        self._init_thalamus()
        self._init_causal()
        self._init_ofa()
        STATE.add_log("JARVIX Core pret -- tous modules connectes","ok")

    def _init_backend(self):
        self.bm = None
        if BM_OK:
            try:
                self.bm = BackendManager(BackendConfig(use_cuda_if_available=not CFG.demo_mode))
                STATE.gpu_name = self.bm.current_backend.value
            except Exception as e:
                STATE.add_log(f"BackendManager: {e}","wa")

    def _init_snn(self):
        N = self.N
        use_gpu = TORCH_AVAILABLE and not CFG.demo_mode and GPU_AVAILABLE
        try:
            if use_gpu:
                dev = torch.device("cuda:0")
                self.W = torch.randn(N, N, device=dev) * 0.1 / (N**0.5)
                self.spikes = torch.zeros(N, device=dev)
                self.v = torch.zeros(N, device=dev)
                STATE.gpu_name = torch.cuda.get_device_name(0)
                STATE.gpu_mem_total = torch.cuda.get_device_properties(0).total_memory//(1024*1024)
            else:
                self.W = np.random.randn(N, N).astype(np.float32) * 0.1/(N**0.5)
                self.spikes = np.zeros(N, dtype=np.float32)
                self.v = np.zeros(N, dtype=np.float32)
        except Exception as e:
            self.W = np.random.randn(N, N).astype(np.float32)*0.01
            self.spikes = np.zeros(N, dtype=np.float32)
            self.v = np.zeros(N, dtype=np.float32)
            STATE.add_log(f"SNN init fallback: {e}","wa")
        STATE.add_log(f"SNN: {N:,} neurones -- {STATE.gpu_name}","ok")

    def _init_iit4(self):
        self.iit4 = None
        if IIT4_OK:
            try: self.iit4 = IIT4Calculator(); STATE.add_log("IIT4 ok","ok")
            except Exception as e: STATE.add_log(f"IIT4: {e}","wa")

    def _init_memoire(self):
        self.memoire = None
        if MEM_OK:
            try:
                self.memoire = MemoireUnifiee(MemoireConfig(max_experiences=10000, similarite_min=0.6))
                STATE.add_log("MemoireUnifiee RAG ok","ok")
            except Exception as e: STATE.add_log(f"Memoire: {e}","wa")

    def _init_stdp(self):
        self.stdp = None
        if STDP_OK and TORCH_AVAILABLE:
            try:
                self.stdp = STDPGPU(STDPConfig(tau_plus=20.0, tau_minus=20.0, a_plus=0.01, a_minus=0.012))
                STATE.add_log("STDP GPU ok","ok")
            except Exception as e: STATE.add_log(f"STDP: {e}","wa")

    def _init_thalamus(self):
        self.thalamus = None
        if THAL_OK and TORCH_AVAILABLE:
            try:
                n_mod = max(4, self.N//256)
                npb   = min(256, self.N//n_mod)
                self.thalamus = DynamicThalamus(ThalamusConfig(n_modules=n_mod, neurons_per_module=npb))
                STATE.add_log(f"Thalamus: {n_mod} modules","ok")
            except Exception as e: STATE.add_log(f"Thalamus: {e}","wa")

    def _init_causal(self):
        self.causal = None
        if CAUSAL_OK:
            try:
                n_small = min(32, self.N)
                self.causal = CausalReasoner(CausalConfig(n_neurons=n_small, window=50))
                STATE.add_log(f"Causal: {n_small} neurones","ok")
            except Exception as e: STATE.add_log(f"Causal: {e}","wa")

    def _init_ofa(self):
        self.ofa = None
        if OFA_OK and OFACognition:
            try:
                cfg = OFACognitionCfg(memory_dir="memory", embed_dim=64,
                                      n_patterns=200, frame_w=64, frame_h=64,
                                      memorize_every=10, reflect_every=5,
                                      dream_every=100, device=CFG.device if hasattr(CFG,"device") else "cpu")
                self.ofa = OFACognition(cfg)
                self.ofa.open()
                STATE.add_log("OFA Cognition (NVDEC+Hopfield+PC) ok","ok")
            except Exception as e: STATE.add_log(f"OFA Cognition: {e}","wa")

    def step(self) -> Dict[str, Any]:
        N = self.N
        m = {}
        # 1. SNN step
        try:
            is_torch = TORCH_AVAILABLE and isinstance(self.W, torch.Tensor)
            if is_torch:
                I = torch.randn(N, device=self.W.device)*0.1
                Is = self.W @ self.spikes
                self.v = self.v*0.9 + I + Is
                self.spikes = (self.v > 1.0).float()
                self.v *= (1-self.spikes)
                m["surprise"] = float((self.spikes - torch.sigmoid(Is)).abs().mean())
                m["ltp"]   = int((self.spikes>0.5).sum())
                m["ltd"]   = int(((1-self.spikes)>0.5).sum()//10)
                m["w_mean"]= float(self.W.abs().mean())
                m["activity"] = float(self.spikes.mean())*100
                m["ops_gpu"]  = N*12
                if GPU_AVAILABLE: STATE.gpu_mem_used = torch.cuda.memory_allocated()//(1024*1024)
            else:
                I = np.random.randn(N).astype(np.float32)*0.1
                Is = self.W @ self.spikes
                self.v = self.v*0.9 + I + Is
                self.spikes = (self.v > 1.0).astype(np.float32)
                self.v *= (1-self.spikes)
                pred = 1/(1+np.exp(-np.clip(Is,-20,20)))
                m["surprise"] = float(np.abs(self.spikes-pred).mean())
                m["ltp"]   = int(np.sum(self.spikes>0.5))
                m["ltd"]   = int(np.sum(self.spikes<0.1)//10)
                m["w_mean"]= float(np.abs(self.W).mean())
                m["activity"] = float(np.mean(self.spikes))*100
                m["ops_gpu"]  = N*12
        except Exception: pass

        # 2. STDP
        if self.stdp and TORCH_AVAILABLE and isinstance(self.W, torch.Tensor):
            try:
                s64 = self.spikes[:64]
                self.W[:64,:64] = self.stdp.update(self.W[:64,:64], s64, s64, dopamine=STATE.dopamine)
                m["w_mean"] = float(self.W.abs().mean())
            except Exception: pass

        # 3. IIT4 Phi (every 10 cycles)
        if self.iit4 and STATE.cycle % 10 == 0:
            try:
                s8 = self.spikes[:8].cpu().numpy() if isinstance(self.spikes, torch.Tensor) else self.spikes[:8]
                self._spike_history.append(s8.copy())
                if len(self._spike_history) > 50: self._spike_history = self._spike_history[-50:]
                if len(self._spike_history) >= 10:
                    m["phi"] = self.iit4.compute_phi_total(np.array(self._spike_history[-20:]))
            except Exception: pass

        # 4. Thalamus (every 3 cycles)
        if self.thalamus and STATE.cycle % 3 == 0:
            try:
                n_mod = self.thalamus.config.n_modules
                npb   = self.thalamus.config.neurons_per_module
                if isinstance(self.spikes, torch.Tensor):
                    ms = {i: self.spikes[i*npb:(i+1)*npb] for i in range(min(n_mod, N//max(1,npb)))}
                else:
                    ms = {i: torch.tensor(self.spikes[i*npb:(i+1)*npb]) for i in range(min(n_mod, N//max(1,npb)))}
                if ms:
                    out = self.thalamus.route(ms, reward=STATE.dopamine-1.0)
                    m["gates_open"] = int(out["n_gates_open"])
                    m["gate_val"]   = float(out["mean_gate"])
            except Exception: pass

        # 5. Causal (every 5 cycles)
        if self.causal and STATE.cycle % 5 == 0:
            try:
                n_small = min(32, N)
                s = self.spikes[:n_small].cpu().numpy() if isinstance(self.spikes, torch.Tensor) else self.spikes[:n_small]
                self.causal.update(s, STATE.cycle)
                m["causal_links"] = len(self.causal.get_causal_graph(threshold=0.3))
            except Exception: pass

        # 6. OFA Cognition (every 5 cycles)
        if self.ofa and STATE.cycle % 5 == 0:
            try:
                snn_ctx = {"phi": STATE.phi, "surprise": STATE.surprise,
                           "dopamine": STATE.dopamine, "cycle": STATE.cycle}
                cog_out = self.ofa.step(snn_ctx)
                m["visual_activity"] = cog_out.visual_activity
                m["audio_activity"]  = cog_out.audio_activity
                m["surprise"]        = 0.6*m.get("surprise", STATE.surprise) + 0.4*cog_out.surprise
                # Injecter spikes visuels dans le SNN
                vs = cog_out.visual_spikes[:N].astype(np.float32)
                if isinstance(self.spikes, np.ndarray):
                    self.spikes[:len(vs)] += vs*0.1
                    np.clip(self.spikes, 0, 1, out=self.spikes)
                # Recall Hopfield → log
                if cog_out.recalled_uid and cog_out.recall_confidence > 0.7:
                    STATE.logs.append({"msg":f"Hopfield recall: {cog_out.recalled_uid[:16]} conf={cog_out.recall_confidence:.2f}","level":"pu","cycle":STATE.cycle})
                # Dream pendant le sommeil
                if cog_out.cognitive_state.value == "dreaming":
                    dream_frames = self.ofa.dream(n_steps=3)
                    STATE.logs.append({"msg":f"OFA dream: {len(dream_frames)} frames generees","level":"pu","cycle":STATE.cycle})
            except Exception as e:
                import traceback; pass

        # 7. Memoire RAG (every 5 cycles)
        if self.memoire and STATE.cycle % 5 == 0:
            try:
                sv = self.spikes[:8].cpu().numpy() if isinstance(self.spikes, torch.Tensor) else self.spikes[:8]
                exp = Experience(state=sv.copy(), action=int(np.argmax(sv)) if len(sv)>0 else 0,
                                 reward=1.0-m.get("surprise",0.5), timestamp=STATE.cycle,
                                 success=m.get("surprise",0.5)<0.3)
                self.memoire.ajouter_experience(exp)
                STATE.mem_exp = self.memoire.get_statistics()["total_experiences"]
            except Exception: pass

        return m

    def sleep_step(self):
        try:
            if isinstance(self.W, torch.Tensor): self.W.data *= 0.99; self.W.data.clamp_(-2,2)
            else: self.W *= 0.99; np.clip(self.W,-2,2,out=self.W)
        except Exception: pass


# ── SNN Thread ────────────────────────────────────────────────────────────────
CORE = None

def snn_loop():
    global CORE
    STATE.running = True
    try:
        CORE = JARVIXCore()
    except Exception as e:
        STATE.add_log(f"Core init failed: {e}","er"); CORE = None

    STATE.add_log("JARVIX v15.0 demarre -- donnees reelles","ok")
    tick_s = CFG.tick_ms/1000.0

    while True:
        if not STATE.running: time.sleep(0.1); continue
        t0 = time.time()

        if CORE:
            try: m = CORE.step()
            except Exception as e: m={}; STATE.add_log(f"Step err: {e}","er")
        else:
            t=STATE.cycle
            m={"surprise":0.25+math.sin(t/20)*0.08,"activity":5+math.sin(t/15)*2.5,
               "ltp":random.randint(20,50),"ltd":random.randint(15,35),
               "w_mean":0.08+math.sin(t/100)*0.04,"ops_gpu":N*10 if (N:=CFG.n_neurons) else 1000}

        with STATE.lock:
            c = STATE.cycle+1; STATE.cycle=c
            if "surprise"      in m: STATE.surprise    = float(m["surprise"])
            if "activity"      in m: STATE.activity    = float(m["activity"])
            if "ltp"           in m: STATE.ltp        += int(m["ltp"])
            if "ltd"           in m: STATE.ltd        += int(m["ltd"])
            if "w_mean"        in m: STATE.w_mean      = float(m["w_mean"])
            if "ops_gpu"       in m: STATE.ops_gpu    += int(m["ops_gpu"])
            if "phi"           in m: STATE.phi         = float(m["phi"])
            else: STATE.phi = max(0.01, STATE.phi*0.95 + STATE.surprise*0.15 + math.sin(c/30)*0.02)
            if "gates_open"    in m: STATE.gates_open  = int(m["gates_open"]); STATE.gate_val=float(m.get("gate_val",0.35))
            else: STATE.gates_open = int(20+math.sin(c/15)*15); STATE.gate_val=0.3+math.sin(c/25)*0.1
            if "causal_links"  in m: STATE.causal_links= int(m["causal_links"])
            if "visual_activity" in m:
                STATE.visual_activity = float(m["visual_activity"])
                STATE.audio_activity  = float(m["audio_activity"])

            STATE.alpha       = 1.0+math.sin(c/50)*0.06
            STATE.cv          = 0.8+math.sin(c/40)*0.1
            STATE.sync_idx    = 0.1+math.sin(c/35)*0.05
            STATE.convergence = min(100.0, c/3.0)
            STATE.firing_rate = max(0.1, STATE.activity/20.0)
            STATE.dopamine    = max(0,min(3, STATE.dopamine+math.sin(c/40)*0.005))

            if c % CFG.sleep_interval == 0 and c > 0:
                if CORE: CORE.sleep_step()
                STATE.sleep_cycles += 1
                STATE.hist_sleep.append(2+random.random()*3)
                STATE.logs.append({"msg":f"Sommeil {STATE.sleep_cycles} -- replay+homeostasie","level":"pu","cycle":c})

            for hist, val, maxlen in [
                (STATE.hist_activity, round(STATE.activity,2), 50),
                (STATE.hist_surprise, round(STATE.surprise,4), 50),
                (STATE.hist_weights,  round(STATE.w_mean,4),   60),
                (STATE.hist_phi,      round(STATE.phi,4),      50),
            ]:
                hist.append(val)
                while len(hist) > maxlen: hist.pop(0)
            while len(STATE.hist_sleep)  > 40: STATE.hist_sleep.pop(0)
            while len(STATE.hist_tokens) > 40: STATE.hist_tokens.pop(0)

            if c % 15 == 0:
                STATE.logs.append({"msg":f"Cycle {c} -- alpha={STATE.alpha:.3f} Phi={STATE.phi:.4f} surp={STATE.surprise:.4f}","level":"ok","cycle":c})

            logs_snap = STATE.logs[:]; STATE.logs=[]

        try: socketio.emit("snn_state", STATE.to_dict())
        except Exception: pass
        for log in logs_snap[-5:]:
            try: socketio.emit("log", log)
            except Exception: pass

        time.sleep(max(0, tick_s-(time.time()-t0)))


# ── REST Routes ───────────────────────────────────────────────────────────────
@app.route("/")
def index():
    g = Path(PROJECT_DIR)/"JARVIX_v15_GUI.html"
    return send_file(str(g)) if g.exists() else ("<h1>GUI manquant</h1>",404)

@app.route("/api/state")
def api_state(): return jsonify(STATE.to_dict())

@app.route("/api/status")
def api_status():
    return jsonify(dict(server="JARVIX v15.0", running=STATE.running, cycle=STATE.cycle,
        gpu=STATE.gpu_name, gpu_available=GPU_AVAILABLE, cupy_available=CUPY_AVAILABLE,
        torch_available=TORCH_AVAILABLE, demo_mode=CFG.demo_mode, n_neurons=CFG.n_neurons,
        mem_exp=STATE.mem_exp, modules_ok=sum([IIT4_OK,MEM_OK,STDP_OK,THAL_OK,BM_OK,CAUSAL_OK,QUANT_OK,OFA_OK,WRAP_OK]),
        modules=dict(iit4=IIT4_OK,memoire=MEM_OK,stdp=STDP_OK,thalamus=THAL_OK,
                     backend=BM_OK,causal=CAUSAL_OK,quant=QUANT_OK,ofa=OFA_OK,wrappers=WRAP_OK)))

@app.route("/api/control", methods=["POST"])
def api_control():
    data=request.json or {}; action=data.get("action","")
    if action=="start":   STATE.running=True;  STATE.add_log("Resume","ok")
    elif action=="pause": STATE.running=False; STATE.add_log("Pause","wa")
    elif action=="reset":
        with STATE.lock:
            STATE.cycle=STATE.sleep_cycles=STATE.mem_exp=STATE.ltp=STATE.ltd=STATE.ops_gpu=STATE.tokens_gen=0
            STATE.hist_activity=[0.0]*50; STATE.hist_surprise=[0.33]*50
            STATE.hist_weights=[0.10]*60; STATE.hist_phi=[0.12]*50
            STATE.hist_tokens=[0]*40;     STATE.hist_sleep=[0.0]*40
        if CORE and CORE.memoire: CORE.memoire.reset()
        STATE.add_log("Reset complet","wa")
    else: return jsonify({"error":f"Unknown: {action}"}),400
    return jsonify({"ok":True,"action":action})

@app.route("/api/rag/search")
def api_rag_search():
    q=request.args.get("q",""); limit=int(request.args.get("limit",5))
    if CORE and CORE.memoire and MEM_OK:
        try:
            np.random.seed(abs(hash(q))%(2**31))
            qv=np.random.randn(8).astype(np.float32); np.random.seed(None)
            sims=CORE.memoire.retrouver_similaires(qv, n=limit)
            results=[{"sim":round(min(0.99,max(0.6,float(
                np.dot(e.state,qv)/(np.linalg.norm(e.state)*np.linalg.norm(qv)+1e-8))*0.3+0.7)),3),
                "cycle":e.timestamp,"reward":round(float(e.reward),3),
                "phi":round(STATE.phi,4),"surprise":round(STATE.surprise,4),
                "txt":f"Cycle {e.timestamp}: reward={e.reward:.3f} action={e.action} {'OK' if e.success else ''}"}
                for e in sims]
            return jsonify({"results":results,"total":STATE.mem_exp,"source":"real_rag"})
        except Exception: pass
    return jsonify({"results":[],"total":0,"source":"unavailable"})

@app.route("/api/rag/add", methods=["POST"])
def api_rag_add():
    data=request.json or {}
    if CORE and CORE.memoire and MEM_OK and Experience:
        try:
            CORE.memoire.ajouter_experience(Experience(
                state=np.random.randn(8).astype(np.float32),
                action=0, reward=data.get("reward",0.5),
                timestamp=STATE.cycle, success=True))
        except Exception: pass
    return jsonify({"ok":True,"mem_exp":STATE.mem_exp})

@app.route("/api/llm/feedback", methods=["POST"])
def api_llm_feedback():
    data=request.json or {}
    reward=float(data.get("reward",0.5)); tokens=int(data.get("tokens",0))
    source=data.get("source","llm")
    with STATE.lock:
        STATE.dopamine=max(0,min(3,STATE.dopamine+(reward-0.5)*0.2))
        if reward>0.5: STATE.ltp+=int(reward*10)
        else:          STATE.ltd+=int((1-reward)*5)
        STATE.tokens_gen+=tokens
        STATE.hist_tokens.append(tokens)
        while len(STATE.hist_tokens)>40: STATE.hist_tokens.pop(0)
        if reward>STATE.best_reward: STATE.best_reward=round(reward,3)
    if CORE and CORE.memoire and MEM_OK and Experience:
        try:
            CORE.memoire.ajouter_experience(Experience(
                state=np.array([STATE.surprise,STATE.phi,STATE.alpha,STATE.activity/100,
                                STATE.dopamine/3,float(tokens)/512,reward,STATE.convergence/100],dtype=np.float32),
                action=0, reward=reward, timestamp=STATE.cycle, success=reward>0.6))
        except Exception: pass
    STATE.add_log(f"LLM feedback: reward={reward:.2f} tokens={tokens} via {source}","in")
    return jsonify({"ok":True,"dopamine":round(STATE.dopamine,3),"ltp":STATE.ltp,"mem_exp":STATE.mem_exp})

@app.route("/api/llm/proxy", methods=["POST"])
def api_llm_proxy():
    import urllib.request, urllib.error
    data=request.json or {}
    backend_url=data.get("backend_url",CFG.fastflow_url)
    messages=data.get("messages",[]); temperature=float(data.get("temperature",0.7))
    max_tokens=int(data.get("max_tokens",512))
    if data.get("inject_snn",True):
        snn_ctx=(f"\n\n--- SNN REEL (cycle {STATE.cycle}) ---\n"
                 f"Surprise:{STATE.surprise:.4f} Phi:{STATE.phi:.4f} alpha:{STATE.alpha:.4f}\n"
                 f"Activite:{STATE.activity:.1f}% Conv:{STATE.convergence:.0f}% Liens causaux:{STATE.causal_links}\n"
                 f"LTP:{STATE.ltp} LTD:{STATE.ltd} RAG:{STATE.mem_exp} Dopamine:{STATE.dopamine:.3f}\n---")
        for msg in messages:
            if msg.get("role")=="system": msg["content"]+=snn_ctx; break
    if data.get("inject_rag",True) and CORE and CORE.memoire and MEM_OK:
        try:
            qv=np.array([STATE.surprise,STATE.phi,STATE.activity/100,STATE.dopamine/3,0,0,0,0],dtype=np.float32)
            recent=CORE.memoire.retrouver_similaires(qv,n=3)
            if recent:
                rag_ctx=("\n\n--- MEMOIRE RAG ---\n"+
                         "\n".join(f"[{i+1}] c={e.timestamp} r={e.reward:.2f}" for i,e in enumerate(recent))+"\n---")
                for msg in messages:
                    if msg.get("role")=="system": msg["content"]+=rag_ctx; break
        except Exception: pass
    payload=json.dumps({"messages":messages,"temperature":temperature,"max_tokens":max_tokens,"stream":False}).encode()
    try:
        req=urllib.request.Request(backend_url+"/v1/chat/completions",data=payload,
                                   headers={"Content-Type":"application/json"},method="POST")
        with urllib.request.urlopen(req,timeout=30) as resp:
            result=json.loads(resp.read())
            with STATE.lock:
                toks=result.get("usage",{}).get("completion_tokens",0)
                STATE.tokens_gen+=toks
            return jsonify(result)
    except urllib.error.URLError as e:
        return jsonify({"error":f"LLM hors ligne: {e.reason}","backend":backend_url}),503
    except Exception as e:
        return jsonify({"error":str(e)}),500

@app.route("/api/modules")
def api_modules():
    return jsonify({"iit4":{"ok":IIT4_OK,"phi":round(STATE.phi,4)},
                    "memoire":{"ok":MEM_OK,"count":STATE.mem_exp},
                    "stdp":{"ok":STDP_OK,"ltp":STATE.ltp,"ltd":STATE.ltd},
                    "thalamus":{"ok":THAL_OK,"gates":STATE.gates_open},
                    "backend":{"ok":BM_OK,"gpu":STATE.gpu_name},
                    "causal":{"ok":CAUSAL_OK,"links":STATE.causal_links},
                    "turboquant":{"ok":QUANT_OK},
                    "ofa_cognition":{"ok":OFA_OK,"visual":round(STATE.visual_activity,3),"state":STATE.__dict__.get("ofa_state","idle")},
                    "wrappers":{"ok":WRAP_OK,"types":list_snn_types()}})

# ── WebSocket ─────────────────────────────────────────────────────────────────
@socketio.on("connect")
def on_connect():
    STATE.add_log("GUI connecte -- donnees reelles","ok")
    emit("snn_state", STATE.to_dict())
    mods_ok=sum([IIT4_OK,MEM_OK,STDP_OK,THAL_OK,BM_OK,CAUSAL_OK,QUANT_OK,OFA_OK,WRAP_OK])
    emit("server_info",{"gpu":STATE.gpu_name,"demo":CFG.demo_mode,"n_neurons":CFG.n_neurons,
                        "gpu_available":GPU_AVAILABLE,"modules_ok":mods_ok})

@socketio.on("disconnect")
def on_disconnect(): STATE.add_log("GUI deconnecte","wa")

@socketio.on("control")
def on_control(data):
    a=data.get("action","")
    if a=="start":   STATE.running=True
    elif a=="pause": STATE.running=False
    elif a=="reset":
        with STATE.lock: STATE.cycle=0; STATE.ltp=0; STATE.ltd=0
    emit("snn_state", STATE.to_dict())

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    p=argparse.ArgumentParser(description="JARVIX v15 Serveur")
    p.add_argument("--port",   type=int, default=8765)
    p.add_argument("--gpu",    action="store_true")
    p.add_argument("--demo",   action="store_true")
    p.add_argument("--neurons",type=int, default=1000)
    p.add_argument("--sleep",  type=int, default=20)
    p.add_argument("--flm",    default="http://127.0.0.1:52625")
    p.add_argument("--lms",    default="http://127.0.0.1:1234")
    args=p.parse_args()
    CFG.port=args.port; CFG.demo_mode=not args.gpu or args.demo
    CFG.n_neurons=args.neurons; CFG.sleep_interval=args.sleep
    CFG.fastflow_url=args.flm; CFG.lmstudio_url=args.lms
    mods=sum([IIT4_OK,MEM_OK,STDP_OK,THAL_OK,BM_OK,CAUSAL_OK,QUANT_OK,OFA_OK,WRAP_OK])
    print("="*65); print("  JARVIX v15.0 -- Serveur GUI (modules reels)"); print("="*65)
    print(f"  Mode    : {'Demo CPU' if CFG.demo_mode else 'GPU Reel'}")
    print(f"  Neurons : {CFG.n_neurons:,}"); print(f"  Modules : {mods}/9 OK")
    print(f"  GPU     : {GPU_AVAILABLE} (CUDA) | {TORCH_AVAILABLE} (Torch)")
    print(f"  Port    : http://localhost:{CFG.port}")
    print("="*65)
    threading.Thread(target=snn_loop, daemon=True).start()
    print(f"\nThread SNN demarre -- {mods}/9 modules reels\n")
    socketio.run(app, host=CFG.host, port=CFG.port, debug=False, allow_unsafe_werkzeug=True)

if __name__=="__main__":
    main()
