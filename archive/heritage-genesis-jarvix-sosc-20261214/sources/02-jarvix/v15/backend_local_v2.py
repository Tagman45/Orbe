#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
═══════════════════════════════════════════════════════════════════
  SNN-LLM-RAG LOCAL BACKEND — 100% offline, zéro API externe
  
  Stack complète locale :
  - SNN réel : snnTorch + CUDA (RTX 5070) ou CPU fallback
  - RAG      : USearch HNSW + embeddings sentence-transformers local
  - LLM      : LM Studio / FastFlow / Ollama sur localhost:1234
  - Parallélisme : asyncio + ThreadPoolExecutor (SNN async)
  - API      : FastAPI avec CORS pour le frontend HTML
  
  Dépendances (pip install) :
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    pip install snntorch fastapi uvicorn usearch sentence-transformers
    pip install numpy scipy aiohttp aiofiles python-multipart
    
  USearch remplace FAISS : plus rapide CPU, même API, pip install usearch
    
  Lancer :
    python backend_local.py
    # Écoute sur http://localhost:8765
═══════════════════════════════════════════════════════════════════
"""

import asyncio
import json
import logging
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, List, Dict, Any
import traceback

import numpy as np
import torch
import torch.nn as nn
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import aiohttp

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
log = logging.getLogger("snn-llm")

# ── Config ─────────────────────────────────────────────────────────────────
class Config:
    # LLM local — LM Studio écoute sur 1234, FastFlow sur 52625, Ollama sur 11434
    LLM_HOST = os.getenv("LLM_HOST", "127.0.0.1")
    LLM_PORT = int(os.getenv("LLM_PORT", "1234"))          # LM Studio par défaut
    LLM_MODEL = os.getenv("LLM_MODEL", "local-model")      # Nom du modèle chargé dans LM Studio
    LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))
    
    # Backend API
    API_PORT = int(os.getenv("API_PORT", "8765"))
    
    # SNN
    SNN_NUM_INPUTS  = int(os.getenv("SNN_INPUTS", "512"))
    SNN_NUM_HIDDEN  = int(os.getenv("SNN_HIDDEN", "1024"))
    SNN_NUM_OUTPUTS = int(os.getenv("SNN_OUTPUTS", "64"))
    SNN_NUM_STEPS   = int(os.getenv("SNN_STEPS", "25"))
    SNN_BETA        = float(os.getenv("SNN_BETA", "0.95"))
    SNN_THRESHOLD   = float(os.getenv("SNN_THRESH", "0.5"))
    
    # RAG
    EMBED_DIM    = int(os.getenv("EMBED_DIM", "384"))
    RAG_TOP_K    = int(os.getenv("RAG_TOPK", "3"))
    RAG_SIM_THRESH = float(os.getenv("RAG_THRESH", "0.5"))
    DOCS_DIR     = Path(os.getenv("DOCS_DIR", "./rag_docs"))
    
    # GPU
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

cfg = Config()
cfg.DOCS_DIR.mkdir(exist_ok=True)
log.info(f"Device: {cfg.DEVICE}")
if cfg.DEVICE == "cuda":
    log.info(f"GPU: {torch.cuda.get_device_name(0)}")

# ══════════════════════════════════════════════════════════════════════════
#  1. SNN RÉEL — snnTorch LIF avec surrogate gradient
# ══════════════════════════════════════════════════════════════════════════
try:
    import snntorch as snn
    from snntorch import surrogate, functional as SF
    from snntorch import spikegen
    SNN_AVAILABLE = True
    log.info("snnTorch disponible ✓")
except ImportError:
    SNN_AVAILABLE = False
    log.warning("snnTorch non installé — SNN en mode fallback numpy")

class LIFNeuron:
    """Fallback LIF sans snnTorch (numpy pur, CPU)"""
    def __init__(self, beta=0.95, threshold=0.5):
        self.beta = beta
        self.threshold = threshold
    
    def forward(self, current, mem):
        mem = self.beta * mem + current
        spike = (mem >= self.threshold).astype(np.float32)
        mem = mem * (1.0 - spike)  # reset
        return spike, mem

class SNNModel(nn.Module):
    """SNN LIF 2 couches avec surrogate gradient (snnTorch)"""
    def __init__(self, num_inputs, num_hidden, num_outputs, beta, threshold):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid(slope=25)
        
        self.fc1   = nn.Linear(num_inputs, num_hidden, bias=False)
        self.lif1  = snn.Leaky(beta=beta, threshold=threshold, spike_grad=spike_grad)
        self.fc2   = nn.Linear(num_hidden, num_outputs, bias=False)
        self.lif2  = snn.Leaky(beta=beta, threshold=threshold, spike_grad=spike_grad)
        
    def forward(self, x_seq):
        """
        x_seq: (T, B, num_inputs) — séquence temporelle de spikes
        returns: spk_rec (T, B, num_outputs), mem_rec (T, B, num_outputs)
        """
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        spk_rec, mem_rec = [], []
        
        for t in range(x_seq.shape[0]):
            cur1       = self.fc1(x_seq[t])
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2       = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            spk_rec.append(spk2)
            mem_rec.append(mem2)
        
        return torch.stack(spk_rec), torch.stack(mem_rec)

class SNNProcessor:
    """Wrapper SNN avec encode/decode texte→spikes→vecteur"""
    
    def __init__(self):
        self.device = cfg.DEVICE
        self.num_steps = cfg.SNN_NUM_STEPS
        self.surprise_history: List[float] = []
        self._lock = threading.Lock()
        
        if SNN_AVAILABLE:
            self.model = SNNModel(
                cfg.SNN_NUM_INPUTS, cfg.SNN_NUM_HIDDEN, cfg.SNN_NUM_OUTPUTS,
                cfg.SNN_BETA, cfg.SNN_THRESHOLD
            ).to(self.device)
            self.model.eval()
            log.info(f"SNN snnTorch chargé sur {self.device} — {sum(p.numel() for p in self.model.parameters()):,} paramètres")
        else:
            self.lif = LIFNeuron(cfg.SNN_BETA, cfg.SNN_THRESHOLD)
            log.info("SNN fallback numpy (LIF manuel)")
    
    def _text_to_spike_train(self, text: str) -> np.ndarray:
        """Encode texte → train de spikes (T, num_inputs)"""
        # Bag-of-chars hashing dans espace num_inputs
        tokens = text.lower().split()
        rates  = np.zeros(cfg.SNN_NUM_INPUTS, dtype=np.float32)
        for i, tok in enumerate(tokens[:cfg.SNN_NUM_INPUTS]):
            h = hash(tok) % cfg.SNN_NUM_INPUTS
            rates[h] = min(1.0, rates[h] + len(tok) / 20.0)
        # Rate coding → spike train stochastique
        spike_train = np.zeros((self.num_steps, cfg.SNN_NUM_INPUTS), dtype=np.float32)
        for t in range(self.num_steps):
            spike_train[t] = (np.random.rand(cfg.SNN_NUM_INPUTS) < rates).astype(np.float32)
        return spike_train
    
    def process(self, text: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        spike_train = self._text_to_spike_train(text)
        
        if SNN_AVAILABLE:
            with self._lock:
                x = torch.tensor(spike_train, dtype=torch.float32).unsqueeze(1).to(self.device)  # (T,1,D)
                with torch.no_grad():
                    spk_out, mem_out = self.model(x)
                
                spk_np  = spk_out.squeeze(1).cpu().numpy()   # (T, num_outputs)
                mem_np  = mem_out.squeeze(1).cpu().numpy()
                
                spike_rate    = float(spk_np.mean())
                active_neurons = int((spk_np.sum(0) > 0).sum())
                membrane_avg  = float(mem_np[-1].mean())
                output_vector = spk_np.mean(0).tolist()       # Vecteur de sortie SNN
        else:
            # Fallback numpy
            mem = np.zeros(cfg.SNN_NUM_INPUTS)
            all_spikes = []
            for t in range(self.num_steps):
                spk, mem = self.lif.forward(spike_train[t], mem)
                all_spikes.append(spk)
            spk_np = np.array(all_spikes)
            spike_rate    = float(spk_np.mean())
            active_neurons = int((spk_np.sum(0) > 0).sum())
            membrane_avg  = float(mem.mean())
            output_vector = spk_np.mean(0)[:cfg.SNN_NUM_OUTPUTS].tolist()
        
        # Surprise = variance du taux de spike dans le temps
        spike_per_step = spk_np.mean(1) if len(spk_np.shape) > 1 else spk_np
        surprise = float(np.var(spike_per_step) * 20.0)
        surprise = min(1.0, surprise)
        
        self.surprise_history.append(surprise)
        if len(self.surprise_history) > 100:
            self.surprise_history.pop(0)
        
        latency_ms = (time.perf_counter() - t0) * 1000
        
        # Spikes pour visualisation (échantillon)
        spike_vis = []
        for t in range(min(self.num_steps, 25)):
            row = spk_np[t] if len(spk_np.shape) > 1 else spk_np
            indices = np.where(row[:20] > 0)[0].tolist()
            for n in indices:
                spike_vis.append({"t": t, "n": n})
        
        return {
            "spike_rate":    round(spike_rate, 4),
            "active_neurons": active_neurons,
            "membrane_avg":  round(membrane_avg, 4),
            "surprise":      round(surprise, 4),
            "output_vector": output_vector[:16],  # 16 dims pour le contexte LLM
            "latency_ms":    round(latency_ms, 2),
            "spikes_vis":    spike_vis,
            "num_steps":     self.num_steps,
            "dominant_pattern": "HIGH" if spike_rate > 0.3 else "MODERATE" if spike_rate > 0.1 else "SPARSE"
        }

# ══════════════════════════════════════════════════════════════════════════
#  2. RAG LOCAL — USearch HNSW + sentence-transformers local
#     USearch remplace FAISS : 4-8× plus rapide CPU, HNSW vs IndexFlatIP
#     pip install usearch sentence-transformers
# ══════════════════════════════════════════════════════════════════════════
from rag_usearch import RAGEngineUSearch, RAGConfig, USEARCH_AVAILABLE, SBERT_AVAILABLE

# Alias drop-in : RAGEngine → RAGEngineUSearch
class RAGEngine(RAGEngineUSearch):
    """Wrapper drop-in : remplace l'ancien RAGEngine FAISS par USearch HNSW."""
    def __init__(self):
        rag_cfg = RAGConfig(
            embed_dim=cfg.EMBED_DIM,
            top_k=cfg.RAG_TOP_K,
            sim_threshold=cfg.RAG_SIM_THRESH,
        )
        super().__init__(config=rag_cfg)
    
    def get_stats(self):
        stats = super().get_stats()
        # Compatibilité avec l'ancien champ faiss_gpu
        stats["faiss_gpu"] = False
        stats["usearch"] = USEARCH_AVAILABLE
        return stats

log.info(f"RAG backend : {'USearch HNSW' if USEARCH_AVAILABLE else 'numpy cosine'}")

# ══════════════════════════════════════════════════════════════════════════
#  3. LLM LOCAL — LM Studio / FastFlow / Ollama (localhost:PORT)
# ══════════════════════════════════════════════════════════════════════════
class LocalLLM:
    """
    Client OpenAI-compatible pour tout serveur local :
    - LM Studio  → localhost:1234
    - FastFlow   → localhost:52625
    - Ollama     → localhost:11434
    Pas de clé API, pas d'internet.
    """
    
    def __init__(self):
        self.base_url = f"http://{cfg.LLM_HOST}:{cfg.LLM_PORT}/v1"
        self.model    = cfg.LLM_MODEL
        log.info(f"LLM local: {self.base_url} — modèle: {self.model}")
    
    async def check_available(self) -> bool:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self.base_url}/models",
                    timeout=aiohttp.ClientTimeout(total=3)
                ) as r:
                    if r.status == 200:
                        data = await r.json()
                        models = [m.get("id","?") for m in data.get("data",[])]
                        log.info(f"LLM disponible: {models}")
                        if models and self.model == "local-model":
                            self.model = models[0]
                        return True
        except Exception as e:
            log.warning(f"LLM non joignable sur {self.base_url}: {e}")
        return False
    
    async def chat_stream(self, messages: List[Dict], system: str,
                          temperature: float = 0.7, max_tokens: int = 800):
        """Générateur async streaming — yield chunks de texte"""
        payload = {
            "model":       self.model,
            "messages":    [{"role": "system", "content": system}] + messages,
            "temperature": temperature,
            "max_tokens":  max_tokens,
            "stream":      True
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=cfg.LLM_TIMEOUT)
                ) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        yield f"[ERREUR LLM {resp.status}]: {body[:200]}"
                        return
                    
                    async for line_bytes in resp.content:
                        line = line_bytes.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            text  = delta.get("content", "")
                            if text:
                                yield text
                        except json.JSONDecodeError:
                            continue
        except aiohttp.ClientConnectorError:
            yield (
                f"\n\n⚠️ LLM local non joignable sur {self.base_url}\n"
                f"Lance LM Studio / FastFlow / Ollama sur le port {cfg.LLM_PORT}\n"
                f"LM Studio : démarrer le serveur local\n"
                f"FastFlow  : flm serve MODEL --port {cfg.LLM_PORT}\n"
                f"Ollama    : ollama serve"
            )
        except asyncio.TimeoutError:
            yield f"\n\n⚠️ Timeout ({cfg.LLM_TIMEOUT}s) — modèle trop lent ou bloqué"
        except Exception as e:
            yield f"\n\n⚠️ Erreur LLM: {e}"
    
    async def chat(self, messages: List[Dict], system: str,
                   temperature: float = 0.7, max_tokens: int = 800) -> str:
        """Non-streaming — retourne texte complet"""
        full = ""
        async for chunk in self.chat_stream(messages, system, temperature, max_tokens):
            full += chunk
        return full

# ══════════════════════════════════════════════════════════════════════════
#  4. PIPELINE HYBRIDE — SNN + RAG + LLM
# ══════════════════════════════════════════════════════════════════════════
class HybridPipeline:
    """
    Pipeline complet async :
    SNN (thread pool) ‖ RAG (async) → LLM (streaming)
    SNN et RAG tournent en parallèle, résultats fusionnés avant LLM
    """
    
    def __init__(self):
        self.snn = SNNProcessor()
        self.rag = RAGEngine()
        self.llm = LocalLLM()
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="snn")
        
        # Seed RAG avec docs d'exemple
        self._seed_rag()
    
    def _seed_rag(self):
        seed_docs = [
            ("snn_architecture.md",
             "Spiking Neural Networks (SNNs) utilisent des neurones LIF (Leaky Integrate-and-Fire). "
             "La règle STDP (Spike-Timing Dependent Plasticity) permet l'apprentissage non-supervisé. "
             "snnTorch implémente les SNN sur GPU avec surrogate gradient pour la backpropagation. "
             "Beta (decay membranaire) contrôle l'intégration temporelle. "
             "Threshold contrôle la sensibilité. "
             "L'architecture correcte : SNN = voie principale, flow optique = superviseur asynchrone. "
             "NVDEC sur RTX 5070 Windows nécessite CUDA 12.4+ et PyTorch nightly."),
            ("rag_local.md",
             "FAISS (Facebook AI Similarity Search) permet la recherche vectorielle ultra-rapide. "
             "all-MiniLM-L6-v2 est un modèle d'embedding léger (22M params, 384 dims) qui tourne localement. "
             "Le chunking avec overlap (512 chars, 64 overlap) évite la perte de contexte. "
             "La similarité cosine après normalisation L2 donne des scores entre 0 et 1. "
             "FAISS GPU accélère la recherche sur grandes bases (>100K chunks)."),
            ("llm_local.md",
             "LM Studio : serveur OpenAI-compatible sur localhost:1234, supporte GGUF, MLX. "
             "FastFlow : flm serve MODEL --npu 50 --port 52625 pour AMD NPU. "
             "Ollama : ollama serve, port 11434, modèles llama, mistral, qwen. "
             "Tous exposent /v1/chat/completions compatible OpenAI. "
             "Zéro API externe, zéro clé, 100% offline."),
        ]
        for name, content in seed_docs:
            self.rag.add_document(name, content)
    
    def _run_snn_sync(self, text: str) -> Dict:
        """SNN dans thread pool pour ne pas bloquer l'event loop"""
        return self.snn.process(text)
    
    def _build_system_prompt(self, snn_result: Dict, rag_results: List[Dict],
                             snn_weight: float = 0.6) -> str:
        parts = [
            "Tu es un assistant IA hybride SNN-LLM, 100% local, zéro API externe.",
            "Tu réponds en français, de façon précise et technique.",
            "",
        ]
        
        # SNN context
        parts += [
            f"[SNN — poids coopération {snn_weight:.2f}]",
            f"- Taux de spike: {snn_result['spike_rate']*100:.1f}%",
            f"- Neurones actifs: {snn_result['active_neurons']}",
            f"- Potentiel membranaire: {snn_result['membrane_avg']:.3f}",
            f"- Pattern dominant: {snn_result['dominant_pattern']}",
            f"- Surprise prédictive: {snn_result['surprise']*100:.0f}%",
            f"- Vecteur SNN: [{', '.join(f'{v:.2f}' for v in snn_result['output_vector'][:8])}]",
            "",
        ]
        
        # RAG context
        if rag_results:
            parts.append(f"[RAG — {len(rag_results)} documents récupérés localement]")
            for i, r in enumerate(rag_results):
                parts.append(f"\nDocument {i+1} (sim={r['score']:.2f}) [{r['doc_name']}]:")
                parts.append(r['text'][:400])
            parts.append("\nFonde ta réponse sur ces documents en priorité.")
        
        return "\n".join(parts)
    
    async def process(self, message: str, history: List[Dict],
                      params: Dict) -> Dict:
        """Lance SNN + RAG en parallèle, puis LLM"""
        t0 = time.perf_counter()
        loop = asyncio.get_event_loop()
        
        # SNN async (thread pool pour ne pas bloquer)
        snn_task = loop.run_in_executor(self.executor, self._run_snn_sync, message)
        
        # RAG async
        async def run_rag():
            t = time.perf_counter()
            results = self.rag.search(
                message,
                top_k=params.get("top_k", cfg.RAG_TOP_K),
                threshold=params.get("rag_threshold", cfg.RAG_SIM_THRESH)
            )
            return results, (time.perf_counter() - t) * 1000
        
        # Parallèle réel : SNN et RAG simultanément
        snn_result, (rag_results, rag_lat) = await asyncio.gather(snn_task, run_rag())
        snn_lat = snn_result["latency_ms"]
        
        system = self._build_system_prompt(
            snn_result, rag_results,
            snn_weight=params.get("snn_weight", 0.6)
        )
        
        total_pre = (time.perf_counter() - t0) * 1000
        
        # Stats cognitives (disponibles si OFACognition est actif)
        cognitive_stats = {}
        if hasattr(self, "cognition") and self.cognition:
            try:
                st = self.cognition.get_status()
                cognitive_stats = {
                    "flow_active": st.get("modules", {}).get("flow_supervisor", False),
                    "flow_supervision_rate": st.get("flow_supervision_rate", 5),
                    "flow_stats": st.get("flow_stats", {}),
                    "turbo_active": st.get("modules", {}).get("turbo", False),
                    "turbo_stats": st.get("turbo_stats", {}),
                }
            except Exception:
                pass

        return {
            "snn":      snn_result,
            "rag":      {"results": rag_results, "latency_ms": round(rag_lat, 2)},
            "system":   system,
            "history":  history + [{"role": "user", "content": message}],
            "cognitive": cognitive_stats,
            "timings":  {
                "snn_ms": round(snn_lat, 2),
                "rag_ms": round(rag_lat, 2),
                "pre_ms": round(total_pre, 2)
            }
        }

# ══════════════════════════════════════════════════════════════════════════
#  5. FASTAPI — API locale pour le frontend
# ══════════════════════════════════════════════════════════════════════════
app = FastAPI(title="SNN-LLM Local Backend", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8765","http://127.0.0.1:8765","null"],  # local seulement
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = HybridPipeline()

# ── Modèles Pydantic ───────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message:   str
    history:   List[Dict] = []
    params:    Dict[str, Any] = {}

class DocRequest(BaseModel):
    name:    str
    content: str

# ── Endpoints ──────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    llm_ok = await pipeline.llm.check_available()
    rag    = pipeline.rag.get_stats()
    return {
        "status":      "ok",
        "device":      cfg.DEVICE,
        "llm_local":   llm_ok,
        "llm_url":     pipeline.llm.base_url,
        "llm_model":   pipeline.llm.model,
        "snn_backend": "snntorch" if SNN_AVAILABLE else "numpy-fallback",
        "rag":         rag,
        "gpu_name":    torch.cuda.get_device_name(0) if cfg.DEVICE == "cuda" else "CPU"
    }

@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    Endpoint streaming SSE :
    1. Lance SNN + RAG en parallèle
    2. Stream les événements SNN/RAG comme metadata SSE
    3. Stream les tokens LLM
    """
    async def event_generator():
        try:
            # Phase 1 : SNN + RAG
            yield f"data: {json.dumps({'type': 'status', 'msg': 'SNN + RAG en cours...'})}\n\n"
            
            result = await pipeline.process(req.message, req.history, req.params)
            
            # Envoie metadata SNN + RAG
            yield f"data: {json.dumps({'type': 'snn', 'data': result['snn']})}\n\n"
            yield f"data: {json.dumps({'type': 'rag', 'data': {'results': result['rag']['results'][:3], 'latency_ms': result['rag']['latency_ms']}})}\n\n"
            # Émettre les stats cognitives (FlowSupervisor + TurboQuant)
            if "cognitive" in result:
                yield f"data: {json.dumps({'type': 'cognitive', 'data': result['cognitive']})}\n\n"
            yield f"data: {json.dumps({'type': 'timings', 'data': result['timings']})}\n\n"
            
            # Phase 2 : LLM streaming
            yield f"data: {json.dumps({'type': 'status', 'msg': 'LLM en cours...'})}\n\n"
            
            t_llm = time.perf_counter()
            token_count = 0
            
            async for token in pipeline.llm.chat_stream(
                result["history"],
                result["system"],
                temperature=req.params.get("temperature", 0.7),
                max_tokens=req.params.get("max_tokens", 800)
            ):
                token_count += 1
                elapsed = (time.perf_counter() - t_llm) * 1000
                yield f"data: {json.dumps({'type': 'token', 'text': token, 'count': token_count, 'ms': round(elapsed)})}\n\n"
            
            llm_total = (time.perf_counter() - t_llm) * 1000
            tps = round(token_count / (llm_total / 1000 + 0.001), 1)
            
            yield f"data: {json.dumps({'type': 'done', 'tokens': token_count, 'llm_ms': round(llm_total), 'tps': tps})}\n\n"
        
        except Exception as e:
            log.error(traceback.format_exc())
            yield f"data: {json.dumps({'type': 'error', 'msg': str(e)})}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )

@app.post("/doc/add")
async def add_doc(req: DocRequest):
    doc = pipeline.rag.add_document(req.name, req.content)
    return {"ok": True, "doc": doc, "stats": pipeline.rag.get_stats()}

@app.post("/doc/upload")
async def upload_doc(file: UploadFile = File(...)):
    content = (await file.read()).decode("utf-8", errors="replace")
    doc = pipeline.rag.add_document(file.filename, content)
    return {"ok": True, "doc": doc, "stats": pipeline.rag.get_stats()}

@app.get("/rag/stats")
async def rag_stats():
    return pipeline.rag.get_stats()

@app.get("/snn/stats")
async def snn_stats():
    surprise_hist = pipeline.snn.surprise_history[-20:]
    return {
        "device":          cfg.DEVICE,
        "backend":         "snntorch" if SNN_AVAILABLE else "numpy",
        "num_inputs":      cfg.SNN_NUM_INPUTS,
        "num_hidden":      cfg.SNN_NUM_HIDDEN,
        "num_outputs":     cfg.SNN_NUM_OUTPUTS,
        "num_steps":       cfg.SNN_NUM_STEPS,
        "beta":            cfg.SNN_BETA,
        "threshold":       cfg.SNN_THRESHOLD,
        "surprise_history": surprise_hist,
        "avg_surprise":    round(np.mean(surprise_hist) if surprise_hist else 0, 4),
    }

@app.get("/llm/models")
async def llm_models():
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(f"{pipeline.llm.base_url}/models", timeout=aiohttp.ClientTimeout(total=5)) as r:
                if r.status == 200:
                    return await r.json()
    except Exception as e:
        return {"error": str(e), "hint": f"Lance LM Studio/FastFlow sur {pipeline.llm.base_url}"}

# ── Launch ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info(f"═══════════════════════════════════════════════")
    log.info(f"  SNN-LLM Local Backend")
    log.info(f"  API    : http://localhost:{cfg.API_PORT}")
    log.info(f"  Device : {cfg.DEVICE}")
    log.info(f"  LLM    : {pipeline.llm.base_url}")
    log.info(f"  SNN    : {'snnTorch' if SNN_AVAILABLE else 'numpy fallback'}")
    log.info(f"  FAISS  : {'GPU' if (FAISS_AVAILABLE and cfg.DEVICE=='cuda') else 'CPU' if FAISS_AVAILABLE else 'numpy'}")
    log.info(f"═══════════════════════════════════════════════")
    uvicorn.run(app, host="0.0.0.0", port=cfg.API_PORT, log_level="info")
