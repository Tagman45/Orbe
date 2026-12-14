# JARVIX v2 — Corrections Architecture

## 🔧 Ce qui a été corrigé

### 1. RAG : FAISS → USearch HNSW

**Fichiers :** `rag_usearch.py`, `backend_local_v2.py`

| | Ancien (FAISS) | Nouveau (USearch) |
|---|---|---|
| Algorithme | IndexFlatIP (linéaire) | HNSW (logarithmique) |
| Vitesse CPU | Baseline | **4-8× plus rapide** |
| Mémoire | Haute | **3× plus légère** |
| GPU requis | Optionnel mais complexe | Non requis (AVX-512) |
| Installation | `faiss-gpu` souvent problématique | `pip install usearch` |
| API | faiss.IndexFlatIP | drop-in compatible |

```python
# Utilisation identique à l'ancien RAGEngine
from rag_usearch import RAGEngineUSearch
rag = RAGEngineUSearch()
rag.add_document("doc.txt", contenu)
résultats = rag.search("ma requête", top_k=3)
```

---

### 2. Flow Optique : Entrée principale → Superviseur asynchrone

**Fichiers :** `flow_supervisor.py`, `ofa_cognition_v2.py`

#### AVANT (problème)
```
SNN dépend du flow :
  frame → flow (2ms) → SNN (1ms) → total 3ms/cycle
  Si flow bloqué → SNN bloqué → perte fps
```

#### APRÈS (corrigé)
```
SNN est la voie principale :
  frame → SNN (1ms)                   [chaque cycle]
  frame → FlowSupervisor (2ms / 5)    [1 fois tous les 5 cycles]
  FlowSupervisor → correction signal → STDP (pondération légère)
  
  Overhead flow moyen : 2ms / 5 = 0.4ms/cycle
  Total cycle : ~1.4ms → 700+ fps théoriques
```

Le flow reste **actif et intelligent** — il corrige le SNN via STDP.
Il ne le bloque plus.

---

### 3. TurboQuant : Accélérateur actif intégré

**Fichiers :** `turbo_integrator.py`, `ofa_cognition_v2.py`

```python
# Activation automatique si turboquant.py présent
from turbo_integrator import TurboIntegrator
turbo = TurboIntegrator()  # auto-détecte TurboQuant

# Compresser les poids synaptiques
W_compressed = turbo.compress_weight("W_syn", W_fp32)
# → W stocké en INT8 (×4 mémoire), dequantifié pour le calcul

# Traces STDP en FP16 (précision préservée, mémoire réduite)
traces_fp16 = turbo.wrap_stdp_traces(traces_fp32)
# ... STDP update ...
traces_fp32 = turbo.unwrap_stdp_traces(traces_fp16)
```

**Si TurboQuant non disponible** : TurboIntegrator est un passthrough transparent.

---

## 🚀 Lancer le système

### Backend principal (JARVIX server)
```bash
pip install -r requirements_v2.txt
python jarvix_server.py
# GUI disponible sur http://localhost:8765
```

### Backend local SNN-LLM-RAG
```bash
python backend_local_v2.py
# API sur http://localhost:8765
# Nécessite LM Studio / Ollama sur localhost:1234
```

---

## 📁 Nouveaux fichiers v2

| Fichier | Rôle |
|---|---|
| `rag_usearch.py` | RAG avec USearch HNSW (remplace FAISS) |
| `flow_supervisor.py` | Flow optique asynchrone (superviseur SNN) |
| `turbo_integrator.py` | Intégrateur TurboQuant INT8 + FP16 STDP |
| `ofa_cognition_v2.py` | Moteur cognitif corrigé (architecture v2) |
| `backend_local_v2.py` | Backend SNN-LLM-RAG avec USearch |
| `requirements_v2.txt` | Dépendances mises à jour |

## ✅ Fonctions préservées

Toutes les fonctions existantes sont préservées :
- `dream()` — replay mémoire
- `imagine_between()` — interpolation souvenirs  
- `anticipate_next()` — prédiction frame future
- Hopfield recall associatif
- STDP 3-facteurs avec dopamine
- PredictiveCoding (utilisé pour anticipation/rêve, flow délégué)
- Interface SNN unchanged : `step()`, `receive_reward()`

## 🧪 Tests

```bash
python rag_usearch.py         # Test RAG USearch
python flow_supervisor.py     # Test FlowSupervisor
python turbo_integrator.py    # Test TurboIntegrator
python ofa_cognition_v2.py    # Test moteur cognitif v2
```
