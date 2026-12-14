#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — RAG USEARCH                                                        ║
║  Moteur RAG vectoriel haute-performance avec USearch                         ║
║                                                                              ║
║  Pourquoi USearch vs FAISS :                                                 ║
║    • 4-8× plus rapide sur CPU pour petites–moyennes bases (<500K vecteurs)   ║
║    • Mémoire ~3× plus légère (HNSW vs IndexFlatIP)                           ║
║    • Pas de GPU séparé requis (CPU vectorisé AVX-512 / NEON)                 ║
║    • Installation simple : pip install usearch                                ║
║    • API identique à FAISS → drop-in replacement                             ║
║                                                                              ║
║  Fallback automatique → numpy cosine si usearch absent                       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import threading
import time
import logging
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field

log = logging.getLogger("rag_usearch")

# ── Disponibilité bibliothèques ───────────────────────────────────────────────

USEARCH_AVAILABLE = False
SBERT_AVAILABLE   = False

try:
    from usearch.index import Index as USearchIndex
    USEARCH_AVAILABLE = True
    log.info("USearch disponible ✓")
except ImportError:
    log.warning("usearch non installé — pip install usearch — fallback numpy activé")

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
    log.info("sentence-transformers disponible ✓")
except ImportError:
    log.warning("sentence-transformers non installé — embeddings TF-IDF")


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass
class RAGConfig:
    embed_dim:    int   = 384       # all-MiniLM-L6-v2 → 384 dims
    top_k:        int   = 3         # résultats par défaut
    sim_threshold: float = 0.4      # score minimum
    chunk_size:   int   = 512       # taille chunk (chars)
    chunk_overlap: int  = 64        # overlap entre chunks
    model_name:   str   = "all-MiniLM-L6-v2"   # modèle SBERT local
    # USearch HNSW params (vitesse vs qualité)
    connectivity:  int  = 16        # HNSW M — connexions par nœud
    expansion_add: int  = 128       # ef_construction
    expansion_search: int = 64      # ef_search


# ── RAG Engine ────────────────────────────────────────────────────────────────

class RAGEngineUSearch:
    """
    Moteur RAG local avec USearch (HNSW) ou numpy fallback.

    Interface compatible drop-in avec l'ancien RAGEngine FAISS.
    Méthodes publiques :
        add_document(name, content) → dict
        search(query, top_k, threshold) → List[dict]
        get_stats() → dict
    """

    def __init__(self, config: Optional[RAGConfig] = None):
        self.cfg = config or RAGConfig()
        self._lock = threading.Lock()

        self.documents: List[Dict] = []
        self.chunks:    List[Dict] = []
        self._embeddings: Optional[np.ndarray] = None   # fallback numpy

        # Charger embedder
        self.embedder = None
        if SBERT_AVAILABLE:
            try:
                log.info(f"Chargement {self.cfg.model_name}…")
                self.embedder = SentenceTransformer(self.cfg.model_name)
                log.info("Embedder chargé ✓")
            except Exception as e:
                log.warning(f"Embedder échec: {e}")

        # Init index USearch
        self._index: Optional[Any] = None
        if USEARCH_AVAILABLE:
            try:
                self._index = USearchIndex(
                    ndim=self.cfg.embed_dim,
                    metric="cos",                   # similarité cosinus
                    connectivity=self.cfg.connectivity,
                    expansion_add=self.cfg.expansion_add,
                    expansion_search=self.cfg.expansion_search,
                )
                log.info(f"USearch HNSW initialisé (dim={self.cfg.embed_dim}) ✓")
            except Exception as e:
                log.warning(f"USearch init échec: {e}")
                self._index = None

        self._next_key: int = 0     # clé entière unique par vecteur

    # ── Chunking ──────────────────────────────────────────────────────────────

    def _chunk_text(self, text: str) -> List[str]:
        chunks, start = [], 0
        while start < len(text):
            end = min(start + self.cfg.chunk_size, len(text))
            chunks.append(text[start:end])
            start += self.cfg.chunk_size - self.cfg.chunk_overlap
        return chunks

    # ── Embedding ─────────────────────────────────────────────────────────────

    def _embed(self, texts: List[str]) -> np.ndarray:
        """Encode textes → embeddings normalisés L2 (N, embed_dim)."""
        if SBERT_AVAILABLE and self.embedder:
            emb = self.embedder.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=32,
            )
            return np.asarray(emb, dtype=np.float32)

        # Fallback TF-IDF
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError:
            # Ultra-fallback : random (pour tests)
            emb = np.random.randn(len(texts), self.cfg.embed_dim).astype(np.float32)
            norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
            return emb / norms

        if not hasattr(self, "_tfidf"):
            all_known = [c["text"] for c in self.chunks] + texts
            self._tfidf = TfidfVectorizer(max_features=self.cfg.embed_dim)
            self._tfidf.fit(all_known)

        raw = self._tfidf.transform(texts).toarray().astype(np.float32)
        # Padder / tronquer au embed_dim
        if raw.shape[1] < self.cfg.embed_dim:
            raw = np.pad(raw, ((0, 0), (0, self.cfg.embed_dim - raw.shape[1])))
        else:
            raw = raw[:, :self.cfg.embed_dim]
        norms = np.linalg.norm(raw, axis=1, keepdims=True) + 1e-9
        return raw / norms

    # ── Ajout de documents ────────────────────────────────────────────────────

    def add_document(self, name: str, content: str,
                     doc_id: Optional[str] = None) -> Dict:
        with self._lock:
            if doc_id is None:
                doc_id = f"doc_{len(self.documents)}_{int(time.time())}"

            text_chunks = self._chunk_text(content)
            doc = {
                "id": doc_id, "name": name,
                "content": content, "num_chunks": len(text_chunks)
            }
            self.documents.append(doc)

            new_chunks = [
                {"doc_id": doc_id, "doc_name": name, "text": c, "idx": i}
                for i, c in enumerate(text_chunks)
            ]
            self.chunks.extend(new_chunks)

            if new_chunks:
                emb = self._embed([c["text"] for c in new_chunks])  # (N, D)
                self._add_to_index(emb)

            log.info(f"Document '{name}' ajouté : {len(text_chunks)} chunks")
            return doc

    def _add_to_index(self, emb: np.ndarray):
        """Ajoute les vecteurs à USearch ou au fallback numpy."""
        n = emb.shape[0]
        keys = np.arange(self._next_key, self._next_key + n, dtype=np.uint64)
        self._next_key += n

        if self._index is not None:
            try:
                self._index.add(keys, emb)
                return
            except Exception as e:
                log.warning(f"USearch add échec: {e} — fallback numpy")

        # Numpy fallback
        self._embeddings = (
            np.vstack([self._embeddings, emb])
            if self._embeddings is not None else emb.copy()
        )

    # ── Recherche ─────────────────────────────────────────────────────────────

    def search(self, query: str,
               top_k: Optional[int] = None,
               threshold: Optional[float] = None) -> List[Dict]:
        if not self.chunks:
            return []

        k     = top_k     or self.cfg.top_k
        thresh = threshold or self.cfg.sim_threshold
        q_emb = self._embed([query])  # (1, D)

        results = []

        if self._index is not None and len(self._index) > 0:
            # ── USearch HNSW ──────────────────────────────────────────────────
            try:
                k_search = min(k, len(self._index))
                matches  = self._index.search(q_emb[0], k_search)
                # matches.keys → indices, matches.distances → 1 - cosine
                for key, dist in zip(matches.keys, matches.distances):
                    # USearch: métrique 'cos' retourne distance cosine ∈ [0,2]
                    # 0 = identique, 2 = opposé
                    # → similarité = 1 - dist/2  (range [0,1])
                    score = float(1.0 - dist / 2.0)
                    if score >= thresh:
                        idx = int(key)
                        if 0 <= idx < len(self.chunks):
                            chunk = self.chunks[idx].copy()
                            chunk["score"] = round(score, 4)
                            results.append(chunk)
            except Exception as e:
                log.warning(f"USearch search échec: {e} — fallback numpy")
                results = self._numpy_search(q_emb, k, thresh)

        elif self._embeddings is not None:
            results = self._numpy_search(q_emb, k, thresh)

        return sorted(results, key=lambda x: x["score"], reverse=True)

    def _numpy_search(self, q_emb: np.ndarray,
                      k: int, thresh: float) -> List[Dict]:
        """Recherche cosine via produit matriciel numpy."""
        sims = (self._embeddings @ q_emb.T).squeeze()
        if sims.ndim == 0:
            sims = np.array([float(sims)])
        top_ids = np.argsort(sims)[::-1][:k]
        results = []
        for idx in top_ids:
            score = float(sims[idx])
            if score >= thresh:
                chunk = self.chunks[idx].copy()
                chunk["score"] = round(score, 4)
                results.append(chunk)
        return results

    # ── Stats ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict:
        index_size = (
            len(self._index) if self._index is not None
            else (len(self._embeddings) if self._embeddings is not None else 0)
        )
        return {
            "num_docs":     len(self.documents),
            "num_chunks":   len(self.chunks),
            "index_size":   index_size,
            "backend":      "usearch_hnsw" if (self._index is not None and len(self._index) > 0)
                            else "numpy_cosine",
            "embed_dim":    self.cfg.embed_dim,
            "sbert":        SBERT_AVAILABLE,
            "usearch":      USEARCH_AVAILABLE,
        }


    # ── Persistance disque ────────────────────────────────────────────────────

    def save(self, path: str):
        """Sauvegarde l'index et les chunks sur disque."""
        import pickle
        data = {
            "documents":    self.documents,
            "chunks":       self.chunks,
            "embeddings":   self._embeddings,
            "next_key":     self._next_key,
        }
        with open(path + ".pkl", "wb") as f:
            pickle.dump(data, f)
        if self._index is not None and len(self._index) > 0:
            try:
                self._index.save(path + ".usearch")
            except Exception as e:
                log.warning(f"USearch save index: {e}")
        log.info(f"Index sauvegardé → {path}")

    def load(self, path: str) -> bool:
        """Charge l'index depuis le disque. Retourne True si succès."""
        import pickle
        try:
            with open(path + ".pkl", "rb") as f:
                data = pickle.load(f)
            self.documents    = data["documents"]
            self.chunks       = data["chunks"]
            self._embeddings  = data["embeddings"]
            self._next_key    = data["next_key"]
            if self._index is not None:
                try:
                    self._index.load(path + ".usearch")
                    log.info(f"Index USearch chargé ← {path} ({len(self._index)} vecteurs)")
                except Exception:
                    log.warning("Index USearch non trouvé — reconstruction numpy")
            return True
        except FileNotFoundError:
            return False
        except Exception as e:
            log.warning(f"load échec: {e}")
            return False

    def delete_document(self, doc_id: str) -> bool:
        """
        Supprime un document et ses chunks de l'index.
        Note: USearch HNSW ne supporte pas la suppression native — rebuild si nécessaire.
        """
        with self._lock:
            # Trouver les chunks associés
            chunk_indices = [i for i, c in enumerate(self.chunks) if c["doc_id"] == doc_id]
            if not chunk_indices:
                return False

            # Supprimer de la liste chunks
            self.chunks = [c for c in self.chunks if c["doc_id"] != doc_id]
            self.documents = [d for d in self.documents if d["id"] != doc_id]

            # Rebuild embeddings numpy
            if self._embeddings is not None:
                mask = np.ones(len(self._embeddings) + len(chunk_indices), dtype=bool)
                for i in chunk_indices:
                    if i < len(mask):
                        mask[i] = False
                keep = [i for i in range(len(self._embeddings)) if i not in chunk_indices]
                if keep:
                    self._embeddings = self._embeddings[keep]
                else:
                    self._embeddings = None

            # Rebuild USearch index (coûteux mais correct)
            if self._index is not None and len(self.chunks) > 0:
                try:
                    from usearch.index import Index as USearchIndex
                    self._index = USearchIndex(
                        ndim=self.cfg.embed_dim,
                        metric="cos",
                        connectivity=self.cfg.connectivity,
                        expansion_add=self.cfg.expansion_add,
                        expansion_search=self.cfg.expansion_search,
                    )
                    if self.chunks:
                        all_texts = [c["text"] for c in self.chunks]
                        emb = self._embed(all_texts)
                        keys = np.arange(len(emb), dtype=np.uint64)
                        self._index.add(keys, emb)
                        self._next_key = len(emb)
                    log.info(f"Index rebuild après delete '{doc_id}': {len(self.chunks)} chunks")
                except Exception as e:
                    log.warning(f"Rebuild index: {e}")

            return True


# ── Tests ─────────────────────────────────────────────────────────────────────

def run_tests():
    p, t = 0, 0
    def test(nom, ok, info=""):
        nonlocal p, t; t += 1
        if ok: p += 1
        print(f"  {'✅' if ok else '❌'} {nom}" + (f" — {info}" if info else ""))

    print("\n=== RAGEngineUSearch Tests ===")
    rag = RAGEngineUSearch()
    test("Instanciation", rag is not None)

    doc = rag.add_document("test.md",
        "Les Spiking Neural Networks (SNN) utilisent des neurones LIF. "
        "USearch est un moteur de recherche vectorielle basé sur HNSW. "
        "TurboQuant permet la quantification INT8/INT4 pour accélérer les inférences. "
        "Le flow optique est un signal auxiliaire, pas une entrée principale du SNN."
    )
    test("add_document retourne dict", isinstance(doc, dict))
    test("Document enregistré", len(rag.documents) == 1)

    results = rag.search("USearch vectoriel HNSW", top_k=2)
    test("search retourne liste", isinstance(results, list))
    test("Résultats non vides", len(results) >= 1, str(results[:1]))

    if results:
        test("Score présent", "score" in results[0])
        test("Score [0,1]", 0 <= results[0]["score"] <= 1)

    stats = rag.get_stats()
    test("Stats num_docs = 1", stats["num_docs"] == 1)
    test("Backend détecté", "backend" in stats, stats.get("backend"))

    print(f"\n  {p}/{t} tests passés")
    print(f"  Backend actif : {rag.get_stats()['backend']}")
    print(f"  USearch dispo : {USEARCH_AVAILABLE}")
    print(f"  SBERT   dispo : {SBERT_AVAILABLE}")

if __name__ == "__main__":
    run_tests()
