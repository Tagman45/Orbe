#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  JARVIX — VISUAL MEMORY                                                      ║
║  Base de données JPEG organisée — mémoire visuelle à long terme              ║
║                                                                              ║
║  Organisation :                                                               ║
║    memory/scenes/      ← lieux mémorisés                                    ║
║    memory/objects/     ← objets reconnus                                     ║
║    memory/movements/   ← flow fields (.npy)                                 ║
║    memory/sequences/   ← séquences courtes (frames)                         ║
║    memory/generated/   ← images imaginées par le SNN                        ║
║                                                                              ║
║  1 JPEG 1080p ≈ 200KB · 10 000 images ≈ 2GB VRAM                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import json
import time
import hashlib
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass, field, asdict
from enum import Enum

# Optional deps
CV2_AVAILABLE   = False
TORCH_AVAILABLE = False
PIL_AVAILABLE   = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    pass

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    pass

try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    pass


class MemoryCategory(Enum):
    SCENE    = "scenes"
    OBJECT   = "objects"
    MOVEMENT = "movements"
    SEQUENCE = "sequences"
    GENERATED= "generated"


@dataclass
class VisualRecord:
    """Entrée dans la mémoire visuelle."""
    id:          str
    category:    str
    path:        str               # chemin fichier JPEG / .npy
    timestamp:   float
    snn_cycle:   int
    tags:        List[str]         = field(default_factory=list)
    embedding:   Optional[List[float]] = None  # vecteur SNN associé
    reward:      float             = 0.0
    access_count:int               = 0
    width:       int               = 0
    height:      int               = 0
    size_kb:     float             = 0.0

    def to_dict(self): return asdict(self)

    @staticmethod
    def from_dict(d): return VisualRecord(**d)


@dataclass
class VisualMemoryConfig:
    root_dir:           str   = "memory"
    max_scenes:         int   = 1000
    max_objects:        int   = 5000
    max_generated:      int   = 2000
    jpeg_quality:       int   = 85
    embed_dim:          int   = 8        # dimension du vecteur SNN
    prefetch_size:      int   = 10       # images à pré-charger en mémoire RAM
    synthetic_size:     Tuple[int,int] = (64, 64)


class VisualMemory:
    """
    Mémoire visuelle longue durée du SNN.

    Fonctionnalités :
    • Stocker des frames/JPEG par catégorie
    • Récupérer par similarité d'embedding SNN
    • Pré-charger en RAM pour NVDEC pipeline
    • Générer des noms de fichier déterministes
    • Organiser en dossiers (scenes/objects/movements/sequences/generated)
    """

    def __init__(self, config: Optional[VisualMemoryConfig] = None):
        self.config = config or VisualMemoryConfig()
        self.root   = Path(self.config.root_dir)
        self._index: Dict[str, VisualRecord] = {}
        self._cache: Dict[str, np.ndarray]   = {}  # RAM prefetch
        self._index_path = self.root / "index.json"

        self._make_dirs()
        self._load_index()

    # ── Setup ────────────────────────────────────────────────────────────────

    def _make_dirs(self):
        for cat in MemoryCategory:
            (self.root / cat.value).mkdir(parents=True, exist_ok=True)

    def _load_index(self):
        if self._index_path.exists():
            try:
                data = json.loads(self._index_path.read_text())
                self._index = {k: VisualRecord.from_dict(v) for k, v in data.items()}
            except Exception:
                self._index = {}

    def _save_index(self):
        self._index_path.write_text(
            json.dumps({k: v.to_dict() for k, v in self._index.items()}, indent=2)
        )

    # ── Stockage ─────────────────────────────────────────────────────────────

    def store_frame(self,
                    frame:    np.ndarray,
                    category: MemoryCategory = MemoryCategory.SCENE,
                    tags:     Optional[List[str]] = None,
                    embedding:Optional[np.ndarray] = None,
                    snn_cycle:int = 0,
                    reward:   float = 0.0) -> str:
        """
        Stocke une frame numpy (H,W,3) uint8 en JPEG.
        Retourne l'ID unique.
        """
        uid = self._gen_id(frame)

        # Construire le chemin
        cat_dir = self.root / category.value
        filename = f"{uid}.jpg"
        filepath = cat_dir / filename

        # Sauvegarder en JPEG
        if not filepath.exists():
            self._save_jpeg(frame, filepath)

        # Enregistrer dans l'index
        h, w = frame.shape[:2] if frame.ndim >= 2 else (0, 0)
        size_kb = filepath.stat().st_size / 1024 if filepath.exists() else 0.0

        rec = VisualRecord(
            id=uid, category=category.value, path=str(filepath),
            timestamp=time.time(), snn_cycle=snn_cycle,
            tags=tags or [], reward=reward,
            embedding=embedding.tolist() if embedding is not None else None,
            width=w, height=h, size_kb=round(size_kb, 1)
        )
        self._index[uid] = rec
        self._enforce_limits(category)
        self._save_index()
        return uid

    def store_flow(self,
                   flow:      np.ndarray,
                   tags:      Optional[List[str]] = None,
                   snn_cycle: int = 0) -> str:
        """Stocke un flow field (H,W,2) float32 en .npy."""
        uid = self._gen_id(flow)
        filepath = self.root / MemoryCategory.MOVEMENT.value / f"{uid}.npy"
        if not filepath.exists():
            np.save(str(filepath), flow.astype(np.float32))
        rec = VisualRecord(
            id=uid, category=MemoryCategory.MOVEMENT.value, path=str(filepath),
            timestamp=time.time(), snn_cycle=snn_cycle, tags=tags or [],
            width=flow.shape[1] if flow.ndim >= 2 else 0,
            height=flow.shape[0] if flow.ndim >= 2 else 0,
        )
        self._index[uid] = rec
        self._save_index()
        return uid

    def store_generated(self,
                        frame:    np.ndarray,
                        tags:     Optional[List[str]] = None,
                        snn_cycle:int = 0,
                        reward:   float = 0.0) -> str:
        """Stocke une image imaginée par le SNN."""
        return self.store_frame(frame, MemoryCategory.GENERATED,
                                tags=tags, snn_cycle=snn_cycle, reward=reward)

    # ── Récupération ─────────────────────────────────────────────────────────

    def load_frame(self, uid: str) -> Optional[np.ndarray]:
        """Charge une frame depuis le disque ou le cache RAM."""
        if uid in self._cache:
            self._index[uid].access_count += 1
            return self._cache[uid]

        rec = self._index.get(uid)
        if rec is None:
            return None

        path = Path(rec.path)
        if not path.exists():
            return None

        if path.suffix == ".npy":
            frame = np.load(str(path))
        else:
            frame = self._load_jpeg(path)

        if frame is not None:
            rec.access_count += 1
            # Mettre en cache si petit
            if len(self._cache) < self.config.prefetch_size:
                self._cache[uid] = frame
        return frame

    def load_flow(self, uid: str) -> Optional[np.ndarray]:
        """Charge un flow field."""
        rec = self._index.get(uid)
        if rec is None or not Path(rec.path).exists():
            return None
        return np.load(rec.path)

    def get_by_category(self, category: MemoryCategory,
                        limit: int = 10,
                        sort_by: str = "timestamp") -> List[VisualRecord]:
        """Retourne les N derniers enregistrements d'une catégorie."""
        recs = [r for r in self._index.values() if r.category == category.value]
        reverse = sort_by in ("timestamp", "reward", "access_count")
        recs.sort(key=lambda r: getattr(r, sort_by, 0), reverse=reverse)
        return recs[:limit]

    def get_by_embedding(self,
                         query_embed: np.ndarray,
                         top_k: int = 5,
                         category: Optional[MemoryCategory] = None) -> List[Tuple[float, VisualRecord]]:
        """
        Recherche par similarité cosinus sur les embeddings SNN.
        Retourne [(similarité, VisualRecord), ...]
        """
        results = []
        qn = query_embed / (np.linalg.norm(query_embed) + 1e-8)

        for rec in self._index.values():
            if rec.embedding is None:
                continue
            if category and rec.category != category.value:
                continue
            emb = np.array(rec.embedding, dtype=np.float32)
            en  = emb / (np.linalg.norm(emb) + 1e-8)
            sim = float(np.dot(qn, en))
            results.append((sim, rec))

        results.sort(key=lambda x: x[0], reverse=True)
        return results[:top_k]

    def get_random(self, category: Optional[MemoryCategory] = None) -> Optional[VisualRecord]:
        """Retourne un enregistrement aléatoire."""
        recs = list(self._index.values())
        if category:
            recs = [r for r in recs if r.category == category.value]
        if not recs:
            return None
        import random
        return random.choice(recs)

    def get_best_rewarded(self, top_k: int = 5) -> List[VisualRecord]:
        """Retourne les souvenirs avec la meilleure récompense."""
        recs = sorted(self._index.values(), key=lambda r: r.reward, reverse=True)
        return recs[:top_k]

    # ── Synthétique (sans fichiers disque) ───────────────────────────────────

    def generate_synthetic_frame(self, seed: int = None,
                                  size: Tuple[int,int] = None) -> np.ndarray:
        """Génère une frame synthétique pour les tests sans caméra."""
        if size is None:
            size = self.config.synthetic_size
        W, H = size
        rng = np.random.default_rng(seed)
        frame = rng.integers(30, 200, (H, W, 3), dtype=np.uint8)
        # Ajouter un objet coloré mobile
        cx = rng.integers(max(1, W//4), max(2, W - W//4))
        cy = rng.integers(max(1, H//4), max(2, H - H//4))
        r  = max(2, rng.integers(2, max(3, min(W, H)//4)))
        color = rng.integers(100, 255, 3).tolist()
        if CV2_AVAILABLE:
            cv2.circle(frame, (int(cx), int(cy)), int(r), color, -1)
        else:
            y0,y1 = max(0,cy-r), min(H,cy+r)
            x0,x1 = max(0,cx-r), min(W,cx+r)
            frame[y0:y1, x0:x1] = color
        return frame

    def generate_synthetic_sequence(self, n_frames: int = 10,
                                     size: Tuple[int,int] = None) -> List[np.ndarray]:
        """Génère une séquence synthétique avec mouvement cohérent."""
        if size is None:
            size = self.config.synthetic_size
        W, H = size
        frames = []
        cx, cy = W//2, H//2
        for i in range(n_frames):
            seed = i * 1000
            frame = self.generate_synthetic_frame(seed=None, size=size)
            # Objet qui se déplace
            ox = int(cx + np.sin(i * 0.5) * W * 0.3)
            oy = int(cy + np.cos(i * 0.3) * H * 0.2)
            ox = np.clip(ox, 5, W-5); oy = np.clip(oy, 5, H-5)
            frame[oy-4:oy+4, ox-4:ox+4] = [255, 128, 0]
            frames.append(frame)
        return frames

    # ── Statistiques ─────────────────────────────────────────────────────────

    def get_statistics(self) -> Dict[str, Any]:
        total = len(self._index)
        by_cat = {}
        total_kb = 0.0
        for rec in self._index.values():
            by_cat[rec.category] = by_cat.get(rec.category, 0) + 1
            total_kb += rec.size_kb
        return {
            "total_records": total,
            "by_category":   by_cat,
            "total_size_mb": round(total_kb / 1024, 2),
            "cached_frames": len(self._cache),
            "root":          str(self.root),
        }

    def clear_cache(self):
        self._cache.clear()

    def clear_category(self, category: MemoryCategory):
        """Supprime tous les fichiers d'une catégorie."""
        to_delete = [uid for uid, r in self._index.items() if r.category == category.value]
        for uid in to_delete:
            try:
                Path(self._index[uid].path).unlink(missing_ok=True)
            except Exception:
                pass
            del self._index[uid]
        self._save_index()

    # ── Helpers internes ─────────────────────────────────────────────────────

    def _gen_id(self, data: np.ndarray) -> str:
        """Génère un ID déterministe depuis les données + timestamp."""
        h = hashlib.md5(data.tobytes()[:256]).hexdigest()[:8]
        return f"{int(time.time()*1000) % 1000000:06d}_{h}"

    def _save_jpeg(self, frame: np.ndarray, path: Path):
        if CV2_AVAILABLE:
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality])
        elif PIL_AVAILABLE:
            img = PILImage.fromarray(frame)
            img.save(str(path), "JPEG", quality=self.config.jpeg_quality)
        else:
            # Fallback: sauver en npy si pas de lib image
            np.save(str(path.with_suffix(".npy")), frame)

    def _load_jpeg(self, path: Path) -> Optional[np.ndarray]:
        if CV2_AVAILABLE:
            frame = cv2.imread(str(path))
            return frame if frame is not None else None
        elif PIL_AVAILABLE:
            return np.array(PILImage.open(str(path)).convert("RGB"))
        elif path.with_suffix(".npy").exists():
            return np.load(str(path.with_suffix(".npy")))
        return None

    def _enforce_limits(self, category: MemoryCategory):
        """Supprime les plus anciens si limite atteinte."""
        limits = {
            MemoryCategory.SCENE:     self.config.max_scenes,
            MemoryCategory.OBJECT:    self.config.max_objects,
            MemoryCategory.GENERATED: self.config.max_generated,
        }
        limit = limits.get(category, 99999)
        recs = [r for r in self._index.values() if r.category == category.value]
        if len(recs) > limit:
            recs.sort(key=lambda r: r.timestamp)
            for old in recs[:len(recs)-limit]:
                try: Path(old.path).unlink(missing_ok=True)
                except Exception: pass
                self._index.pop(old.id, None)


# ── Tests ─────────────────────────────────────────────────────────────────────

def run_tests():
    import tempfile, shutil
    p, t = 0, 0

    def test(nom, ok, info=""):
        nonlocal p, t
        t += 1
        if ok: p += 1
        print(f"  {'✅' if ok else '❌'} {nom}" + (f" — {info}" if info else ""))

    print("\n=== VisualMemory Tests ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = VisualMemoryConfig(root_dir=tmpdir+"/mem", synthetic_size=(32,32))
        vm  = VisualMemory(cfg)

        frame = vm.generate_synthetic_frame(seed=42)
        test("Synthetic frame", frame.shape == (32,32,3))

        uid = vm.store_frame(frame, MemoryCategory.SCENE, tags=["test"], snn_cycle=1)
        test("Store frame", uid in vm._index)

        loaded = vm.load_frame(uid)
        test("Load frame", loaded is not None)

        emb = np.random.randn(8).astype(np.float32)
        uid2 = vm.store_frame(
            vm.generate_synthetic_frame(seed=99), MemoryCategory.SCENE,
            embedding=emb, snn_cycle=2
        )
        results = vm.get_by_embedding(emb, top_k=2)
        test("Embedding search", len(results) > 0 and results[0][0] > 0.5)

        flow = np.random.randn(32,32,2).astype(np.float32)
        fuid = vm.store_flow(flow, snn_cycle=3)
        loaded_flow = vm.load_flow(fuid)
        test("Flow store/load", loaded_flow is not None and loaded_flow.shape == (32,32,2))

        seq = vm.generate_synthetic_sequence(5, size=(32,32))
        test("Synthetic sequence", len(seq) == 5 and seq[0].shape == (32,32,3))

        stats = vm.get_statistics()
        test("Statistics", stats["total_records"] >= 3)

        gid = vm.store_generated(frame, tags=["imagined"], snn_cycle=10)
        gens = vm.get_by_category(MemoryCategory.GENERATED)
        test("Generated category", any(r.id == gid for r in gens))

    print(f"\n  {p}/{t} tests passés")

if __name__ == "__main__":
    run_tests()
