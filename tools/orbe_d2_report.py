#!/usr/bin/env python3
"""Read an Orbe JSON export locally. Requires NumPy; no network calls."""
import argparse
import json
from pathlib import Path

import numpy as np


def rank_fit(singular, limit=None):
    vals = singular[singular > 1e-5][:limit]
    if vals.size < 2:
        return {"alpha": None, "raw": None, "n": int(vals.size), "r2": None}
    x, y = np.log(np.arange(1, vals.size + 1)), np.log(vals)
    slope, offset = np.polyfit(x, y, 1)
    ss = float(((y - y.mean()) ** 2).sum())
    raw = float(-2 * slope)
    return {"alpha": max(1.0, raw), "raw": raw, "n": int(vals.size),
            "r2": float(1 - ((y - slope * x - offset) ** 2).sum() / ss) if ss > 1e-24 else None}


def analyze(data):
    if data.get("schema") != "orbe-d2-trace-v1" or data.get("n") != 20:
        raise ValueError("Format Orbe v1 à 20 neurones requis")
    if data.get("orientation") != "W[postsynaptic][presynaptic]":
        raise ValueError("Orientation de matrice inattendue")
    w = np.asarray(data["matrix"], dtype=float)
    spikes = np.asarray(data["spikes"], dtype=float)
    if w.shape != (20, 20) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Matrice de poids non négative 20×20 requise")
    if spikes.ndim != 2 or spikes.shape[1] != 20 or not 2 <= spikes.shape[0] <= 240:
        raise ValueError("Trace : 2 à 240 pas à 20 neurones requis")
    if not ((spikes == 0) | (spikes == 1)).all():
        raise ValueError("Les spikes doivent être binaires")
    step = float(data["step_seconds"])
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Pas temporel invalide")
    s = np.linalg.svd(w, compute_uv=False)
    counts = spikes.sum(axis=1)
    x, y = counts[:-1], counts[1:]
    mx, my = x - x.mean(), y - y.mean()
    variance = float(mx @ mx)
    sufficient = len(counts) >= 32 and np.count_nonzero(counts) >= 12 and variance >= 1e-12
    active = counts > 0
    bounds = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    avalanches = [{"duration_steps": int(end - start), "size": int(counts[start:end].sum()),
                   "censored": bool(start == 0 or end == len(counts))} for start, end in bounds]
    return {"actual_spectral_radius": float(np.max(np.abs(np.linalg.eigvals(w)))),
            "rank_fit": rank_fit(s), "rank_fit_top10": rank_fit(s, 10),
            "n_steps": len(counts), "step_seconds": step, "activity": float(counts.mean() / 20),
            "coincidence": float((counts * (counts - 1)).mean() / (20 * 19)),
            "m1": float((mx @ my) / variance) if sufficient else None,
            "avalanches": avalanches,
            "interpretation": "Descriptif sur réseau stimulé ; ni m1 ni le rayon ne prouvent un point critique."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        if args.trace.stat().st_size > 1_000_000:
            raise ValueError("Export trop volumineux")
        print(json.dumps(analyze(json.loads(args.trace.read_text(encoding="utf-8"))),
                         indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, np.linalg.LinAlgError) as err:
        parser.exit(2, f"{err}\n")


if __name__ == "__main__":
    main()
