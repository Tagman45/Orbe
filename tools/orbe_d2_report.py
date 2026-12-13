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


def replay_impact(data, w, spikes):
    replay = data.get("replay")
    if replay is None:
        return None
    if data.get("weight_scale") != 1024:
        raise ValueError("Échelle Q10 du rejeu invalide")
    exact_w = w * 1024
    if not np.all(exact_w == np.rint(exact_w)) or (exact_w > 2**16).any():
        raise ValueError("Poids hors format de rejeu")
    W = exact_w.astype(np.int64)
    n = W.shape[0]
    state = np.asarray(replay["initial_state_q10"], dtype=float)
    drives = np.asarray(replay["drive_q10"], dtype=float)
    if state.shape != (4 * n,) or drives.shape != spikes.shape:
        raise ValueError("Dimensions de rejeu incorrectes")
    if not all(np.isfinite(a).all() and (a >= 0).all() and (a <= 2**16).all()
               and np.all(a == np.rint(a)) for a in (state, drives)):
        raise ValueError("État ou stimulation Q10 invalide")
    state = state.reshape(n, 4).astype(np.int64)
    drives = drives.astype(np.int64)
    if not np.isin(state[:, 2], [0, 1]).all() or (state[:, 1] > 640).any():
        raise ValueError("État neuronal initial invalide")
    events = decisive = orphans = 0
    links = W.any(axis=0)
    for t, drive in enumerate(drives):
        v, adaptation, last, visible = state.T
        decay = (adaptation * 963) >> 10
        voltage = ((v * 830) >> 10) + drive + W @ last
        margin = voltage - decay - 1024
        fired = margin >= 0
        if not np.array_equal(fired, spikes[t]):
            raise ValueError(f"Rejeu divergent au pas {t}")
        events += int(last.sum())
        orphans += int((last.astype(bool) & ~links).sum())
        removed = (W > margin[:, None]) & fired[:, None] & last.astype(bool)[None, :]
        decisive += int(removed.any(axis=0).sum())
        state = np.column_stack((np.where(fired, 0, voltage),
                                 np.minimum(640, decay + fired * 142), fired,
                                 np.minimum(1024, ((visible * 865) >> 10) + fired * 560)))
    return {"events": events, "decisive": decisive, "orphans": orphans,
            "no_individual_effect": events - decisive}


def analyze(data):
    n = data.get("n")
    if data.get("schema") != "orbe-d2-trace-v1" or n not in (20, 80):
        raise ValueError("Format Orbe v1 à 20 ou 80 neurones requis")
    if data.get("orientation") != "W[postsynaptic][presynaptic]":
        raise ValueError("Orientation de matrice inattendue")
    w = np.asarray(data["matrix"], dtype=float)
    spikes = np.asarray(data["spikes"], dtype=float)
    if w.shape != (n, n) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Matrice de poids non négative de taille N×N requise")
    if spikes.ndim != 2 or spikes.shape[1] != n or not 2 <= spikes.shape[0] <= 240:
        raise ValueError("Trace : 2 à 240 pas, largeur N requise")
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
            "n_steps": len(counts), "step_seconds": step, "activity": float(counts.mean() / n),
            "coincidence": float((counts * (counts - 1)).mean() / (n * (n - 1))),
            "m1": float((mx @ my) / variance) if sufficient else None,
            "avalanches": avalanches,
            "inactive_neurons_zero_based": np.flatnonzero(spikes.sum(axis=0) == 0).tolist(),
            "one_step_impact": replay_impact(data, w, spikes),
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
