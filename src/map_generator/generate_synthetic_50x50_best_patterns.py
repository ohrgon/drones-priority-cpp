#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Synthetic 50x50 priority-score map generator for priority-aware UAV coverage planning.

Purpose
-------
This generator is designed for a paper setting where each map is a 50x50 grid:
    0   = transit cell, movable but not a coverage target
    1-5 = active cell, coverage target with cell-wise mission priority

The generator separates:
    (1) active-mask generation: where coverage targets exist
    (2) priority-field generation: which active cells should be visited earlier

Default dataset size
--------------------
For each pattern and each sparsity tier:
    train: 10 maps
    test : 10 maps
    total: 20 maps

Default output structure
------------------------
<out>/
  train/<pattern>/<tier>/all_weight_map/*.npy
  train/<pattern>/<tier>/viz_meta/*.png, *.json
  test/<pattern>/<tier>/all_weight_map/*.npy
  test/<pattern>/<tier>/viz_meta/*.png, *.json
  dataset_index_all.csv
  pattern_manifest.csv
  generation_config.json

Dependencies
------------
Only numpy and matplotlib are required.

Example
-------
python generate_synthetic_50x50_best_patterns.py --out ./synthetic_50x50_best
python generate_synthetic_50x50_best_patterns.py --out ./debug --samples-per-split 1 --no-viz
python generate_synthetic_50x50_best_patterns.py --patterns perlin_patch,ring_loop,corridor_network
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================================================
# 0. Default configuration
# =========================================================
DEFAULT_CFG = {
    "out": "./final_generate/synthetic_50x50_best_patterns",
    "samples_per_split": 10,   # per pattern-tier-split. 10 train + 10 test = 20 per tier
    "seed": 42,
    "save_viz": True,
    "force_bbox_span": True,   # keep actual active bbox equal to sampled active region
}

ROWS, COLS = 50, 50
ACTIVE_MIN, ACTIVE_MAX = 25, 49
TIERS = ["tier1", "tier2", "tier3", "tier4", "tier5"]
SPLITS = ["train", "test"]

# Keep ranges are active-cell ratios inside the generated active region.
TIER_KEEP_RANGES: Dict[str, Tuple[float, float]] = {
    "tier1": (0.11, 0.20),
    "tier2": (0.21, 0.40),
    "tier3": (0.41, 0.60),
    "tier4": (0.61, 0.80),
    "tier5": (0.81, 1.00),
}

# Recommended non-redundant pattern set.
# Duplicated/near-duplicated categories are intentionally removed:
#   - no separate "noise" and "uniform_random" duplication
#   - no separate "hotspot" active pattern; hotspot is handled as a priority mode
#   - no separate gradient/gradient_noisy duplication; noise is internal variation
PATTERNS: List[str] = [
    "uniform_random",
    "uniform_lattice",
    "checkerboard_sparse",
    "single_cluster",
    "multi_cluster",
    "perlin_patch",
    "perlin_ridge",
    "directional_gradient",
    "band_gradient",
    "radial_decay",
    "ring_loop",
    "crescent_open_ring",
    "linear_corridor",
    "branching_corridor",
    "serpentine_corridor",
    "barrier_split",
    "island_chain",
    "edge_frame",
]

PATTERN_DESCRIPTIONS: Dict[str, str] = {
    "uniform_random": (
        "Structure-free random active cells. Baseline for unbiased spatial sampling."
    ),
    "uniform_lattice": (
        "Regular lattice-like target distribution. Tests whether the policy can exploit repeated spacing."
    ),
    "checkerboard_sparse": (
        "Alternating active/transit texture. Stresses frequent short transits and revisit suppression."
    ),
    "single_cluster": (
        "One compact active mass. Tests local coverage efficiency and boundary handling."
    ),
    "multi_cluster": (
        "Several separated compact active masses. Tests inter-cluster ordering and transit minimization."
    ),
    "perlin_patch": (
        "Spatially correlated irregular patches from Perlin/fBM noise. Emulates smooth real-world relevance."
    ),
    "perlin_ridge": (
        "Ridge-like correlated structures from ridged Perlin/fBM. Emulates elongated terrain/road/risk bands."
    ),
    "directional_gradient": (
        "Monotonic directional density trend with mild roughness. Tests priority/density gradient adaptation."
    ),
    "band_gradient": (
        "Oriented band-shaped density field. Tests sweep alignment and turn-aware movement."
    ),
    "radial_decay": (
        "Center-to-edge density decay. Tests center-biased coverage and outward expansion behavior."
    ),
    "ring_loop": (
        "Closed loop or annular active topology. Tests non-convex coverage and avoidance of central detours."
    ),
    "crescent_open_ring": (
        "Open C-shaped ring topology. Tests endpoint handling and non-closed non-convex coverage."
    ),
    "linear_corridor": (
        "Long narrow corridor-like active band. Tests straight-flight efficiency and turn minimization."
    ),
    "branching_corridor": (
        "T/Y-shaped branch corridor network. Tests branch-order decisions and strategic revisit."
    ),
    "serpentine_corridor": (
        "Sinuous corridor following a curved path. Tests repeated heading change under turn-aware cost."
    ),
    "barrier_split": (
        "Two or more active masses separated by a low-active transit gap. Tests long connector movement."
    ),
    "island_chain": (
        "Ordered chain of small active islands. Tests sequential patch linking and sparse coverage."
    ),
    "edge_frame": (
        "Active cells concentrated near the active-region boundary. Tests boundary-following coverage."
    ),
}

# Pattern-specific priority modes.
# Each map samples one mode from the list, so density and priority are related but not identical.
PRIORITY_MODES_BY_PATTERN: Dict[str, List[str]] = {
    "uniform_random": ["hotspot", "split_high", "far_hotspot", "anti_correlated"],
    "uniform_lattice": ["edge_high", "hotspot", "corner_high"],
    "checkerboard_sparse": ["hotspot", "anti_correlated", "split_high"],
    "single_cluster": ["edge_high", "far_hotspot", "anti_correlated", "correlated"],
    "multi_cluster": ["split_high", "correlated", "far_hotspot"],
    "perlin_patch": ["correlated", "hotspot", "mixed"],
    "perlin_ridge": ["ridge_high", "correlated", "mixed"],
    "directional_gradient": ["correlated", "anti_correlated", "far_hotspot"],
    "band_gradient": ["ridge_high", "correlated", "split_high"],
    "radial_decay": ["correlated", "edge_high", "anti_correlated"],
    "ring_loop": ["arc_high", "edge_high", "corner_high"],
    "crescent_open_ring": ["endpoint_high", "arc_high", "far_hotspot"],
    "linear_corridor": ["endpoint_high", "ridge_high", "far_hotspot"],
    "branching_corridor": ["junction_high", "split_high", "endpoint_high"],
    "serpentine_corridor": ["ridge_high", "endpoint_high", "split_high"],
    "barrier_split": ["split_high", "far_hotspot", "edge_high"],
    "island_chain": ["endpoint_high", "split_high", "far_hotspot"],
    "edge_frame": ["edge_high", "corner_high", "arc_high"],
}


# =========================================================
# 1. Generic helpers
# =========================================================
def normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn)).astype(np.float32)


def grid_xy(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx / max(1.0, float(w - 1))
    y = yy / max(1.0, float(h - 1))
    return x, y


def gaussian_field(
    h: int,
    w: int,
    centers: Sequence[Tuple[float, float]],
    sigmas: Sequence[Tuple[float, float]] | Tuple[float, float],
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    x, y = grid_xy(h, w)
    f = np.zeros((h, w), dtype=np.float32)
    if isinstance(sigmas, tuple):
        sigmas = [sigmas for _ in centers]
    if weights is None:
        weights = [1.0 for _ in centers]
    for (cx, cy), (sx, sy), wt in zip(centers, sigmas, weights):
        sx = max(float(sx), 1e-4)
        sy = max(float(sy), 1e-4)
        g = np.exp(-(((x - cx) ** 2) / (2.0 * sx * sx) + ((y - cy) ** 2) / (2.0 * sy * sy)))
        f += float(wt) * g.astype(np.float32)
    return normalize(f)


def line_distance_field(
    h: int,
    w: int,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    sigma: float,
) -> np.ndarray:
    """High score near a line segment in normalized coordinates."""
    x, y = grid_xy(h, w)
    px, py = p0
    qx, qy = p1
    vx, vy = qx - px, qy - py
    denom = vx * vx + vy * vy + 1e-8
    t = ((x - px) * vx + (y - py) * vy) / denom
    t = np.clip(t, 0.0, 1.0)
    projx = px + t * vx
    projy = py + t * vy
    d2 = (x - projx) ** 2 + (y - projy) ** 2
    return np.exp(-d2 / (2.0 * sigma * sigma + 1e-8)).astype(np.float32)


def edge_distance_high(h: int, w: int) -> np.ndarray:
    x, y = grid_xy(h, w)
    d = np.minimum.reduce([x, 1.0 - x, y, 1.0 - y])
    return normalize(1.0 - d)


def corner_high_field(h: int, w: int) -> np.ndarray:
    centers = [(0.03, 0.03), (0.97, 0.03), (0.03, 0.97), (0.97, 0.97)]
    return gaussian_field(h, w, centers, (0.13, 0.13))


def random_centers(rng: np.random.Generator, n: int, margin: float = 0.10) -> List[Tuple[float, float]]:
    return [
        (float(rng.uniform(margin, 1.0 - margin)), float(rng.uniform(margin, 1.0 - margin)))
        for _ in range(n)
    ]


def far_apart_centers(
    rng: np.random.Generator,
    n: int,
    margin: float = 0.12,
    min_dist: float = 0.35,
    max_trials: int = 1000,
) -> List[Tuple[float, float]]:
    centers: List[Tuple[float, float]] = []
    for _ in range(max_trials):
        cand = (float(rng.uniform(margin, 1.0 - margin)), float(rng.uniform(margin, 1.0 - margin)))
        if all(math.hypot(cand[0] - c[0], cand[1] - c[1]) >= min_dist for c in centers):
            centers.append(cand)
            if len(centers) >= n:
                break
    while len(centers) < n:
        centers.append((float(rng.uniform(margin, 1.0 - margin)), float(rng.uniform(margin, 1.0 - margin))))
    return centers


# =========================================================
# 2. Perlin noise and fBM
# =========================================================
def fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + t * (b - a)


def perlin2d(h: int, w: int, periods_y: int, periods_x: int, rng: np.random.Generator) -> np.ndarray:
    """2D gradient Perlin noise, returned as a normalized [0, 1] field."""
    periods_y = max(1, int(periods_y))
    periods_x = max(1, int(periods_x))

    angles = rng.uniform(0.0, 2.0 * np.pi, size=(periods_y + 1, periods_x + 1)).astype(np.float32)
    gradients = np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32)

    ys = np.linspace(0.0, periods_y, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, periods_x, w, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    y0 = np.floor(yy).astype(np.int32)
    x0 = np.floor(xx).astype(np.int32)
    y1 = np.clip(y0 + 1, 0, periods_y)
    x1 = np.clip(x0 + 1, 0, periods_x)

    yf = yy - y0.astype(np.float32)
    xf = xx - x0.astype(np.float32)

    g00 = gradients[y0, x0]
    g10 = gradients[y0, x1]
    g01 = gradients[y1, x0]
    g11 = gradients[y1, x1]

    d00 = np.stack([xf, yf], axis=-1)
    d10 = np.stack([xf - 1.0, yf], axis=-1)
    d01 = np.stack([xf, yf - 1.0], axis=-1)
    d11 = np.stack([xf - 1.0, yf - 1.0], axis=-1)

    n00 = np.sum(g00 * d00, axis=-1)
    n10 = np.sum(g10 * d10, axis=-1)
    n01 = np.sum(g01 * d01, axis=-1)
    n11 = np.sum(g11 * d11, axis=-1)

    u = fade(xf)
    v = fade(yf)
    nx0 = lerp(n00, n10, u)
    nx1 = lerp(n01, n11, u)
    nxy = lerp(nx0, nx1, v)
    return normalize(nxy)


def fbm_perlin(
    h: int,
    w: int,
    rng: np.random.Generator,
    base_periods: Optional[Tuple[int, int]] = None,
    octaves: Optional[int] = None,
    persistence: float = 0.55,
    lacunarity: float = 2.0,
) -> np.ndarray:
    if base_periods is None:
        base_periods = (int(rng.integers(2, 6)), int(rng.integers(2, 6)))
    if octaves is None:
        octaves = int(rng.integers(3, 6))

    fy, fx = base_periods
    field = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    for _ in range(octaves):
        field += amp * perlin2d(h, w, fy, fx, rng)
        amp_sum += amp
        fy = max(1, int(round(fy * lacunarity)))
        fx = max(1, int(round(fx * lacunarity)))
        amp *= persistence
    return normalize(field / max(amp_sum, 1e-8))


def ridged_fbm_perlin(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = fbm_perlin(h, w, rng, base_periods=(int(rng.integers(2, 5)), int(rng.integers(2, 5))))
    ridge = 1.0 - np.abs(2.0 * base - 1.0)
    return normalize(ridge)


# =========================================================
# 3. Sparsity / top-k active mask
# =========================================================
def keep_ratio_range(tier: str) -> Tuple[float, float]:
    if tier not in TIER_KEEP_RANGES:
        raise ValueError(f"Unknown tier: {tier}")
    return TIER_KEEP_RANGES[tier]


def sample_keep_ratio(tier: str, rng: np.random.Generator) -> float:
    lo, hi = keep_ratio_range(tier)
    return float(rng.uniform(lo, hi))


def exact_topk_mask(field: np.ndarray, keep_ratio: float, rng: np.random.Generator) -> np.ndarray:
    h, w = field.shape
    total = h * w
    k = int(round(total * float(np.clip(keep_ratio, 0.0, 1.0))))
    k = int(np.clip(k, 1, total))

    jitter = rng.normal(0.0, 1e-7, size=field.shape).astype(np.float32)
    flat = (field + jitter).reshape(-1)
    order = np.argsort(flat)[::-1]
    mask_flat = np.zeros(total, dtype=bool)
    mask_flat[order[:k]] = True
    return mask_flat.reshape(h, w)


def enforce_bbox_span(mask: np.ndarray, score: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Make active cells touch bottom/top/left/right edges of the active region.
    This keeps the actual active-cell bounding box equal to the sampled active region.
    """
    h, w = mask.shape
    target_k = int(mask.sum())
    if target_k <= 0:
        return mask

    out = mask.copy()
    pinned = np.zeros_like(out, dtype=bool)

    boundaries: List[List[Tuple[int, int]]] = [
        [(0, c) for c in range(w)],
        [(h - 1, c) for c in range(w)],
        [(r, 0) for r in range(h)],
        [(r, w - 1) for r in range(h)],
    ]

    for cells in boundaries:
        vals = np.array([score[r, c] for r, c in cells], dtype=np.float32)
        # small random tie-breaking
        vals = vals + rng.normal(0.0, 1e-7, size=vals.shape).astype(np.float32)
        r, c = cells[int(np.argmax(vals))]
        out[r, c] = True
        pinned[r, c] = True

    # If we added cells, remove lowest-score unpinned active cells to keep the same active count.
    cur = int(out.sum())
    if cur > target_k:
        removable = np.argwhere(out & (~pinned))
        if removable.size > 0:
            vals = np.array([score[r, c] for r, c in removable], dtype=np.float32)
            order = np.argsort(vals)  # lowest first
            n_drop = min(cur - target_k, len(order))
            for idx in order[:n_drop]:
                r, c = removable[idx]
                out[r, c] = False

    # If something rare caused underfill, add highest-score inactive cells.
    cur = int(out.sum())
    if cur < target_k:
        addable = np.argwhere(~out)
        vals = np.array([score[r, c] for r, c in addable], dtype=np.float32)
        order = np.argsort(vals)[::-1]
        for idx in order[: target_k - cur]:
            r, c = addable[idx]
            out[r, c] = True

    return out


# =========================================================
# 4. Active-mask pattern fields
# =========================================================
def field_uniform_random(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    return rng.random((h, w)).astype(np.float32), {}


def field_uniform_lattice(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    x, y = grid_xy(h, w)
    stride = int(rng.integers(3, 7))
    # periodic distance to lattice intersections in cell coordinates
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = np.minimum(xx % stride, stride - (xx % stride))
    dy = np.minimum(yy % stride, stride - (yy % stride))
    d2 = dx * dx + dy * dy
    sigma = float(rng.uniform(0.45, 1.10))
    f = np.exp(-d2 / (2.0 * sigma * sigma)).astype(np.float32)
    f += 0.04 * rng.random((h, w)).astype(np.float32)
    return normalize(f), {"stride": stride, "lattice_sigma": sigma}


def field_checkerboard_sparse(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    block = int(rng.integers(2, 5))
    yy, xx = np.mgrid[0:h, 0:w]
    board = ((yy // block + xx // block) % 2).astype(np.float32)
    if rng.random() < 0.5:
        board = 1.0 - board
    # The low half receives small variation, allowing high tiers to fill while preserving checker texture.
    f = 0.15 * rng.random((h, w)).astype(np.float32) + 0.85 * board
    return normalize(f), {"checker_block": block}


def field_single_cluster(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    center = (
        float(rng.uniform(0.25, 0.75)),
        float(rng.uniform(0.25, 0.75)),
    )
    sx = float(rng.uniform(0.12, 0.24))
    sy = float(rng.uniform(0.12, 0.24))
    f = gaussian_field(h, w, [center], (sx, sy))
    f += 0.08 * fbm_perlin(h, w, rng, base_periods=(2, 2), octaves=3)
    return normalize(f), {"cluster_center": center, "cluster_sigma": [sx, sy]}


def field_multi_cluster(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    n = int(rng.integers(3, 7))
    centers = far_apart_centers(rng, n, margin=0.12, min_dist=0.22)
    sigmas = [(float(rng.uniform(0.07, 0.15)), float(rng.uniform(0.07, 0.15))) for _ in range(n)]
    weights = [float(rng.uniform(0.75, 1.25)) for _ in range(n)]
    f = gaussian_field(h, w, centers, sigmas, weights)
    f += 0.05 * rng.random((h, w)).astype(np.float32)
    return normalize(f), {"n_clusters": n, "cluster_centers": centers}


def field_perlin_patch(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    base_periods = (int(rng.integers(2, 5)), int(rng.integers(2, 5)))
    f = fbm_perlin(h, w, rng, base_periods=base_periods, octaves=int(rng.integers(4, 6)))
    return normalize(f), {"perlin_type": "fbm_patch", "base_periods": base_periods}


def field_perlin_ridge(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    f = ridged_fbm_perlin(h, w, rng)
    # Mix with a weak oriented component so ridges tend to form elongated strips.
    angle = float(rng.uniform(0.0, np.pi))
    x, y = grid_xy(h, w)
    oriented = np.sin((math.cos(angle) * x + math.sin(angle) * y) * float(rng.uniform(10.0, 18.0)) * np.pi)
    oriented = normalize(1.0 - np.abs(oriented))
    f = normalize(0.75 * f + 0.25 * oriented)
    return f, {"perlin_type": "ridged_fbm", "ridge_angle_rad": angle}


def field_directional_gradient(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    x, y = grid_xy(h, w)
    dirs = [
        ("left_to_right", x),
        ("right_to_left", 1.0 - x),
        ("bottom_to_top", y),
        ("top_to_bottom", 1.0 - y),
        ("bottomleft_to_topright", (x + y) / 2.0),
        ("topright_to_bottomleft", 1.0 - (x + y) / 2.0),
        ("topleft_to_bottomright", ((1.0 - y) + x) / 2.0),
        ("bottomright_to_topleft", 1.0 - ((1.0 - y) + x) / 2.0),
    ]
    tag, base = dirs[int(rng.integers(0, len(dirs)))]
    rough = fbm_perlin(h, w, rng, base_periods=(3, 3), octaves=3)
    f = normalize(0.82 * base.astype(np.float32) + 0.18 * rough)
    return f, {"gradient_dir": tag}


def field_band_gradient(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    angle = float(rng.uniform(0.0, np.pi))
    x, y = grid_xy(h, w)
    # coordinate perpendicular to oriented band
    u = math.cos(angle) * x + math.sin(angle) * y
    center = float(rng.uniform(0.30, 0.70))
    sigma = float(rng.uniform(0.08, 0.17))
    band = np.exp(-((u - center) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
    # add a cross-direction smooth gradient to avoid being identical to a corridor
    v = -math.sin(angle) * x + math.cos(angle) * y
    f = normalize(0.78 * band + 0.22 * normalize(v))
    f += 0.04 * fbm_perlin(h, w, rng, base_periods=(3, 3), octaves=3)
    return normalize(f), {"band_angle_rad": angle, "band_center": center, "band_sigma": sigma}


def field_radial_decay(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    cx = float(rng.uniform(0.35, 0.65))
    cy = float(rng.uniform(0.35, 0.65))
    x, y = grid_xy(h, w)
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    f = normalize(1.0 - r)
    f += 0.08 * fbm_perlin(h, w, rng, base_periods=(3, 3), octaves=3)
    return normalize(f), {"radial_center": [cx, cy]}


def field_ring_loop(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    cx = float(rng.uniform(0.42, 0.58))
    cy = float(rng.uniform(0.42, 0.58))
    x, y = grid_xy(h, w)
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    radius = float(rng.uniform(0.30, 0.48))
    sigma = float(rng.uniform(0.045, 0.09))
    ring = np.exp(-((r - radius) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
    ring += 0.05 * fbm_perlin(h, w, rng, base_periods=(4, 4), octaves=3)
    return normalize(ring), {"ring_center": [cx, cy], "ring_radius": radius, "ring_sigma": sigma}


def field_crescent_open_ring(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    cx = float(rng.uniform(0.42, 0.58))
    cy = float(rng.uniform(0.42, 0.58))
    x, y = grid_xy(h, w)
    dx = x - cx
    dy = y - cy
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    radius = float(rng.uniform(0.30, 0.46))
    sigma = float(rng.uniform(0.045, 0.085))
    ring = np.exp(-((r - radius) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
    gap_center = float(rng.uniform(-np.pi, np.pi))
    gap_width = float(rng.uniform(0.75, 1.25))
    # angular distance to gap center
    dtheta = np.abs(np.angle(np.exp(1j * (theta - gap_center))))
    open_mask = 1.0 - np.exp(-(dtheta ** 2) / (2.0 * gap_width * gap_width)).astype(np.float32)
    f = ring * open_mask
    f += 0.04 * fbm_perlin(h, w, rng, base_periods=(4, 4), octaves=3)
    return normalize(f), {
        "crescent_center": [cx, cy],
        "crescent_radius": radius,
        "gap_center_rad": gap_center,
        "gap_width_rad": gap_width,
    }


def field_linear_corridor(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    # One long straight segment crossing most of the active region.
    angle = float(rng.uniform(0.0, np.pi))
    cx, cy = 0.5, 0.5
    length = 0.95
    dx = math.cos(angle) * length / 2.0
    dy = math.sin(angle) * length / 2.0
    p0 = (cx - dx, cy - dy)
    p1 = (cx + dx, cy + dy)
    sigma = float(rng.uniform(0.035, 0.075))
    f = line_distance_field(h, w, p0, p1, sigma)
    f += 0.03 * rng.random((h, w)).astype(np.float32)
    return normalize(f), {"corridor_angle_rad": angle, "corridor_sigma": sigma}


def field_branching_corridor(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    center = (float(rng.uniform(0.42, 0.58)), float(rng.uniform(0.42, 0.58)))
    n_branches = int(rng.integers(3, 5))
    base_angle = float(rng.uniform(0.0, 2.0 * np.pi))
    sigma = float(rng.uniform(0.035, 0.070))
    f = np.zeros((h, w), dtype=np.float32)
    endpoints: List[Tuple[float, float]] = []
    for k in range(n_branches):
        angle = base_angle + k * (2.0 * np.pi / n_branches) + float(rng.uniform(-0.25, 0.25))
        length = float(rng.uniform(0.38, 0.62))
        end = (
            float(np.clip(center[0] + math.cos(angle) * length, 0.02, 0.98)),
            float(np.clip(center[1] + math.sin(angle) * length, 0.02, 0.98)),
        )
        endpoints.append(end)
        f = np.maximum(f, line_distance_field(h, w, center, end, sigma))
    f += 0.03 * rng.random((h, w)).astype(np.float32)
    return normalize(f), {"junction": center, "branch_endpoints": endpoints, "branch_sigma": sigma}


def field_serpentine_corridor(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    x, y = grid_xy(h, w)
    horizontal = bool(rng.random() < 0.5)
    amp = float(rng.uniform(0.12, 0.24))
    freq = float(rng.uniform(1.5, 3.5))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    sigma = float(rng.uniform(0.035, 0.065))
    if horizontal:
        center_y = 0.5 + amp * np.sin(2.0 * np.pi * freq * x + phase)
        d = np.abs(y - center_y)
        tag = "horizontal"
    else:
        center_x = 0.5 + amp * np.sin(2.0 * np.pi * freq * y + phase)
        d = np.abs(x - center_x)
        tag = "vertical"
    f = np.exp(-(d ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
    f += 0.03 * rng.random((h, w)).astype(np.float32)
    return normalize(f), {"serpentine_orientation": tag, "amplitude": amp, "frequency": freq, "sigma": sigma}


def field_barrier_split(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    x, y = grid_xy(h, w)
    vertical = bool(rng.random() < 0.5)
    gap_center = float(rng.uniform(0.42, 0.58))
    gap_sigma = float(rng.uniform(0.035, 0.075))
    if vertical:
        barrier_low = 1.0 - np.exp(-((x - gap_center) ** 2) / (2.0 * gap_sigma * gap_sigma)).astype(np.float32)
        side_bias = 0.15 * np.abs(x - gap_center)
        tag = "vertical_gap"
    else:
        barrier_low = 1.0 - np.exp(-((y - gap_center) ** 2) / (2.0 * gap_sigma * gap_sigma)).astype(np.float32)
        side_bias = 0.15 * np.abs(y - gap_center)
        tag = "horizontal_gap"
    f = normalize(barrier_low + side_bias)
    f += 0.10 * fbm_perlin(h, w, rng, base_periods=(3, 3), octaves=3)
    return normalize(f), {"barrier_type": tag, "gap_center": gap_center, "gap_sigma": gap_sigma}


def field_island_chain(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    n = int(rng.integers(4, 8))
    start = (float(rng.uniform(0.08, 0.22)), float(rng.uniform(0.08, 0.22)))
    end = (float(rng.uniform(0.78, 0.92)), float(rng.uniform(0.78, 0.92)))
    if rng.random() < 0.5:
        start = (start[0], 1.0 - start[1])
        end = (end[0], 1.0 - end[1])
    centers: List[Tuple[float, float]] = []
    for i in range(n):
        t = i / max(1, n - 1)
        cx = (1.0 - t) * start[0] + t * end[0] + float(rng.uniform(-0.06, 0.06))
        cy = (1.0 - t) * start[1] + t * end[1] + float(rng.uniform(-0.06, 0.06))
        centers.append((float(np.clip(cx, 0.04, 0.96)), float(np.clip(cy, 0.04, 0.96))))
    sigmas = [(float(rng.uniform(0.045, 0.085)), float(rng.uniform(0.045, 0.085))) for _ in centers]
    f = gaussian_field(h, w, centers, sigmas)
    # faint bridge makes this different from pure multi-cluster
    for a, b in zip(centers[:-1], centers[1:]):
        f = np.maximum(f, 0.35 * line_distance_field(h, w, a, b, float(rng.uniform(0.018, 0.035))))
    f += 0.03 * rng.random((h, w)).astype(np.float32)
    return normalize(f), {"n_islands": n, "island_centers": centers}


def field_edge_frame(h: int, w: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    edge = edge_distance_high(h, w)
    thickness_bias = float(rng.uniform(0.65, 0.90))
    # subtract weak center preference so it behaves as a frame, not a ring.
    center_low = 1.0 - gaussian_field(h, w, [(0.5, 0.5)], (0.30, 0.30))
    f = normalize(thickness_bias * edge + (1.0 - thickness_bias) * center_low)
    f += 0.04 * rng.random((h, w)).astype(np.float32)
    return normalize(f), {"frame_thickness_bias": thickness_bias}


FIELD_FUNCS = {
    "uniform_random": field_uniform_random,
    "uniform_lattice": field_uniform_lattice,
    "checkerboard_sparse": field_checkerboard_sparse,
    "single_cluster": field_single_cluster,
    "multi_cluster": field_multi_cluster,
    "perlin_patch": field_perlin_patch,
    "perlin_ridge": field_perlin_ridge,
    "directional_gradient": field_directional_gradient,
    "band_gradient": field_band_gradient,
    "radial_decay": field_radial_decay,
    "ring_loop": field_ring_loop,
    "crescent_open_ring": field_crescent_open_ring,
    "linear_corridor": field_linear_corridor,
    "branching_corridor": field_branching_corridor,
    "serpentine_corridor": field_serpentine_corridor,
    "barrier_split": field_barrier_split,
    "island_chain": field_island_chain,
    "edge_frame": field_edge_frame,
}


# =========================================================
# 5. Priority field generation
# =========================================================
def make_priority_field(
    pattern: str,
    density_field: np.ndarray,
    active_mask: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, str, Dict[str, Any]]:
    h, w = density_field.shape
    modes = PRIORITY_MODES_BY_PATTERN.get(pattern, ["mixed"])
    mode = modes[int(rng.integers(0, len(modes)))]
    meta: Dict[str, Any] = {"priority_mode": mode}

    smooth = fbm_perlin(h, w, rng, base_periods=(3, 3), octaves=3)

    if mode == "correlated":
        f = normalize(0.82 * density_field + 0.18 * smooth)

    elif mode == "anti_correlated":
        f = normalize(0.78 * (1.0 - density_field) + 0.22 * smooth)

    elif mode == "mixed":
        n = int(rng.integers(1, 4))
        centers = random_centers(rng, n, margin=0.12)
        hotspot = gaussian_field(h, w, centers, (0.11, 0.11))
        f = normalize(0.45 * density_field + 0.35 * hotspot + 0.20 * smooth)
        meta["priority_hotspots"] = centers

    elif mode == "hotspot":
        n = int(rng.integers(1, 3))
        centers = random_centers(rng, n, margin=0.12)
        hotspot = gaussian_field(h, w, centers, (float(rng.uniform(0.08, 0.16)), float(rng.uniform(0.08, 0.16))))
        f = normalize(0.70 * hotspot + 0.15 * density_field + 0.15 * smooth)
        meta["priority_hotspots"] = centers

    elif mode == "far_hotspot":
        corners = [(0.06, 0.06), (0.94, 0.06), (0.06, 0.94), (0.94, 0.94)]
        c = corners[int(rng.integers(0, len(corners)))]
        hotspot = gaussian_field(h, w, [c], (float(rng.uniform(0.12, 0.20)), float(rng.uniform(0.12, 0.20))))
        f = normalize(0.72 * hotspot + 0.18 * density_field + 0.10 * smooth)
        meta["priority_hotspots"] = [c]

    elif mode == "split_high":
        n = int(rng.integers(2, 5))
        centers = far_apart_centers(rng, n, margin=0.10, min_dist=0.35)
        hotspot = gaussian_field(h, w, centers, (float(rng.uniform(0.07, 0.13)), float(rng.uniform(0.07, 0.13))))
        f = normalize(0.72 * hotspot + 0.18 * density_field + 0.10 * smooth)
        meta["priority_hotspots"] = centers

    elif mode == "edge_high":
        edge = edge_distance_high(h, w)
        f = normalize(0.72 * edge + 0.18 * density_field + 0.10 * smooth)

    elif mode == "corner_high":
        corner = corner_high_field(h, w)
        f = normalize(0.72 * corner + 0.18 * density_field + 0.10 * smooth)

    elif mode == "ridge_high":
        ridge = ridged_fbm_perlin(h, w, rng)
        f = normalize(0.68 * ridge + 0.22 * density_field + 0.10 * smooth)

    elif mode == "arc_high":
        x, y = grid_xy(h, w)
        cx, cy = 0.5, 0.5
        theta = np.arctan2(y - cy, x - cx)
        arc_center = float(rng.uniform(-np.pi, np.pi))
        width = float(rng.uniform(0.40, 0.90))
        dtheta = np.abs(np.angle(np.exp(1j * (theta - arc_center))))
        arc = np.exp(-(dtheta ** 2) / (2.0 * width * width)).astype(np.float32)
        f = normalize(0.70 * arc + 0.20 * density_field + 0.10 * smooth)
        meta["arc_center_rad"] = arc_center
        meta["arc_width_rad"] = width

    elif mode == "endpoint_high":
        # High priority near two opposite boundary/corner endpoints.
        endpoint_pairs = [
            [(0.05, 0.05), (0.95, 0.95)],
            [(0.05, 0.95), (0.95, 0.05)],
            [(0.05, 0.50), (0.95, 0.50)],
            [(0.50, 0.05), (0.50, 0.95)],
        ]
        centers = endpoint_pairs[int(rng.integers(0, len(endpoint_pairs)))]
        endpoint = gaussian_field(h, w, centers, (0.12, 0.12))
        f = normalize(0.72 * endpoint + 0.18 * density_field + 0.10 * smooth)
        meta["priority_endpoints"] = centers

    elif mode == "junction_high":
        centers = [(0.50, 0.50)] + far_apart_centers(rng, int(rng.integers(2, 4)), margin=0.12, min_dist=0.35)
        weights = [1.25] + [0.85 for _ in centers[1:]]
        junction = gaussian_field(h, w, centers, (0.11, 0.11), weights=weights)
        f = normalize(0.70 * junction + 0.20 * density_field + 0.10 * smooth)
        meta["priority_junctions"] = centers

    else:
        raise ValueError(f"Unknown priority mode: {mode}")

    # Add tiny jitter for stable ranking and avoid exact ties.
    f = normalize(f + 1e-5 * rng.random((h, w)).astype(np.float32))
    return f.astype(np.float32), mode, meta


# =========================================================
# 6. Priority score assignment
# =========================================================
def sample_priority_weights(n: int, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Sample priority histogram for active cells.

    The count allocation is bounded directly, rather than sampling raw ratios and
    normalizing them afterward. This keeps the final integer histogram close to
    the intended paper setting:
      W1: 20-25%, W2: 20-25%, W3: 25-30%, W4: 10-20%, W5: 5-10%
    """
    if n <= 0:
        return np.zeros((0,), dtype=np.uint8), {}

    lo = np.array([0.20, 0.20, 0.25, 0.10, 0.05], dtype=np.float64)
    hi = np.array([0.25, 0.25, 0.30, 0.20, 0.10], dtype=np.float64)

    min_counts = np.ceil(lo * n).astype(int)
    max_counts = np.floor(hi * n).astype(int)

    # In the unlikely event that small n makes the integer bounds infeasible,
    # relax them minimally while preserving the intended ordering. With the
    # default active sizes/tier1 lower bound, n is normally large enough.
    while int(min_counts.sum()) > n:
        i = int(np.argmax(min_counts - lo * n))
        min_counts[i] -= 1
    while int(max_counts.sum()) < n:
        i = int(np.argmin(max_counts - hi * n))
        max_counts[i] += 1

    counts = min_counts.copy()
    remaining = int(n - counts.sum())

    # Randomly distribute the remaining cells without exceeding max_counts.
    while remaining > 0:
        available = np.where(counts < max_counts)[0]
        if available.size == 0:
            # Fallback should rarely be reached, but keeps the function safe.
            counts[int(np.argmin(counts))] += remaining
            remaining = 0
            break
        caps = (max_counts[available] - counts[available]).astype(np.float64)
        probs = caps / caps.sum()
        chosen = int(rng.choice(available, p=probs))
        counts[chosen] += 1
        remaining -= 1

    weights = np.concatenate([
        np.full(counts[0], 1, dtype=np.uint8),
        np.full(counts[1], 2, dtype=np.uint8),
        np.full(counts[2], 3, dtype=np.uint8),
        np.full(counts[3], 4, dtype=np.uint8),
        np.full(counts[4], 5, dtype=np.uint8),
    ])
    rng.shuffle(weights)

    hist = {f"w{i+1}": int(counts[i]) for i in range(5)}
    ratio = {f"w{i+1}": float(counts[i] / max(n, 1)) for i in range(5)}
    bounds = {
        f"w{i+1}": {"lo": float(lo[i]), "hi": float(hi[i])}
        for i in range(5)
    }
    meta = {
        "weight_hist": {"n_nonzero": int(n), **hist},
        "weight_ratio": ratio,
        "weight_ratio_bounds": bounds,
    }
    return weights, meta


def assign_priority_scores(
    active_mask: np.ndarray,
    priority_field: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    active = np.zeros(active_mask.shape, dtype=np.uint8)
    idx = np.argwhere(active_mask)
    n = int(idx.shape[0])
    weights, meta = sample_priority_weights(n, rng)
    if n == 0:
        return active, meta

    vals = priority_field[idx[:, 0], idx[:, 1]]
    vals = vals + rng.normal(0.0, 1e-7, size=vals.shape).astype(np.float32)
    order_cells = np.argsort(vals)       # low priority field -> low score
    weights_sorted = np.sort(weights)    # 1 -> 5
    rrcc = idx[order_cells]
    active[rrcc[:, 0], rrcc[:, 1]] = weights_sorted
    return active, meta


# =========================================================
# 7. Full map generation
# =========================================================
def sample_active_hw(rng: np.random.Generator, active_min: int, active_max: int) -> Tuple[int, int]:
    h = int(rng.integers(active_min, active_max + 1))
    w = int(rng.integers(active_min, active_max + 1))
    return h, w


def embed_active(active: np.ndarray, rows: int = ROWS, cols: int = COLS) -> np.ndarray:
    full = np.zeros((rows, cols), dtype=np.uint8)
    h, w = active.shape
    full[0:h, 0:w] = active
    return full


def generate_one_active_map(
    pattern: str,
    tier: str,
    rng: np.random.Generator,
    active_min: int = ACTIVE_MIN,
    active_max: int = ACTIVE_MAX,
    force_span: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if pattern not in FIELD_FUNCS:
        raise ValueError(f"Unknown pattern: {pattern}")

    h, w = sample_active_hw(rng, active_min, active_max)
    keep_ratio = sample_keep_ratio(tier, rng)

    density_field, pattern_meta = FIELD_FUNCS[pattern](h, w, rng)
    density_field = normalize(density_field)

    active_mask = exact_topk_mask(density_field, keep_ratio, rng)
    if force_span:
        active_mask = enforce_bbox_span(active_mask, density_field, rng)

    priority_field, priority_mode, priority_meta = make_priority_field(pattern, density_field, active_mask, rng)
    active, weight_meta = assign_priority_scores(active_mask, priority_field, rng)

    meta: Dict[str, Any] = {
        "pattern": pattern,
        "tier": tier,
        "active_hw": [int(h), int(w)],
        "keep_ratio_sampled": float(keep_ratio),
        "nonzero_ratio_active_region": float((active > 0).mean()),
        "zero_ratio_active_region": float(1.0 - (active > 0).mean()),
        "priority_mode": priority_mode,
        "force_bbox_span": bool(force_span),
        "density_field_minmax": [float(density_field.min()), float(density_field.max())],
        "priority_field_minmax": [float(priority_field.min()), float(priority_field.max())],
        "pattern_meta": pattern_meta,
        "priority_meta": priority_meta,
        **weight_meta,
    }
    return active, meta


# =========================================================
# 8. Save utilities
# =========================================================
def ensure_dirs(base: Path) -> Tuple[Path, Path]:
    npy_dir = base / "all_weight_map"
    viz_dir = base / "viz_meta"
    npy_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)
    return npy_dir, viz_dir


def save_viz_png(path: Path, full_map: np.ndarray, title: str) -> None:
    plt.figure(figsize=(5.5, 5.5))
    plt.imshow(full_map, origin="lower", vmin=0, vmax=5)
    plt.colorbar(label="Priority score (0-5)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_one(
    out_root: Path,
    split: str,
    pattern: str,
    tier: str,
    map_id: str,
    full_map: np.ndarray,
    meta: Dict[str, Any],
    save_viz: bool = True,
) -> Dict[str, Any]:
    base = out_root / split / pattern / tier
    npy_dir, viz_dir = ensure_dirs(base)

    npy_path = npy_dir / f"{map_id}.npy"
    np.save(npy_path, full_map.astype(np.uint8))

    png_path = viz_dir / f"{map_id}.png"
    if save_viz:
        save_viz_png(png_path, full_map, map_id)
    else:
        png_path = Path("")

    json_path = viz_dir / f"{map_id}.json"
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    wh = meta.get("weight_hist", {})
    wr = meta.get("weight_ratio", {})
    row: Dict[str, Any] = {
        "id": map_id,
        "split": split,
        "pattern": pattern,
        "tier": tier,
        "npy": str(npy_path),
        "png": str(png_path) if save_viz else "",
        "json": str(json_path),
        "active_h": meta["active_hw"][0],
        "active_w": meta["active_hw"][1],
        "keep_ratio_sampled": meta["keep_ratio_sampled"],
        "nonzero_ratio_active_region": meta["nonzero_ratio_active_region"],
        "zero_ratio_active_region": meta["zero_ratio_active_region"],
        "priority_mode": meta["priority_mode"],
        "n_nonzero": wh.get("n_nonzero", 0),
        "w1_count": wh.get("w1", 0),
        "w2_count": wh.get("w2", 0),
        "w3_count": wh.get("w3", 0),
        "w4_count": wh.get("w4", 0),
        "w5_count": wh.get("w5", 0),
        "w1_ratio": wr.get("w1", 0.0),
        "w2_ratio": wr.get("w2", 0.0),
        "w3_ratio": wr.get("w3", 0.0),
        "w4_ratio": wr.get("w4", 0.0),
        "w5_ratio": wr.get("w5", 0.0),
    }
    return row


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def write_pattern_manifest(out_root: Path, patterns: Sequence[str]) -> None:
    rows = []
    for p in patterns:
        rows.append({
            "pattern": p,
            "description": PATTERN_DESCRIPTIONS.get(p, ""),
            "priority_modes": ";".join(PRIORITY_MODES_BY_PATTERN.get(p, [])),
        })
    write_csv(out_root / "pattern_manifest.csv", rows)


# =========================================================
# 9. Main
# =========================================================
def parse_patterns(pattern_arg: str) -> List[str]:
    if pattern_arg.strip().lower() in ("all", ""):
        return PATTERNS[:]
    patterns = [p.strip() for p in pattern_arg.split(",") if p.strip()]
    bad = [p for p in patterns if p not in PATTERNS]
    if bad:
        raise ValueError(f"Unknown patterns: {bad}. Available: {PATTERNS}")
    return patterns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=DEFAULT_CFG["out"])
    parser.add_argument("--samples-per-split", type=int, default=DEFAULT_CFG["samples_per_split"],
                        help="Maps per pattern-tier-split. Default 10 => 20 maps per pattern-tier.")
    parser.add_argument("--seed", type=int, default=DEFAULT_CFG["seed"])
    parser.add_argument("--patterns", type=str, default="all",
                        help="Comma-separated pattern names, or 'all'.")
    parser.add_argument("--active-min", type=int, default=ACTIVE_MIN)
    parser.add_argument("--active-max", type=int, default=ACTIVE_MAX)
    parser.add_argument("--no-viz", action="store_true", help="Do not save PNG visualizations.")
    parser.add_argument("--no-force-bbox-span", action="store_true",
                        help="Do not force active cells to touch all four active-region boundaries.")
    args = parser.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(args.seed))
    random.seed(int(args.seed))

    patterns = parse_patterns(args.patterns)
    samples_per_split = int(args.samples_per_split)
    if samples_per_split <= 0:
        raise ValueError("--samples-per-split must be positive")

    active_min = int(args.active_min)
    active_max = int(args.active_max)
    if active_min < 2 or active_max > min(ROWS, COLS) or active_min > active_max:
        raise ValueError(f"Invalid active size range: {active_min}..{active_max}; must fit inside {ROWS}x{COLS}")

    save_viz = not bool(args.no_viz)
    force_span = not bool(args.no_force_bbox_span)

    config = {
        "rows": ROWS,
        "cols": COLS,
        "active_min": active_min,
        "active_max": active_max,
        "tiers": TIER_KEEP_RANGES,
        "splits": SPLITS,
        "samples_per_split": samples_per_split,
        "maps_per_pattern_tier": samples_per_split * len(SPLITS),
        "patterns": patterns,
        "seed": int(args.seed),
        "save_viz": save_viz,
        "force_bbox_span": force_span,
    }
    (out_root / "generation_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_pattern_manifest(out_root, patterns)

    all_rows: List[Dict[str, Any]] = []
    per_folder_rows: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}

    total_maps = len(patterns) * len(TIERS) * len(SPLITS) * samples_per_split
    made = 0

    print("[CONFIG]")
    print(f"  out={out_root.resolve()}")
    print(f"  full={ROWS}x{COLS}, active={active_min}..{active_max}")
    print(f"  patterns={len(patterns)}, tiers={len(TIERS)}, splits={SPLITS}")
    print(f"  samples_per_split={samples_per_split} => {samples_per_split * 2} maps per pattern-tier")
    print(f"  total_maps={total_maps}")
    print(f"  seed={args.seed}")

    for pattern in patterns:
        print(f"\n[PATTERN] {pattern}")
        for tier in TIERS:
            for split in SPLITS:
                key = (split, pattern, tier)
                per_folder_rows.setdefault(key, [])

                for i in range(samples_per_split):
                    active, meta_active = generate_one_active_map(
                        pattern=pattern,
                        tier=tier,
                        rng=rng,
                        active_min=active_min,
                        active_max=active_max,
                        force_span=force_span,
                    )
                    full = embed_active(active)

                    map_id = (
                        f"syn50_{split}_{pattern}_{tier}_{i:03d}"
                        f"_active{meta_active['active_hw'][0]}x{meta_active['active_hw'][1]}"
                    )
                    meta = {
                        "id": map_id,
                        "source": "synthetic_best_50x50",
                        "split": split,
                        "full_hw": [ROWS, COLS],
                        "active_offset_rc": [0, 0],
                        **meta_active,
                    }

                    row = save_one(
                        out_root=out_root,
                        split=split,
                        pattern=pattern,
                        tier=tier,
                        map_id=map_id,
                        full_map=full,
                        meta=meta,
                        save_viz=save_viz,
                    )
                    per_folder_rows[key].append(row)
                    all_rows.append(row)
                    made += 1

                # per folder index
                split_dir = out_root / split / pattern / tier
                write_csv(split_dir / "dataset_index.csv", per_folder_rows[key])
            print(f"  - {tier}: train={samples_per_split}, test={samples_per_split}")

    write_csv(out_root / "dataset_index_all.csv", all_rows)

    print("\n[DONE]")
    print(f"  generated maps: {made}/{total_maps}")
    print(f"  dataset index : {(out_root / 'dataset_index_all.csv').resolve()}")
    print(f"  manifest      : {(out_root / 'pattern_manifest.csv').resolve()}")


if __name__ == "__main__":
    main()
