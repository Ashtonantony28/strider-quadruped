"""Terrain height lookup shared by the MJX env and the CPU evaluator (ADR 0005).

The world terrain is at most one MuJoCo height field centred at the origin (rl/model.py). Its top
surface at hfield sample (row r, col c) is ``data[r, c] * size_z`` above the geom origin, with
x = -hx + c * 2hx / (ncol - 1) and y = -hy + r * 2hy / (nrow - 1) (MuJoCo's hfield layout). Between
samples MuJoCo triangulates; bilinear interpolation is used here, which agrees exactly at the samples
and on flat treads, and differs only within one sample (0.05 m) of a riser.
"""
from __future__ import annotations

from typing import Any

import numpy as np


class TerrainGrid:
    """Height field as a dense array plus its geometry. ``heights=None`` means flat ground (z = 0)."""

    def __init__(self, heights: np.ndarray | None, half_x: float = 1.0, half_y: float = 1.0):
        self.flat = heights is None
        self.h = np.zeros((2, 2)) if heights is None else np.asarray(heights, dtype=np.float64)
        self.half_x, self.half_y = half_x, half_y

    @classmethod
    def from_model(cls, m) -> "TerrainGrid":
        """From a compiled MjModel: the first height field, or flat if there is none."""
        if m.nhfield == 0:
            return cls(None)
        nrow, ncol = int(m.hfield_nrow[0]), int(m.hfield_ncol[0])
        hx, hy, sz, _ = (float(v) for v in m.hfield_size[0])
        data = np.asarray(m.hfield_data[: nrow * ncol]).reshape(nrow, ncol) * sz
        return cls(data, hx, hy)

    # numpy (CPU evaluator) -------------------------------------------------------------------
    def height_np(self, x, y):
        if self.flat:
            return np.zeros(np.broadcast(x, y).shape)
        return _bilinear(np, self.h, self.half_x, self.half_y, x, y)

    # jax (MJX env) ---------------------------------------------------------------------------
    def height_jnp(self, x, y):
        import jax.numpy as jnp

        if self.flat:
            return jnp.zeros(jnp.broadcast_shapes(jnp.shape(x), jnp.shape(y)))
        return _bilinear(jnp, jnp.asarray(self.h, dtype=jnp.float32), self.half_x, self.half_y, x, y)


def _bilinear(xp, h, hx, hy, x, y):
    nrow, ncol = h.shape
    u = (xp.clip(x, -hx, hx) + hx) / (2 * hx) * (ncol - 1)
    v = (xp.clip(y, -hy, hy) + hy) / (2 * hy) * (nrow - 1)
    c0 = xp.clip(xp.floor(u), 0, ncol - 2).astype(int if xp is np else "int32")
    r0 = xp.clip(xp.floor(v), 0, nrow - 2).astype(int if xp is np else "int32")
    fu, fv = u - c0, v - r0
    return ((1 - fv) * ((1 - fu) * h[r0, c0] + fu * h[r0, c0 + 1])
            + fv * ((1 - fu) * h[r0 + 1, c0] + fu * h[r0 + 1, c0 + 1]))


def scan_points(spec: dict[str, Any]) -> np.ndarray:
    """Height-scan sample offsets [n, 2] in the yaw-aligned body frame (rl_sim.height_scan)."""
    hs = spec["rl_sim"]["height_scan"]
    xs = np.linspace(*hs["x"][:2], int(hs["x"][2]))
    ys = np.linspace(*hs["y"][:2], int(hs["y"][2]))
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel()], 1)


def scan_size(spec: dict[str, Any]) -> int:
    hs = spec["rl_sim"]["height_scan"]
    return int(hs["x"][2]) * int(hs["y"][2])


def stairs_heights(spec: dict[str, Any], seed: int) -> tuple[np.ndarray, float]:
    """Square stair pyramid around the origin. Returns (samples in [0, 1], hfield size_z in m).

    Ring k (Chebyshev distance from the start pad, in treads) rises by
    rise0 + (rise1 - rise0) * min(k / ramp_rings, 1), times a seeded jitter in [1 - j, 1 + j], so the
    first steps are low and the policy meets taller ones as it walks out (a curriculum in distance).
    Walking back towards the centre descends the same stairs."""
    st = spec["rl_sim"]["stairs"]
    n = int(st["samples"])
    half = st["size"] / 2
    xs = np.linspace(-half, half, n)
    gx, gy = np.meshgrid(xs, xs, indexing="xy")          # rows = y, cols = x (MuJoCo layout)
    cheb = np.maximum(np.abs(gx), np.abs(gy))
    ring = np.floor(np.maximum(cheb - st["start_pad"], 0.0) / st["tread"]).astype(int)
    ring = np.where(cheb < st["start_pad"], -1, ring)
    n_rings = int(ring.max()) + 1
    rng = np.random.default_rng(seed)
    r0, r1 = st["rise"]
    k = np.arange(n_rings)
    rise = (r0 + (r1 - r0) * np.minimum(k / st["ramp_rings"], 1.0)) * rng.uniform(
        1 - st["jitter"], 1 + st["jitter"], n_rings)
    level = np.concatenate([[0.0], np.cumsum(rise)])     # level[ring + 1]; pad (ring -1) is 0
    z = level[ring + 1]
    size_z = float(max(z.max(), 1e-3))
    return z / size_z, size_z
