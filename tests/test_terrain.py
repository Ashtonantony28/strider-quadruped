"""Reference tests for terrain heights, the stair pyramid and the teacher's height scan (ADR 0005).

Tolerances are stated next to each test and are never loosened silently.
"""
from __future__ import annotations

import importlib.util

import mujoco
import numpy as np
import pytest

from model.spec import load_spec
from rl.model import load_rl_model
from rl.terrain import TerrainGrid, scan_points, scan_size, stairs_heights

SPEC = load_spec()
needs_rl = pytest.mark.skipif(importlib.util.find_spec("brax") is None, reason="RL stack not installed")


@pytest.mark.parametrize("terrain", ["rough", "stairs"])
def test_height_lookup_matches_mujoco_ray(terrain):
    """TerrainGrid agrees with MuJoCo's own ray cast onto the height field. Tolerance: median 1 mm and
    95th percentile 5 mm (bilinear vs MuJoCo's triangulation differ only within one sample of a riser
    or bump; exact at samples)."""
    m = load_rl_model(SPEC, terrain=terrain, seed=5)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = TerrainGrid.from_model(m)
    tid = m.geom("terrain").id
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(300):
        x, y = rng.uniform(-3, 3, 2)
        gid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(m, d, np.array([x, y, 10.0]), np.array([0, 0, -1.0]), None, 1, -1, gid)
        if gid[0] == tid:
            errs.append(abs((10 - dist) - g.height_np(x, y)))
    e = np.array(errs)
    assert len(e) > 200
    assert np.median(e) < 1e-3 and np.percentile(e, 95) < 5e-3, (np.median(e), np.percentile(e, 95))


def test_flat_model_has_flat_terrain():
    g = TerrainGrid.from_model(load_rl_model(SPEC))
    assert g.flat and float(g.height_np(1.3, -0.7)) == 0.0


def test_stairs_geometry():
    """Analytic stair layout: flat start pad, then each tread one rise above the previous one, rises
    within rl_sim.stairs.rise x (1 +- jitter), risers within one sample (0.05 m) of their nominal positions."""
    st = SPEC["rl_sim"]["stairs"]
    z01, size_z = stairs_heights(SPEC, seed=7)
    z = z01 * size_z
    n = st["samples"]
    xs = np.linspace(-st["size"] / 2, st["size"] / 2, n)
    row = z[n // 2]                                     # y = 0, along +x
    assert np.all(row[np.abs(xs) < st["start_pad"]] == 0.0)
    levels = np.unique(np.round(row[xs >= 0], 9))
    rises = np.diff(levels)
    lo, hi = st["rise"][0] * (1 - st["jitter"]), st["rise"][1] * (1 + st["jitter"])
    assert np.all((rises >= lo - 1e-9) & (rises <= hi + 1e-9)), rises
    first = xs[(xs >= 0) & (row > 0)][0]
    # the riser lands within one sample of start_pad (samples sit at float multiples of 0.05 m)
    assert abs(first - st["start_pad"]) <= st["size"] / (n - 1) + 1e-9
    # symmetric pyramid: same height at (+x, 0) and (0, +x)
    np.testing.assert_allclose(row, z[:, n // 2], atol=0)


def test_scan_layout():
    pts = scan_points(SPEC)
    assert pts.shape == (scan_size(SPEC), 2)
    hs = SPEC["rl_sim"]["height_scan"]
    assert pts[:, 0].min() == pytest.approx(hs["x"][0]) and pts[:, 1].max() == pytest.approx(hs["y"][1])


@needs_rl
def test_teacher_scan_matches_cpu_eval_runner():
    """The perceptive env and the CPU runner build the same observation (45 blind + scan) at a pose
    placed on the stairs with yaw. Tolerance 1e-4 (float32 bilinear lookup)."""
    import jax

    import rl.jax_compat  # noqa: F401
    from rl.env import StriderJoystick, obs_size
    from rl.eval_cpu import CpuPolicyRunner
    from rl.train import load_cfg

    cfg = load_cfg("teacher_stairs")
    cfg["noise"] = {k: 0.0 for k in cfg["noise"]}
    env = StriderJoystick(cfg, terrain="stairs", terrain_seed=3)
    s = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert s.obs.shape == (obs_size(cfg),)
    q = np.asarray(s.pipeline_state.q).copy()
    q[0:3] = [1.37, -0.42, q[2] + 0.2]
    yaw = 0.6
    q[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    ps = jax.jit(env.pipeline_init)(q, np.zeros(env.sys.nv))
    scan_env = np.asarray(jax.jit(env._height_scan)(ps))
    runner = CpuPolicyRunner(load_rl_model(SPEC, terrain="stairs", seed=3), cfg, SPEC, pd_in_model=True)
    runner.d.qpos[:] = q
    mujoco.mj_forward(runner.m, runner.d)
    np.testing.assert_allclose(runner.height_scan(), scan_env, atol=1e-4)
    assert np.ptp(scan_env) > 0.05      # the scan actually sees steps here
