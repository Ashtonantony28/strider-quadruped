"""Reference tests for the MJX training model and env (plan M5, ADR 0004).

Skipped when the RL stack (requirements-rl.txt: jax, mujoco-mjx, brax) is not installed.
Tolerances are stated next to each test and are never loosened silently.
"""
from __future__ import annotations

import importlib.util

import mujoco
import numpy as np
import pytest

from model.build import load_model
from model.spec import JOINT_ORDER, LEG_ORDER, load_spec
from rl.model import MJX_WORLD_TYPES, load_rl_model

SPEC = load_spec()


def _arr(key):
    return np.array([SPEC[key[0]][key[1]][j] if len(key) == 2 else SPEC[key[0]][key[1]][key[2]][j]
                     for _ in LEG_ORDER for j in JOINT_ORDER])


def test_training_model_keeps_robot_physics():
    """Same timestep, gravity, body masses/inertias and joint properties as the robot model (exact)."""
    full, rl = load_model(), load_rl_model()
    assert rl.opt.timestep == full.opt.timestep
    np.testing.assert_array_equal(rl.opt.gravity, full.opt.gravity)
    np.testing.assert_array_equal(rl.body_mass, full.body_mass)
    np.testing.assert_array_equal(rl.body_inertia, full.body_inertia)
    for f in ("dof_damping", "dof_frictionloss", "dof_armature", "jnt_range"):
        np.testing.assert_array_equal(getattr(rl, f), getattr(full, f), err_msg=f)


def test_training_model_contacts():
    """No robot-robot contacts; every robot geom that touches the world is a type MJX can collide."""
    m = load_rl_model()
    robot = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0]
    for g in robot:
        for h in robot:
            assert not (m.geom_contype[g] & m.geom_conaffinity[h]), (m.geom(g).name, m.geom(h).name)
    floor = m.geom("floor").id
    names = {mujoco.mjtGeom(t).name.removeprefix("mjGEOM_").lower() for t in m.geom_type[robot]}
    colliding = [g for g in robot if m.geom_contype[g] & m.geom_conaffinity[floor]]
    assert {m.geom(f"{leg}_foot").id for leg in LEG_ORDER} <= set(colliding)
    for g in colliding:
        t = mujoco.mjtGeom(m.geom_type[g]).name.removeprefix("mjGEOM_").lower()
        assert t in MJX_WORLD_TYPES, m.geom(g).name
    assert "cylinder" in names  # cylinders exist but are non-colliding in the training model


@pytest.mark.parametrize("q_off,qd", [(0.1, 0.0), (-0.3, 2.0), (1.5, -5.0)])
def test_pd_servo_is_clipped_pd_law(q_off, qd):
    """actuator_force == clip(kp (q* - q) - kd qd, -limit, limit) per joint, to 1e-9 N m.
    q_off = 1.5 rad drives every joint into its torque limit, so clipping is exercised."""
    m = load_rl_model()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    q = d.qpos[7:].copy()
    target = np.clip(q + q_off, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
    d.qvel[6:] = qd
    d.ctrl[:] = target
    mujoco.mj_forward(m, d)
    kp, kd = _arr(("control", "joint_pd", "kp")), _arr(("control", "joint_pd", "kd"))
    lim = _arr(("actuators", "torque_limit"))
    expected = np.clip(kp * (target - q) - kd * qd, -lim, lim)
    np.testing.assert_allclose(d.actuator_force, expected, atol=1e-9)
    if q_off == 1.5:
        assert np.any(np.abs(expected) == lim)


def test_rough_terrain_is_seeded_and_flat_at_spawn():
    """Same seed -> identical heights (bit-exact); spawn pad is exactly flat; heights in [0, 1]."""
    from rl.model import rough_heights

    a, b = np.array(rough_heights(SPEC, 3)), np.array(rough_heights(SPEC, 3))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, np.array(rough_heights(SPEC, 4)))
    n = SPEC["rl_sim"]["rough"]["samples"]
    z = a.reshape(n, n)
    assert z.min() >= 0.0 and z.max() <= 1.0
    assert z[n // 2, n // 2] == 0.0


_HAVE_RL = all(importlib.util.find_spec(m) is not None for m in ("jax", "brax", "mujoco.mjx"))
needs_rl = pytest.mark.skipif(not _HAVE_RL, reason="RL stack not installed (requirements-rl.txt)")


@needs_rl
def test_mjx_matches_cpu_mujoco_on_training_model():
    """100 physics steps (0.2 s) standing from the home pose: MJX (float32) vs CPU MuJoCo (float64)
    on the same training model. Tolerance 2 mm on base position, 0.01 rad on joints (float32 drift)."""
    import jax
    from mujoco import mjx

    m = load_rl_model()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.ctrl[:] = d.qpos[7:]
    d.qpos[2] += 0.02  # small drop so contacts make and settle
    dx = mjx.put_data(m, d)
    mx = mjx.put_model(m)
    step = jax.jit(mjx.step)
    for _ in range(100):
        mujoco.mj_step(m, d)
        dx = step(mx, dx)
    np.testing.assert_allclose(np.asarray(dx.qpos[:3]), d.qpos[:3], atol=2e-3)
    np.testing.assert_allclose(np.asarray(dx.qpos[7:]), d.qpos[7:], atol=1e-2)


@needs_rl
def test_env_obs_matches_cpu_eval_runner():
    """The CPU evaluation runner builds the same 45-d observation as the MJX env at reset (noise off,
    joint jitter removed). Tolerance 1e-5 (float32)."""
    import jax

    import rl.jax_compat  # noqa: F401
    from rl.env import OBS_SIZE, StriderJoystick
    from rl.eval_cpu import CpuPolicyRunner
    from rl.train import load_cfg

    cfg = load_cfg("blind_flat")
    cfg["noise"] = {k: 0.0 for k in cfg["noise"]}
    env = StriderJoystick(cfg)
    s = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert s.obs.shape == (OBS_SIZE,)
    runner = CpuPolicyRunner(load_rl_model(), cfg, SPEC, pd_in_model=True)
    runner.d.qpos[:] = np.asarray(s.pipeline_state.q)
    mujoco.mj_forward(runner.m, runner.d)
    np.testing.assert_allclose(runner.obs(np.asarray(s.info["command"])), np.asarray(s.obs), atol=1e-5)
    np.testing.assert_allclose(np.asarray(s.obs[3:6]), [0, 0, -1], atol=1e-6)  # level at reset
