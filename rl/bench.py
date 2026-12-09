"""Throughput baseline: policy-rate env steps per second for the training env (plan D3, honest CPU vs GPU).

    python -m rl.bench [--envs 256 1024] [--native]

`mjx`: jitted, vmapped StriderJoystick.step (10 physics steps each) on the default JAX device, excluding
compile time. `--native`: CPU MuJoCo (C) on the same training model, one process per core, the fastest
CPU route a non-JAX trainer would use (physics only; no policy or reward cost)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time


def bench_mjx(n_envs: int, n_steps: int = 50) -> float:
    import jax
    import jax.numpy as jnp

    from rl.env import StriderJoystick
    from rl.train import load_cfg

    env = StriderJoystick(load_cfg("blind_flat"))
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    s = reset(jax.random.split(jax.random.PRNGKey(0), n_envs))
    a = jnp.zeros((n_envs, 12))
    s = step(s, a)
    jax.block_until_ready(s.obs)
    t = time.perf_counter()
    for _ in range(n_steps):
        s = step(s, a)
    jax.block_until_ready(s.obs)
    return n_envs * n_steps / (time.perf_counter() - t)


def _native_worker(n_phys: int) -> float:
    import mujoco

    from rl.model import load_rl_model

    m = load_rl_model()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.ctrl[:] = d.qpos[7:]
    t = time.perf_counter()
    for _ in range(n_phys):
        mujoco.mj_step(m, d)
    return n_phys / (time.perf_counter() - t)


def bench_native(n_phys: int = 20000) -> dict:
    from model.spec import load_spec

    cores = os.cpu_count() or 1
    with mp.get_context("spawn").Pool(cores) as pool:
        rates = pool.map(_native_worker, [n_phys] * cores)
    decim = load_spec()["sim"]["control_decimation"]
    return {"cores": cores, "physics_steps_per_s": round(sum(rates)), "env_steps_per_s": round(sum(rates) / decim)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--envs", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    import jax

    out = {"device": str(jax.devices()[0]), "mjx_env_steps_per_s": {}}
    for n in a.envs:
        out["mjx_env_steps_per_s"][n] = round(bench_mjx(n))
        print(f"mjx {n:>6d} envs: {out['mjx_env_steps_per_s'][n]:>10,d} env steps/s", flush=True)
    if a.native:
        out["native_cpu"] = bench_native()
        print(f"native CPU MuJoCo: {out['native_cpu']}")
    if a.out:
        open(a.out, "w").write(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
