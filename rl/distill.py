"""Distil a perceptive teacher into a blind student with proprioceptive history (DAgger, ADR 0005).

    python -m rl.distill --teacher runs/teacher_stairs --out runs/student_stairs            # GPU
    python -m rl.distill --teacher runs/teacher_stairs --out runs/student_stairs --resume   # after a disconnect
    python -m rl.distill --teacher runs/teacher_stairs --out /tmp/s --smoke                 # tiny CPU check

The teacher (rl.train with ``perceptive: true``) sees a terrain height scan; the student sees only the
last ``history`` blind observations (45 each) and must infer the terrain from how its legs have been
moving. Each iteration rolls out ``envs`` x ``horizon`` steps on MJX in the teacher's environment
(same terrain, noise, pushes and domain randomisation). Actions come from the teacher with probability
beta and from the student otherwise; beta decays linearly to 0 over ``beta_iters``, so most data is
collected on the student's own state distribution (DAgger: Ross et al. 2011). Every visited state is
labelled with the teacher's deterministic action and the student regresses onto it (MSE).

State (params, Adam moments, observation statistics, iteration) is saved to student.msgpack after
every iteration (well under 5 minutes on a GPU, CLAUDE.md rule 6); --resume continues from it.
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import rl.jax_compat  # noqa: F401  (before brax.training)

BLIND = 45


def _mlp(hidden):
    import flax.linen as nn
    import jax.numpy as jnp

    class Student(nn.Module):
        @nn.compact
        def __call__(self, x):
            for h in hidden:
                x = nn.elu(nn.Dense(h)(x))
            return jnp.tanh(nn.Dense(12)(x))

    return Student()


def _normalize(stats, x):
    import jax.numpy as jnp

    mean, var = stats["mean"], stats["m2"] / jnp.maximum(stats["n"], 1.0)
    return jnp.clip((x - mean) / jnp.sqrt(var + 1e-6), -10.0, 10.0)


def _update_stats(stats, x):
    """Chan et al. parallel Welford update with a batch x [N, D]."""
    import jax.numpy as jnp

    n_b = x.shape[0]
    mean_b = x.mean(0)
    m2_b = ((x - mean_b) ** 2).sum(0)
    n = stats["n"] + n_b
    delta = mean_b - stats["mean"]
    mean = stats["mean"] + delta * n_b / n
    m2 = stats["m2"] + m2_b + delta ** 2 * stats["n"] * n_b / n
    return {"n": n, "mean": mean, "m2": m2}


class StudentPolicy:
    """CPU-side student: fn(obs, key) -> (action, {}) with an internal history; reset() between episodes."""

    def __init__(self, params, stats, hidden, history):
        import jax

        self.history = history
        net = _mlp(hidden)
        self._fn = jax.jit(lambda h: net.apply(params, _normalize(stats, h)))
        self.reset()

    def reset(self):
        self._hist = np.zeros((self.history, BLIND), np.float32)

    def __call__(self, obs, key=None):
        self._hist = np.roll(self._hist, -1, axis=0)
        self._hist[-1] = np.asarray(obs, np.float32)[:BLIND]
        return self._fn(self._hist.reshape(1, -1))[0], {}


def load_student(run: Path) -> StudentPolicy:
    from flax import serialization

    meta = json.loads((run / "student.json").read_text())
    state = serialization.msgpack_restore((run / "student.msgpack").read_bytes())
    return StudentPolicy(state["params"], state["stats"], meta["hidden"], meta["history"])


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=50, help="policy steps per env per iteration")
    ap.add_argument("--history", type=int, default=15, help="blind observations stacked as student input")
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 256, 128])
    ap.add_argument("--beta-iters", type=int, default=20, help="teacher-action probability 1 -> 0 over this many iters")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop (after saving) past this wall time")
    a = ap.parse_args(argv)
    if a.smoke:
        a.iters, a.envs, a.horizon, a.minibatch, a.hidden, a.beta_iters = 2, 16, 10, 64, [32], 1

    import jax
    import jax.numpy as jnp
    import optax
    from brax.envs.wrappers import training as wrappers
    from flax import serialization

    from rl.env import StriderJoystick, domain_randomize
    from rl.policy import load_policy

    cfg = json.loads((a.teacher / "config.json").read_text())["cfg"]
    assert cfg.get("perceptive"), "the teacher must be a perceptive run (cfg perceptive: true)"
    if a.smoke:
        cfg = dict(cfg, episode_length=50)
    teacher, teacher_ck = load_policy(a.teacher)
    a.out.mkdir(parents=True, exist_ok=True)
    meta = {"teacher": str(a.teacher), "teacher_ckpt": str(teacher_ck), "history": a.history,
            "hidden": a.hidden, "args": {k: str(v) for k, v in vars(a).items()}}
    (a.out / "student.json").write_text(json.dumps(meta, indent=2))
    (a.out / "config.json").write_text(json.dumps({"cfg": cfg, "seed": a.seed, "student": meta}, indent=2))

    key = jax.random.PRNGKey(a.seed)
    key, k_env, k_rand, k_init = jax.random.split(key, 4)
    env = StriderJoystick(cfg, terrain=cfg["terrain"], terrain_seed=a.seed)
    env = wrappers.wrap(env, episode_length=cfg["episode_length"], randomization_fn=functools.partial(
        domain_randomize, rng=jax.random.split(k_rand, a.envs), cfg=cfg))
    in_dim = a.history * BLIND
    net = _mlp(a.hidden)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))
    params = net.init(k_init, jnp.zeros((1, in_dim)))
    state = {"params": params, "opt": opt.init(params), "it": 0,
             "stats": {"n": jnp.zeros(()), "mean": jnp.zeros(in_dim), "m2": jnp.ones(in_dim)}}
    ck_path = a.out / "student.msgpack"
    if a.resume and ck_path.exists():
        state = serialization.from_bytes(state, ck_path.read_bytes())
        print(f"resuming at iteration {int(state['it'])}")

    env_state = jax.jit(env.reset)(jax.random.split(k_env, a.envs))
    hist0 = jnp.zeros((a.envs, a.history, BLIND))

    def rollout(params, stats, env_state, hist, beta, key):
        def step(carry, _):
            es, hist, key = carry
            key, k_t, k_mix = jax.random.split(key, 3)
            hist = jnp.concatenate([hist[:, 1:], es.obs[:, None, :BLIND]], axis=1)
            x = hist.reshape(a.envs, -1)
            t_act, _ = teacher(es.obs, k_t)
            s_act = net.apply(params, _normalize(stats, x))
            use_t = jax.random.uniform(k_mix, (a.envs, 1)) < beta
            nxt = env.step(es, jnp.where(use_t, t_act, s_act))
            fall = nxt.done * (1.0 - nxt.info["truncation"])
            hist = jnp.where(nxt.done[:, None, None] > 0, 0.0, hist)
            return (nxt, hist, key), (x, t_act, nxt.reward, fall, jnp.mean(jnp.square(s_act - t_act)))

        (es, hist, _), out = jax.lax.scan(step, (env_state, hist, key), None, length=a.horizon)
        return es, hist, out

    rollout = jax.jit(rollout)

    def loss_fn(params, stats, x, y):
        return jnp.mean(jnp.square(net.apply(params, _normalize(stats, x)) - y))

    @jax.jit
    def train_epochs(params, opt_state, stats, xs, ys, key):
        n = xs.shape[0]
        nb = max(n // a.minibatch, 1)

        def epoch(carry, k):
            params, opt_state = carry
            perm = jax.random.permutation(k, n)[: nb * a.minibatch].reshape(nb, -1)

            def mb(carry, idx):
                params, opt_state = carry
                loss, g = jax.value_and_grad(loss_fn)(params, stats, xs[idx], ys[idx])
                upd, opt_state = opt.update(g, opt_state, params)
                return (optax.apply_updates(params, upd), opt_state), loss

            (params, opt_state), losses = jax.lax.scan(mb, (params, opt_state), perm)
            return (params, opt_state), losses.mean()

        (params, opt_state), losses = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, a.epochs))
        return params, opt_state, losses[-1]

    log = (a.out / "progress.jsonl").open("a")
    t0 = time.time()
    hist = hist0
    rec: dict[str, Any] = {}
    while int(state["it"]) < a.iters:
        it = int(state["it"])
        beta = max(0.0, 1.0 - it / max(a.beta_iters, 1))
        key, k_roll, k_train = jax.random.split(key, 3)
        env_state, hist, (xs, ys, rew, fall, gap) = rollout(state["params"], state["stats"], env_state, hist,
                                                            jnp.float32(beta), k_roll)
        xs, ys = xs.reshape(-1, in_dim), ys.reshape(-1, 12)
        stats = _update_stats(state["stats"], xs)
        params, opt_state, loss = train_epochs(state["params"], state["opt"], stats, xs, ys, k_train)
        state = {"params": params, "opt": opt_state, "stats": stats, "it": it + 1}
        ck_path.write_bytes(serialization.to_bytes(state))
        rec = {"iter": it + 1, "beta": round(beta, 3), "wall_s": round(time.time() - t0, 1),
               "bc_loss": float(loss), "rollout_action_mse": float(gap.mean()),
               "reward_per_step": float(rew.mean()), "falls_per_1k_steps": float(fall.mean() * 1000)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"iter {rec['iter']:4d} beta {beta:.2f}  loss {rec['bc_loss']:.4f}  gap {rec['rollout_action_mse']:.4f}  "
              f"reward/step {rec['reward_per_step']:.3f}  falls/1k {rec['falls_per_1k_steps']:.2f}  "
              f"t={rec['wall_s']:.0f}s", flush=True)
        if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
            print("time budget reached; stopping after a save (resume with --resume)")
            break
    summary = {"iters": int(state["it"]), "wall_s": round(time.time() - t0, 1), "last": rec,
               "device": str(jax.devices()[0])}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
