"""Train a blind PPO locomotion policy for Strider on MJX (plan M5, ADR 0004).

    python -m rl.train --cfg blind_flat --out runs/blind_flat                 # GPU (Colab) or CPU
    python -m rl.train --cfg blind_flat --out runs/blind_flat --resume        # continue after a disconnect
    python -m rl.train --cfg blind_rough --out runs/blind_rough --init-from runs/blind_flat
    python -m rl.train --cfg blind_flat --out /tmp/smoke --smoke              # tiny CPU smoke run

Checkpoints (Brax/orbax) are written at every eval, i.e. every num_timesteps/num_evals steps; configs
size this to well under 5 minutes on the target GPU (CLAUDE.md rule 6). `--resume` restarts from the
newest checkpoint with the remaining step budget (policy, value and normaliser are restored; the Adam
moments restart, which is logged). Progress goes to <out>/progress.jsonl.
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path
from typing import Any

import yaml

CFG_DIR = Path(__file__).resolve().parent / "config"


def load_cfg(name: str) -> dict[str, Any]:
    path = CFG_DIR / f"{name}.yaml" if not name.endswith(".yaml") else Path(name)
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        base = load_cfg(str(path.parent / cfg.pop("base")))
        cfg = _merge(base, cfg)
    return cfg


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def latest_checkpoint(ckpt_dir: Path) -> Path | None:
    if not ckpt_dir.exists():
        return None
    steps = sorted((int(p.name), p) for p in ckpt_dir.iterdir() if p.name.isdigit())
    return steps[-1][1] if steps else None


def smoke_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    return _merge(cfg, {"episode_length": 50, "ppo": {
        "num_timesteps": 20_000, "num_evals": 2, "episode_length": 50, "num_envs": 32, "batch_size": 32,
        "num_minibatches": 4, "num_updates_per_batch": 1, "unroll_length": 10,
        "policy_hidden": [32, 32], "value_hidden": [32, 32]}})


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default="blind_flat")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", type=Path, help="run dir whose final checkpoint initialises the policy")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--num-timesteps", type=int, help="override ppo.num_timesteps (e.g. to fit a GPU time budget)")
    a = ap.parse_args(argv)

    import jax

    import rl.jax_compat  # noqa: F401  (before brax.training)
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo

    from rl.env import StriderJoystick, domain_randomize

    cfg = load_cfg(a.cfg)
    if a.smoke:
        cfg = smoke_overrides(cfg)
    if a.num_timesteps:
        cfg = _merge(cfg, {"ppo": {"num_timesteps": a.num_timesteps}})
    p = cfg["ppo"]
    a.out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = (a.out / "ckpt").resolve()
    (a.out / "config.json").write_text(json.dumps({"cfg": cfg, "seed": a.seed, "argv": argv}, indent=2))

    restore, done_steps = None, 0
    if a.resume and (ck := latest_checkpoint(ckpt_dir)) is not None:
        restore, done_steps = ck, int(ck.name)
        print(f"resuming from {ck} ({done_steps} steps done; optimiser moments restart)")
    elif a.init_from is not None:
        restore = latest_checkpoint((a.init_from / "ckpt").resolve())
        assert restore is not None, f"no checkpoint under {a.init_from}"
        print(f"initialising from {restore}")
    remaining = max(p["num_timesteps"] - done_steps, 0)

    env = StriderJoystick(cfg, terrain=cfg["terrain"], terrain_seed=a.seed)
    eval_env = StriderJoystick(cfg, terrain=cfg["terrain"], terrain_seed=a.seed + 1000)
    log = (a.out / "progress.jsonl").open("a")
    t0 = time.time()

    def progress(step, metrics):
        rec = {"step": int(step) + done_steps, "wall_s": round(time.time() - t0, 1),
               **{k: float(v) for k, v in metrics.items() if getattr(v, "shape", ()) == ()}}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"step {rec['step']:>11,d}  t={rec['wall_s']:7.1f}s  "
              f"reward={rec.get('eval/episode_reward', float('nan')):8.2f}  "
              f"len={rec.get('eval/avg_episode_length', float('nan')):6.1f}", flush=True)

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=tuple(p["policy_hidden"]),
        value_hidden_layer_sizes=tuple(p["value_hidden"]))
    make_inference, params, metrics = ppo.train(
        environment=env, eval_env=eval_env, num_timesteps=remaining, num_evals=p["num_evals"],
        episode_length=p["episode_length"], num_envs=p["num_envs"], batch_size=p["batch_size"],
        num_minibatches=p["num_minibatches"], num_updates_per_batch=p["num_updates_per_batch"],
        unroll_length=p["unroll_length"], learning_rate=p["learning_rate"], entropy_cost=p["entropy_cost"],
        discounting=p["discounting"], reward_scaling=p["reward_scaling"],
        normalize_observations=p["normalize_observations"], clipping_epsilon=p["clipping_epsilon"],
        max_grad_norm=p["max_grad_norm"], action_repeat=1, seed=a.seed, network_factory=network_factory,
        randomization_fn=functools.partial(domain_randomize, cfg=cfg), progress_fn=progress,
        save_checkpoint_path=str(ckpt_dir), restore_checkpoint_path=str(restore) if restore else None)
    wall = time.time() - t0
    summary = {"cfg": a.cfg, "seed": a.seed, "steps": remaining + done_steps, "wall_s": round(wall, 1),
               "steps_per_s": round(remaining / max(wall, 1e-9)), "device": str(jax.devices()[0]),
               "final": {k: float(v) for k, v in metrics.items() if getattr(v, "shape", ()) == ()}}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("steps", "wall_s", "steps_per_s", "device")}))
    return summary


if __name__ == "__main__":
    main()
