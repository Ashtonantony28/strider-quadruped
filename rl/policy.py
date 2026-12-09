"""Load a trained Strider PPO checkpoint as a jitted inference function (obs, key) -> (action, extras).

Brax's own `load_policy` cannot rebuild networks made with a custom `network_factory` partial (its
config has no kernel-init name), so the networks are rebuilt here from the run's config.json."""
from __future__ import annotations

import json
from pathlib import Path

import rl.jax_compat  # noqa: F401  (before brax.training)


def load_policy(run: Path, deterministic: bool = True, ckpt: Path | None = None):
    """PPO run -> (jitted fn(obs, key) -> (action, extras), checkpoint). A distilled student run
    (rl.distill, has student.msgpack) -> (StudentPolicy, path), same call signature plus reset()."""
    if (run / "student.msgpack").exists():
        from rl.distill import load_student

        return load_student(run), run / "student.msgpack"
    import jax
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import checkpoint as ppo_ckpt
    from brax.training.agents.ppo import networks as ppo_networks

    from rl.env import obs_size
    from rl.train import latest_checkpoint

    cfg = json.loads((run / "config.json").read_text())["cfg"]
    ck = ckpt or latest_checkpoint((run / "ckpt").resolve())
    if ck is None:
        raise FileNotFoundError(f"no checkpoint under {run}")
    params = ppo_ckpt.load(str(ck))
    p = cfg["ppo"]
    net = ppo_networks.make_ppo_networks(
        obs_size(cfg), 12, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(p["policy_hidden"]), value_hidden_layer_sizes=tuple(p["value_hidden"]))
    fn = ppo_networks.make_inference_fn(net)(params, deterministic=deterministic)
    return jax.jit(fn), ck
