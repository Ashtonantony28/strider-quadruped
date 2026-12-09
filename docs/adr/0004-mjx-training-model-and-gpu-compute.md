# 0004: RL trains on a generated MJX variant of the model, on a Colab GPU; policies are judged on the full model

Status: Accepted
Date: 2026-12-09

## Context
Plan decision D3 started RL on the 4-core CPU container and named a free/owned GPU notebook with
MuJoCo MJX as the fallback. Measured on the container (`python -m rl.bench --native`): CPU MuJoCo does
~179k physics steps/s on 4 cores, i.e. ~17.9k policy steps/s at 50 Hz, before any policy or PPO cost.
A 100M-step blind policy is then >1.5 h of physics alone, and rough terrain several times that. MJX on
the same CPU is slower still (~400 steps/s), so MJX only makes sense on a GPU. The owner has Colab
compute units, so training runs on a Colab GPU.

MJX cannot collide cylinders with boxes or terrain and is fastest with few solver iterations and
pyramidal cones, so the full robot model (ADR 0003: self-collision on, cylinder actuator housings,
elliptic cones, impratio 10, 100 iterations) cannot be used as is.

## Decision
- `rl/model.py` generates the training model from the same MJCF builder (ADR 0002). It keeps the
  timestep, masses, inertias and joint properties bit-identical (a test checks this) and changes only:
  PD position servos in place of torque motors (exact clipped PD law, tested), no self-collision, world
  contact only for sphere/capsule/box geoms, and the solver settings in `spec/robot.yaml: rl_sim`.
- Training: Brax PPO on MJX (`rl/train.py`), checkpoints at every eval and `--resume` (CLAUDE.md 6).
- Every reported policy result comes from `rl/eval_cpu.py`, which runs the policy on CPU MuJoCo on both
  the training model and the **full** robot model (torque motors + numpy PD, self-collision, all
  collision geoms, elliptic cones). The gap is reported, never hidden.
- Brax 0.14 calls `jax.device_put_replicated`, removed in newer JAX; `rl/jax_compat.py` restores it with
  the documented drop-in rather than pinning an old JAX.

## Consequences
GPU runs are reproducible from the repo and the notebook (`notebooks/strider_m5_colab.ipynb`); results
depend on GPU float32 maths, so they are reproducible per device, not bit-identical to CPU (CLAUDE.md 5
is about same-machine reproducibility). If the full-model gap is large, the fix is a richer training
model (e.g. convex meshes for the housings), recorded in a new ADR.
