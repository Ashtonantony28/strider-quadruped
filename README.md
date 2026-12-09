# Strider: a walking robot dog in simulation

Strider is a 12-joint, ~12 kg quadruped designed in code and made to walk in MuJoCo, with a classical
convex-MPC controller and a learned (PPO) policy compared head to head, a sim-to-sim transfer check, and the
int8 policy running bit-exact on the [Vortex-V](https://github.com/Ashtonantony28/vortex-v) RISC-V core.
Full plan: [docs/PLAN.md](docs/PLAN.md).

## Status

| Milestone | Scope | State |
|---|---|---|
| M0 | Scaffold, spec, MJCF generator, Go2 reference, analytic physics tests | done |
| M1 | build123d CAD, mass properties from CAD, geometry audit | CAD + audit done; actuator models next |
| M5 (early) | Blind PPO policy on MJX (GPU), flat then rough terrain; judged on the full model (ADR 0004) | tooling done, GPU training run pending |
| M2-M4, M6-M9 | CPG, EKF, MPC, stairs, sim-to-sim, Vortex-V HIL, replay | planned |

## Learned walking (M5, GPU)

RL trains on a generated MJX variant of the model (PD servos, no self-collision, MJX-friendly contacts and
solver; masses and joints bit-identical) on a Colab GPU, and every result is re-measured on CPU MuJoCo on
the **full** model (ADR 0004).

```bash
pip install -r requirements-rl.txt
python -m rl.bench --native                                   # CPU baseline: ~17.9k policy steps/s on 4 cores
python -m rl.train --cfg blind_flat --out runs/blind_flat     # GPU; --resume after a disconnect
python -m rl.eval_cpu --run runs/blind_flat                   # standard course on training + full model
python -m rl.eval_cpu --run runs/blind_flat --course rough    # 20 unseen rough-terrain seeds
MUJOCO_GL=egl python -m rl.video --run runs/blind_flat --out docs/media/
```

Colab: [`notebooks/strider_m5_colab.ipynb`](notebooks/strider_m5_colab.ipynb) runs tests, the GPU
benchmark, both training stages and the evaluations, then disconnects the runtime.

### Stairs: perceptive teacher, blind student (ADR 0005)

A seeded square stair pyramid (0.30 m treads, rises ramping from 4 cm to 11 cm) is the terrain. A teacher
policy also sees a 10 x 7 terrain height scan, privileged information the robot does not have. It is
then distilled by DAgger into a blind student that sees only its last 15 proprioceptive observations.
The blind rough-terrain policy is the baseline.

```bash
python -m rl.train --cfg teacher_stairs --out runs/teacher_stairs                          # GPU
python -m rl.distill --teacher runs/teacher_stairs --out runs/student_stairs               # GPU, DAgger
python -m rl.eval_cpu --run runs/student_stairs --course stairs                            # 20 unseen stair seeds
```

## Demo

![Strider in MuJoCo: drop test and PD-held poses](docs/media/strider-demo.gif)

*The CAD-meshed 12.4 kg model in MuJoCo. It is dropped from 15 cm, then driven through crouch, stand and paw-raise poses by the joint PD hold from `sim/stand.py`. This is physics **simulation** with spec actuator limits. There is no gait or balance controller yet (M2+), which is why it tips onto three legs when a paw comes up. Regenerate it with `MUJOCO_GL=egl python -m viz.demo_video`. [MP4](docs/media/strider-demo.mp4)*

<img src="docs/media/strider-hero.png" width="640" alt="Strider hero render">

## Quick start

```bash
pip install -r requirements.txt
python -m model.fetch_reference   # Unitree Go2 from MuJoCo Menagerie, pinned + checksummed
python -m cad.build               # CAD -> meshes, spec/massprops.yaml, build/cad/strider_home.step
python -m model.build             # build/strider.xml from spec/robot.yaml + CAD outputs
python -m cad.audit               # geometry audit -> docs/AUDIT-geometry.md
MUJOCO_GL=egl python -m viz.render --out renders/
pytest -q tests/                  # Verify command
```

## Layout

- `spec/robot.yaml`: every robot parameter (single source of truth)
- `cad/`: parametric CAD of every part (build123d), exact mass properties, geometry audit
- `model/`: spec loader, MJCF generator, Go2 fetcher
- `viz/`: renders
- `sim/`: simulation helpers (M0: joint PD hold used as a smoke test)
- `tests/`: analytic physics references (free fall, exact large-amplitude pendulum period, energy and
  angular-momentum conservation, Coulomb friction) and model tests
- `docs/adr/`: decisions (0001 frames/joint order/units, 0002 MuJoCo + generated model, 0003 CAD-derived
  geometry and mass)
- `docs/AUDIT-geometry.md`: latest geometry audit (overlaps, attachment, mass, collision coverage, sweeps)

The Unitree Go2 model is © Unitree Robotics, BSD-3-Clause, fetched at run time from MuJoCo Menagerie and not
redistributed here.
