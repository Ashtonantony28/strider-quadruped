# 0005: Stairs use a perceptive PPO teacher distilled into a blind student by DAgger

Status: Accepted
Date: 2026-12-09

## Context
The plan's stairs milestone needs a policy that climbs and descends steps. A blind PPO policy has to
discover from contact alone that a step is there, which is hard to learn from scratch, while a policy
that sees the terrain learns it readily but needs a height map the real robot would not have without
a depth camera and elevation mapping. The usual answer in legged locomotion (Lee et al. 2020,
"Learning quadrupedal locomotion over challenging terrain"; Kumar et al. 2021, RMA) is to train a
teacher with privileged terrain information, then distil it into a student that only has
proprioception and a short history.

Options:
1. Blind PPO directly on stairs (existing blind_rough recipe). Kept as the baseline.
2. Asymmetric actor-critic (privileged critic, blind actor with history). Cheaper, but the actor still
   has to discover stepping from reward alone.
3. Perceptive teacher + DAgger student. Two stages, but each is a well-posed problem.

## Decision
Option 3, with option 1 evaluated on the same course as the baseline.

- Terrain: a seeded square stair pyramid as one height field (`rl_sim.stairs`): flat start pad, 0.30 m
  treads, rises ramping from 4 cm to 11 cm over the first 10 rings with +-20 % per-ring jitter, so
  walking outwards is a curriculum in distance and walking inwards descends.
- Teacher: `rl/config/teacher_stairs.yaml`, the blind observation plus a 10 x 7 height scan
  (`rl_sim.height_scan`, 0.1 m grid from 0.3 m behind to 0.6 m ahead, +-0.3 m sideways, in the
  yaw-aligned body frame), PPO from scratch on the stairs.
- Student: `rl/distill.py`, an MLP on the last 15 blind observations, trained by DAgger (Ross et al.
  2011): the student acts with probability 1 - beta (beta 1 -> 0 over 20 iterations), every visited
  state is labelled with the teacher's deterministic action, MSE loss.
- Heights above terrain (base-height reward, termination, CPU evaluator fall check) come from the
  height field (`rl/terrain.py`), not absolute z, so they are right on rough and stair terrain.
- Evaluation: `python -m rl.eval_cpu --course stairs` on 20 unseen terrain seeds (100-119): climb
  12 s at 0.5 m/s, turn, walk 10 s back down. Reported: falls, mean maximum height reached, mean
  descent. The stairs exist only in the training model, so this is a CPU-MuJoCo run of the
  training model, not the full model (as for the rough course).

## Consequences
- The student is deployable on the robot's sensors; the teacher is not, and is reported as an upper
  bound.
- Changing the base-height and termination terms to height above terrain changes rough-terrain
  training slightly compared with M5 (it was absolute z there). On flat ground they are identical.
- The height-field lookup is bilinear while MuJoCo triangulates; they agree on samples and treads and
  differ only within one 0.05 m sample of a riser (tested against `mj_ray`).
