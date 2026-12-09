"""Evaluate a trained policy on CPU MuJoCo: the MJX training model and the full robot model (sim-to-sim).

    python -m rl.eval_cpu --run runs/blind_flat [--model full|train|both] [--course standard] [--out eval.json]

`full` is `model.build.load_model()`: torque motors driven by the same clipped PD law written in numpy,
self-collision ON, every collision geom (including cylinders), elliptic cones, impratio 10 and the default
100 solver iterations. `train` is the simplified MJX training model (rl/model.py) stepped by CPU MuJoCo.
The gap between the two is the cost of the training-model simplifications (ADR 0004).

Course `standard` (plan M4/M5 criteria): forward 0.5/1.0/1.5 m/s, backward 0.5, lateral 0.4, turn
0.8 rad/s, stand; each segment 4 s, error is RMS over the last 3 s. Pushes: 50 N for 0.1 s on the trunk,
lateral, every 2 s during the `push` segments (plan M4: recovers from 50 N x 0.1 s pushes).
No observation noise and no domain randomisation: this is the nominal robot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from model.build import load_model
from model.spec import JOINT_ORDER, LEG_ORDER, load_spec
from rl.model import load_rl_model
from rl.terrain import TerrainGrid, scan_points

COURSES: dict[str, list[dict[str, Any]]] = {
    "standard": [
        {"name": "stand", "cmd": [0.0, 0.0, 0.0], "t": 3.0},
        {"name": "fwd_0.5", "cmd": [0.5, 0.0, 0.0], "t": 4.0},
        {"name": "fwd_1.0", "cmd": [1.0, 0.0, 0.0], "t": 4.0},
        {"name": "fwd_1.5", "cmd": [1.5, 0.0, 0.0], "t": 4.0},
        {"name": "back_0.5", "cmd": [-0.5, 0.0, 0.0], "t": 4.0},
        {"name": "lat_0.4", "cmd": [0.0, 0.4, 0.0], "t": 4.0},
        {"name": "turn_0.8", "cmd": [0.0, 0.0, 0.8], "t": 4.0},
        {"name": "push_stand", "cmd": [0.0, 0.0, 0.0], "t": 6.0, "push": True},
        {"name": "push_fwd_1.0", "cmd": [1.0, 0.0, 0.0], "t": 6.0, "push": True},
    ],
    # rough: run on the seeded height field (training model only; the full model has no terrain)
    "rough": [
        {"name": "fwd_0.8", "cmd": [0.8, 0.0, 0.0], "t": 8.0},
        {"name": "turn_fwd", "cmd": [0.5, 0.0, 0.6], "t": 6.0},
        {"name": "lat_0.3", "cmd": [0.0, 0.3, 0.0], "t": 4.0},
    ],
    # stairs: climb out of the pyramid's centre, turn round, walk back down (training model + stairs)
    "stairs": [
        {"name": "up_0.5", "cmd": [0.5, 0.0, 0.0], "t": 12.0},
        {"name": "turn", "cmd": [0.0, 0.0, 0.8], "t": 4.0},
        {"name": "down_0.5", "cmd": [0.5, 0.0, 0.0], "t": 10.0},
    ],
}
STAIRS_SEEDS = range(100, 120)
ROUGH_SEEDS = range(100, 120)   # terrain seeds disjoint from training (train seed s, eval s + 1000)
SETTLE_S = 1.0
PUSH = {"force": 50.0, "duration": 0.1, "period": 2.0}


class CpuPolicyRunner:
    """Reproduces rl.env.StriderJoystick's observation/action interface on a CPU MjModel."""

    def __init__(self, model: mujoco.MjModel, cfg: dict[str, Any], spec: dict[str, Any], pd_in_model: bool):
        self.m, self.cfg, self.spec, self.pd_in_model = model, cfg, spec, pd_in_model
        self.d = mujoco.MjData(model)
        st = spec["stance"]
        self.q_stance = np.array([st[j] for _ in LEG_ORDER for j in JOINT_ORDER])
        self.q_lo = np.array([spec["joints"]["range"][j][0] for _ in LEG_ORDER for j in JOINT_ORDER])
        self.q_hi = np.array([spec["joints"]["range"][j][1] for _ in LEG_ORDER for j in JOINT_ORDER])
        pd = spec["control"]["joint_pd"]
        self.kp = np.array([pd["kp"][j] for _ in LEG_ORDER for j in JOINT_ORDER])
        self.kd = np.array([pd["kd"][j] for _ in LEG_ORDER for j in JOINT_ORDER])
        self.tau_lim = np.array([spec["actuators"]["torque_limit"][j] for _ in LEG_ORDER for j in JOINT_ORDER])
        self.decim = spec["sim"]["control_decimation"]
        self.last_act = np.zeros(12)
        self.base = model.body("base").id
        self.terrain = TerrainGrid.from_model(model)
        self.perceptive = bool(cfg.get("perceptive", False))
        self.scan_pts = scan_points(spec)
        self.scan_clip = float(spec["rl_sim"]["height_scan"]["clip"])
        self.nominal = float(model.key_qpos[0][2])
        mujoco.mj_resetDataKeyframe(model, self.d, model.key("home").id)
        self.q_target = self.q_stance.copy()
        mujoco.mj_forward(model, self.d)

    def obs(self, cmd: np.ndarray) -> np.ndarray:
        s = self.cfg["obs_scale"]
        R = self.d.xmat[self.base].reshape(3, 3)
        ang_body = self.d.qvel[3:6]                 # free-joint angular velocity is in the body frame
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        o = np.concatenate([ang_body * s["ang_vel"], grav, cmd * np.array(s["cmd"]),
                            self.d.qpos[7:] - self.q_stance, self.d.qvel[6:] * s["joint_vel"], self.last_act])
        if self.perceptive:
            o = np.concatenate([o, self.height_scan()])
        return o

    def height_scan(self) -> np.ndarray:
        """Same samples as rl.env.StriderJoystick._height_scan (yaw-aligned body frame)."""
        p = self.d.xpos[self.base]
        R = self.d.xmat[self.base].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        wx = p[0] + c * self.scan_pts[:, 0] - s * self.scan_pts[:, 1]
        wy = p[1] + s * self.scan_pts[:, 0] + c * self.scan_pts[:, 1]
        h = p[2] - self.terrain.height_np(wx, wy) - self.nominal
        return np.clip(h, -self.scan_clip, self.scan_clip)

    def terrain_z(self) -> float:
        return float(self.terrain.height_np(self.d.qpos[0], self.d.qpos[1]))

    def apply(self, action: np.ndarray) -> None:
        self.q_target = np.clip(self.q_stance + self.cfg["action_scale"] * action, self.q_lo, self.q_hi)
        self.last_act = action

    def physics_step(self) -> None:
        if self.pd_in_model:
            self.d.ctrl[:] = self.q_target
        else:
            tau = self.kp * (self.q_target - self.d.qpos[7:]) - self.kd * self.d.qvel[6:]
            self.d.ctrl[:] = np.clip(tau, -self.tau_lim, self.tau_lim)
        mujoco.mj_step(self.m, self.d)

    def body_vel(self) -> np.ndarray:
        R = self.d.xmat[self.base].reshape(3, 3)
        lin_body = R.T @ self.d.qvel[0:3]
        return np.array([lin_body[0], lin_body[1], self.d.qvel[5]])

    def fallen(self) -> bool:
        R = self.d.xmat[self.base].reshape(3, 3)
        return bool(R[2, 2] < 0.0 or self.d.qpos[2] - self.terrain_z() < self.cfg["terminate"]["min_height"])


def run_course(policy, model: mujoco.MjModel, cfg: dict, spec: dict, course: str, pd_in_model: bool,
               record: list | None = None) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    r = CpuPolicyRunner(model, cfg, spec, pd_in_model)
    if hasattr(policy, "reset"):
        policy.reset()
    max_z = 0.0
    dt_ctrl = model.opt.timestep * r.decim
    key = jax.random.PRNGKey(0)
    seg_out, fell_at = [], None
    t_total = 0.0
    for seg in COURSES[course]:
        cmd = np.array(seg["cmd"], dtype=float)
        n = int(round(seg["t"] / dt_ctrl))
        errs, push_count = [], 0
        for k in range(n):
            t = k * dt_ctrl
            act, _ = policy(jnp.asarray(r.obs(cmd), dtype=jnp.float32), key)
            r.apply(np.asarray(act, dtype=float))
            for _ in range(r.decim):
                r.d.xfrc_applied[r.base] = 0.0
                if seg.get("push") and (t % PUSH["period"]) >= PUSH["period"] - PUSH["duration"] - 1e-9:
                    sign = 1.0 if (int(t // PUSH["period"]) % 2 == 0) else -1.0
                    r.d.xfrc_applied[r.base, 1] = sign * PUSH["force"]
                r.physics_step()
            if seg.get("push") and abs((t % PUSH["period"]) - (PUSH["period"] - PUSH["duration"])) < dt_ctrl / 2:
                push_count += 1
            if record is not None:
                record.append((r.d.qpos.copy(), seg["name"], cmd.copy(), r.body_vel()))
            max_z = max(max_z, r.terrain_z())
            if t >= SETTLE_S:
                errs.append(r.body_vel() - cmd)
            if r.fallen():
                fell_at = {"segment": seg["name"], "t": round(t_total + t, 2)}
                break
        e = np.array(errs) if errs else np.full((1, 3), np.nan)
        seg_out.append({"name": seg["name"], "cmd": seg["cmd"],
                        "rms_err_vxy": float(np.sqrt(np.mean(np.sum(e[:, :2] ** 2, axis=1)))),
                        "rms_err_wz": float(np.sqrt(np.mean(e[:, 2] ** 2))),
                        "mean_v": [float(x) for x in np.nanmean(e, axis=0) + cmd], "pushes": push_count})
        t_total += seg["t"]
        if fell_at:
            break
    return {"segments": seg_out, "fell": fell_at, "completed": fell_at is None,
            "max_terrain_z": round(max_z, 4), "final_terrain_z": round(r.terrain_z(), 4)}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--model", choices=["full", "train", "both"], default="both")
    ap.add_argument("--course", default="standard", choices=sorted(COURSES))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    from rl.policy import load_policy

    cfg = json.loads((a.run / "config.json").read_text())["cfg"]
    spec = load_spec()
    policy, ck = load_policy(a.run)

    out: dict[str, Any] = {"checkpoint": str(ck), "course": a.course}
    if a.course == "stairs":
        runs = [run_course(policy, load_rl_model(spec, terrain="stairs", seed=s), cfg, spec, "stairs", True)
                for s in STAIRS_SEEDS]
        falls = sum(not r["completed"] for r in runs)
        climbed = [r["max_terrain_z"] for r in runs]
        out["stairs"] = {"seeds": list(STAIRS_SEEDS), "falls": falls, "episodes": len(runs),
                         "mean_max_height_m": float(np.mean(climbed)),
                         "mean_descent_m_completed": float(np.mean(
                             [r["max_terrain_z"] - r["final_terrain_z"] for r in runs if r["completed"]] or [0.0])),
                         "per_seed": [{"seed": s, "fell": r["fell"], "max_z": r["max_terrain_z"],
                                       "final_z": r["final_terrain_z"]} for s, r in zip(STAIRS_SEEDS, runs)]}
        print(f"== stairs: {falls}/{len(runs)} falls, mean max height {out['stairs']['mean_max_height_m']:.3f} m, "
              f"mean descent (completed) {out['stairs']['mean_descent_m_completed']:.3f} m")
        if a.out:
            a.out.write_text(json.dumps(out, indent=2))
        return out
    if a.course == "rough":
        runs = [run_course(policy, load_rl_model(spec, terrain="rough", seed=s), cfg, spec, "rough", True)
                for s in ROUGH_SEEDS]
        falls = sum(not r["completed"] for r in runs)
        errs = [seg["rms_err_vxy"] for r in runs if r["completed"] for seg in r["segments"]]
        out["rough"] = {"seeds": list(ROUGH_SEEDS), "falls": falls, "episodes": len(runs),
                        "mean_rms_err_vxy_completed": float(np.mean(errs)) if errs else None,
                        "per_seed": [{"seed": s, "fell": r["fell"]} for s, r in zip(ROUGH_SEEDS, runs)]}
        print(f"== rough terrain: {falls}/{len(runs)} falls, mean v_err (completed) "
              f"{out['rough']['mean_rms_err_vxy_completed']}")
        if a.out:
            a.out.write_text(json.dumps(out, indent=2))
        return out
    if a.model in ("train", "both"):
        out["train_model"] = run_course(policy, load_rl_model(spec), cfg, spec, a.course, pd_in_model=True)
    if a.model in ("full", "both"):
        out["full_model"] = run_course(policy, load_model(), cfg, spec, a.course, pd_in_model=False)
    for k in ("train_model", "full_model"):
        if k in out:
            print(f"== {k}: completed={out[k]['completed']} fell={out[k]['fell']}")
            for s in out[k]["segments"]:
                print(f"   {s['name']:>13s}  v_err {s['rms_err_vxy']:.3f} m/s  wz_err {s['rms_err_wz']:.3f} rad/s")
    if a.out:
        a.out.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
