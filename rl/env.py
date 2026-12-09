"""Blind (proprioceptive) velocity-tracking locomotion env for Strider on MJX (plan M5, ADR 0004).

Observation (45, ADR 0001 joint order), all in the body frame:
    gyro * obs_scale.ang_vel (3) | projected gravity (3) | command * obs_scale.cmd (3)
    | q - q_stance (12) | qd * obs_scale.joint_vel (12) | last action (12)
With cfg ``perceptive: true`` (the teacher, ADR 0005) a height scan is appended: for each
rl_sim.height_scan point (yaw-aligned body frame) clip(base_z - terrain_z - nominal_height, +-clip),
privileged information a blind robot does not have. Heights above terrain (base-height reward,
termination) use rl.terrain, so they are correct on rough and stair terrain, not just on flat ground.
Action (12): joint position offsets; q_target = q_stance + action_scale * a, then the PD servo
(spec control.joint_pd) runs at the physics rate. The policy runs every `control_decimation` steps.

Reward terms follow the Brax/Barkour joystick recipe (Caluwaerts et al. 2023, "Barkour") with
weights in the config, each multiplied by the control dt.
"""
from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from brax import base, math
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf

from model.spec import JOINT_ORDER, LEG_ORDER, load_spec
from rl.model import load_rl_model
from rl.terrain import TerrainGrid, scan_points, scan_size

OBS_SIZE = 45   # blind (proprioceptive) observation


def obs_size(cfg: dict[str, Any], spec: dict[str, Any] | None = None) -> int:
    return OBS_SIZE + (scan_size(spec or load_spec()) if cfg.get("perceptive") else 0)


class StriderJoystick(PipelineEnv):
    def __init__(self, cfg: dict[str, Any], spec: dict[str, Any] | None = None, terrain: str = "flat",
                 terrain_seed: int = 0, **kwargs):
        spec = spec or load_spec()
        self.cfg, self.spec = cfg, spec
        mj = load_rl_model(spec, terrain=terrain, seed=terrain_seed)
        sys = mjcf.load_model(mj)
        n_frames = spec["sim"]["control_decimation"]
        super().__init__(sys, backend="mjx", n_frames=n_frames, **kwargs)

        st = spec["stance"]
        self._q_stance = jnp.array([st[j] for _ in LEG_ORDER for j in JOINT_ORDER])
        self._init_q = jnp.array(mj.key_qpos[0])
        rng_lo = jnp.array([spec["joints"]["range"][j][0] for _ in LEG_ORDER for j in JOINT_ORDER])
        rng_hi = jnp.array([spec["joints"]["range"][j][1] for _ in LEG_ORDER for j in JOINT_ORDER])
        self._q_lo, self._q_hi = rng_lo, rng_hi
        self._foot_geoms = jnp.array([mj.geom(f"{leg}_foot").id for leg in LEG_ORDER])
        self._foot_bodies = jnp.array([mj.body(f"{leg}_calf").id for leg in LEG_ORDER])
        self._foot_offset = jnp.array([0.0, 0.0, -spec["legs"]["calf"]["length"]])
        self._foot_radius = spec["legs"]["foot"]["radius"]
        self._base_body = mj.body("base").id
        self._floor_geoms = tuple(i for i in range(mj.ngeom) if mj.geom(i).name in ("floor", "terrain"))
        self._nominal_height = float(mj.key_qpos[0][2])
        self._terrain = TerrainGrid.from_model(mj)
        self._scan_pts = jnp.asarray(scan_points(spec), dtype=jnp.float32)
        self._scan_clip = float(spec["rl_sim"]["height_scan"]["clip"])
        self._perceptive = bool(cfg.get("perceptive", False))

    # ---------------------------------------------------------------- helpers
    def _sample_command(self, rng: jax.Array) -> jax.Array:
        c = self.cfg["command"]
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        vx = jax.random.uniform(k1, (), minval=c["vx"][0], maxval=c["vx"][1])
        vy = jax.random.uniform(k2, (), minval=c["vy"][0], maxval=c["vy"][1])
        wz = jax.random.uniform(k3, (), minval=c["wz"][0], maxval=c["wz"][1])
        cmd = jnp.array([vx, vy, wz])
        # a fraction of episodes command standing still, so the policy learns to stop
        return jnp.where(jax.random.uniform(k4) < c["p_zero"], jnp.zeros(3), cmd)

    def _feet_pos(self, ps: base.State) -> jax.Array:
        xpos = ps.x.pos[self._foot_bodies - 1]
        rot = ps.x.rot[self._foot_bodies - 1]
        return xpos + jax.vmap(math.rotate, in_axes=(None, 0))(self._foot_offset, rot)

    def _height_above(self, ps: base.State) -> jax.Array:
        p = ps.x.pos[0]
        return p[2] - self._terrain.height_jnp(p[0], p[1])

    def _height_scan(self, ps: base.State) -> jax.Array:
        p, q = ps.x.pos[0], ps.x.rot[0]
        yaw = jnp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        wx = p[0] + c * self._scan_pts[:, 0] - s * self._scan_pts[:, 1]
        wy = p[1] + s * self._scan_pts[:, 0] + c * self._scan_pts[:, 1]
        h = p[2] - self._terrain.height_jnp(wx, wy) - self._nominal_height
        return jnp.clip(h, -self._scan_clip, self._scan_clip)

    def _obs(self, ps: base.State, info: dict, rng: jax.Array) -> jax.Array:
        s = self.cfg["obs_scale"]
        inv_rot = math.quat_inv(ps.x.rot[0])
        ang = math.rotate(ps.xd.ang[0], inv_rot)
        grav = math.rotate(jnp.array([0.0, 0.0, -1.0]), inv_rot)
        obs = jnp.concatenate([
            ang * s["ang_vel"], grav, info["command"] * jnp.array(s["cmd"]),
            ps.q[7:] - self._q_stance, ps.qd[6:] * s["joint_vel"], info["last_act"],
        ])
        noise = self.cfg["noise"]
        scale = jnp.concatenate([
            jnp.full(3, noise["gyro"] * s["ang_vel"]), jnp.full(3, noise["gravity"]), jnp.zeros(3),
            jnp.full(12, noise["joint_pos"]), jnp.full(12, noise["joint_vel"] * s["joint_vel"]), jnp.zeros(12),
        ])
        obs = obs + scale * jax.random.uniform(rng, obs.shape, minval=-1.0, maxval=1.0)
        if self._perceptive:
            k = jax.random.fold_in(rng, 1)
            scan = self._height_scan(ps)
            scan = scan + noise.get("scan", 0.0) * jax.random.uniform(k, scan.shape, minval=-1.0, maxval=1.0)
            obs = jnp.concatenate([obs, scan])
        return jnp.clip(obs, -100.0, 100.0)

    # ---------------------------------------------------------------- env API
    def reset(self, rng: jax.Array) -> State:
        rng, k_cmd, k_q, k_obs = jax.random.split(rng, 4)
        q = self._init_q.at[7:].add(jax.random.uniform(k_q, (12,), minval=-0.05, maxval=0.05))
        ps = self.pipeline_init(q, jnp.zeros(self.sys.nv), ctrl=q[7:])
        info = {
            "rng": rng, "command": self._sample_command(k_cmd), "last_act": jnp.zeros(12),
            "last_vel": jnp.zeros(12), "feet_air_time": jnp.zeros(4), "last_contact": jnp.zeros(4, bool),
            "step": 0, "kick": jnp.zeros(2),
        }
        metrics = {f"r_{k}": jnp.zeros(()) for k in self.cfg["reward"]}
        obs = self._obs(ps, info, k_obs)
        return State(ps, obs, jnp.zeros(()), jnp.zeros(()), metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        info = dict(state.info)
        rng, k_cmd, k_kick, k_obs = jax.random.split(info["rng"], 4)
        cfg = self.cfg

        # push: random planar base-velocity kick every `kick.interval` policy steps
        kick_on = jnp.mod(info["step"], cfg["kick"]["interval"]) == 0
        theta = jax.random.uniform(k_kick, maxval=2 * jnp.pi)
        kick = jnp.array([jnp.cos(theta), jnp.sin(theta)]) * cfg["kick"]["speed"] * kick_on
        ps0 = state.pipeline_state
        qd = ps0.qd.at[:2].add(kick)
        ps0 = ps0.replace(qd=qd)

        q_target = jnp.clip(self._q_stance + cfg["action_scale"] * action, self._q_lo, self._q_hi)
        ps = self.pipeline_step(ps0, q_target)

        # contacts / air time (foot height above the local ground ~ foot radius; terrain-safe via contact dist)
        feet = self._feet_pos(ps)
        contact = self._foot_contact(ps)
        first = (info["feet_air_time"] > 0) & (contact | info["last_contact"])
        info["feet_air_time"] = info["feet_air_time"] + self.dt

        rew = self._rewards(ps, ps0, action, info, contact, first, feet)
        info["feet_air_time"] = info["feet_air_time"] * ~(contact | info["last_contact"])
        info["last_contact"] = contact
        info["last_act"] = action
        info["last_vel"] = ps.qd[6:]
        info["step"] = info["step"] + 1
        info["kick"] = kick
        resample = jnp.mod(info["step"], cfg["command"]["resample_steps"]) == 0
        info["command"] = jnp.where(resample, self._sample_command(k_cmd), info["command"])
        info["rng"] = rng

        up = math.rotate(jnp.array([0.0, 0.0, 1.0]), ps.x.rot[0])
        done = (up[2] < cfg["terminate"]["min_up_z"]) | (self._height_above(ps) < cfg["terminate"]["min_height"])
        done = done | jnp.any(~jnp.isfinite(ps.q))
        w = cfg["reward"]
        terms = {k: v * w[k] for k, v in rew.items()}
        terms["termination"] = w["termination"] * done * (info["step"] < cfg["episode_length"])
        reward = jnp.clip(sum(terms.values()) * self.dt, 0.0, 10000.0)
        metrics = dict(state.metrics)
        metrics.update({f"r_{k}": terms[k] for k in self.cfg["reward"]})
        obs = self._obs(ps, info, k_obs)
        return state.replace(pipeline_state=ps, obs=obs, reward=reward, done=done.astype(jnp.float32),
                             metrics=metrics, info=info)

    def _foot_contact(self, ps) -> jax.Array:
        """Foot touching any world geom: signed distance of the foot-floor/terrain contact < 1 mm."""
        con = ps.contact
        dist = con.dist
        geom = con.geom
        hits = []
        for fg in self._foot_geoms.tolist():
            is_foot = (geom[:, 0] == fg) | (geom[:, 1] == fg)
            hits.append(jnp.any(is_foot & (dist < 1e-3)))
        return jnp.array(hits)

    def _rewards(self, ps, ps0, action, info, contact, first, feet) -> dict[str, jax.Array]:
        cmd = info["command"]
        inv_rot = math.quat_inv(ps.x.rot[0])
        lin = math.rotate(ps.xd.vel[0], inv_rot)
        ang = math.rotate(ps.xd.ang[0], inv_rot)
        sig = self.cfg["tracking_sigma"]
        up = math.rotate(jnp.array([0.0, 0.0, 1.0]), ps.x.rot[0])
        moving = jnp.linalg.norm(cmd) > 0.05
        tau = ps.qfrc_actuator[6:]
        air = jnp.sum((info["feet_air_time"] - self.cfg["air_time_target"]) * first) * moving
        foot_vel_xy = (feet - self._feet_pos(ps0))[:, :2] / self.dt
        return {
            "tracking_lin_vel": jnp.exp(-jnp.sum(jnp.square(cmd[:2] - lin[:2])) / sig),
            "tracking_ang_vel": jnp.exp(-jnp.square(cmd[2] - ang[2]) / sig),
            "lin_vel_z": jnp.square(lin[2]),
            "ang_vel_xy": jnp.sum(jnp.square(ang[:2])),
            "orientation": jnp.sum(jnp.square(up[:2])),
            "base_height": jnp.square(jnp.minimum(self._height_above(ps) - self.cfg["min_base_height"], 0.0)),
            "torques": jnp.sum(jnp.square(tau)),
            "action_rate": jnp.sum(jnp.square(action - info["last_act"])),
            "joint_acc": jnp.sum(jnp.square((ps.qd[6:] - info["last_vel"]) / self.dt)),
            "feet_air_time": air,
            "stand_still": jnp.sum(jnp.abs(ps.q[7:] - self._q_stance)) * ~moving,
            "foot_slip": jnp.sum(jnp.square(foot_vel_xy) * contact[:, None]),
            "termination": jnp.zeros(()),
        }


def domain_randomize(sys: base.System, rng: jax.Array, cfg: dict[str, Any]):
    """Per-env friction, trunk added mass and joint-damping scale (DR ranges in cfg['randomize'])."""
    r = cfg["randomize"]

    @jax.vmap
    def rand(key):
        k1, k2, k3 = jax.random.split(key, 3)
        fr = jax.random.uniform(k1, minval=r["friction"][0], maxval=r["friction"][1])
        friction = sys.geom_friction.at[:, 0].set(fr)
        dm = jax.random.uniform(k2, minval=r["added_mass"][0], maxval=r["added_mass"][1])
        body_mass = sys.body_mass.at[1].add(dm)
        ds = jax.random.uniform(k3, minval=r["damping_scale"][0], maxval=r["damping_scale"][1])
        damping = sys.dof_damping.at[6:].multiply(ds)
        return friction, body_mass, damping

    friction, body_mass, damping = rand(rng)
    in_axes = jax.tree_util.tree_map(lambda x: None, sys)
    in_axes = in_axes.tree_replace({"geom_friction": 0, "body_mass": 0, "dof_damping": 0})
    sys = sys.tree_replace({"geom_friction": friction, "body_mass": body_mass, "dof_damping": damping})
    return sys, in_axes
