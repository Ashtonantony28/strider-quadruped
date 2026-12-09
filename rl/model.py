"""MJX training variant of the Strider model, generated from the same MJCF builder (ADR 0002, ADR 0004).

The training model differs from `model.build.load_model()` in exactly these ways, all read from
`spec/robot.yaml` (`control.joint_pd` and `rl_sim`):

  * Actuation: the 12 torque motors become PD position servos (MuJoCo `general` actuators with
    gain kp and bias -kp*q - kd*qd), force-limited to the same per-joint torque limits. This is the
    exact clipped PD law `tau = clip(kp*(q* - q) - kd*qd, -limit, limit)` evaluated every physics step.
  * Contacts: robot-robot (self) contacts are off, and only geoms of types MJX can collide with the
    floor/terrain (sphere, capsule, box) keep world contact. Cylinders (actuator housings, hubs) are
    made non-colliding. `rl.eval_cpu` re-runs trained policies on the full CPU model (self-collision on,
    all collision geoms) so the effect of this simplification is measured, not assumed.
  * Solver: fewer constraint-solver iterations (`rl_sim.iterations`, `rl_sim.ls_iterations`) for speed.
  * Integrator: `rl_sim.integrator` (MJX does not implement every integrator of the CPU model).

Physics timestep, gravity, friction, masses and joint properties are unchanged.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import mujoco

from model.build import WORLD_CONTACT, _fmt, robot_mjcf, to_xml
from model.spec import JOINT_ORDER, LEG_ORDER, load_spec

MJX_WORLD_TYPES = {"sphere", "capsule", "box"}
# Robot geoms: collide with the world (contype 1 / conaffinity 2 above) but not with each other.
RL_ROBOT_CONTACT = {"contype": "2", "conaffinity": "1"}


def rl_mjcf(spec: dict[str, Any] | None = None, terrain: str = "flat") -> ET.Element:
    spec = spec or load_spec()
    root = robot_mjcf(spec, visuals=False)
    rs, pd = spec["rl_sim"], spec["control"]["joint_pd"]

    opt = root.find("option")
    assert opt is not None
    opt.set("integrator", rs["integrator"])
    opt.set("iterations", str(rs["iterations"]))
    opt.set("ls_iterations", str(rs["ls_iterations"]))
    opt.set("cone", rs["cone"])
    opt.set("impratio", _fmt(rs["impratio"]))

    for geom in root.iter("geom"):
        if geom.get("contype") is None:
            continue
        if geom.get("type", "sphere") in MJX_WORLD_TYPES:
            geom.set("contype", RL_ROBOT_CONTACT["contype"])
            geom.set("conaffinity", RL_ROBOT_CONTACT["conaffinity"])
        else:
            geom.set("contype", "0")
            geom.set("conaffinity", "0")

    # Replace torque motors with clipped PD servos.
    act = root.find("actuator")
    assert act is not None
    for m in list(act):
        act.remove(m)
    default = root.find("default")
    assert default is not None
    for cls in default.findall("default"):
        for motor in cls.findall("motor"):
            cls.remove(motor)
    lim = spec["actuators"]["torque_limit"]
    for leg in LEG_ORDER:
        for j in JOINT_ORDER:
            kp, kd = pd["kp"][j], pd["kd"][j]
            ET.SubElement(act, "general", name=f"{leg}_{j}_pd", joint=f"{leg}_{j}",
                          gainprm=_fmt(kp), biasprm=_fmt(0, -kp, -kd), biastype="affine",
                          forcelimited="true", forcerange=_fmt(-lim[j], lim[j]),
                          ctrllimited="true", ctrlrange=_fmt(*spec["joints"]["range"][j]))

    world = root.find("worldbody")
    assert world is not None
    world.insert(0, ET.Element("geom", name="floor", type="plane", size="0 0 0.05",
                               friction=_fmt(*spec["ground"]["friction"]), **WORLD_CONTACT))
    if terrain == "rough":
        _add_rough_terrain(root, world, spec)
    elif terrain == "stairs":
        _add_stairs_terrain(root, world, spec)
    elif terrain != "flat":
        raise ValueError(f"unknown terrain {terrain!r}")
    return root


def _add_rough_terrain(root: ET.Element, world: ET.Element, spec: dict[str, Any]) -> None:
    """Height field of seeded random bumps (rl_sim.rough), placed over the flat floor."""
    rough = spec["rl_sim"]["rough"]
    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(3, asset)
    n = rough["samples"]
    half = rough["size"] / 2
    ET.SubElement(asset, "hfield", name="rough", nrow=str(n), ncol=str(n),
                  size=_fmt(half, half, rough["max_height"], rough["base"]))
    world.insert(1, ET.Element("geom", name="terrain", type="hfield", hfield="rough",
                               pos="0 0 0",
                               friction=_fmt(*spec["ground"]["friction"]), **WORLD_CONTACT))


def stairs_size_z(spec: dict[str, Any]) -> float:
    """Upper bound on the stair pyramid's height (every ring at max rise and max jitter): the hfield's
    size_z, fixed at compile time so the geom's bounding radius covers every seed."""
    st = spec["rl_sim"]["stairs"]
    n_rings = int((st["size"] / 2 - st["start_pad"]) / st["tread"]) + 2
    return float(n_rings * st["rise"][1] * (1 + st["jitter"]))


def _add_stairs_terrain(root: ET.Element, world: ET.Element, spec: dict[str, Any]) -> None:
    """Square stair pyramid (rl_sim.stairs, rl.terrain.stairs_heights), placed over the flat floor."""
    st = spec["rl_sim"]["stairs"]
    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(3, asset)
    n = st["samples"]
    half = st["size"] / 2
    ET.SubElement(asset, "hfield", name="stairs", nrow=str(n), ncol=str(n),
                  size=_fmt(half, half, stairs_size_z(spec), st["base"]))
    world.insert(1, ET.Element("geom", name="terrain", type="hfield", hfield="stairs",
                               pos="0 0 0",
                               friction=_fmt(*spec["ground"]["friction"]), **WORLD_CONTACT))


def rough_heights(spec: dict[str, Any], seed: int) -> "list[float]":
    """Seeded height-field samples in [0, 1] (scaled by rl_sim.rough.max_height). Smooth random
    bumps: white noise box-filtered to the requested correlation length, with a flat start pad."""
    import numpy as np

    rough = spec["rl_sim"]["rough"]
    n = rough["samples"]
    rng = np.random.default_rng(seed)
    z = rng.random((n, n))
    k = max(1, int(round(rough["bump_length"] / (rough["size"] / (n - 1)))))
    ker = np.ones(k) / k
    z = np.apply_along_axis(lambda r: np.convolve(r, ker, mode="same"), 0, z)
    z = np.apply_along_axis(lambda r: np.convolve(r, ker, mode="same"), 1, z)
    z = (z - z.min()) / max(z.max() - z.min(), 1e-9)
    c = n // 2
    pad = max(1, int(round(rough["start_pad"] / (rough["size"] / (n - 1)))))
    z[c - pad:c + pad + 1, c - pad:c + pad + 1] = 0.0
    return z.ravel().tolist()


def load_rl_model(spec: dict[str, Any] | None = None, terrain: str = "flat", seed: int = 0) -> mujoco.MjModel:
    spec = spec or load_spec()
    m = mujoco.MjModel.from_xml_string(to_xml(rl_mjcf(spec, terrain)))
    if terrain == "rough":
        m.hfield_data[:] = rough_heights(spec, seed)
    elif terrain == "stairs":
        from rl.terrain import stairs_heights

        z01, size_z = stairs_heights(spec, seed)
        m.hfield_data[:] = (z01 * size_z / stairs_size_z(spec)).ravel()
    return m
