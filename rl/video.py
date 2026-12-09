"""Render a trained policy walking the standard course on the FULL CAD-meshed model (sim-to-sim view).

    MUJOCO_GL=egl python -m rl.video --run runs/blind_flat --out docs/media/ [--name strider-walk]

Physics is rl.eval_cpu's full-model run (torque motors + clipped PD, self-collision on); frames are
rendered at 25 fps from the recorded 50 Hz states. Writes <name>.mp4, <name>.gif and <name>.png."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from model.build import load_model
from model.spec import load_spec
from rl.eval_cpu import run_course
from viz.demo_video import font


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("docs/media"))
    ap.add_argument("--name", default="strider-walk")
    ap.add_argument("--course", default="standard")
    a = ap.parse_args(argv)
    from rl.policy import load_policy

    cfg = json.loads((a.run / "config.json").read_text())["cfg"]
    spec = load_spec()
    policy, _ = load_policy(a.run)
    model = load_model(visuals=True)
    rec: list = []
    res = run_course(policy, model, cfg, spec, a.course, pd_in_model=False, record=rec)
    data = mujoco.MjData(model)
    W, H = 1280, 720
    r = mujoco.Renderer(model, H, W)
    cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = opt.geomgroup[2] = 1
    big, small = font(30), font(18)
    tmp = Path(tempfile.mkdtemp())
    a.out.mkdir(parents=True, exist_ok=True)
    dt_ctrl = model.opt.timestep * spec["sim"]["control_decimation"]
    look = None
    n = 0
    for i, (q, name, cmd, vel) in enumerate(rec):
        if i % 2:
            continue
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        target = np.array([q[0], q[1], 0.25])
        look = target if look is None else 0.9 * look + 0.1 * target
        cam.lookat[:] = look
        cam.distance, cam.elevation, cam.azimuth = 2.0, -15, 120 + 0.6 * i * dt_ctrl
        r.update_scene(data, cam, opt)
        img = Image.fromarray(r.render())
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle((0, 0, W, 96), fill=(13, 17, 23, 200))
        d.rectangle((0, H - 64, W, H), fill=(13, 17, 23, 200))
        d.text((28, 22), "Strider: learned walking policy (PPO, MJX on GPU)", font=big, fill=(240, 240, 240))
        d.text((28, 62), "SIMULATION (MuJoCo, full model: self-collision on, torque-limited PD). Blind: proprioception only.",
               font=small, fill=(215, 215, 215))
        d.text((28, H - 50), f"{name}", font=big, fill=(255, 196, 120))
        d.text((W - 620, H - 44), f"cmd vx {cmd[0]:+.1f} vy {cmd[1]:+.1f} wz {cmd[2]:+.1f}   "
               f"actual {vel[0]:+.2f} {vel[1]:+.2f} {vel[2]:+.2f}", font=small, fill=(215, 215, 215))
        img.save(tmp / f"f{n:05d}.png")
        n += 1
    shutil.copy(tmp / f"f{n // 3:05d}.png", a.out / f"{a.name}.png")
    ff = ["ffmpeg", "-loglevel", "error", "-y", "-framerate", "25", "-i", str(tmp / "f%05d.png")]
    subprocess.run(ff + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(a.out / f"{a.name}.mp4")], check=True)
    subprocess.run(ff + ["-vf", "fps=8,scale=480:-1:flags=lanczos,split[x][y];[x]palettegen=max_colors=64:stats_mode=diff[p];"
                         "[y][p]paletteuse=dither=none:diff_mode=rectangle", str(a.out / f"{a.name}.gif")], check=True)
    shutil.rmtree(tmp)
    print(f"{n} frames; completed={res['completed']} fell={res['fell']}")


if __name__ == "__main__":
    main()
