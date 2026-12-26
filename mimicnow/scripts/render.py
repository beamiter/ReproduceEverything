"""Render a paired MimicNow save_replay NPZ as a 25 fps MP4 or a single PNG.

MUJOCO_GL=egl python scripts/render.py replay.npz MimicNow.mp4 --start 66 --seconds 10
The camera follows the midpoint of the two pelvis traces. Both panels use the
same camera, clock and world frame. Only the camera trajectory is smoothed.
"""

import argparse
import os
import subprocess
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1600, 900
PANEL_W, PANEL_H = 799, 656
HZ = 50
INK, TEXT, DIM, MINT, AMBER = "#102234", "#FAFCFF", "#A6BBCD", "#6DE5C7", "#F4AF66"

SCENE = f"""
<scene>
  <visual>
    <global offwidth="{PANEL_W}" offheight="{PANEL_H}" fovy="39"/>
    <map fogstart="1.1" fogend="3.5" shadowclip="4" shadowscale="1"/>
    <rgba fog=".87 .91 .95 1"/>
    <headlight ambient=".48 .50 .54" diffuse=".45 .44 .42" specular=".15 .15 .15"/>
    <quality shadowsize="2048" offsamples="4"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1=".87 .91 .95" width="256" height="1536"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1=".61 .68 .74" rgb2=".60 .67 .73" mark="edge" markrgb=".72 .78 .83"/>
    <material name="ground" texture="grid" texuniform="true" texrepeat="1.5 1.5"/>
  </asset>
  <worldbody>
    <light pos="1 -1 4" dir="-.35 .55 -1" directional="true" diffuse=".43 .43 .43"
           specular=".32 .32 .32"/>
    <geom name="floor" group="2" material="ground" size="0 0 .01" type="plane"/>
  </worldbody>
</scene>
"""


def model(root):
    folder = root.resolve() / "data/g1_description"
    xml = ET.parse(folder / "g1_29dof.xml").getroot()
    xml.find("compiler").set("meshdir", str(folder))
    scene = ET.fromstring(SCENE)
    xml.append(scene.find("visual"))
    for key in ("asset", "worldbody"):
        xml.find(key).extend(scene.find(key))
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


@lru_cache(None)
def font(size, bold=False, mono=False):
    if mono:
        return ImageFont.truetype("DejaVuSansMono.ttf", size)
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"NotoSansCJK-{weight}.ttc", size, index=2)


def replay(path, start, seconds):
    with np.load(path, allow_pickle=False) as data:
        x, ref = data["states"], data["reference"]
        errors, margin = data["errors"], data["margins"]
    if x.shape != ref.shape or x.ndim != 2 or x.shape[1] != 76:
        raise ValueError("Expected equally sized T × 76 states and reference")
    if errors.shape != (len(x)-1,) or margin.shape != errors.shape:
        raise ValueError("Expected one error and one margin per transition")
    if not all(np.isfinite(v).all() for v in (x, ref, errors, margin)):
        raise ValueError("Non-finite replay")
    # Match Julia's post-step scoring. R33 is a cosine, not an angle.
    height = np.abs(x[1:, 2] - ref[1:, 2])
    tilt = np.abs(x[1:, 11] - ref[1:, 11])
    if not np.allclose(margin, np.maximum(height/.25, tilt/.8), atol=2e-6):
        raise ValueError("Saved and reconstructed failure margins differ")
    start, count = round(start*HZ), round(seconds*HZ)
    if start < 0 or count < 1 or start + count > len(errors):
        raise ValueError(f"Choose a segment within the {len(errors)/HZ:.2f} s replay")
    center = (x[:, :2] + ref[:, :2]) / 2
    win = np.hanning(25)
    center = np.stack([np.convolve(np.pad(v, 12, mode="edge"), win/win.sum(), "valid")
                       for v in center.T], axis=1)
    return x, ref, errors, height, tilt, center, range(start, start+count, 2)


def panel(renderer, m, data, cam, opt, state):
    data.qpos[:3] = state[:3]
    mj.mju_mat2Quat(data.qpos[3:7], np.ascontiguousarray(state[3:12], dtype=np.float64))
    data.qpos[7:] = state[18:47]
    mj.mj_forward(m, data)
    renderer.update_scene(data, camera=cam, scene_option=opt)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_HAZE] = False
    return Image.fromarray(renderer.render())


def gauge(draw, x, title, value, limit, label):
    fraction = value / limit
    color = MINT if fraction <= .6 else (AMBER if fraction <= 1 else "#FF826C")
    draw.text((x, 794), title, font=font(23), anchor="lm", fill=DIM)
    draw.text((x+428, 794), label, font=font(24, mono=True), anchor="rm", fill=TEXT)
    draw.rectangle((x, 837, x+428, 847), fill="#344B5E")
    draw.rectangle((x, 837, x+round(428*min(fraction, 1)), 847), fill=color)
    for k in range(1, 10):
        p = x + round(428*k/10)
        draw.line((p, 837, p, 847), fill=INK, width=2)
    draw.line((x+428, 832, x+428, 852), fill=AMBER, width=3)


def metrics(draw, errors, height, tilt, i):
    draw.text((42, 794), "14 个部位的位置 RMSE", font=font(23), anchor="lm", fill=DIM)
    draw.text((480, 794), f"{errors[i]*100:.2f} cm", font=font(24, mono=True), anchor="rm", fill=TEXT)
    history = errors[max(0, i-124):i+1]
    points = [(480-round(k*438/124), 859-round(38*v/max(.08, np.max(errors))))
              for k, v in enumerate(history[::-1])]
    draw.line((42, 859, 480, 859), fill="#445B70", width=2)
    if len(points) >= 2:
        draw.line(points, fill=MINT, width=3)
    px, py = points[0]
    draw.ellipse((px-5, py-5, px+5, py+5), fill=MINT)
    gauge(draw, 582, "骨盆高度差", height[i], .25, f"{height[i]*100:.2f} / 25 cm")
    gauge(draw, 1130, "倾斜差  |ΔR33|", tilt[i], .8, f"{tilt[i]:.3f} / 0.800")


def frames(args):
    x, ref, errors, height, tilt, center, steps = replay(args.replay, args.start, args.seconds)
    m = model(args.root)
    data, opt, cam = mj.MjData(m), mj.MjvOption(), mj.MjvCamera()
    opt.geomgroup[:] = (0, 1, 1, 0, 0, 0)
    cam.elevation, cam.azimuth, cam.distance = -12, args.azimuth, 2.92
    with mj.Renderer(m, PANEL_H, PANEL_W) as renderer:
        for index, i in enumerate(steps):
            img = Image.new("RGB", (WIDTH, HEIGHT), INK)
            d = ImageDraw.Draw(img)
            d.text((40, 44), "MimicNow", fill=MINT, font=font(42, True), anchor="lm")
            d.text((310, 46), "Unitree G1    /    全身动作跟踪", fill=TEXT, font=font(28), anchor="lm")
            d.text((1370, 47), "MuJoCo CPU     ·     50 Hz", fill=DIM, font=font(24), anchor="rm")
            d.text((1558, 47), f"{(i+1)/HZ:.2f} s", fill=TEXT, font=font(24, mono=True), anchor="rm")
            cam.lookat[:] = (*center[i+1], 0.72)
            for k, (trace, name, desc, color) in enumerate((
                (ref, "参考动作", args.source, "#C5682A"),
                (x, "闭环跟踪", f"MimicNow   /   Seed {args.seed}", "#047F71"),
            )):
                left = k*(PANEL_W+2)
                img.paste(panel(renderer, m, data, cam, opt, trace[i+1]), (left, 90))
                d.rectangle((left+42, 109, left+47, 140), fill=color)
                d.text((left+62, 122), name, fill=INK, font=font(27, True), anchor="lm")
                d.text((left+200, 124), desc, fill=color, font=font(22, True), anchor="lm")
            metrics(d, errors, height, tilt, i)
            d.rectangle((0, HEIGHT-6, round(WIDTH*(index+1)/len(steps)), HEIGHT), fill=MINT)
            yield img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=os.getenv("MIMICNOW_ROOT", "assets"))
    parser.add_argument("--start", type=float, default=0, help="seconds into replay")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source", default="Holosoma   /   PPO")
    parser.add_argument("--azimuth", type=float, default=155)
    parser.add_argument("--cover", type=Path)
    parser.add_argument("--cover-time", type=float, default=2, help="seconds from video start")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".png":
        args.seconds = 1/HZ
        next(frames(args)).save(args.output)
        return
    if args.cover:
        args.cover.parent.mkdir(parents=True, exist_ok=True)
        if not 0 <= round(args.cover_time*25) < (round(args.seconds*HZ)+1)//2:
            parser.error("--cover-time must be within the exported video")
    cmd = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", "25", "-i", "-", "-an", "-c:v", "libx264",
           "-threads", "2", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(args.output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ffmpeg:
        for i, image in enumerate(frames(args)):
            if args.cover and i == round(args.cover_time*25):
                image.save(args.cover)
            ffmpeg.stdin.write(image.tobytes())
    if ffmpeg.returncode:
        raise SystemExit(ffmpeg.returncode)


if __name__ == "__main__":
    main()
