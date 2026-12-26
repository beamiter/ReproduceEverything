"""Optional headless rendering of saved Julia states. No simulation steps here."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANELS = [
    ("go1", "Unitree Go1", "Rough terrain"),
    ("g1", "Unitree G1", "Flat ground"),
    ("t1", "Booster T1", "Rough terrain"),
    ("bh", "Berkeley Humanoid", "Flat ground"),
    ("apollo", "Apptronik Apollo", "Flat ground"),
    ("leap_reorient", "LEAP Hand", "Cube rotation"),
]
W, H, FPS = 464, 292, 20
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size, style=""):
    return ImageFont.truetype(str(FONT_DIR / f"DejaVuSans{style}.ttf"), size)


def display_assets(source, target):
    # Optional software-rendering shortcut. Only the disposable playback tree
    # receives lighter STL meshes. The recorded qpos and physics assets are intact.
    import trimesh

    def copy(src, dst):
        if ("unitree_go1" not in Path(src).parts and str(src).lower().endswith(".stl")
                and os.path.getsize(src) > 100_000):
            mesh = trimesh.load_mesh(src)
            reduced = mesh.simplify_quadric_decimation(face_count=1600)
            reduced.export(dst, file_type="stl")
        else:
            shutil.copyfile(src, dst)

    for folder in ("pg", "mujoco_menagerie"):
        shutil.copytree(source / folder, target / folder, copy_function=copy)
    return target


def render(root, trace, times, output):
    model = mj.MjModel.from_xml_path(str((root / trace["scene"]).resolve()))
    data = mj.MjData(model)
    # Use the native visuals, smaller shadow maps and no reflections for CPU rendering.
    model.vis.quality.shadowsize = 1024
    model.vis.quality.offsamples = 2
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    rough = trace["robot"] in ("go1", "t1")
    model.vis.headlight.ambient[:] = 0.65 if rough else 0.29
    model.vis.headlight.diffuse[:] = 0.68 if rough else 0.38
    model.vis.headlight.specular[:] = 0.3
    gamma = np.uint8(255 * (np.arange(256) / 255.0) ** 0.70)
    cam = mj.MjvCamera()
    hand = bool(trace["goal"])
    if hand:
        data.mocap_quat[0] = trace["goal"]
        cam.azimuth, cam.elevation, cam.distance = 128, -47, 0.47
        cam.lookat[:] = (0.17, 0.057, 0.01)
    else:
        height = trace["qpos"][0][2]
        cam.azimuth, cam.elevation = 125, -24
        cam.distance = height * (3.25 if trace["robot"] == "go1" else 2.94)
    frames = np.memmap(output, np.uint8, mode="w+", shape=(len(times), H, W, 3))
    option = mj.MjvOption()
    option.geomgroup[3:] = 0
    option.sitegroup[:] = 0
    with mj.Renderer(model, H, W) as renderer:
        for i, t in enumerate(times):
            j = np.argmin(np.abs(np.asarray(trace["times"]) - t))
            data.qpos[:] = trace["qpos"][j]
            if not hand:
                cam.lookat[:] = (*data.qpos[:2], height * 0.87)
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=cam, scene_option=option)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
            frame = renderer.render()
            frames[i] = gamma[frame] if rough else frame
    return frames


def compose(images, t, i, traces):
    sheet = Image.new("RGB", (1440, 872), "#0a1421")
    draw = ImageDraw.Draw(sheet)
    white, muted, accent = "#f4f6fc", "#a9bacc", "#68e3c6"
    draw.text((18, 12), "MuJoCo Playground", font=font(34, "-Bold"), fill=white)
    draw.text((20, 59), "Julia inference   /   RSS 2025 policies   /   MuJoCo 3.3.7",
              font=font(17), fill=muted)
    draw.text((1420, 26), f"{t:04.2f} s     /     6.00 s", anchor="ra", font=font(24, "Mono"), fill=white)
    draw.rectangle((20, 91, 1419, 94), fill="#283b51")
    draw.rectangle((20, 91, 20 + round(1399 * t / 6), 94), fill=accent)
    for k, (name, label, terrain) in enumerate(PANELS):
        x, y = 16 + 472 * (k % 3), 110 + 378 * (k // 3)
        sheet.paste(Image.fromarray(images[k][i]), (x, y))
        draw.rectangle((x, y + H, x + W - 1, y + H + 69), fill="#152539")
        draw.text((x + 12, y + H + 7), label, font=font(19, "-Bold"), fill=white)
        draw.text((x + W - 12, y + H + 9), terrain, anchor="ra", font=font(15), fill=muted)
        trace = traces[k]
        q = trace["qpos"][np.argmin(np.abs(np.asarray(trace["times"]) - t))]
        if name == "leap_reorient":
            angle = np.degrees(2 * np.arccos(min(1, abs(np.dot(q[-4:], trace["goal"])))))
            detail = f"Yaw goal +90°    /    Error {angle:5.1f}°"
        else:
            stage = "Walk 0.40 m/s" if 1 <= t < 5 else "Hold 0.00 m/s"
            detail = f"{stage}    /    x {q[0]:+.2f} m   y {q[1]:+.2f} m"
        draw.text((x + 12, y + H + 39), detail, font=font(16, "Mono"), fill=accent)
    return sheet


def main():
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, default=os.getenv("PLAYGROUND_ROOT", package / "assets"))
    parser.add_argument("--traces", type=Path, default=package / "traces")
    parser.add_argument("--output", type=Path, default=package / "results")
    parser.add_argument("--still", action="store_true")
    parser.add_argument("--light", action="store_true", help="simplify STL files in a temporary playback copy")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    times = [3.5] if args.still else np.arange(6 * FPS + 1) / FPS
    images, traces = [], []
    with tempfile.TemporaryDirectory() as tmp:
        root = display_assets(args.assets, Path(tmp) / "visual") if args.light else args.assets
        for name, _, _ in PANELS:
            print(name, flush=True)
            scenario = "z90" if name == "leap_reorient" else "straight"
            trace = json.loads((args.traces / f"{name}_{scenario}.json").read_text())
            traces.append(trace)
            images.append(render(root, trace, times, Path(tmp) / name))
        compose(images, 3.5, 0 if args.still else int(3.5 * FPS), traces).save(args.output / "preview.png")
        if args.still:
            return
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1440x872", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output / "PlaygroundSim.mp4")]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i, t in enumerate(times):
                proc.stdin.write(compose(images, t, i, traces).tobytes())
        if proc.returncode:
            raise RuntimeError("video encoding failed")


if __name__ == "__main__":
    main()
