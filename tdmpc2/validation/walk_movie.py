"""Render a matched pair of recorded Julia rollouts with the MuJoCo side camera.

    MUJOCO_GL=egl LP_NUM_THREADS=1 python validation/walk_movie.py --seed 1
    MUJOCO_GL=egl LP_NUM_THREADS=1 python validation/walk_movie.py --scratch --directory runs/scratch

Each public frame follows four 50 ms decisions. Playback at 10 fps is 2x.
The poster uses decision 400 (20 s) for every seed. Speed is the torso's
net horizontal velocity over the preceding 0.5 s or the available prefix.
"""
import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import walking as walk
else:
    import walking as walk

ROOT = Path(__file__).resolve().parents[1] / "runs" / "walking"
W, H, GAP = 576, 336, 16
SHAPE = (2*W+3*GAP, 672)
INK, MUTED, BG = "#eff8f6", "#b1c8c6", "#0e242a"
COLORS = ("#ffb482", "#7ce2cb")
CJK = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def font(size):
    if CJK.exists():
        return ImageFont.truetype(str(CJK), size, index=2)
    return ImageFont.truetype("DejaVuSans.ttf", size)


def text(zh, en):
    return zh if CJK.exists() else en


def observe(step):
    return np.concatenate([np.asarray(value).ravel() for value in step.observation.values()])


class Playback:
    def __init__(self, directory, seed, mode, stack):
        episode = json.loads((directory/mode/f"{seed}.json").read_text())
        expected = {"prior": "prior", "preview": "walk_mpc", "initial": "scratch", "trained": "scratch"}
        if (episode["seed"] != seed or episode["mode"] != expected[mode] or
                (expected[mode] == "scratch" and episode["model"] != mode)):
            raise ValueError(f"Unexpected seed or controller for {mode}")
        self.label = {"prior": text("原始策略", "Policy prior"),
                      "preview": text("短时仿真前瞻", "Simulator lookahead"),
                      "initial": text("随机初始化", "Random initialization"),
                      "trained": text("从零训练", "Trained from scratch")}[mode]
        self.metrics = walk.measure(episode)
        self.stable, self.falls = walk.posture(episode)
        self.heights = [o[14] for o in episode["observations"]]
        self.ep = episode
        # Native [-1, 1] bounds are checked by the shared helper. These are
        # the exact MuJoCo controls from Julia, so do not scale them again.
        self.env = stack.enter_context(closing(walk.replay_environment(seed)))
        if abs(2*self.env.control_timestep()-walk.DT) > 1e-12:
            raise ValueError("Unexpected walker timestep")
        self.score = 0.
        self.positions = []

    def advance(self, i):
        if i == 0:
            step = self.env.reset()
        else:
            action = np.asarray(self.ep["actions"][i-1], dtype=np.float64)
            reward = self.env.step(action).reward
            step = self.env.step(action)
            reward += step.reward
            if not np.array_equal(self.env.physics.data.ctrl, action):
                raise ValueError(f"MuJoCo control changed at decision {i}")
            if not abs(reward-self.ep["rewards"][i-1]) < 1e-10:
                raise ValueError(f"Reward mismatch at decision {i}")
            self.score += reward
        if step.last() != (i == walk.STEPS):
            raise ValueError(f"Unexpected episode boundary at decision {i}")
        self.obs = observe(step)
        if not np.allclose(self.obs, self.ep["observations"][i], rtol=0., atol=1e-9):
            raise ValueError(f"Observation mismatch at decision {i}")
        self.positions.append(float(self.env.physics.named.data.xpos["torso", "x"]))
        if i == walk.STEPS and abs(self.score-self.ep["score"]) > 1e-8:
            raise ValueError("Total reward mismatch")


def panel(frame, draw, fonts, side, trial, i):
    small, label, number = fonts
    x, y = GAP+(W+GAP)*side, 108
    color = COLORS[side]
    draw.text((x+5, 79), f"{'AB'[side]}    {trial.label}", font=label, fill=color, anchor="lm")
    draw.text((x+W-5, 79), f"{text('累计回报', 'Return')}   {trial.score:.1f} / 1000",
              font=label, fill=INK, anchor="rm")
    rgb = trial.env.physics.render(height=H, width=W, camera_id=0)
    frame.paste(Image.fromarray(rgb), (x, y))
    draw.rectangle((x, y+H, x+W-1, y+H+93), fill="#18343a")
    start = max(0, i-walk.PACE_STEPS)
    speed = (trial.positions[i]-trial.positions[start])/((i-start)*walk.DT) if i else None
    height = trial.obs[14]
    upright = trial.obs[0]
    fields = [(text("躯干高度", "Height"), f"{height:.2f} m"),
              (text("直立余弦", "Vertical"), f"{upright:.2f}"),
              (text("水平位置", "Position"), f"{trial.positions[-1]:.2f} m"),
              (text("近 0.5 秒速度", "Speed (0.5 s)"), f"{speed:.2f} m/s" if i else "—")]
    for k, (key, value) in enumerate(fields):
        left = x+12+k*W//4
        draw.text((left, 470), key, font=small, fill=MUTED, anchor="lm")
        draw.text((left, 505), value, font=number, fill=INK, anchor="lm")
    if i <= walk.WARMUP:
        status = text("起身期", "Rising")
    elif trial.stable[i]:
        status = text("姿态稳定", "Stable")
    elif height < walk.LOW or upright < walk.TIPPED:
        status = text("低位或倾倒", "Low or tipped")
    else:
        status = text("姿态偏离", "Unsteady")
    falls = sum(t+walk.PERSIST-1 <= i for t in trial.falls)
    draw.text((x+5, 565), status, font=label,
              fill=INK if trial.stable[i] or i <= walk.WARMUP else "#ffa999", anchor="lm")
    draw.text((x+W-5, 565), f"{text('已确认倒地', 'Falls')}   {falls}",
              font=small, fill=MUTED, anchor="rm")

    # Torso height history, fixed 0..2 m scale for both traces.
    def point(j):
        return x+j*(W-1)/walk.STEPS, 634-min(2., max(0., trial.heights[j]))*24

    draw.rectangle((x, 586, x+W-1, 634), fill="#19383f")
    draw.line((x, 634-walk.HEIGHT*24, x+W-1, 634-walk.HEIGHT*24), fill="#658283")
    if i:
        draw.line([point(j) for j in range(i+1)], fill=color, width=2)
    px, py = point(i)
    draw.ellipse((px-3, py-3, px+3, py+3), fill=color)


def render(seed, directory, scratch=False):
    with ExitStack() as stack:
        modes = ("initial", "trained") if scratch else ("prior", "preview")
        trials = [Playback(directory, seed, mode, stack) for mode in modes]
        fonts = font(16), font(21), ImageFont.truetype("DejaVuSansMono.ttf", 18)
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=directory)))
        command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-s",
                   f"{SHAPE[0]}x{SHAPE[1]}", "-pix_fmt", "rgb24", "-r", "10", "-i", "-",
                   "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp/"compare.mp4")]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for i in range(walk.STEPS+1):
                for trial in trials:
                    trial.advance(i)
                if i % 4:
                    continue
                frame = Image.new("RGB", SHAPE, BG)
                draw = ImageDraw.Draw(frame)
                title = text("双足行走", "Walker walk")
                draw.text((20, 27), f"TDMPC2.jl    /    {title}    /    {text('种子', 'Seed')} {seed}",
                          font=fonts[1], fill=INK, anchor="lm")
                draw.text((SHAPE[0]-20, 27), f"{i*walk.DT:04.1f} s / 25.0 s    |    2×",
                          font=fonts[2], fill=INK, anchor="rm")
                draw.line((GAP, 51, SHAPE[0]-GAP, 51), fill="#365359")
                for side, trial in enumerate(trials):
                    panel(frame, draw, fonts, side, trial, i)
                footer = text("躯干高度随时间变化    ·    水平线为 1.0 米    ·    两侧各自跟随躯干",
                              "Torso height   /   Horizontal line at 1.0 m   /   Separate tracking cameras")
                draw.text((GAP+4, 652), footer, font=fonts[0], fill=MUTED, anchor="lm")
                draw.text((SHAPE[0]-GAP-4, 652), f"{i:03} / {walk.STEPS}", font=fonts[0],
                          fill=MUTED, anchor="rm")
                if i == 400:
                    frame.save(temp/"preview.png")
                proc.stdin.write(frame.tobytes())
                if i % 100 == 0:
                    print(i, [round(float(t.score), 3) for t in trials], flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Video encoding failed")
        for name in ("preview.png", "compare.mp4"):
            (temp/name).replace(directory/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--scratch", action="store_true", help="Compare initial and trained policies")
    args = parser.parse_args()
    render(args.seed, args.directory or (ROOT.parent/"scratch" if args.scratch else ROOT), args.scratch)
