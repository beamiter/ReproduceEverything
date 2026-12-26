"""Optional rendering of actual Julia rollouts. No policy or physics code here."""
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs"
BG, INK, MUTED, BLUE, GREEN = "#f1f5f5", "#192f45", "#516778", "#2755ce", "#0b7f62"
SIZE, GAP, LEFT = 464, 20, 32
WIDTH, HEIGHT = 1496, 854
TEE = [(-60, 0), (60, 0), (60, 30), (15, 30), (15, 120), (-15, 120), (-15, 30), (-60, 30)]


@lru_cache(None)
def font(size, bold=False):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2)


def tee(draw, x, y, a, color, edge):
    c, s = math.cos(a), math.sin(a)
    points = [(2*(x+c*u-s*v), 2*(y+s*u+c*v)) for u, v in TEE]
    draw.polygon(points, color)
    draw.line(points + [points[0]], edge, 3, joint="curve")


def board():
    img = Image.new("RGB", (1024, 1024), "#eaf1f6")
    d = ImageDraw.Draw(img)
    for x in range(32, 1024, 32):
        for y in range(32, 1024, 32):
            d.rectangle((x-1, y-1, x+1, y+1), fill="#ccdae4")
    d.rectangle((10, 10, 1012, 1012), outline="#bdcdd6", width=7)
    tee(d, 256, 256, math.pi/4, "#9bdfbf", GREEN)
    return img


def paint(template, run, i):
    img = template.copy()
    d = ImageDraw.Draw(img)
    px, py, x, y, angle = run["poses"][i]
    history = [(a*2, b*2) for a, b, *_ in run["poses"][:i+1]]
    d.line(history, "#edb99d", 3)
    d.line(history[-16:], "#e3804e", 4)
    tee(d, x, y, angle, "#2b4665", "#142c4a")
    if i < run["steps"]:
        start = i // 8 * 8
        goals = [(2*a, 2*b) for a, b in run["targets"][i:start+8]]
        d.line(goals, BLUE, 4)
        for a, b in goals:
            d.ellipse((a-7, b-7, a+7, b+7), BLUE, "white", 2)
    for radius, color in [(31, "#b94524"), (28, "#ea6843"), (11, "#fff9f0")]:
        a, b = 2*px, 2*py
        d.ellipse((a-radius, b-radius, a+radius, b+radius), color)
    return img.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def choose(rows):
    successes = sorted((r for r in rows if r["success"]), key=lambda r: r["steps"])
    misses = sorted((r for r in rows if not r["success"]), key=lambda r: r["best"])
    if not successes or len(misses) < 2:
        raise ValueError("rendering this comparison requires a success and at least two misses")
    return [("最早达标", successes[0]), ("最接近阈值的未达标回合", misses[-1]), ("最低分回合", misses[0])]


def main():
    summary = json.loads((RUNS / "evaluation.json").read_text())
    selected = [(label, json.loads((RUNS / f"{r['seed']}.json").read_text()))
                for label, r in choose(summary["episodes"])]
    background = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(background)
    d.text((LEFT, 13), "Push-T    /    扩散策略闭环回放", INK, font(36, True))
    d.text((LEFT+1, 74), "Julia   ·   100 步 DDPM   ·   10 Hz 控制   ·   每 8 步重新规划", MUTED, font(20))
    d.text((WIDTH-LEFT, 25), f"{summary['count']} 个初态    平均分 {summary['mean_score']:.4f}    达标 {summary['success']} 次",
           INK, font(23, True), anchor="rt")
    d.text((WIDTH-LEFT, 79), "橙色为推杆，蓝点为下一组动作目标，绿色为目标区域", MUTED, font(18), anchor="rt")
    for j, (label, r) in enumerate(selected):
        x = LEFT + j * (SIZE+GAP)
        d.rounded_rectangle((x, 125, x+SIZE, 759), radius=15, fill="white")
        d.text((x+13, 139), label, INK, font(20, True))
        d.text((x+SIZE-14, 148), f"#{r['seed']}", MUTED, font(18), anchor="rt")
        d.text((x+14, 712), f"最高覆盖率 {r['best']:.2%}      回合得分 {r['score']:.4f}", MUTED, font(18))
    d.text((LEFT, 788), "覆盖率超过 95% 即成功。每段最多 300 步，回合结束后画面停在最后一帧。", MUTED, font(19))
    table = board()
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-s", f"{WIDTH}x{HEIGHT}", "-pixel_format", "rgb24", "-framerate", "20", "-i", "-",
           "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-crf", "17", "-movflags", "+faststart", str(RUNS / "PushT.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for step in range(321):
            frame = background.copy()
            draw = ImageDraw.Draw(frame)
            for j, (_, r) in enumerate(selected):
                x = LEFT + j * (SIZE+GAP)
                i = min(step, r["steps"])
                frame.paste(paint(table, r, i), (x, 182))
                area = f"{r['overlaps'][i-1]:.2%}" if i else "—"
                draw.text((x+14, 658), f"覆盖率  {area}", INK, font(23, True))
                status = f"第 {i} 步" if i < r["steps"] else ("成功" if r["success"] else "未达标")
                draw.text((x+SIZE-14, 668), status, GREEN if status == "成功" else MUTED,
                          font(21, True), anchor="rt")
            draw.text((WIDTH-LEFT, 798), f"{min(30,step/10):.1f} s    /    30.0 s       2×", BLUE, font(20, True), anchor="rt")
            if step == 75:
                frame.save(RUNS / "preview.png")
            writer.stdin.write(frame.tobytes())
    if writer.returncode:
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
