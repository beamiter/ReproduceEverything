"""Render two recorded Julia episodes, without inferring or interpolating actions."""
from pathlib import Path
from functools import lru_cache
import json
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RUNS = Path("runs")
DARK = "#163245"
GREEN = "#116c60"
AMBER = "#ab4e14"
TEXT = "#476374"
FONTS = Path("/usr/share/fonts/opentype/noto")
SCENES = [1001, 1004]
STAGE = ["未接触指定夹指", "右臂接触", "右臂抬起", "左臂接触桌上方块", "交接达标"]


@lru_cache
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(FONTS / f"NotoSansCJK-{weight}.ttc"), size, index=2)


def frame(m, d, renderer, seed, tracks, t):
    canvas = Image.new("RGB", (1360, 776), "#f2f5f6")
    pen = ImageDraw.Draw(canvas)

    def text(x, y, s, size=20, color=DARK, bold=False, anchor="lm"):
        pen.text((x,y),s,fill=color,font=font(size,bold),anchor=anchor)

    close = seed == 1001 and t >= 178
    text(28,42,"ACT    /    双臂方块交接",34,bold=True)
    text(1332,41,f"初态  #{seed}     ·     {t/50:.2f} 秒     ·     "+("夹爪近景" if close else "正面视角"),23,TEXT,True,"rm")
    for i,r in enumerate(tracks):
        x = 26+664*i
        last = r["summary"]["steps"]
        step = min(t, last)
        d.qpos[:] = r["poses"][step]
        mj.mj_forward(m,d)
        renderer.update_scene(d,camera="front_close" if close else "angle")
        pen.rounded_rectangle((x-2,86,x+642,708),radius=12,fill="white",outline="#d9e3e7")
        text(x+14,116,["LeRobot","原版 ACT"][i],24,bold=True)
        text(x+628,116,f"第 {step} 步   /   {last} 步",19,TEXT,False,"rm")
        canvas.paste(Image.fromarray(renderer.render()),(x,146))
        stage = r["rewards"][step-1] if step else 0
        label = STAGE[stage] if step < last or stage == 4 else "到时未达标"
        text(x+14,658,label,22,GREEN if stage==4 else AMBER if step==last else DARK,True)
        text(x+625,658,f"方块中心高度   {d.qpos[18]*100:.1f} cm",19,TEXT,False,"rm")
        pen.rectangle((x+14,684,x+626,691),fill="#e4ecef")
        pen.rectangle((x+14,684,x+14+612*step/300,691),fill=GREEN)
        for k in [1,2]:
            pen.line((x+14+204*k,684,x+14+204*k,691),fill="white",width=3)
    text(28,743,"Julia 闭环实测    ·    50 Hz 控制    ·    每 100 步重新规划    ·    达标后停留在最后一帧",19,TEXT)
    text(1332,743,"MuJoCo 3.3.7",19,TEXT,False,"rm")
    return canvas


def main():
    model = mj.MjModel.from_xml_path("assets/scene/bimanual_viperx_transfer_cube.xml")
    # Smaller shadow map only for the movie. These images never go to the policy.
    model.vis.quality.shadowsize = 1024
    data = mj.MjData(model)
    cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1360x776","-r","25",
           "-i","-","-an","-c:v","libx264","-threads","2","-preset","fast","-crf","18",
           "-pix_fmt","yuv420p","-movflags","+faststart",str(RUNS / "ACT.mp4")]
    with mj.Renderer(model,width=640,height=480) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        for seed in SCENES:
            tracks = [json.loads((RUNS / m / f"{seed}.json").read_text()) for m in ("lerobot","original")]
            end = max(r["summary"]["steps"] for r in tracks)
            for t in range(0,end+2,2):
                im = frame(model,data,renderer,seed,tracks,min(end,t))
                if seed == 1001 and t == 212:
                    im.save(RUNS / "preview.png")
                ff.stdin.write(im.tobytes())
                if t%50==0:
                    print(seed,t,flush=True)
            for _ in range(25):
                ff.stdin.write(im.tobytes())
    if ff.returncode:
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
