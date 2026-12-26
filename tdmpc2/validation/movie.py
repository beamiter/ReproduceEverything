"""Optional headless MuJoCo render of four fixed Julia action logs."""
import json
from pathlib import Path
import subprocess

from dm_control import suite
from dm_control.suite.wrappers import action_scale
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1] / "runs"
SEED = 3
TASKS = ("walker-run", "cheetah-run", "reacher-hard", "acrobot-swingup")
W, H = 512, 296


def main():
    font = ImageFont.truetype("DejaVuSans.ttf", 19)
    label = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
    number = ImageFont.truetype("DejaVuSansMono.ttf", 17)
    data, envs = [], []
    for task in TASKS:
        domain, name = task.split("-", 1)
        ep = json.loads((ROOT/"prior_500"/f"single-{task}-{SEED}.json").read_text())
        data.append(ep)
        env = action_scale.Wrapper(suite.load(domain, name, task_kwargs={"random": SEED}),
                                   minimum=-1., maximum=1.)
        env.reset()
        envs.append(env)
    shape = (2*W+36, 2*H+178)
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
               "-s", f"{shape[0]}x{shape[1]}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
               "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(ROOT/"control.mp4")]
    scores = [0.]*4
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for j in range(501):
            frame = Image.new("RGB", shape, "#102529")
            draw = ImageDraw.Draw(frame)
            draw.text((18, 16), "TD-MPC2.jl", font=label, fill="#83e1cd")
            draw.text((159, 16), "5M   /   single-task policy   /   seed 3", font=font)
            draw.text((shape[0]-20, 19), f"STEP  {j:03} / 500", font=number, anchor="rt")
            for i, (ep, env) in enumerate(zip(data, envs)):
                if j:
                    act = np.asarray(ep["actions"][j-1])
                    scores[i] += env.step(act).reward + env.step(act).reward
                if j % 2:
                    continue
                x,y = 12+(W+12)*(i%2), 54+(H+49)*(i//2)
                rgb = env.physics.render(height=H, width=W, camera_id=0)
                frame.paste(Image.fromarray(rgb), (x, y))
                draw.text((x+6, y+H+8), ep["task"], font=label, fill="#f4f7ef")
                draw.text((x+W-6, y+H+12), f"{scores[i]:6.1f} / 1000", font=number,
                          fill="#83e1cd", anchor="rt")
            if not j % 2:
                draw.rectangle((12,shape[1]-17,shape[0]-12,shape[1]-12), fill="#335359")
                draw.rectangle((12,shape[1]-17,12+j*(shape[0]-24)/500,shape[1]-12), fill="#83e1cd")
                proc.stdin.write(frame.tobytes())
                if j % 100 == 0:
                    print(j, scores, flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
    for i, env in enumerate(envs):
        env.close()
        assert abs(data[i]["score"] - scores[i]) < 1e-8


if __name__ == "__main__":
    main()
