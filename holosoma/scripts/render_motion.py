"""Compare the kinematic target with four uninterrupted, recorded MuJoCo runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from check_motion import reference
from render import font, robot_model

MINT, PALE, RED = '#76E5C8', '#B7CADF', '#FFB39C'


def inputs(path, directory, model):
    order = [model.joint(i).name for i in range(1,30)]
    with np.load(path, allow_pickle=False) as z:
        names = z['joint_names'].tolist()
        target = z['joint_pos'][:, [*range(7), *(7+names.index(n) for n in order)]]
    digest = hashlib.sha256(reference(path,order).tobytes()).hexdigest()
    runs = []
    for i, (algo, color) in enumerate([('PPO','#7ED6FF'),('FastSAC','#F5CE82')]):
        folder = directory/('dance_'+algo.lower())
        report = json.loads((folder/'training.json').read_text())
        if report['frames'] != len(target) or digest != report['motion_sha256']:
            raise ValueError('wrong reference motion')
        for j, stage in enumerate(['before','after']):
            rec = json.loads((folder/(stage+'.json')).read_text())
            states = np.array(rec['poses'])
            if rec['joints'] != order or states.shape != (report[stage]['steps']+1,36):
                raise ValueError('inconsistent recording')
            runs.append((i,j,algo,color,states,report[stage]['fell']))
    return target, runs


def frames(root, path, directory, preview):
    model = robot_model(root,'g1')
    model.vis.global_.offheight = 670
    data = mj.MjData(model)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = opt.sitegroup[:] = 0
    cam = mj.MjvCamera()
    cam.elevation, cam.azimuth = -14, 122
    target, runs = inputs(path,directory,model)
    end = max(len(r[4])-1 for r in runs)
    # The first step consumes reference 0 and advances simulation time by 20 ms.
    # Align the next reference frame with the current simulation timestamp.
    def pose(renderer, q, distance):
        data.qpos[:] = q
        mj.mj_forward(model,data)
        cam.lookat[:] = [*q[:2],.73 if renderer is large else .66]
        cam.distance = distance
        renderer.update_scene(data,camera=cam,scene_option=opt)
        return Image.fromarray(renderer.render())

    held = {}
    with mj.Renderer(model,658,492) as large, mj.Renderer(model,320,504) as small:
        for t in ([0,end//2,end] if preview else range(end+1)):
            out = Image.new('RGB',(1600,900),'#0B1725')
            draw = ImageDraw.Draw(out)
            def label(x,y,text,size=22,color='white',bold=False,anchor='lm'):
                draw.text((x,y),text,anchor=anchor,font=font(size,bold),fill=color)
            label(32,46,'HOLOSOMA.JL',30,MINT,True)
            label(297,45,'G1   /   攀爬动作迁移到平地',30,bold=True)
            label(1568,46,f'0.5×    |    MuJoCo    50 Hz       {t/50:05.2f} s',23,PALE,anchor='rm')
            for x, title in [(32,'运动学参考'),(542,'微调前'),(1064,'微调后')]:
                label(x,108,title,23,bold=True)
            label(505,108,f'共 {len(target):,} 帧',19,PALE,anchor='rm')
            out.paste(pose(large,target[min(t,len(target)-1)],2.82),(32,138))
            for row,col,algo,color,states,fell in runs:
                x,y = 542+col*522,138+row*338
                k = min(t,len(states)-1)
                done = k==len(states)-1
                key = row,col
                if key not in held:
                    panel = pose(small,states[k],2.78)
                    if done:
                        held[key] = panel
                else:
                    panel = held[key]
                out.paste(panel,(x,y))
                draw.rectangle((x,y,x+144,y+39),fill='#13263A')
                label(x+15,y+19,algo,20,color,True)
                if done:
                    draw.rectangle((x+310,y,x+503,y+39),fill='#2C2631')
                    label(x+407,y+19,('跌倒' if fell else '结束')+f'    {k/50:.2f} s',
                          21,RED if fell else MINT,True,'mm')
                else:
                    label(x+487,y+19,f'{states[k,2]:.2f} m',19,'white',True,'rm')
            label(32,839,'参考动作未施加接触约束。四次仿真均从站姿开始，跌倒后画面定格。',21,PALE)
            label(1568,839,'右上角显示基座高度',20,PALE,anchor='rm')
            draw.rectangle((32,872,1567,877),fill='#294256')
            draw.rectangle((32,872,32+int(1535*t/end),877),fill=MINT)
            yield out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion',type=Path)
    parser.add_argument('benchmark',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--preview',action='store_true')
    args = parser.parse_args()
    images = frames(Path(os.getenv('HOLOSOMA_ROOT','assets')),args.motion,args.benchmark,args.preview)
    if args.preview:
        for i,img in enumerate(images):
            img.save(args.output/f'transfer-{i}.png')
    else:
        cmd = ['ffmpeg','-v','error','-n','-f','rawvideo','-r','25','-s','1600x900','-pix_fmt',
               'rgb24','-i','-','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt',
               'yuv420p','-movflags','+faststart',str(args.output)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for img in images:
                proc.stdin.write(img.tobytes())
            for _ in range(35):
                proc.stdin.write(img.tobytes())
        if proc.returncode:
            raise SystemExit(proc.returncode)
