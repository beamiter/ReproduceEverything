"""Render paired Julia state traces. No inference or interpolation during rendering."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mujoco as mj

SCENE = """
<visual>
  <global offwidth="610" offheight="490" fovy="39"/>
  <rgba fog=".19 .26 .35 1"/>
  <map shadowscale="1" shadowclip="4.0"/>
  <headlight diffuse=".62 .62 .62" ambient=".44 .44 .44" specular=".2 .2 .2"/>
  <quality shadowsize="2048" offsamples="2"/>
</visual>
<asset>
  <texture type="skybox" builtin="gradient" rgb1=".10 .18 .26" rgb2=".32 .43 .56" width="256" height="1536"/>
  <texture name="grid" type="2d" builtin="checker" mark="edge" width="512" height="512"
           rgb1=".31 .40 .49" rgb2=".29 .38 .47" markrgb=".48 .57 .64"/>
  <material name="ground" texture="grid" texuniform="true" texrepeat="1 1" reflectance="0"/>
</asset>
<worldbody>
  <light pos="1 -1 4" dir="-.2 .3 -1" directional="true" diffuse=".46 .46 .45" specular=".25 .25 .25"/>
  <geom name="floor" material="ground" size="0 0 .01" type="plane"/>
"""


@lru_cache(None)
def font(size, bold=False):
    weight = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc', size, index=2)


def robot_model(root, name, scene=SCENE):
    folder = root / 'src/holosoma/holosoma/data/robots' / name
    xml = (folder / (name+'_29dof.xml')).read_text()
    xml = re.sub(r'meshdir="[^"]*"',f'meshdir="{folder.resolve()}/meshes/"', xml)
    return mj.MjModel.from_xml_string(xml.replace('<worldbody>', scene))


def sequence(path, start, n):
    with path.open() as f:
        rows = [json.loads(line) for i,line in enumerate(f) if start <= i < start + n and i%2 == 0]
    if len(rows) != n//2:
        raise ValueError('incomplete trace')
    points = np.stack([r['x'][:2] for r in rows])
    # Only the camera path is smoothed, the robot pose is the exact recorded frame.
    centers = np.stack([np.convolve(np.pad(v,12,mode='edge'), np.ones(25)/25, 'valid') for v in points.T],axis=1)
    return list(zip(rows,centers))


def frames(root, traces, preview):
    panels = [('g1','Unitree G1   /   速度跟踪',0,0,700),
              ('t1','Booster T1   /   速度跟踪',0,0,700),
              ('dance','Unitree G1   /   全身动作跟踪',3400,3500,500)]
    cam = mj.MjvCamera()
    cam.elevation = -16
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    for idx,(key, title, t1,t2,n) in enumerate(panels):
        robot = 't1' if key == 't1' else 'g1'
        dance = key == 'dance'
        model = robot_model(root,robot)
        data = mj.MjData(model)
        cam.distance = 2.67 if dance else (2.44 if robot == 'g1' else 2.35)
        cam.azimuth = 132 if not dance else 114
        inputs = [sequence(traces/f'{key}_{algo}.jsonl',start,n)
                  for start,algo in ((t1,'ppo'),(t2,'fastsac'))]
        with mj.Renderer(model,490,610) as renderer:
            for j in ([110] if preview else range(n//2)):
                img = Image.new('RGB',(1280,720),'#0C1825')
                draw = ImageDraw.Draw(img)
                draw.text((26,14),'HOLOSOMA.JL',font=font(30,True),fill='#78E3C3')
                draw.text((292,15),title,font=font(27,True),fill='white')
                draw.text((1254,24),f'MuJoCo    /    50 Hz     •     0{idx+1} / 03',anchor='rt',font=font(18),fill='#ABC0D4')
                for k,(algo,color) in enumerate([('PPO','#7ED6FF'),('FastSAC','#F3CC83')]):
                    row,center = inputs[k][j]
                    data.qpos[:] = row['x'][:36]
                    mj.mj_forward(model,data)
                    cam.lookat[:] = [*center,.705 if robot=='g1' else .645]
                    renderer.update_scene(data,camera=cam,scene_option=opt)
                    x=24+k*622
                    img.paste(Image.fromarray(renderer.render()),(x,112))
                    draw.rectangle([x,69,x+609,111],fill='#1A2C40')
                    draw.rectangle([x,69,x+4,111],fill=color)
                    draw.text((x+16,73),algo,font=font(22,True),fill=color)
                    draw.text((x+594,90),f"{row['t']/50:6.2f} s",anchor='rm',font=font(19),fill='#C9DDEF')
                if dance:
                    label='舞蹈片段     /     两套参考动作的起点相差 2 秒'
                    detail='PPO    131.48 s       ·       FastSAC    135.48 s'
                else:
                    vx,vy,w = row['cmd']
                    label='速度指令      ' + ('转弯' if w else '侧移' if vy else '后退' if vx<0 else '前进' if vx>0 else '站立')
                    detail=f'前向   {vx:+.2f} m/s         侧向   {vy:+.2f} m/s         转速   {w:+.2f} rad/s'
                draw.text((26,623),label,font=font(22,True),fill='white')
                draw.text((1254,641),detail,anchor='rm',font=font(20),fill='#C5D7E8')
                draw.rectangle([25,680,1255,685],fill='#294256')
                draw.rectangle([25,680,25+int(1230*(j+1)/(n//2)),685],fill='#78E3C3')
                yield img


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--preview', action='store_true')
    args=parser.parse_args()
    images=frames(Path(os.getenv('HOLOSOMA_ROOT','assets')),args.traces,args.preview)
    if args.preview:
        for i,img in enumerate(images):
            img.save(args.output/f'frame-{i}.png')
    else:
        cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-r','25','-s','1280x720','-pix_fmt',
             'rgb24','-i','-','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt',
             'yuv420p','-movflags','+faststart',str(args.output)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for img in images:
                proc.stdin.write(img.tobytes())
        if proc.returncode:
            raise SystemExit(proc.returncode)
