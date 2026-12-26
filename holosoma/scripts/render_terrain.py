"""Render the 50 Hz corrected trajectory and uninterrupted three-box training trials."""
import argparse
import json
from math import cos, sin
import os
from pathlib import Path
import subprocess

import mujoco as mj
from PIL import Image, ImageDraw

from render import SCENE, font, robot_model

MINT, BLUE, RED, PALE = '#7CE5C7', '#91CEFE', '#FFAB92', '#C3D4E5'


def load(file):
    return json.loads(file.read_text())


def stage(root, boxes):
    scene = SCENE.replace('shadowsize="2048"', 'shadowsize="1024"')
    colors = ('.43 .68 .70', '.63 .75 .82', '.88 .69 .40')
    for b,c in zip(boxes, colors, strict=True):
        pos = ' '.join(map(str, b['center']))
        half = ' '.join(map(str, b['half']))
        angle = b['yaw']/2
        scene += (f'<geom type="box" pos="{pos}" size="{half}" rgba="{c} 1" '
                  f'quat="{cos(angle)} 0 0 {sin(angle)}" group="2"/>')
    return robot_model(root,'g1',scene)


def panels(directory,training):
    summary = load(directory/'terrain.json')
    refs = load(directory/'reference.json')
    outputs = []
    for name,key in [('原始参考','before'),('校正参考','after')]:
        poses = [r['raw' if key=='before' else 'corrected'] for r in refs]
        gaps = [min(*r[key],r['other_'+key]) for r in refs]
        outputs.append((name, poses, gaps, False))
    yield '运动学校正', outputs, 4
    for policy,method in [('dance_ppo','PPO'),('dance_fastsac','FastSAC')]:
        folder = training/policy
        trial = load(folder/'training.json')
        base = next(c for c in summary['cases'] if c['policy']==policy and
                    c['terrain']=='climb' and c['reference']=='corrected')
        if (trial.get('terrain') != 'climb' or trial['before']['steps'] != base['steps']
                or trial['motion_sha256'] != base['motion_sha256']):
            raise ValueError('expected a training run with the same corrected reference and terrain')
        outputs = []
        for name,key in [('微调前','before'),('微调后','after')]:
            poses = load(folder/f'{key}.json')['poses']
            if len(poses) != trial[key]['steps']+1:
                raise ValueError('wrong trace length')
            outputs.append((name, poses, None, trial[key]['fell']))
        yield f'{method} 闭环仿真', outputs, 2


def frames(args):
    model = stage(Path(os.getenv('HOLOSOMA_ROOT','assets')), load(args.run/'terrain.json')['boxes'])
    data = mj.MjData(model)
    opts = mj.MjvOption()
    opts.geomgroup[3:] = opts.sitegroup[:] = 0
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation = 26, -22
    with mj.Renderer(model,490,610) as renderer:
        for part, (title, pairs, stride) in enumerate(panels(args.run,args.training)):
            n = max(len(p[1]) for p in pairs)-1
            # The timestamp corresponds to the recorded pose. Include each terminal pose.
            ticks = sorted(set(range(0,n+1,stride)) | {n})
            if args.preview:
                ticks = [0, min(407,n), min(841,n), n] if not part else [n]
            frozen = {}
            for t in ticks:
                img = Image.new('RGB',(1280,720),'#0B1826')
                draw = ImageDraw.Draw(img)
                def label(x,y,text,size=21,color='white',bold=False,anchor='lm'):
                    draw.text((x,y),text,anchor=anchor,font=font(size,bold),fill=color)
                label(24,36,'HOLOSOMA.JL',29,MINT,True)
                label(270,36,'G1 三箱场景   /   '+title,27,bold=True)
                label(1254,36,f'{stride/2:g}×    ·    {t/50:05.2f} s      ·      0{part+1} / 03',20,PALE,anchor='rm')
                for j,(name,poses,gaps,fell) in enumerate(pairs):
                    x = 24 + 622*j
                    k = min(t,len(poses)-1)
                    done = k == len(poses)-1
                    pose = poses[k]
                    if j not in frozen:
                        data.qpos[:] = pose
                        mj.mj_forward(model,data)
                        cam.distance = 3.45
                        cam.lookat[:] = [pose[0]*.72-.10,pose[1]*.72-.12,.71 if part else .45*pose[2]+.36]
                        renderer.update_scene(data,camera=cam,scene_option=opts)
                        panel = Image.fromarray(renderer.render())
                        if done:
                            frozen[j] = panel
                    else:
                        panel = frozen[j]
                    img.paste(panel,(x,116))
                    draw.rectangle((x,69,x+609,115),fill='#1B3044')
                    label(x+16,92,name,23,MINT if j else BLUE,True)
                    if gaps is not None:
                        depth = max(0.,-gaps[k]*1000)
                        msg = f'穿透  {depth:.1f} mm' if depth > .05 else '未检测到穿透'
                        color = RED if depth > .05 else MINT
                    else:
                        msg = f'跌倒    {k/50:.2f} s' if done and fell else f'基座高度    {pose[2]:.2f} m'
                        color = RED if done and fell else PALE
                    label(x+592,92,msg,20,color,True,'rm')
                note = ('参考姿态逐帧摆放，仅检查机器人碰撞体与地形的间距。' if not part else
                        '从同一站姿开始跟踪校正动作，首次跌倒后定格。')
                label(25,644,note,21,PALE)
                label(1255,644,'运动学参考' if not part else 'MuJoCo   /   200 Hz',20,MINT,anchor='rm')
                draw.rectangle((25,683,1255,688),fill='#263E54')
                draw.rectangle((25,683,25+int(1230*t/n),688),fill=MINT)
                yield img
            if not args.preview:
                for _ in range(23):
                    yield img


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run','training','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--preview',action='store_true')
    args = parser.parse_args()
    if args.preview:
        for i,img in enumerate(frames(args)):
            img.save(args.output/f'terrain-{i}.png')
    else:
        cmd = ['ffmpeg','-v','error','-n','-f','rawvideo','-r','25','-s','1280x720','-pix_fmt',
               'rgb24','-i','-','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt',
               'yuv420p','-movflags','+faststart',str(args.output)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for img in frames(args):
                proc.stdin.write(img.tobytes())
        if proc.returncode:
            raise SystemExit(proc.returncode)
