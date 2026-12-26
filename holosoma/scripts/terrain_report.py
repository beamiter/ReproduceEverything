"""Build a self-contained report from the 50 Hz reference and uninterrupted terrain trials."""
import argparse
from itertools import product
import json
from pathlib import Path

OPTIONS = (('dance_ppo', 'dance_fastsac'), ('flat', 'climb'), ('raw', 'corrected'))


def read_runs(directory, audit=None):
    data = json.loads((directory / 'terrain.json').read_text())
    ref = json.loads((directory / 'reference.json').read_text())
    if len(ref) < 2 or len(data['boxes']) != 3:
        raise ValueError('expected a reference clip and three boxes')
    poses, stats = [], []
    for name, field in zip(OPTIONS[2], ('before', 'after')):
        gaps = [frame[field][:2] for frame in ref]
        if any(len(g) != 2 or len(f[name]) != 36 for f, g in zip(ref, gaps)):
            raise ValueError('inconsistent reference layout')
        # Count each frame once, even if both feet penetrate. Keep thresholds in metres.
        stats.append(dict(count=sum(min(g) < -0.001 for g in gaps),
                          depth=max(0., -1000*min(map(min, gaps)))))
        poses.append([[*f[name][:3], 1000*g[0], 1000*g[1]] for f, g in zip(ref, gaps)])

    trials = {}
    for case in data['cases']:
        key = (case['policy'], case['terrain'], case['reference'])
        if key in trials:
            raise ValueError(f'duplicate run {key}')
        path = (directory / case['file']).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError('recording must be inside the run directory')
        track = []
        with path.open() as rows:
            for t, line in enumerate(rows):
                r = json.loads(line)
                if r['t'] != t or len(r['x']) != 71 or len(r['next']) != 71:
                    raise ValueError(f'invalid sample at {path.name} step {t}')
                if not t:
                    track.append(r['x'][:3])
                elif track[-1] != r['x'][:3]:
                    raise ValueError(f'discontinuous trajectory at {path.name} step {t}')
                track.append(r['next'][:3])
        if not track or len(track)-1 != case['steps'] or not isinstance(case['fell'], bool):
            raise ValueError(f'inconsistent trial {key}')
        trials[key] = dict(track=track, fell=case['fell'], joint=case['joint_rmse'],
                           torso=case['torso_rmse'])
    if trials.keys() != set(product(*OPTIONS)):
        raise ValueError('expected the eight policy, terrain and reference combinations')
    probes = None
    if audit is not None:
        check = json.loads(audit.read_text())
        probes = check['reference']['between_corrected_samples']
        for c in check['cases']:
            trial = trials[c['policy'], c['terrain'], c['reference']]
            if ('contact' in trial or c['fell'] != trial['fell']
                    or c['steps'] != len(trial['track'])-1):
                raise ValueError('contact audit does not match recording')
            trial['contact'] = dict(first=c['first_contact_s'], loaded=c['loaded_s'],
                                    threshold=check['top_load_threshold_n'])
        if not all('contact' in trial for trial in trials.values()):
            raise ValueError('incomplete contact audit')
    return dict(boxes=data['boxes'], ref=poses, stats=stats, probes=probes,
                runs=[trials[key] for key in product(*OPTIONS)])


PAGE = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Holosoma · G1 攀爬动作评测</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f5f3;color:#142e33;font:15px/1.55 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1150px;margin:auto;padding:30px 24px 40px}
header,nav,.row,.legend,.timeline,.stats{display:flex;align-items:center;flex-wrap:wrap;gap:10px 18px}
header,.row,nav,.stats{justify-content:space-between}
header{padding-bottom:20px}h1,h2,p{margin:0}h1{font-size:clamp(25px,4vw,34px);letter-spacing:.02em}h2{font-size:18px}
small,.note,.legend,nav{font-size:13px;color:#526c70}small{font-weight:700;letter-spacing:.13em;color:#006c63}
nav{border-top:1px solid #cdd9d6;padding:15px 0}nav span{display:flex;align-items:center;gap:3px}
button{cursor:pointer;border:0;color:inherit;background:transparent;padding:6px 11px;font:inherit;border-radius:6px}
nav button{background:#e4ebe8;color:#354f50}nav button:first-child{margin-left:7px}
button[aria-pressed=true],#play{background:#116660;color:white}
button:focus-visible,input:focus-visible{outline:3px solid #d38a29}
.grid{display:grid;grid-template-columns:1.08fr 1fr;gap:16px}
section{background:white;border:1px solid #d9e3df;border-radius:14px;padding:18px;min-width:0}
svg{width:100%;display:block;overflow:hidden}svg text{font:12px system-ui,sans-serif;fill:#4c666b}
#map{height:328px;margin:10px 0;background:#f4f8f7;border-radius:8px}
.legend i{display:inline-block;width:22px;border-top:3px solid #07776d;vertical-align:middle;margin-right:6px}
.legend i.ref{border-top:2px dashed #c36a17}.legend i.old{border-color:#c36a17}
#status{font-weight:700} #metrics{margin-top:8px}
#runs{margin:13px 0 10px}#runs button,.head{display:grid;grid-template-columns:1.1fr .92fr .92fr 1.35fr 1fr;align-items:center;text-align:right;width:100%;font-size:14px;min-height:40px;padding:0 9px;position:relative}
.head{font-size:12px;min-height:24px;color:#627c80}
#runs span:first-child,.head span:first-child{text-align:left}
#runs button>span{z-index:1}#runs button:before{content:"";background:#eaf3f0;position:absolute;inset:4px 0 4px 0;width:var(--len);border-radius:5px}
#runs button[aria-pressed=true]{background:#eaf3f0;color:#102f32;box-shadow:inset 0 0 0 2px #07776d;font-weight:700}
#runs button[aria-pressed=true]:before{background:#b9e2d9;left:2px}
#runs button:hover{text-decoration:underline}.fall{color:#a53820}
.timeline{margin:16px 0;gap:12px;padding:12px 18px}.timeline input{flex:1;min-width:90px;accent-color:#07776d}
.timeline output{font-size:14px;font-weight:bold}#play{width:72px}
.stats{margin:10px 0}.stats b{font-size:20px;padding-left:6px}#gap{height:280px;touch-action:pan-y;cursor:crosshair;margin:6px 0}
footer{margin-top:12px}
@media(max-width:875px){.grid{grid-template-columns:1fr}main{max-width:700px;padding:18px 12px}section{padding:14px}nav{justify-content:start}header{padding-bottom:12px}}
@media(max-width:480px){#runs button,.head{font-size:12px;padding:0 5px}#map{height:278px}.timeline{padding:10px;gap:5px}#play{width:auto}.timeline output{font-size:12px}.timeline .note{width:100%}.stats b{font-size:17px}}
</style>
<main>
<header><div><small>HOLOSOMA　/　UNITREE G1</small><h1>攀爬动作与地形接触</h1></div><div id="summary"></div></header>
<nav aria-label="选择连续仿真"></nav>
<div class="grid">
<section><div class="row"><h2>基座轨迹 · 俯视</h2><div class="legend"><span><i class="ref"></i>参考</span><span><i></i>仿真</span></div></div>
<svg id="map" role="img" aria-label="世界坐标系下的基座轨迹"></svg>
<div class="row"><span id="status"></span><span id="height" class="note"></span></div>
<p class="note" id="metrics"></p><p class="note" id="contact"></p></section>
<section><div class="row"><h2>连续回合</h2><span class="note">选择任意一行查看轨迹</span></div>
<div id="runs"></div><p class="note">每次仿真仅启动一次，跌倒即停止。横条按最长回合缩放。终止后地图保留最后位置，时间轴继续展示参考动作。</p></section>
</div>
<section class="timeline"><button id="play">播放</button><input id="scrub" type="range" aria-label="回放时间" min="0" value="0"><output id="time"></output><span class="note" id="frame"></span></section>
<section><div class="row"><h2>参考姿态 · 足底到地形的最小间距</h2><div class="legend"><span><i class="old"></i>原始参考</span><span><i></i>校正参考</span></div></div>
<div class="stats" id="stats"></div>
<svg id="gap" role="img" aria-label="左脚及右脚间距随时间变化，单位毫米"></svg>
<p class="note">按三箱场景计算每只脚的碰撞胶囊与地面、箱体之间的最小有符号间距。负值表示穿透。任一脚低于 −1 mm 即计一帧。这里仅评估参考动作的几何关系，实际受力需检查物理接触记录。</p>
</section>
<p class="note" id="probes"></p>
<footer class="note">MuJoCo · 50 Hz 控制频率　/　图中箱体数字为顶面高度。俯视图的路径显示完整记录，圆点标出当前时刻。</footer>
</main>
<script>
const {boxes,ref,stats,runs,probes}=__DATA__, $=id=>document.getElementById(id);
const labels=[['PPO','FastSAC'],['平地','三箱'],['原始','校正']], names=['策略','场地','参考'];
const count=ref[0].length, end=Math.max(count-1,...runs.map(r=>r.track.length-1)), green='#07776d', orange='#c36a17';
let selected=3, timer=0, frame=0;
const seconds=i=>(i/50).toFixed(2), bit=(i,k)=>(i>>(2-k))&1, mm=n=>n.toFixed(1);
$('summary').textContent='参考动作 '+count.toLocaleString('zh-CN')+' 帧 · '+seconds(count-1)+' s　/　8 次仿真中 '+runs.filter(r=>r.fell).length+' 次跌倒';
$('scrub').max=end;
const nav=document.querySelector('nav');
nav.innerHTML=names.map((name,k)=>'<span>'+name+labels[k].map(v=>'<button>'+v+'</button>').join('')+'</span>').join('');
const controls=[...nav.querySelectorAll('button')];
controls.forEach((b,i)=>b.onclick=()=>{const mask=1<<(2-(i>>1));choose(i%2?selected|mask:selected&~mask)});
const maxSteps=Math.max(...runs.map(r=>r.track.length-1));
$('runs').innerHTML='<div class="head"><span>策略</span><span>场地</span><span>参考</span><span>时长 (s)</span><span>终止</span></div>'+runs.map((r,i)=>
  '<button style="--len:'+99*(r.track.length-1)/maxSteps+'%">'+labels.map((a,k)=>'<span>'+a[bit(i,k)]+'</span>').join('')+
  '<span>'+seconds(r.track.length-1)+'</span>'+(r.fell?'<span class="fall">跌倒</span>':'<span>结束</span>')+'</button>').join('');
const rows=[...$('runs').querySelectorAll('button')];
rows.forEach((b,i)=>b.onclick=()=>choose(i));
$('stats').innerHTML=['穿透帧数','最深穿透 (mm)'].map((s,i)=>'<span>'+s+'<b>'+stats.map(x=>i?mm(x.depth):x.count).join(' → ')+'</b></span>').join('');
if(probes)$('probes').textContent='帧间复核　校正后按 200 Hz 插值，另查 '+probes.probes.toLocaleString('zh-CN')+' 个姿态，机器人任一碰撞体穿透地形超过 1 mm 的有 '+probes.over_1mm+' 个。';
const text=(x,y,s,anchor='start')=>`<text x="${x}" y="${y}" text-anchor="${anchor}">${s}</text>`;
const line=(x,y,X,Y,color='#dbe5e2')=>`<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" stroke="${color}"/>`;
const path=(points,color,dash='')=>`<polyline points="${points.join(' ')}" fill="none" stroke="${color}" stroke-width="2.1" stroke-dasharray="${dash}" stroke-linejoin="round"/>`;
function map(){
  const svg=$('map'), w=svg.clientWidth,h=svg.clientHeight, target=ref[selected%2], track=runs[selected].track;
  const rects=bit(selected,1)?boxes.map(({center:[x,y,z],half:[a,b,c],yaw:t})=>({
    x,y,top:z+c, corners:[[a,b],[-a,b],[-a,-b],[a,-b]].map(([u,v])=>[x+u*Math.cos(t)-v*Math.sin(t),y+u*Math.sin(t)+v*Math.cos(t)])
  })):[];
  const all=[...target,...track,...rects.flatMap(b=>b.corners)], xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
  const x0=Math.min(...xs), y0=Math.min(...ys), x1=Math.max(...xs), y1=Math.max(...ys);
  const scale=Math.min((w-52)/Math.max(.5,x1-x0),(h-52)/Math.max(.5,y1-y0));
  const X=x=>w/2+(x-(x0+x1)/2)*scale, Y=y=>h/2-(y-(y0+y1)/2)*scale, xy=([x,y])=>X(x).toFixed(2)+','+Y(y).toFixed(2);
  let s='';
  for(let x=Math.floor(x0)-4;x<=x1+4;x+=.5)s+=line(X(x),0,X(x),h);
  for(let y=Math.floor(y0)-4;y<=y1+4;y+=.5)s+=line(0,Y(y),w,Y(y));
  for(const b of rects)s+=`<polygon points="${b.corners.map(xy).join(' ')}" fill="#d4dfe3" stroke="#80949c"/>`+text(X(b.x),Y(b.y)+4,(b.top*100).toFixed(1)+' cm','middle');
  svg.innerHTML=s+text(10,17,'↑ Y　X →')+text(w-10,17,'网格 0.5 m','end')+path(target.map(xy),orange,'5 4')+path(track.map(xy),green)+'<g id="dots"></g>';
  return (a,b)=>{$('dots').innerHTML=[a,b].map((p,i)=>`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="${i?4.5:7}" fill="${i?green:orange}" stroke="white" stroke-width="1.6"/>`).join('')};
}
const chart=$('gap'), left=45;
const gaps=ref.flat().flatMap(p=>p.slice(3)), range=Math.max(1,...gaps.map(Math.abs));
const low=Math.floor(Math.min(-range/5,...gaps)/50)*50,high=Math.ceil(Math.max(range/5,...gaps)/50)*50;
function plot(){
  const width=chart.clientWidth-left-14,X=i=>left+width*i/end;
  let s='';
  for(let foot=0;foot<2;foot++){
    const y=28+foot*128,Y=v=>y+90*(high-v)/(high-low);
    s+=text(0,y-10,(foot?'右脚':'左脚')+' (mm)');
    for(const v of [low,0,high])s+=text(left-6,Y(v)+4,v,'end')+line(left,Y(v),X(end),Y(v),v?'#dbe5e2':'#779094');
    ref.forEach((r,i)=>s+=path(r.map((p,t)=>X(t).toFixed(2)+','+Y(p[3+foot]).toFixed(2)),i?green:orange));
  }
  for(let t=0;t<end;t+=250)s+=text(X(t),271,t/50+' s','middle');
  chart.innerHTML=s+'<g id="cursor"></g>';
  return t=>{$('cursor').innerHTML=line(X(t),22,X(t),252,'#193b40')+[0,1].map(f=>text(left+width,18+128*f,ref.map(r=>mm(r[Math.min(t,count-1)][3+f])).join(' → ')+' mm','end')).join('')};
}
let dots,cursor;
function draw(t){
  frame=Math.min(t,end);
  const r=runs[selected], n=r.track.length-1, a=ref[selected%2][Math.min(frame,count-1)], b=r.track[Math.min(frame,n)];
  dots(a,b);cursor(frame);
  $('scrub').value=frame;$('time').textContent=seconds(frame)+' / '+seconds(end)+' s';
  $('frame').textContent=frame<count?'参考帧 '+frame:'参考已结束';
  $('status').textContent=frame<n?'仿真步 '+frame+' / '+n:(r.fell?'已跌倒':'已结束')+' · '+seconds(n)+' s';
  $('status').className=frame>=n && r.fell?'fall':'';
  $('height').textContent='基座高度　参考 '+a[2].toFixed(2)+' m　仿真 '+b[2].toFixed(2)+' m';
}
function choose(i){
  selected=i;
  controls.forEach((b,j)=>b.setAttribute('aria-pressed',bit(i,j>>1)===j%2));
  rows.forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
  const r=runs[i];
  $('metrics').textContent='本回合均方根误差　关节 '+r.joint.toFixed(3)+' rad　躯干 '+r.torso.toFixed(3)+' rad';
  const c=r.contact;
  $('contact').textContent=c && bit(i,1)?(c.first===null?'双脚均未接触箱体':'脚首次碰箱 '+c.first.toFixed(3)+' s')+
    '　顶面竖向力超过 '+c.threshold+' N 共 '+c.loaded.toFixed(3)+' s':'';
  dots=map();draw(frame);
}
function stop(){cancelAnimationFrame(timer);timer=0;$('play').textContent='播放'}
$('play').onclick=()=>{
  if(timer)return stop();
  if(frame===end)draw(0);
  const start=performance.now()-frame*20;
  function tick(now){draw(Math.max(0,Math.floor((now-start)/20)));if(frame===end)stop();else timer=requestAnimationFrame(tick)}
  $('play').textContent='暂停';timer=requestAnimationFrame(tick);
};
$('scrub').oninput=e=>{stop();draw(+e.target.value)};
chart.onpointerdown=e=>{stop();draw(Math.max(0,Math.round(end*(e.clientX-chart.getBoundingClientRect().left-left)/(chart.clientWidth-left-14))))};
function layout(){cursor=plot();choose(selected)}
window.addEventListener('resize',layout);layout();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--audit', type=Path, help='include contact measurements from check_terrain.py')
    args = parser.parse_args()
    payload = json.dumps(read_runs(args.directory, args.audit), separators=(',', ':'), allow_nan=False)
    with args.output.open('x', encoding='utf-8') as out:
        out.write(PAGE.replace('__DATA__', payload.replace('<', r'\u003c')))


if __name__ == '__main__':
    main()
