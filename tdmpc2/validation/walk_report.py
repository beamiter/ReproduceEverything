"""Write a standalone two-controller replay from recorded walker-walk episodes.

    python validation/walk_report.py --group baseline='runs/prior_500/single-walker-walk-*.json' \
        --group new=runs/walking --output runs/walking.html

The report uses only the Python standard library. Use walking.py --replay to
independently verify all trajectories against dm_control before publication.
"""
import argparse
from itertools import accumulate
import json
from pathlib import Path

if __package__:
    from . import walking as walk
else:
    import walking as walk


def build(inputs):
    groups = {}
    for name, path, ep in walk.iter_episodes(inputs):
        try:
            metrics = walk.measure(ep)
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"{path}: {error}") from error
        stable, events = walk.posture(ep)
        # Compact millimetre coordinates. Compute the metrics before rounding.
        data = dict(metrics=metrics, falls=events, stable="".join("1" if s else "0" for s in stable),
                    h=[round(o[14], 4) for o in ep["observations"]],
                    u=[round(o[0], 4) for o in ep["observations"]],
                    x=[round((p[0]+p[2])/2, 4) for p in ep["poses"]],
                    r=[round(r, 3) for r in accumulate(ep["rewards"], initial=0.)],
                    p=[[round(v*1000) for v in pose] for pose in ep["poses"]])
        groups.setdefault(name, {})[ep["seed"]] = data
    runs = [dict(name=name, episodes=episodes,
                 summary=walk.summarize([e["metrics"] for e in episodes.values()]))
            for name, episodes in groups.items()]
    payload = dict(runs=runs, dt=walk.DT, steps=walk.STEPS, warm=walk.WARMUP, tail=walk.TAIL,
                   z=walk.HEIGHT, u=walk.VERTICAL, low=walk.LOW, tipped=walk.TIPPED,
                   persist=walk.PERSIST, gap=walk.LEAD, speed=walk.SPEED, rate=walk.RATE,
                   fraction=walk.FRACTION, clearance=walk.CLEARANCE,
                   maxPace=walk.MAX_PACE, paceSteps=walk.PACE_STEPS)
    serialized = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    return PAGE.replace("__WALK_DATA__", serialized.replace("<", r"\u003c"))


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TDMPC2.jl · 双足行走评测</title>
<style>
:root{--bg:#f5f6f2;--ink:#173138;--muted:#52656a;--edge:#d7dedb;--a:#006b70;--b:#b34c20;--red:#b13238}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1160px,94%);margin:auto;padding:24px 0 42px}
header,.row,.playbar,.title{display:flex;align-items:center;gap:12px}
header,.title{justify-content:space-between;flex-wrap:wrap}
header{padding-bottom:16px;border-bottom:1px solid #bdccc8}
h1,h2,p{margin:0}
h1{font-size:clamp(24px,3vw,34px);line-height:1.4}h1 span{font-size:.66em;color:var(--muted);font-weight:500}
h2{font-size:18px}
.mono,output,.eyebrow,.number{font-family:ui-monospace,"DejaVu Sans Mono",monospace}
.eyebrow{font-weight:bold;letter-spacing:2px;font-size:12px;color:var(--a)}
small,.hint{font-size:13px;color:var(--muted)}
select,button{font:inherit;background:white;color:var(--ink);border-radius:8px;border:1px solid #c6d5d1;cursor:pointer;padding:6px 10px;min-height:37px;max-width:100%}
button:hover,select:hover{border-color:var(--a)}button:disabled{opacity:.5;cursor:default}
select:focus-visible,button:focus-visible,input:focus-visible{outline:3px solid #8fcac6}
#top{padding:16px 0}.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
article,section{border-radius:14px;background:#fff;border:1px solid var(--edge);overflow:hidden}
article{--tone:var(--a)}article+article{--tone:var(--b)}
article .title{padding:11px 14px;gap:6px}
article .row{max-width:100%;gap:8px;min-width:0;flex:1}
article select{background:#f0f5f3;border:none;font-weight:600;min-width:0}
.tag{font-weight:700;display:inline-grid;place-items:center;color:white;background:var(--tone);width:27px;height:27px;border-radius:6px;flex-shrink:0}
canvas{display:block;width:100%}
.walker{aspect-ratio:2.22;background:#ecf1ef}
.stats{display:grid;grid-template-columns:repeat(4,1fr);padding:9px 15px 11px;gap:6px}
.stats span{display:block;font-size:12px;color:var(--muted)}
.number{font-size:clamp(17px,1.9vw,22px);color:var(--tone);font-weight:600}
.foot{padding:8px 14px;border-top:1px solid #e6ece9;display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap;font-size:13px}
.pass{color:var(--a)}.warn{color:var(--red)}
.playbar{margin:14px 0}#play{background:#16333b;color:white;min-width:73px;border-color:#16333b}
input[type=range]{flex:1;min-width:40px;accent-color:var(--a);cursor:pointer}output{white-space:nowrap;font-size:13px}
section{padding:14px 17px;margin:14px 0}
#signal{height:194px;cursor:crosshair}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px;white-space:nowrap}
th,td{padding:9px 8px;border-bottom:1px solid #e5ebe8}
th{color:var(--muted);font-size:13px;font-weight:500}th:first-child,td:first-child{text-align:left}
td:first-child{font-weight:600;max-width:250px;overflow:hidden;text-overflow:ellipsis}
.legend{font-size:13px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.key:before{display:inline-block;width:9px;height:9px;border-radius:2px;background:var(--key);content:"";margin-right:5px}
#details{line-height:1.85}
@media(max-width:800px){
 main{padding-top:12px}.cards{grid-template-columns:1fr;gap:9px}.walker{aspect-ratio:2.8}
 header,.title,.row,.playbar{gap:6px}header{align-items:flex-start;flex-direction:column}
 article .title{padding:7px 10px}select,button{min-height:33px;padding:5px;font-size:13px}
 .stats{padding:6px 10px}.stats span{font-size:11px}.foot{padding:6px 10px;font-size:12px}
 #top{padding:10px 0}.playbar{flex-wrap:wrap}#play{min-width:50px}
 section{padding:10px}#signal{height:176px}#jump{order:5}.row{flex-wrap:wrap}article .row{flex-wrap:nowrap}
}
</style>
<main>
<header>
<div><div class="eyebrow">REPRODUCE EVERYTHING &nbsp; / &nbsp; JULIA</div>
<h1>双足行走 <span>　TDMPC2.jl · walker-walk</span></h1></div>
<span class="mono" id="total"></span>
</header>
<div class="title" id="top">
<div class="row"><select id="seed" aria-label="环境种子"></select>
<button id="recovery">起身窗口结束</button><button id="tail">最后 5 秒</button></div>
<span class="hint" id="match"></span>
</div>
<div class="cards"></div>
<div class="playbar">
<button id="play">播放</button><button id="restart" aria-label="回到起点">↺</button>
<input type="range" min="0" value="0" id="frame" aria-label="回放时间轴">
<output id="clock"></output>
<select id="speed" aria-label="播放倍速"><option value="0.25">0.25×</option><option value="0.5">0.5×</option>
<option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>
<button id="jump">下次倒地</button>
</div>
<section>
<div class="title"><div class="row"><h2>稳定性</h2><select id="metric" aria-label="曲线指标">
<option value="h">躯干高度 (m)</option><option value="u">直立余弦</option>
<option value="x">水平位置 (m)</option><option value="r">累计回报</option></select></div>
<div class="legend"><span class="key" style="--key:#dde4e2">起身期</span><span class="key" style="--key:var(--a)">A 稳定</span>
<span class="key" style="--key:var(--b)">B 稳定</span><span class="key warn" style="--key:var(--red)">倒地起点</span></div></div>
<canvas id="signal" role="img" aria-label="两组回放的时序曲线、稳定区间与倒地事件"></canvas>
<div class="title"><span class="hint">点击曲线定位，深色条表示姿态稳定，竖虚线标记末段起点。</span>
<small id="value"></small></div>
</section>
<section>
<h2>各组完整回合</h2>
<div class="scroll"><table><thead><tr><th>组别</th><th>回合</th><th>平均回报</th><th>倒地总次数</th>
<th>平均稳定率</th><th>末段稳定</th><th>均速 m/s</th><th>步速区间占比</th><th>双脚离地占比</th><th>平均换脚</th><th>走稳达标</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="hint" style="margin-top:9px">统计包含各组全部种子。各组种子不同时，均值仅供参考。上方选择种子可比较同一初态。</p>
</section>
<div class="hint" id="details"></div>
</main>
<script id="data" type="application/json">__WALK_DATA__</script>
<script>
"use strict";
const $=id=>document.getElementById(id)
const D=JSON.parse($("data").textContent), groups=D.runs, N=D.steps, T=N-D.tail
const colors=["#006b70","#b34c20"], pct=x=>(x*100).toFixed(1)+"%"
const seeds=Array.from(new Set(groups.flatMap(g=>g.summary.seeds))).sort((a,b)=>a-b)
const options=(node,pairs)=>node.replaceChildren(...pairs.map(([key,label])=>new Option(label,key)))
options($("seed"),seeds.map(s=>[s,"种子 "+s]))
$("frame").max=N
$("seed").value=seeds.find(s=>groups.filter(g=>g.episodes[s]).length>=2)??seeds[0]
$("total").textContent=groups.length+" 组  /  "+seeds.length+" 个种子  /  "+groups.reduce((n,g)=>n+g.summary.episodes,0)+" 个回合"
$("details").textContent="每回合 "+N+" 次决策，每步 "+(D.dt*1000)+" 毫秒。前 "+D.warm+" 步供起身，随后躯干高度至少 "+D.z.toFixed(1)+" 米且直立余弦至少 "+D.u+" 计为稳定。连续 "+D.persist+" 步低于 "+D.low+" 米或余弦低于 "+D.tipped+" 记一次倒地，重新连续稳定 "+D.persist+" 步后才能再次计数。走稳要求零倒地、末帧稳定，且起身后和最后 "+D.tail+" 步两个时段均满足稳定率至少 "+pct(D.fraction)+"、净速度至少 "+D.speed+" 米/秒、双脚交替领先至少 "+D.rate+" 次/秒。换脚按稳定时足中心前后差至少 "+Math.round(D.gap*100)+" 厘米的领先脚变化计数，仅作步态参考。回放使用记录的 MuJoCo 刚体几何位置，双方各自使用跟随镜头。"
const extra=document.createElement("p")
extra.textContent="步速区间占比按起身后每 "+(D.paceSteps*D.dt)+" 秒不重叠窗口的躯干净速度计算，统计落在 "+D.speed+" 到 "+D.maxPace+" 米/秒范围的比例。双脚离地占比按起身后每 "+(D.dt*1000)+" 毫秒采样的姿态估算，两脚胶囊的最低点都高于地面 "+(100*D.clearance)+" 厘米才计入。短暂或低空离地可能漏计，其他身体部位可能触地。两项只作诊断。"
$("details").append(extra)
document.querySelector(".cards").innerHTML=["A","B"].map((k,i)=>`
<article>
 <div class="title"><div class="row"><span class="tag">${k}</span>
 <select id="group${i}" aria-label="控制器 ${k}"></select></div>
 <small id="state${i}"></small></div>
 <canvas class="walker" role="img" aria-label="双足运动 ${k}" id="scene${i}"></canvas>
 <div class="stats">${["高度 (m)","直立余弦","位置 (m)","累计回报"].map((name,j)=>`<div><span>${name}</span><b class="number" id="n${i}${j}"></b></div>`).join("")}</div>
 <div class="foot"><span id="summary${i}"></span><strong id="pass${i}"></strong></div>
</article>`).join("")
groups.forEach(g=>{
 const r=g.summary,tr=document.createElement("tr")
 const fields=[g.name,r.episodes,r.mean_score.toFixed(1),r.falls,pct(r.mean_stable_fraction),
 r.tail_stable_episodes+"/"+r.episodes,r.mean_speed_m_s.toFixed(2),pct(r.mean_pace_fraction),pct(r.mean_both_feet_clear_fraction),
 r.mean_lead_changes.toFixed(1),
 r.walk_successes+"/"+r.episodes]
 fields.forEach(v=>{const cell=document.createElement("td");cell.textContent=v;tr.append(cell)})
 $("rows").append(tr)
})
let pair=[],events=[],now=0,playing=false,last=0
function updateGroups(changed=-1){
 const available=groups.map((g,i)=>[i,g.name]).filter(([i])=>groups[i].episodes[$("seed").value])
 let picks=[0,1].map(i=>Number($("group"+i).value))
 if(changed===1)picks.reverse()
 const possible=available.map(x=>x[0])
 picks=picks.map(idx=>{
  const i=possible.includes(idx)?idx:possible[0]
  if(i!==undefined)possible.splice(possible.indexOf(i),1)
  return i
 })
 if(changed===1)picks.reverse()
 pair=picks.map((index,i)=>{
  const sel=$("group"+i)
  options(sel,available)
  sel.value=String(index);sel.disabled=available.length<2
  if(index===undefined){options(sel,[[-1,"无配对回合"]]);return null}
  return groups[index].episodes[$("seed").value]
 })
 events=Array.from(new Set(pair.flatMap(e=>e?e.falls:[]))).sort((a,b)=>a-b)
 $("jump").disabled=!events.length
 $("match").textContent=pair[1]?"同一环境种子　·　两侧同步回放":"当前种子仅有一个回合"
 pair.forEach((e,i)=>{
  const m=e?.metrics
  $("summary"+i).textContent=m?"起身后　"+m.falls+" 次倒地　·　稳定 "+pct(m.stable_fraction)+"　·　"+m.speed_m_s.toFixed(2)+" m/s":""
  $("pass"+i).textContent=m?(m.walk_success?"走稳达标":"未达标"):""
  $("pass"+i).className=m?.walk_success?"pass":"warn"
 })
 draw()
}
function board(id){
 const el=$(id),w=el.clientWidth,h=el.clientHeight,d=Math.min(devicePixelRatio||1,2)
 if(el.width!==Math.round(w*d)||el.height!==Math.round(h*d)){el.width=Math.round(w*d);el.height=Math.round(h*d)}
 const c=el.getContext("2d")
 c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h)
 return [c,w,h]
}
function line(c,x,y,a,b,color,size=1){
 c.strokeStyle=color;c.lineWidth=size;c.beginPath();c.moveTo(x,y);c.lineTo(a,b);c.stroke()
}
function dot(c,x,y,r,color){
 c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=color;c.fill()
}
function scene(i,n){
 const e=pair[i],color=colors[i],[c,w,h]=board("scene"+i)
 ;["h","u","x","r"].forEach((k,j)=>$("n"+i+j).textContent=e?e[k][n].toFixed(j===3?1:2):"—")
 $("state"+i).textContent=!e?"":n<=D.warm?"起身期":e.stable[n]==="1"?"姿态稳定":e.h[n]<D.low||e.u[n]<D.tipped?"低位或倾倒":"姿态偏离"
 $("state"+i).className=e&&n>D.warm&&e.stable[n]!=="1"?"warn":""
 if(!e)return
 const p=e.p[n],scale=h/2.28,X=x=>w*.43+(x-e.x[n])*scale,Y=y=>h*.89-y*scale
 const bg=c.createLinearGradient(0,0,0,h);bg.addColorStop(0,"#f4f8f7");bg.addColorStop(1,"#e3edeb")
 c.fillStyle=bg;c.fillRect(0,0,w,h)
 for(let x=Math.floor((e.x[n]-w*.43/scale)*2)/2;X(x)<w;x+=.5)line(c,X(x),0,X(x),Y(0),"#dbe5e1")
 for(let y=.5;y<=2;y+=.5)line(c,0,Y(y),w,Y(y),"#dbe5e1")
 c.fillStyle="#cedbd6";c.fillRect(0,Y(0),w,h);line(c,0,Y(0),w,Y(0),"#8a9f98",1.5)
 c.font="11px monospace";c.fillStyle="#49615c";c.textAlign="center"
 for(let x=Math.ceil(e.x[n]-w*.43/scale);X(x)<w;x++)c.fillText(x+" m",X(x),Y(0)+Math.min(16,h*.09))
 c.setLineDash([5,5]);line(c,0,Y(D.z),w,Y(D.z),"#96aca2");c.setLineDash([])
 c.fillText(D.z.toFixed(1)+" m",28,Y(D.z)-5)
 c.textAlign="left";c.fillText((n*D.dt).toFixed(2)+" s",12,18)
 c.lineCap="round"
 for(const j of [4,5,6,1,2,3,0]){
  const k=5*j,a=X(p[k]/1000),b=Y(p[k+1]/1000),x=X(p[k+2]/1000),y=Y(p[k+3]/1000),r=p[k+4]*scale/1000
  line(c,a,b,x,y,"#223d45",r*2+1.3);line(c,a,b,x,y,j>=4?"#425e68":color,r*2)
  for(const [u,v] of [[a,b],[x,y]]){dot(c,u,v,r*.54,"#16353d");dot(c,u,v,r*.29,"#f3f8f6")}
 }
}
function graph(n){
 const [c,w,h]=board("signal"),key=$("metric").value
 const vals=pair.flatMap(e=>e?e[key]:[])
 let [lo,hi]=({h:[0,Math.max(2,Math.ceil(Math.max(...vals)))],u:[-1,1],x:[Math.floor(Math.min(...vals)),Math.ceil(Math.max(...vals))],r:[0,1000]})[key]
 if(hi===lo)hi++
 const X=t=>47+t/N*(w-66),Y=v=>h-69-(v-lo)/(hi-lo)*(h-83)
 c.fillStyle="#e8edeb";c.fillRect(X(0),7,X(D.warm)-X(0),h-29)
 c.font="11px monospace";c.fillStyle="#4e6568";c.textAlign="right"
 for(const v of [lo,(lo+hi)/2,hi]){
  line(c,X(0),Y(v),X(N),Y(v),"#e0e7e4");c.fillText(v.toFixed(1),40,Y(v)+4)
 }
 c.setLineDash([4,4]);line(c,X(T),7,X(T),h-22,"#648280")
 if(key==="u"||key==="h")line(c,X(0),Y(D[key==="h"?"z":"u"]),X(N),Y(D[key==="h"?"z":"u"]),"#739488")
 c.setLineDash([]);c.textAlign="center"
 for(let t=0;t<=N;t+=100)c.fillText(t,X(t),h-5)
 pair.forEach((e,i)=>{
  if(!e)return
  const y=h-49+18*i,col=colors[i]
  c.fillStyle=col;c.fillText(i?"B":"A",29,y+4)
  c.beginPath();e[key].forEach((v,j)=>c.lineTo(X(j),Y(v)))
  c.strokeStyle=col;c.lineWidth=2;c.stroke();dot(c,X(n),Y(e[key][n]),3.6,col)
  c.fillStyle="#e4eae7";c.fillRect(X(D.warm),y-4,X(N)-X(D.warm),8)
  c.fillStyle=col
  for(let j=D.warm+1;j<=N;j++)if(e.stable[j]==="1")c.fillRect(X(j-1),y-4,X(j)-X(j-1)+.4,8)
  for(const t of e.falls){dot(c,X(t),y,5.5,"white");dot(c,X(t),y,4,"#b13238")}
 })
 line(c,X(n),6,X(n),h-20,"#274447",1.3)
 $("value").textContent=pair.map((e,i)=>e?(i?"B ":"A ")+e[key][n].toFixed(2):"").join("　")
}
function draw(){
 const n=Math.floor(now)
 $("frame").value=n;$("clock").textContent=n+" / "+N
 scene(0,n);scene(1,n);graph(n)
}
function setPlaying(active){
 playing=active;last=performance.now();$("play").textContent=active?"暂停":"播放"
 if(active&&now>=N){now=0;draw()}
}
function seek(t){setPlaying(false);now=Math.min(N,Math.max(0,Math.round(t)));draw()}
function animate(time){
 if(playing){
  const prev=Math.floor(now)
  now=Math.min(N,now+Math.min(120,Math.max(0,time-last))*Number($("speed").value)/(1000*D.dt))
  last=time;if(Math.floor(now)!==prev)draw()
  if(now>=N)setPlaying(false)
 }
 requestAnimationFrame(animate)
}
$("play").onclick=()=>setPlaying(!playing)
$("restart").onclick=()=>seek(0)
$("frame").oninput=()=>seek(Number($("frame").value))
$("recovery").onclick=()=>seek(D.warm)
$("tail").onclick=()=>seek(T)
$("jump").onclick=()=>seek(events.find(t=>t>now)??events[0])
$("metric").onchange=draw
$("signal").onclick=e=>seek(N*(e.offsetX-47)/($("signal").clientWidth-66))
$("seed").onchange=()=>{now=0;updateGroups()}
for(let i=0;i<2;i++)$("group"+i).onchange=()=>updateGroups(i)
window.addEventListener("resize",draw)
updateGroups()
setPlaying(!matchMedia("(prefers-reduced-motion: reduce)").matches)
requestAnimationFrame(animate)
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, default=Path("runs/walking.html"))
    args, inputs = walk.parse_inputs(parser)
    page = build(inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
