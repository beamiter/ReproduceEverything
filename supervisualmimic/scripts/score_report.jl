# julia --project=. scripts/score_report.jl runs/out.html official=results/php5/official ours=results/php5/ours
using JSON3

_escape(x) = replace(string(x), '&'=>"&amp;", '<'=>"&lt;", '>'=>"&gt;", '"'=>"&quot;", '\''=>"&#39;")
_num(x) = string(round(x;digits=3))
_iter(i) = i == 0 ? "独立权重" : "迭代 $i"

function load_scores(label,dir)
    s = JSON3.read(read(joinpath(dir,"summary.json")))
    s.score == "crossed_all_on_feet" && !isempty(s.snapshots) ||
        error("unsupported or empty summary in $dir")
    runs = NamedTuple[]
    names = nothing
    for snapshot in sort(collect(s.snapshots);by=x->x.iteration,rev=true)
        it = snapshot.iteration
        pair = map(("clock","commander")) do mode
            file = joinpath(dir,"it$(it)_$mode.json")
            r = JSON3.read(read(file))
            all(k->r[k]==s[k],(:set,:variant,:seed,:dataset,:prefix,:clips)) &&
                r.iteration == it && r.mode == mode && length(r.per_clip) == s.clips &&
                snapshot[mode] == r.crossed_all_on_feet ==
                    count(x->x.crossed_all_on_feet,values(r.per_clip)) ||
                error("score metadata or counts disagree with summary in $file")
            clips = Set(keys(r.per_clip))
            isnothing(names) && (names = clips)
            names == clips || error("clip names disagree in $file")
            r
        end
        clock,commander = pair
        clock.policy_sha256 == commander.policy_sha256 || error("different policies for iteration $it")
        push!(runs,(;it,clock,commander))
    end
    (;label,summary=s,runs)
end

const REPORT_HEAD = raw"""
<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SuperVisualMimic · 越障评测</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1180px;padding:30px 4% 80px;color:#162e3b;background:#f2f6f7;font:15px/1.6 system-ui,sans-serif}
h1,h2,p{margin:0 0 9px}h1{font-size:clamp(26px,5vw,38px);letter-spacing:-.02em}
small,p,footer{color:#486171}small{display:block}header>strong{color:#006c62;letter-spacing:.13em}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,235px),1fr));gap:12px;margin:20px 0}
article,section{background:white;border:1px solid #d8e2e6;border-radius:13px;overflow:hidden}
article{padding:16px;overflow-wrap:anywhere}article b{font-size:25px;color:#006c62}
summary{cursor:pointer;color:#075b73}nav{display:flex;flex-wrap:wrap;align-items:center;gap:9px;margin:21px 0}
select,input{border:1px solid #b5c7ce;border-radius:8px;padding:8px;background:white;color:inherit;font:inherit;max-width:100%}
input{flex:1;min-width:145px}section{margin:15px 0}h2{font-size:16px;padding:13px 15px;margin:0;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:10px;border-top:1px solid #e5edef}th{font-weight:500;background:#eaf1f4;color:#385568}
td:first-child{max-width:190px;overflow-wrap:anywhere}td strong{display:block}tbody tr:hover{background:#f8fbfc}
.ok,.bad,.warn{font-weight:650}.ok{color:#006c58}.bad{color:#ab2f37}.warn{color:#985110}
[hidden]{display:none!important}footer{font-size:13px}
@media(max-width:820px){
thead{display:none}table,tbody{display:block}tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));border-top:1px solid #d8e2e6;padding:5px}
td{display:block;border:0;padding:6px 10px}td:before{display:block;content:attr(data-title);color:#567180;font-size:12px}
}
</style>
<header><strong>SUPERVISUALMIMIC · G1</strong><h1>越障与终点表现</h1>
<p>每组独立计分。越障得分只统计越过全部障碍且终态高度和倾斜符合参考的片段。无障碍片段不计入分母。到达终点另行判定。</p>
<p>不同子集、地形版本和种子的总分不可合并。单个权重的得分只取两种控制模式的平均值。多权重取最近至多四个快照的平均值。</p></header>
<div class="grid">
"""

function score_card(io,source)
    s,runs = source.summary,source.runs
    subset = isempty(s.prefix) ? "全部片段" : "前缀 "*s.prefix
    n = first(runs).clock.clips_with_obstacles
    window = length(runs)==1 ? "单个权重" : "共 $(length(runs)) 个快照，计分迭代 $(join(s.final_over,", "))"
    println(io,"<article><strong>$(_escape(source.label))</strong>",
        "<small>$(_escape(s.set)) · 地形 $(s.variant) · 种子 $(s.seed)</small>",
        "<small>$(_escape(subset)) · $(s.clips) 条</small>",
        "<b>",n==0 ? "无障碍片段" : "$(_num(s.final)) / $n","</b>　越障得分",
        "<small>$(_escape(window))</small><details><summary>各权重成绩与指纹</summary>",
        "<small>数据 $(_escape(first(s.dataset,12)))</small>")
    for r in runs
        println(io,"<small>$(_iter(r.it)) · 时钟 $(r.clock.crossed_all_on_feet)/$n · 路线 $(r.commander.crossed_all_on_feet)/$n",
                " · 权重 $(_escape(first(r.clock.policy_sha256,12)))</small>")
    end
    println(io,"</details></article>")
end

function score_row(io,label,it,latest,r)
    mode = r.mode == "clock" ? "时钟" : "路线"
    kind = r.obstacles == 0 ? "" : r.crossed_all_on_feet ? "ok" : "bad"
    crossed = r.obstacles == 0 ? "无障碍" : "$(r.crossed)/$(r.obstacles) " *
              (r.crossed_all_on_feet ? "得分" : r.crossed_all ? "终态失准" : "未越完")
    cause = get(Dict("height"=>"高度","tilt"=>"倾斜","both"=>"高度与倾斜"),r.first_stray_cause,"")
    stray = r.strayed ? "第 $(r.first_stray) 步 · $cause" : "未偏离"
    state = r.lost ? "终态失准" : r.recovered ? "已恢复" : "保持"
    finish = !r.finished ? "参考未走完" : r.failed ? "未达标" : "达标"
    issue = r.failed || r.strayed || (r.obstacles > 0 && !r.crossed_all_on_feet)
    println(io,"<tr data-mode='$(_escape(r.mode))' data-latest='$latest' data-issue='$issue'>",
        "<td data-title='策略'><strong>$(_escape(label))</strong><small>$(_iter(it))</small></td>",
        "<td data-title='控制'>$mode<small>$(r.steps) 步</small></td>",
        "<td data-title='越障' class='$kind'>$crossed</td>",
        "<td data-title='首次偏离'>$stray<small>偏离 $(round(100*r.stray_share;digits=1))%</small></td>",
        "<td data-title='姿态' class='",r.lost ? "bad" : r.recovered ? "warn" : "ok","'>$state</td>",
        "<td data-title='终点距离'>$(_num(r.distance)) m<small class='",r.failed ? "bad" : "ok","'>$finish</small></td></tr>")
end

const CONTROLS = raw"""
</div><h2 style="padding-left:0">逐条回放诊断</h2>
<p>时钟按录制时间推进，路线按机器人位置和朝向推进。首次偏离按控制步计数。恢复表示终态重新符合参考姿态，仍可能错过终点。</p>
<nav hidden id="filters">
<select aria-label="片段" id="group"><option value="low">低台阶</option><option value="all">全部片段</option><option value="issue">偏离或失败</option></select>
<select aria-label="控制模式" id="mode"><option value="">两种模式</option><option value="clock">时钟</option><option value="commander">路线</option></select>
<select aria-label="权重范围" id="version"><option value="true">各组最新权重</option><option value="">全部权重</option></select>
<input type="search" aria-label="搜索片段" id="query" placeholder="按片段名称搜索"><span id="count" aria-live="polite"></span>
</nav>
"""
const REPORT_END = raw"""
<footer>闭环控制步长 20 ms。高度误差超过 0.25 m 或竖直投影重力误差超过 0.8 即偏离。终点达标要求走完参考、终态未偏离并且水平距离小于 0.5 m。距离显示至毫米，判定使用原始精度。筛选只影响明细。</footer>
<script>
const el=id=>document.getElementById(id), sections=[...document.querySelectorAll('section')];
el('filters').hidden=false;
if(!sections.some(s=>s.dataset.low==='true')) el('group').value='all';
function filter(){
 let shown=0;
 for(const s of sections){
  const group=el('group').value, mode=el('mode').value, version=el('version').value;
  const match=s.querySelector('h2').textContent.toLowerCase().includes(el('query').value.trim().toLowerCase());
  let any=false;
  for(const row of s.querySelectorAll('tbody tr')){
   const d=row.dataset;
   row.hidden=!match || (group==='low' && s.dataset.low!=='true') || (group==='issue' && d.issue!=='true') ||
              (mode && d.mode!==mode) || (version && d.latest!==version);
   if(!row.hidden) any=true;
  }
  s.hidden=!any;
  if(any) shown++;
 }
 el('count').textContent=shown+' 条片段';
}
el('filters').addEventListener('input',filter);filter();
</script></html>
"""

function score_report(output,args)
    sources = map(args) do arg
        parts = split(arg,'=';limit=2)
        length(parts)==2 && all(!isempty,parts) || error("expected label=directory")
        load_scores(parts...)
    end
    allunique(s.label for s in sources) || error("duplicate report labels")
    byclip = Dict{Tuple{String,Int,Int,String},IOBuffer}()
    for source in sources
        s = source.summary
        for (index,run) in enumerate(source.runs), mode in (run.clock,run.commander), r in values(mode.per_clip)
            key = (s.set,s.variant,s.seed,r.name)
            io = get!(IOBuffer,byclip,key)
            score_row(io,source.label,run.it,index==1,r)
        end
    end
    mkpath(dirname(abspath(output)))
    open(output,"w") do io
        println(io,REPORT_HEAD)
        foreach(s->score_card(io,s),sources)
        println(io,CONTROLS)
        for key in sort(collect(keys(byclip)))
            set,variant,seed,name = key
            low = startswith(name,"low_step")
            println(io,"<section data-low='$low'><h2>$(_escape(name))",
                "<small>$(_escape(set)) · 地形 $variant · 种子 $seed</small></h2>",
                "<table><thead><tr><th>策略</th><th>控制</th><th>越障</th><th>首次偏离</th><th>姿态</th><th>终点距离</th></tr></thead><tbody>")
            write(io,take!(byclip[key]))
            println(io,"</tbody></table></section>")
        end
        println(io,REPORT_END)
    end
    println("已生成 $(output)，共 $(length(byclip)) 条片段。")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)>=2 || error("usage: score_report.jl output.html label=directory ...")
    score_report(first(ARGS),ARGS[2:end])
end
