# Offline results page, optionally with both locally rendered MP4s embedded.
using JSON3, Base64
html(x) = replace(string(x), '&'=>"&amp;", '<'=>"&lt;", '>'=>"&gt;", '"'=>"&quot;")
metres(v) = round(v;digits=3)
function report(dir, out, videos)
    readjson(file) = JSON3.read(read(joinpath(dir, file)))
    groups = [readjson("singles.json"), readjson("courses.json")]
    parity = readjson("parity.json")
    rows = [r for g in groups for r in g.results]
    @assert length(rows) == length(unique(r.name for r in rows)) == 185
    for g in groups
        rs, s = g.results, g.stats
        @assert s.mode == "commander" && s.seed == 1 && s.variant == 8
        @assert count(r->r.complete,rs) == s.complete && count(r->r.demo_ok,rs) == s.demo_ok
        @assert sum(r.steps for r in rs) == s.steps && length(rs) == s.episodes
        @assert sum(r.crossed for r in rs) == s.crossed && sum(r.obstacles for r in rs) == s.obstacles
        @assert all(r->r.complete == (r.demo_ok && r.crossed == r.obstacles),rs)
    end
    n = count(r->r.complete,rows)
    mkpath(dirname(abspath(out)))
    open(out,"w") do io
        println(io,"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>SuperVisualMimic.jl · G1 闭环评测</title>
        <style>
        *{box-sizing:border-box}body{font:16px/1.65 system-ui,sans-serif;background:#f6f8fb;color:#132c41;margin:0}
        main{max-width:1090px;margin:auto;padding:40px 4%}h1{font-size:clamp(26px,5vw,48px);margin:.1em 0}
        small{letter-spacing:.09em;color:#166861;font-weight:700}h2{margin-top:2em}p{color:#475f72}
        .banner{background:#112c42;color:white;border-radius:12px;padding:25px 5%;border-left:6px solid #f58238}
        strong{font:700 2.4rem/1.5 system-ui;color:#68e5d6}
        .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:20px}
        video{width:100%;border-radius:8px}figure{margin:0}figcaption{padding-top:5px}
        .scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;background:white;font-variant-numeric:tabular-nums}
        th,td{padding:9px;border-bottom:1px solid #e2e9ef;white-space:nowrap}th{background:#e2eaf2}
        td:first-child,th:first-child{text-align:left}.miss{background:#fff1e5;color:#803100}
        summary{padding:12px 0;cursor:pointer;color:#12645e;font-weight:700}code{font-size:.88em}
        </style><main><small>JULIA 1.12.6　/　MUJOCO 3.16.0　/　UNITREE G1</small>
        <h1>SuperVisualMimic.jl</h1><p>官方视觉权重 · Parkour16 保留路线 · 地形变体 8 · 路线指令模式 · 延迟种子 1</p>
        <div class="banner"><strong>$n / 185</strong>　条路线通过全部障碍并满足终点判定<br>
        共 $(sum(r.steps for r in rows)) 个控制步，穿越 $(sum(r.crossed for r in rows)) / $(sum(r.obstacles for r in rows)) 个障碍。</div>
        <p>每条路线只运行一次。终点平面误差需小于 1 米，骨盆高度误差需小于 0.25 米。第 269 号路线额外检查翻滚恢复。中途跌倒后仍可能完成路线。该统计只反映官网演示权重在本次测试中的表现。</p>
        <div class="scroll"><table><tr><th>路线</th><th>演示判定通过</th><th>同时跨过全部障碍</th><th>控制步</th></tr>""")
        for (label,g) in zip(("单障碍","组合障碍"),groups)
            s = g.stats
            println(io,"<tr><td>$label</td><td>$(s.demo_ok) / $(s.episodes)</td><td>$(s.complete) / $(s.episodes)</td><td>$(s.steps)</td></tr>")
        end
        println(io,"</table></div>")
        if length(videos) == 2
            println(io,"<h2>两次撑越回放</h2><div class='grid'>")
            for (file,caption) in zip(videos,("1.0 秒助跑片段 · 越过 76 厘米高箱","0.5 秒助跑片段 · 滑落后起身完成路线"))
                println(io,"<figure><video controls preload='metadata' playsinline src='data:video/mp4;base64,$(base64encode(read(file)))'></video><figcaption>$caption</figcaption></figure>")
            end
            println(io,"</div><p>右上角是实际送入策略的深度图，较画面延迟 60 或 80 毫秒。画面和数据来自同一次仿真。</p>")
        end
        println(io,"""<h2>数值对照</h2><p>五组官方样例中，Julia 与 ONNX Runtime 的动作最大绝对误差为 $(parity.onnx)，与官网干净深度图的最大误差为 $(parity.depth)。给定相同动作，单步广义位置最大误差为 $(parity.physics)。指令与路径帧匹配 $(parity.matched) / $(parity.total) 步。</p>
        <h2>逐条路线</h2><p>按完成情况和终点平面误差排序。高度为世界坐标下的骨盆高度，翻滚动作会主动降低骨盆。</p>""")
        for (ok,label) in ((false,"未完成"),(true,"已完成"))
            subset = sort(filter(r->r.complete==ok,rows); by=r->-r.distance)
            println(io,"""<details $(ok ? "" : "open")><summary>$label · $(length(subset)) 条</summary><div class="scroll"><table>
            <tr><th>路线名</th><th>过障</th><th>平面误差 m</th><th>高度误差 m</th><th>最低骨盆 m</th><th>步数</th></tr>""")
            for r in subset
                println(io,"<tr class='$(ok ? "" : "miss")'><td><code>$(html(r.name))</code></td><td>$(r.crossed)/$(r.obstacles)</td><td>$(metres(r.distance))</td><td>$(metres(r.height))</td><td>$(metres(r.lowest))</td><td>$(r.steps)</td></tr>")
            end
            println(io,"</table></div></details>")
        end
        println(io,"</main></html>")
    end
end
length(ARGS) in (0,2,4) || error("usage: report.jl [result_dir output.html [vault.mp4 recovery.mp4]]")
report(get(ARGS,1,joinpath(@__DIR__,"..","results")),get(ARGS,2,"runs/report.html"),ARGS[3:end])
