"""Draw the measured Unitree trajectories directly from the rollout JSON."""
module UnitreePaths

import JSON3

const MODELS = (("g1","G1","#1267bd"), ("h1","H1","#007966"), ("h1_2","H1-2","#c35314"))
const INK = "#192f44"
const MUTED = "#465e73"
const GRID = "#dce5ec"

function tickstep(target)
    unit = 10.0^floor(log10(target))
    return argmin(x -> abs(x-target),unit .* (1,2,2.5,5,10))
end

function offset(y)
    n = round(Int,100y)
    whole,cents = divrem(abs(n),100)
    sign = n < 0 ? "−" : n > 0 ? "+" : ""
    return sign*string(whole)*"."*lpad(cents,2,'0')
end

"""Return a self-contained SVG for the raw and feedback paths, sampled at equal intervals."""
function render(data)
    seconds = round(Int,data.seconds)
    seconds > 0 || throw(ArgumentError("expected a positive duration"))
    runs = map(MODELS) do (id,name,color)
        row = only(r for r in data.robots if string(r.robot) == id)
        length(row.raw) == length(row.feedback) >= 2 || throw(ArgumentError("invalid $id paths"))
        for path in (row.raw,row.feedback)
            all(p -> length(p) == 2 && all(isfinite,p),path) || throw(ArgumentError("invalid $id point"))
        end
        (;name,color,row.raw,row.feedback)
    end

    svg = IOBuffer()
    println(svg,"""<svg xmlns="http://www.w3.org/2000/svg" width="1152" height="780" viewBox="0 0 1152 780" role="img" aria-labelledby="title desc">
    <title id="title">Unitree walking paths over $seconds seconds</title>
    <desc id="desc">Dashed lines show the raw policy. Solid lines show line tracking. The ground plot uses equal scales in metres. The time plot shows lateral displacement in centimetres.</desc>
    <rect width="1152" height="780" fill="white"/>
    <g font-family="Arial, sans-serif" fill="$INK">""")
    function label(x,y,text,size=18;anchor="start",color=INK,bold=false,vertical=false)
        weight = bold ? "bold" : "normal"
        transform = vertical ? " transform=\"rotate(-90 $x $y)\"" : ""
        println(svg,"""<text x="$x" y="$y" text-anchor="$anchor" font-size="$size" font-weight="$weight" fill="$color"$transform>$text</text>""")
    end
    function line(x,y,u,v,color=GRID,width=1.4;dashed=false)
        dash = dashed ? "10 7" : "none"
        println(svg,"""<line x1="$x" y1="$y" x2="$u" y2="$v" stroke="$color" stroke-width="$width" stroke-dasharray="$dash"/>""")
    end
    function dot(x,y,color;hollow=false)
        fill,stroke = hollow ? ("white",color) : (color,"white")
        println(svg,"""<circle cx="$x" cy="$y" r="6.5" fill="$fill" stroke="$stroke" stroke-width="2.5"/>""")
    end
    function curve(points,color;dashed=false)
        coords = join(("$x,$y" for (x,y) in points)," ")
        dash = dashed ? "10 7" : "none"
        println(svg,"""<polyline points="$coords" fill="none" stroke="$color" stroke-width="4" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="$dash"/>""")
    end
    function grid(left,top,right,bottom,X,Y,xticks,yticks,xlabel,ylabel)
        tick(n) = isinteger(n) ? string(Int(n)) : string(round(n;digits=5))
        for x in xticks
            line(X(x),top,X(x),bottom)
            label(X(x),bottom+26,tick(x);anchor="middle",color=MUTED)
        end
        for y in yticks
            line(left,Y(y),right,Y(y),iszero(y) ? "#94a8b9" : GRID)
            label(left-12,Y(y)+6,tick(y);anchor="end",color=MUTED)
        end
        println(svg,"""<rect x="$left" y="$top" width="$(right-left)" height="$(bottom-top)" fill="none" stroke="#bcccd9" stroke-width="1.4"/>""")
        label((left+right)/2,bottom+59,xlabel,19;anchor="middle")
        label(left-57,(top+bottom)/2,ylabel,19;anchor="middle",vertical=true)
    end

    label(36,52,"Unitree walking paths over $seconds s",32;bold=true)
    for (i,r) in pairs(runs)
        x = 775+115(i-1)
        dot(x,43,r.color)
        label(x+15,50,r.name,20;bold=true)
    end
    line(36,78,1116,78)
    line(650,108,650,736)
    label(36,122,"Ground tracks",22;bold=true)
    line(232,115,280,115,MUTED,4;dashed=true)
    label(290,122,"Raw")
    line(384,115,432,115,MUTED,4)
    label(442,122,"Line tracking")

    # A single scale preserves direction and curvature on the ground plane.
    bounds(i) = extrema(p[i] for r in runs for path in (r.raw,r.feedback) for p in path)
    xl,xh = bounds(1)
    yl,yh = bounds(2)
    span = 1.12 * max(xh-xl,yh-yl,1.0)
    left,low = (xl+xh-span)/2,(yl+yh-span)/2
    step = tickstep(span/7)
    ticks(a) = (ceil(Int,a/step):floor(Int,(a+span)/step)) .* step
    px(x) = round(x;digits=2)
    X(x) = px(88+528*(x-left)/span)
    Y(y) = px(678-528*(y-low)/span)
    grid(88,150,616,678,X,Y,ticks(left),ticks(low),"Forward x (m)","Lateral y (m)")
    for kind in (:raw,:feedback), r in runs
        curve([(X(x),Y(y)) for (x,y) in r[kind]],r.color;dashed=kind === :raw)
    end
    # The tracked paths nearly coincide. Draw all their endpoints on top.
    for kind in (:raw,:feedback), r in runs
        x,y = last(r[kind])
        dot(X(x),Y(y),r.color;hollow=kind === :raw)
    end
    dot(X(0),Y(0),INK)

    # Plot feedback y against time separately so small offsets remain visible.
    label(685,122,"Lateral offset during line tracking",22;bold=true)
    y0,y1 = extrema(100p[2] for r in runs for p in r.feedback)
    dy = tickstep(max(y1-y0,10.0)/4)
    lo,hi = floor(y0/dy-0.1)*dy,ceil(y1/dy+0.1)*dy
    time(t) = px(743+373t/seconds)
    residual(y) = px(364-214*(y-lo)/(hi-lo))
    grid(743,150,1116,364,time,residual,range(0,seconds;length=5),lo:dy:hi,"Time (s)","Lateral y (cm)")
    for r in runs
        ts = range(0,seconds;length=length(r.feedback))
        points = [(time(t),residual(100p[2])) for (t,p) in zip(ts,r.feedback)]
        curve(points,r.color)
        dot(last(points)...,r.color)
    end

    label(685,495,"Final lateral offset (m)",22;bold=true)
    label(685,542,"Robot";color=MUTED)
    label(933,542,"Raw";anchor="end",color=MUTED)
    label(1116,542,"Line tracking";anchor="end",color=MUTED)
    line(685,558,1116,558)
    for (i,r) in pairs(runs)
        y = 596+59(i-1)
        dot(693,y-7,r.color)
        label(710,y,r.name,20;bold=true)
        label(933,y,offset(last(r.raw)[2]),21;anchor="end")
        label(1116,y,offset(last(r.feedback)[2]),21;anchor="end",bold=true)
        line(685,y+21,1116,y+21)
    end
    println(svg,"</g>\n</svg>")
    return String(take!(svg))
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: paths.jl INPUT.json OUTPUT.svg")
    write(ARGS[2],render(JSON3.read(read(ARGS[1],String))))
end

end
