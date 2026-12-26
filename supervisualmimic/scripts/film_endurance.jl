# julia --project=. scripts/film_endurance.jl old.jls new.jls output.mp4 [clip-index seed]
# The two panels have identical initial conditions, commands and camera scale.
# Use trusted local checkpoints, PHP5, Noto Sans CJK SC and FFmpeg with libx264.
include("film_balance.jl")
include("balance_timing.jl")

struct EnduranceTrack{T} <: AbstractVector{T}
    frames::Vector{T}
    mode::Symbol
    duration::Int
    fall::Union{Nothing,Int}
end
Base.size(t::EnduranceTrack) = size(t.frames)
Base.getindex(t::EnduranceTrack,i::Int) = t.frames[i]

function endurance_frames(p,start,mode,plan,seed)
    reset!(p,start;seed)
    sim = p.sim
    origin = start.qpos
    sn,cs = sincos(SVM._pelvis_yaw(origin))
    stages = fill("站立",plan.stand)
    for (i,walk) in enumerate(plan.walks)
        append!(stages,fill(i==1 ? "前进" : "重新起步",walk))
        append!(stages,fill("停步",plan.stop))
    end
    peak = 0.
    fall = nothing
    frames = NamedTuple[]
    local state
    for (i,stage) in enumerate(stages)
        if isnothing(fall)
            step!(p,Int(stage=="前进" || stage=="重新起步"))
            q = sim_state(sim).qpos
            dx,dy = q[1]-origin[1],q[2]-origin[2]
            side = dy*cs-dx*sn
            peak = max(peak,abs(side))
            if q[3]<origin[3]-BALANCE_RULES.max_height_drop || SVM._pelvis_up(q)<BALANCE_RULES.min_up
                fall = i
            end
            if iseven(i) || i==length(stages) || !isnothing(fall)
                GC.@preserve sim begin
                    xpos = copy(SVM._buffer(sim.data,SVM._DATA.xpos,(3,48)))
                    xmat = copy(SVM._buffer(sim.data,SVM._DATA.xmat,(9,48)))
                end
                state = (;xpos,xmat,x=q[1],y=q[2],progress=dx*cs+dy*sn,side,peak)
            end
        end
        # Two 20 ms steps per output frame. Freeze and mark the first
        # fallen pose, so post-fall sliding cannot look like forward travel.
        if iseven(i) || i==length(stages)
            push!(frames,(;state...,i,stage))
        end
    end
    EnduranceTrack(frames,mode,length(stages),fall)
end

function side_plot!(ctx,track,index,x,limit,color)
    # Same metres per pixel and time axis for both controllers.
    x0,w,y0,h = x+87,525,653,52/limit
    threshold = BALANCE_RULES.max_lateral
    for y in (-threshold,0.,threshold)
        pos = y0-y*h
        rect(ctx,x0,pos,w,1,y==0 ? 0x819bb1 : 0x546d80)
        label(ctx,x+26,pos+5,14,y==0 ? "0 m" : (y>0 ? "+" : "−")*decimal2(abs(y)),0xacc2d0)
    end
    ink(ctx,color)
    ccall((:cairo_set_line_width,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble),ctx,2.5)
    last = isnothing(track.fall) ? index : min(index,cld(track.fall,2))
    ccall((:cairo_move_to,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble),ctx,x0,y0)
    for j in 1:last
        px,py = x0+w*track[j].i/track.duration,y0-h*track[j].side
        ccall((:cairo_line_to,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble),ctx,px,py)
    end
    ccall((:cairo_stroke,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
    px,py = x0+w*track[last].i/track.duration,y0-h*track[last].side
    ccall((:cairo_arc,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble,Cdouble,Cdouble,Cdouble),ctx,px,py,4.5,0,2π)
    ccall((:cairo_fill,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
end

# Specialize the HUD, reusing film_balance's renderer and split-screen cameras.
function balance_hud!(ctx,tracks::Tuple{EnduranceTrack,EnduranceTrack},i)
    navy = 0x10283c
    track = first(tracks)
    cur = track[i]
    rect(ctx,0,0,W,72,navy)
    label(ctx,30,45,25,"SuperVisualMimic.jl",0xffffff)
    title = track.mode==:timing ? "01   /   随机停步后重启" : "02   /   连续行走 20 秒"
    caption(ctx,330,44,21,title,0xabc9d9)
    rect(ctx,682,14,172,44,0x66e2d1)
    caption(ctx,698,43,19,"指令   "*cur.stage,navy)
    label(ctx,902,44,19,"2×",0x9cb8d1)
    label(ctx,991,45,21,decimal2(cur.i/50)*" / "*decimal2(track.duration/50)*" s",0xffffff)
    rect(ctx,0,585,W,H-585,navy)
    limit = max(0.8,maximum(t->last(t).peak,tracks))
    for (k,t) in enumerate(tracks)
        f = t[i]
        x = (k-1)*(W÷2)
        accent = k==1 ? 0xc14c21 : 0x007e75
        light = k==1 ? 0xff995d : 0x63e4d1
        rect(ctx,x+28,96,5,60,accent)
        caption(ctx,x+48,119,23,k==1 ? "上版控制器" : "新版控制器",navy)
        caption(ctx,x+48,154,18,"前移 "*decimal2(f.progress)*" m    峰值横漂 "*decimal2(f.peak)*" m",0x455e71)
        if !isnothing(t.fall) && f.i>=t.fall
            rect(ctx,x+374,94,237,42,0x9d321e)
            caption(ctx,x+387,122,18,decimal2(t.fall/50)*" s   跌倒定格",0xffffff)
        elseif f.peak>BALANCE_RULES.max_lateral
            rect(ctx,x+452,94,159,42,0x9d321e)
            caption(ctx,x+470,122,18,"横漂已超限",0xffffff)
        end
        side_plot!(ctx,t,i,x,limit,light)
        rect(ctx,x,581,W÷2,4,0xb4c8d6)
        rect(ctx,x,581,W÷2*f.i/t.duration,4,accent)
    end
    rect(ctx,W÷2-1,72,2,513,0xacc2d0)
    rect(ctx,W÷2-1,585,2,H-585,0x28455e)
end

function film_endurance(previous,current,output;index=4,seed=2)
    BLAS.set_num_threads(1)
    plans = (timing=timing_plan(index,seed),long=STRESS_PLANS.long)
    dir = joinpath(SVM.asset_root(),"php_g1_npz_split","test")
    paths = filter(x->startswith(basename(x),"low_step__") && endswith(x,".npz"),readdir(dir;join=true))
    length(paths)==6 || error("expected all six PHP5 low steps")
    meta = SVM._metadata(SVM.asset_root())
    start = balance_start(load_clip(paths[index],meta;variant=8),index,seed)
    parts = meshes(meta)
    mkpath(dirname(abspath(output)))
    mktempdir() do dir
        for (mode,plan) in pairs(plans)
            tracks = map((previous,current)) do file
                p = Player(;policy=deserialize(file))
                try
                    t = endurance_frames(p,start,mode,plan,seed)
                    println((;mode,index,seed,plan.walks,file,t.fall,last(t).peak))
                    t
                finally
                    close(p)
                end
            end
            render_balance(joinpath(dir,string(mode)*".mp4"),tracks,parts)
        end
        list = joinpath(dir,"episodes.txt")
        write(list,"file 'timing.mp4'\nfile 'long.mp4'\n")
        run(`ffmpeg -loglevel error -y -f concat -i $list -c copy -movflags +faststart $output`)
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in (3,5) || error("usage: film_endurance.jl old.jls new.jls output.mp4 [clip-index seed]")
    film_endurance(ARGS[1:3]...;index=parse(Int,get(ARGS,4,"4")),seed=parse(Int,get(ARGS,5,"2")))
end
