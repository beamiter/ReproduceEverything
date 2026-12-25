# julia -t 2 --project=. scripts/balance_eval.jl runs/php5/vision.jls runs/balance.json 3
# PHP5 low steps without obstacles. All six recordings share almost the
# same initial pose. Seed 1 preserves it, later seeds perturb it per clip.
using SuperVisualMimic, JSON3, SHA, Serialization, Random, LinearAlgebra
using Statistics: mean
const BalanceSVM = SuperVisualMimic

const BALANCE_RULES = (
    max_height_drop=0.25, min_up=0.5, max_stand_drift=0.25, max_end_speed=0.20,
    min_forward=0.50, max_lateral=0.50, min_steps=4, min_lift=0.010,
    max_landing_gap=0.002, min_step_progress=0.020,
)
const BALANCE_NOISE = (linear=0.08,angular=0.08,joint=0.005)

function balance_start(clip,index,seed)
    q,v = copy(clip.qpos),copy(clip.qvel)
    if seed > 1
        rng = Xoshiro(6*(seed-2)+index)
        noise(n,amplitude) = (2 .* rand(rng,n) .- 1) .* amplitude
        v[1:2] .+= noise(2,BALANCE_NOISE.linear)
        v[4:6] .+= noise(3,BALANCE_NOISE.angular)
        q[8:36] .+= noise(29,BALANCE_NOISE.joint)
    end
    (;qpos=q,qvel=v,boxes=empty(clip.boxes))
end

# Geometry IDs in simulator.jl's digest-checked MJB. The floor is geom 0.
# Minimum signed distance across all seven foot capsules catches toe support.
# Read the ankle's progress in the initial heading, never infer footfalls from
# commands, gait phase, or the reference.
function foot_samples(s,forward)
    S = BalanceSVM
    S._checkopen(s)
    GC.@preserve s begin
        xpos = S._buffer(s.data,S._DATA.xpos,(3,48))
        distance = S._mj(s,:mj_geomDistance)
        function sample(body,geoms)
            gap = minimum(geoms) do geom
                ccall(distance,Cdouble,(Ptr{Cvoid},Ptr{Cvoid},Cint,Cint,Cdouble,Ptr{Cdouble}),
                      s.model,s.data,0,geom,1.0,C_NULL)
            end
            x = forward[1]*xpos[1,body+1] + forward[2]*xpos[2,body+1]
            (;x,gap)
        end
        return (sample(8,6:12),sample(14,17:23))
    end
end

mutable struct Strides
    support::Vector{Float64}
    lifted::BitVector
    last::Int
    placements::Vector{Int}
end
Strides(feet) = Strides([f.x for f in feet],falses(2),0,[0,0])

function observe_stride!(g,feet)
    rules = BALANCE_RULES
    for i in 1:2
        foot = feet[i]
        if foot.gap <= rules.max_landing_gap
            if g.lifted[i] && foot.x-g.support[i] >= rules.min_step_progress && i != g.last
                g.placements[i] += 1
                g.last = i
            end
            g.lifted[i] = false
            g.support[i] = foot.x
        elseif foot.gap >= rules.min_lift && feet[3-i].gap <= rules.max_landing_gap
            g.lifted[i] = true
        end
    end
end

function balance_pass(mode,fall,drift,forward,lateral,end_speed,steps)
    r = BALANCE_RULES
    isnothing(fall) && end_speed <= r.max_end_speed || return false
    mode == :stand && return drift <= r.max_stand_drift
    forward >= r.min_forward && lateral <= r.max_lateral && steps >= r.min_steps
end

function balance_trial!(p,start,mode,seed)
    mode in (:stand,:walk) || throw(ArgumentError("expected stand or walk"))
    reset!(p,start;seed)
    yaw = BalanceSVM._pelvis_yaw(start.qpos)
    heading = (cos(yaw),sin(yaw))
    drift = lateral = progress = walk_start = 0.0
    low,up_min = start.qpos[3],1.0
    speeds = Float64[]
    fall = cause = nothing
    gait = Strides(foot_samples(p.sim,heading))
    for t in 1:(mode == :stand ? 500 : 400)
        walking = mode == :walk && 51 <= t <= 300
        step!(p,walking ? 1 : 0)
        q,v = sim_state(p.sim)
        push!(speeds,hypot(v[1],v[2]))
        dx,dy = q[1]-start.qpos[1],q[2]-start.qpos[2]
        along = dx*heading[1] + dy*heading[2]
        lateral = max(lateral,abs(dy*heading[1]-dx*heading[2]))
        drift = max(drift,hypot(dx,dy))
        low = min(low,q[3])
        up = BalanceSVM._pelvis_up(q)
        up_min = min(up_min,up)
        if mode == :walk && t == 50
            walk_start = along
            gait = Strides(foot_samples(p.sim,heading))
        elseif walking
            progress = along-walk_start
            observe_stride!(gait,foot_samples(p.sim,heading))
        end
        if q[3] < start.qpos[3]-BALANCE_RULES.max_height_drop || up < BALANCE_RULES.min_up
            fall = t
            cause = up < BALANCE_RULES.min_up ? :tilt : :height
            break
        end
    end
    # On a fall, end_speed describes the half second leading up to that fall.
    end_speed = mean(speeds[max(1,end-24):end])
    left,right = gait.placements
    passed = balance_pass(mode,fall,drift,progress,lateral,end_speed,left+right)
    (;mode,seed,passed,steps=length(speeds),fall,fall_cause=cause,
      fall_s=isnothing(fall) ? nothing : fall*p.sim.meta.control_dt,
      min_height=low,min_up=up_min,max_drift=drift,max_lateral=lateral,
      forward=progress,left,right,end_speed)
end

function balance_stats(rows)
    isempty(rows) && return nothing
    (;episodes=length(rows),passed=count(r->r.passed,rows),
      falls=count(r->!isnothing(r.fall),rows),mean_forward=mean(r.forward for r in rows),
      mean_end_speed=mean(r.end_speed for r in rows),
      mean_alternating_steps=mean(r.left+r.right for r in rows),
      max_drift=maximum(r.max_drift for r in rows),max_lateral=maximum(r.max_lateral for r in rows))
end

function balance_trials(trial!,file,output,seeds,modes;with_index=false,prepare=identity)
    seeds > 0 || throw(ArgumentError("seed count must be positive"))
    ispath(output) && samefile(file,output) && throw(ArgumentError("choose a separate output file"))
    policy,policy_sha256 = open(file) do io
        (endswith(lowercase(file),".json") ? load_gait(io) : deserialize(io)), bytes2hex(sha256(seekstart(io)))
    end
    policy = prepare(policy)
    dir = joinpath(BalanceSVM.asset_root(),"php_g1_npz_split","test")
    paths = filter(x->startswith(basename(x),"low_step__") && endswith(x,".npz"),
                   readdir(dir;join=true))
    length(paths)==6 || error("expected all six PHP5 low steps")
    trials = [(i,seed,mode) for seed in 1:seeds for i in eachindex(paths) for mode in modes]
    rows = Vector{NamedTuple}(undef,length(trials))
    jobs = Channel{Int}(length(trials))
    foreach(i->put!(jobs,i),eachindex(trials))
    close(jobs)
    @sync for _ in 1:min(Threads.nthreads(),length(trials))
        Threads.@spawn begin
            p = Player(;policy=deepcopy(policy))
            try
                clips = [load_clip(path,p.sim.meta;variant=8) for path in paths]
                for j in jobs
                    i,seed,mode = trials[j]
                    clip = clips[i]
                    start = balance_start(clip,i,seed)
                    result = with_index ? trial!(p,start,mode,seed,i) : trial!(p,start,mode,seed)
                    rows[j] = (;clip.name,result...)
                end
            finally
                close(p)
            end
        end
    end
    policy_sha256,rows
end

function balance_eval(file,output,seeds=1;selection=:both)
    selection in (:both,:stand,:walk) || throw(ArgumentError("expected both, stand, or walk"))
    modes = selection == :both ? (:stand,:walk) : (selection,)
    policy_sha256,rows = balance_trials(balance_trial!,file,output,seeds,modes)
    stand,walk = map(mode->balance_stats(filter(r->r.mode == mode,rows)),(:stand,:walk))
    report = (;policy_sha256,seeds,rules=BALANCE_RULES,perturbations=BALANCE_NOISE,stand,walk,rows)
    mkpath(dirname(abspath(output)))
    write(output,JSON3.write(report)*"\n")
    println(JSON3.write((;stand,walk)))
    report
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in 2:4 || error("usage: balance_eval.jl gait.json|trusted-policy.jls output.json [seed-count] [both|stand|walk]")
    BLAS.set_num_threads(1)
    balance_eval(ARGS[1],ARGS[2],parse(Int,get(ARGS,3,"1")); selection=Symbol(get(ARGS,4,"both")))
end
