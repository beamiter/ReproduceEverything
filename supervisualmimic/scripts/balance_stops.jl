# julia --project=. scripts/balance_stops.jl runs/gait.jls runs/stops.json 22 31
isdefined(@__MODULE__,:WALK_DURATIONS) || include("balance_timing.jl")

const EXTRA_STAND = 150

# Observe the position at each walk-to-stop command. This lets the extra
# three seconds use the same drift origin as the original two-second stop.
mutable struct StopProbe{P}
    player::P
    sim::Simulator
    walking::Bool
    origin::NTuple{2,Float64}
end
StopProbe(p) = StopProbe(p,p.sim,false,(0.,0.))

function BalanceSVM.reset!(p::StopProbe,start;seed)
    p.walking = false
    reset!(p.player,start;seed)
end

function BalanceSVM.step!(p::StopProbe,command)
    if p.walking && command==0
        q = sim_state(p.sim).qpos
        p.origin = (q[1],q[2])
    end
    p.walking = command==1
    step!(p.player,command)
end

function stop_fall(plan,step)
    isnothing(step) && return (fall_phase=nothing,fall_step=nothing)
    durations = (stand=plan.stand,walk1=plan.walks[1],stop1=plan.stop,
                 walk2=plan.walks[2],stop2=plan.stop,extension=EXTRA_STAND)
    for (phase,n) in pairs(durations)
        1 <= step <= n && return (fall_phase=phase,fall_step=step)
        step -= n
    end
    throw(ArgumentError("fall outside the planned episode"))
end

function extend_stop!(p,start,row)
    r = BALANCE_RULES
    q0 = start.qpos
    sn,cs = sincos(BalanceSVM._pelvis_yaw(q0))
    stop_drift = last(row.segments).stop_drift
    max_lateral = row.max_lateral
    speeds = Float64[]
    fall = cause = nothing
    for t in 1:EXTRA_STAND
        step!(p,0)
        q,v = sim_state(p.sim)
        push!(speeds,hypot(v[1],v[2]))
        stop_drift = max(stop_drift,hypot(q[1]-p.origin[1],q[2]-p.origin[2]))
        max_lateral = max(max_lateral,abs((q[2]-q0[2])*cs-(q[1]-q0[1])*sn))
        up = BalanceSVM._pelvis_up(q)
        if q[3] < q0[3]-r.max_height_drop || up < r.min_up
            fall = row.steps+t
            cause = up < r.min_up ? :tilt : :height
            break
        end
    end
    end_speed = mean(speeds[max(1,end-24):end])
    (;steps=length(speeds),fall,fall_cause=cause,stop_drift,max_lateral,end_speed)
end

function stop_result(plan,row,extension)
    r = BALANCE_RULES
    # Late recovery cannot turn a failure at the original deadline into a pass.
    extended_passed = row.passed && !isnothing(extension) && isnothing(extension.fall) &&
        extension.stop_drift<=r.max_stand_drift && extension.end_speed<=r.max_end_speed &&
        extension.max_lateral<=r.max_lateral
    phase = stop_fall(plan,isnothing(extension) ? row.fall : extension.fall)
    (;plan.walks,row...,phase...,extended_passed,extension)
end

function stop_trial!(p,start,mode,seed,i)
    plan = timing_plan(i,seed)
    probe = StopProbe(p)
    row = stress_trial!(probe,start,mode,seed;plan)
    extension = isnothing(row.fall) ? extend_stop!(probe,start,row) : nothing
    stop_result(plan,row,extension)
end

function stop_stats(rows)
    phases = (:stand,:walk1,:stop1,:walk2,:stop2,:extension)
    falls_by_phase = (;(k=>count(r->r.fall_phase==k,rows) for k in phases)...)
    (;episodes=length(rows),passed=count(r->r.passed,rows),
      extended_passed=count(r->r.extended_passed,rows),falls_by_phase)
end

function balance_stops(file,output,seeds=22:31)
    seeds isa UnitRange{Int} && !isempty(seeds) && first(seeds)>1 ||
        throw(ArgumentError("choose a nonempty range of perturbed seeds"))
    policy_sha256,rows = balance_trials(file,output,last(seeds),(:timing,);with_index=true) do p,start,mode,seed,i
        seed in seeds || return (;seed)  # Skip simulation for seeds outside this range.
        stop_trial!(p,start,mode,seed,i)
    end
    filter!(r->r.seed in seeds,rows)
    stats = stop_stats(rows)
    schedule = (;STRESS_PLANS.restart.stand,STRESS_PLANS.restart.stop,extra_stand=EXTRA_STAND,
                min_walk=first(WALK_DURATIONS),max_walk=last(WALK_DURATIONS))
    report = (;policy_sha256,first_seed=first(seeds),last_seed=last(seeds),
              rules=BALANCE_RULES,perturbations=BALANCE_NOISE,schedule,stats,rows)
    mkpath(dirname(abspath(output)))
    write(output,JSON3.write(report)*"\n")
    println(JSON3.write(stats))
    report
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in (2,4) || error("usage: balance_stops.jl gait.json|trusted-policy.jls output.json [first-seed last-seed]")
    BLAS.set_num_threads(1)
    seeds = length(ARGS)==4 ? (parse(Int,ARGS[3]):parse(Int,ARGS[4])) : (22:31)
    balance_stops(ARGS[1],ARGS[2],seeds)
end
