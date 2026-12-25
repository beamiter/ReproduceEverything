# julia -t 2 --project=. scripts/balance_stress.jl runs/flat/vision.jls runs/stress.json 1
# Stress tests on the same six held-out starts as balance_eval.jl. The policy
# gets a command at each step, never the schedule or remaining walking time.
isdefined(@__MODULE__,:BalanceSVM) || include("balance_eval.jl")

# Durations are control periods of 20 ms. Each walk is followed by a stop.
const STRESS_PLANS = (
    direct=(stand=0, walks=(250,), stop=100, side_speed=0.0),
    restart=(stand=50, walks=(250,250), stop=100, side_speed=0.0),
    long=(stand=50, walks=(1000,), stop=100, side_speed=0.0),
    left=(stand=0, walks=(250,), stop=100, side_speed=0.20),
    right=(stand=0, walks=(250,), stop=100, side_speed=-0.20),
)

function stress_start(start,side_speed,heading)
    # Add lateral velocity in the initial pelvis heading, retaining the
    # initial-condition noise for paired left/right trials. No force injection.
    v = copy(start.qvel)
    v[1] -= heading[2]*side_speed
    v[2] += heading[1]*side_speed
    (;start...,qvel=v)
end

function stress_pass(duration,forward,placements,stop_drift,end_speed)
    r = BALANCE_RULES
    # The standard test requires 0.50 m and four alternating placements in
    # 250 periods. A 20 s walk must sustain that pace rather than coast.
    forward >= r.min_forward * duration / 250 &&
        placements >= cld(r.min_steps * duration,250) &&
        stop_drift <= r.max_stand_drift && end_speed <= r.max_end_speed
end

function stress_trial!(p,start,mode,seed;plan=STRESS_PLANS[mode])
    yaw = BalanceSVM._pelvis_yaw(start.qpos)
    heading = (cos(yaw),sin(yaw))
    reset!(p,stress_start(start,plan.side_speed,heading);seed)
    origin = start.qpos
    q = origin
    min_height,min_up = q[3],1.0
    drift = lateral = warmup_drift = 0.0
    speeds = Float64[]
    segments = NamedTuple[]
    fall = cause = nothing
    progress(x) = (x[1]-origin[1])*heading[1] + (x[2]-origin[2])*heading[2]
    distance(a,b) = hypot(a[1]-b[1],a[2]-b[2])
    function advance!(command)
        step!(p,command)
        q,v = sim_state(p.sim)
        push!(speeds,hypot(v[1],v[2]))
        drift = max(drift,distance(q,origin))
        lateral = max(lateral,abs((q[2]-origin[2])*heading[1]-(q[1]-origin[1])*heading[2]))
        min_height = min(min_height,q[3])
        up = BalanceSVM._pelvis_up(q)
        min_up = min(min_up,up)
        if q[3] < origin[3]-BALANCE_RULES.max_height_drop || up < BALANCE_RULES.min_up
            fall = length(speeds)
            cause = up < BALANCE_RULES.min_up ? :tilt : :height
        end
        isnothing(fall)
    end
    for _ in 1:plan.stand
        advance!(0) || break
        warmup_drift = drift
    end
    for duration in plan.walks
        isnothing(fall) || break
        gait = Strides(foot_samples(p.sim,heading))
        before = progress(q)
        for _ in 1:duration
            advance!(1) || break
            observe_stride!(gait,foot_samples(p.sim,heading))
        end
        forward = progress(q)-before
        left,right = gait.placements
        stop_origin = q
        stop_drift = 0.0
        if isnothing(fall)
            for _ in 1:plan.stop
                advance!(0) || break
                stop_drift = max(stop_drift,distance(q,stop_origin))
            end
        end
        end_speed = mean(speeds[max(1,end-24):end])
        passed = isnothing(fall) && stress_pass(duration,forward,left+right,stop_drift,end_speed)
        push!(segments,(;duration,forward,left,right,stop_drift,end_speed,passed))
    end
    passed = isnothing(fall) && lateral <= BALANCE_RULES.max_lateral &&
        warmup_drift <= BALANCE_RULES.max_stand_drift &&
        length(segments) == length(plan.walks) && all(r->r.passed,segments)
    (;mode,seed,passed,steps=length(speeds),fall,fall_cause=cause,
      fall_s=isnothing(fall) ? nothing : fall*p.sim.meta.control_dt,
      min_height,min_up,max_drift=drift,max_lateral=lateral,warmup_drift,
      forward=sum(r->r.forward,segments;init=0.0),
      left=sum(r->r.left,segments;init=0),right=sum(r->r.right,segments;init=0),
      end_speed=mean(speeds[max(1,end-24):end]),segments)
end

function balance_stress(file,output,seeds=1)
    policy_sha256,rows = balance_trials(stress_trial!,file,output,seeds,keys(STRESS_PLANS))
    stats = (;(mode=>balance_stats(filter(r->r.mode == mode,rows)) for mode in keys(STRESS_PLANS))...)
    report = (;policy_sha256,seeds,rules=BALANCE_RULES,perturbations=BALANCE_NOISE,
              plans=STRESS_PLANS,stats,rows)
    mkpath(dirname(abspath(output)))
    write(output,JSON3.write(report)*"\n")
    println(JSON3.write(stats))
    report
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in 2:3 || error("usage: balance_stress.jl gait.json|trusted-policy.jls output.json [seed-count]")
    BLAS.set_num_threads(1)
    balance_stress(ARGS[1],ARGS[2],parse(Int,get(ARGS,3,"1")))
end
