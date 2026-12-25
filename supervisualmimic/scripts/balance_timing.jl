# julia -t 2 --project=. scripts/balance_timing.jl runs/gait.json runs/timing.json 3
isdefined(@__MODULE__,:STRESS_PLANS) || include("balance_stress.jl")

const WALK_DURATIONS = 125:500
function timing_plan(i,seed)
    1 <= i <= 6 && seed > 0 || throw(ArgumentError("expected clip index 1:6 and positive seed"))
    # A separate RNG per episode. Independent of the policy, perturbations,
    # fall time, and worker scheduling. Both durations are drawn before reset.
    rng = Xoshiro(97_000 + 6*(seed-1) + i)
    walks = (rand(rng,WALK_DURATIONS),rand(rng,WALK_DURATIONS))
    (;STRESS_PLANS.restart...,walks)
end

function balance_timing(file,output,seeds=3;dwell=0)
    dwell >= 0 || throw(ArgumentError("dwell must be nonnegative"))
    tracking = nothing
    function prepare(policy)
        if policy isa GaitLQRPolicy
            tracking = (period=policy.period,braking=size(policy.targets,2)-policy.walk)
        end
        dwell == 0 && return policy
        policy isa GaitLQRPolicy || throw(ArgumentError("post-brake dwell requires a GaitLQRPolicy"))
        SettledGait(policy,dwell)
    end
    policy_sha256,rows = balance_trials(file,output,seeds,(:timing,);with_index=true,prepare) do p,start,mode,seed,i
        plan = timing_plan(i,seed)
        result = stress_trial!(p,start,mode,seed;plan)
        row = (;plan.walks,result...)
        dwell == 0 ? row : (;row...,delayed=p.policy.delayed)
    end
    stats = balance_stats(rows)
    schedule = (;STRESS_PLANS.restart.stand,STRESS_PLANS.restart.stop,
                min_walk=first(WALK_DURATIONS),max_walk=last(WALK_DURATIONS))
    report = (;policy_sha256,seeds,rules=BALANCE_RULES,perturbations=BALANCE_NOISE,
              schedule,stats,rows)
    isnothing(tracking) || (report = (;report...,tracking,dwell))
    mkpath(dirname(abspath(output)))
    write(output,JSON3.write(report)*"\n")
    println(JSON3.write(stats))
    report
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in 2:4 || error("usage: balance_timing.jl gait.json|trusted-policy.jls output.json [seed-count [post-brake-dwell]]")
    BLAS.set_num_threads(1)
    balance_timing(ARGS[1],ARGS[2],parse(Int,get(ARGS,3,"3"));dwell=parse(Int,get(ARGS,4,"0")))
end
