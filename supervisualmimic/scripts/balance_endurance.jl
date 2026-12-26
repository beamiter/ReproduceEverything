# julia --project=. scripts/balance_endurance.jl runs/gait-lqr.jls runs/endurance.json 3
isdefined(@__MODULE__,:WALK_DURATIONS) || include("balance_timing.jl")

const ENDURANCE_MODES = (:long40,:triple)
function endurance_plan(mode,i,seed)
    plan = timing_plan(i,seed)
    mode == :long40 && return (;plan...,walks=(2000,))
    mode == :triple || throw(ArgumentError("expected long40 or triple"))
    # Keep the prefix identical to the two-walk test, even on early falls.
    rng = Xoshiro(197_000 + 6*(seed-1) + i)
    (;plan...,walks=(plan.walks...,rand(rng,WALK_DURATIONS)))
end

function endurance_trial!(p,start,mode,seed,i)
    plan = endurance_plan(mode,i,seed)
    result = stress_trial!(p,start,mode,seed;plan)
    # Each segment includes its stop. A fall in the initial stand has index 0.
    fall_segment = isnothing(result.fall) ? nothing : length(result.segments)
    (;plan.walks,fall_segment,result...)
end

function endurance_stats(rows)
    isempty(rows) && return nothing
    n = length(first(rows).walks)
    by_segment = [count(r->r.fall_segment==k,rows) for k in 1:n]
    (;balance_stats(rows)...,falls_standing=count(r->r.fall_segment==0,rows),
      falls_by_segment=by_segment,mean_max_lateral=mean(r.max_lateral for r in rows),
      lateral_exceeded_upright=count(r->isnothing(r.fall) && r.max_lateral>BALANCE_RULES.max_lateral,rows))
end

function endurance_summary(rows)
    summarize(group) = (;(m=>endurance_stats(filter(r->r.mode==m,group)) for m in ENDURANCE_MODES)...)
    stats = summarize(rows)
    nominal = summarize(filter(r->r.seed==1,rows))
    perturbed = summarize(filter(r->r.seed>1,rows))
    # Once the boxes are removed, the six seed-1 resets are practically
    # identical. Triple-walk durations still differ between clips.
    (;stats,nominal,perturbed,nominal_repeats_per_mode=nominal.long40.episodes)
end

function balance_endurance(file,output,seeds=3)
    policy_sha256,rows = balance_trials(endurance_trial!,file,output,seeds,ENDURANCE_MODES;with_index=true)
    summary = endurance_summary(rows)
    schedule = (;STRESS_PLANS.restart.stand,STRESS_PLANS.restart.stop,
                long40=2000,min_walk=first(WALK_DURATIONS),max_walk=last(WALK_DURATIONS))
    report = (;policy_sha256,seeds,rules=BALANCE_RULES,perturbations=BALANCE_NOISE,
              schedule,summary...,rows)
    mkpath(dirname(abspath(output)))
    write(output,JSON3.write(report)*"\n")
    println(JSON3.write(summary))
    report
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in 2:3 || error("usage: balance_endurance.jl gait.json|trusted-policy.jls output.json [seed-count]")
    BLAS.set_num_threads(1)
    balance_endurance(ARGS[1],ARGS[2],parse(Int,get(ARGS,3,"3")))
end
