# julia -O0 --startup-file=no --project=rl examples/shooting.jl [--sweep]
module ShootingControl
using Random, Printf, Statistics
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# Unit sampling interval, constant acceleration over each interval.
advance(x,v,u) = (x + v + 0.5u, v + u)
stage(x,v,u) = 0.25x^2 + 0.4v^2 + 0.03u^2

function rollout(x, v, actions)
    total = 0.
    for u in actions
        x,v = advance(x,v,u)
        total += stage(x,v,u)
    end
    return total + x^2 + v^2
end

function run_controller(planner,seed,samples; options...)
    rng = MersenneTwister(seed)
    x,v = 5.,0.
    initial = zeros(1,6)
    total, peak = 0.,0.
    for _ in 1:12
        plan = planner(a -> rollout(x,v,a), initial; rng, samples,
                       iterations=4, sigma=0.8, options...)
        u = plan.actions[1,1]
        x,v = advance(x,v,u)
        total += stage(x,v,u)
        peak = max(peak,abs(u))
        # Shift the feasible plan and append a zero acceleration.
        initial = hcat(plan.actions[:,2:end],0.)
    end
    @assert all(isfinite,(total,x,v)) && peak <= 1
    return (;total,x,v,peak,stopped=total < 20 && abs(x) < 0.25 && abs(v) < 0.25)
end

function sweep(label,planner,seeds,samples;options...)
    rows = [run_controller(planner,seed,samples;options...) for seed in seeds]
    passed = count(row -> row.stopped,rows)
    @printf("%s samples=%d seeds=%d-%d mean_cost=%.8f max_abs_x=%.8f max_abs_v=%.8f stopped=%d/%d\n",
            label,samples,first(seeds),last(seeds),mean(row.total for row in rows),
            maximum(abs(row.x) for row in rows),maximum(abs(row.v) for row in rows),
            passed,length(rows))
    return passed
end

function run(args=ARGS)
    isempty(args) || args==["--sweep"] || error("expected --sweep or no arguments")
    @printf("zero_action stage_cost=%.8f horizon=6 steps=12\n",12 * stage(5.,0.,0.))
    if !isempty(args)
        # The lower MPPI budget is a sensitivity comparison. The second
        # group was held out when selecting the larger planning budget.
        sweep("MPPI",mppi_plan,731:740,1024;temperature=0.1)
        @assert sweep("CEM",cem_plan,731:740,1024;elites=64)==10
        for seeds in (731:740,741:750)
            @assert sweep("MPPI",mppi_plan,seeds,4096;temperature=0.1)==length(seeds)
        end
        return
    end
    for (label,planner,samples,options) in (("CEM",cem_plan,1024,(;elites=64)),
                                             ("MPPI",mppi_plan,4096,(;temperature=0.1)))
        r = run_controller(planner,731,samples;options...)
        @printf("%s samples=%d stage_cost=%.8f final_position=%.8f final_velocity=%.8f peak_action=%.8f\n",
                label,samples,r.total,r.x,r.v,r.peak)
        @assert r.stopped
    end
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && ShootingControl.run()
