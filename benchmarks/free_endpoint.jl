# julia --startup-file=no --project=traj benchmarks/free_endpoint.jl [--smoke|--stress]
using Random
include(joinpath(@__DIR__, "..", "traj", "traj_final.jl"))
using .JuliaFunTraj
include("motion_fixtures.jl")

function verify_free(start, goal, lim, tr)
    @assert tr.feasible && tr.knots[1]==start
    ts,js = tr.profile.times,tr.profile.jerks
    @assert length(ts)==length(js) && all(h->isfinite(h) && h>=0,ts)
    @assert all(j->lim.j_min-1e-8 <= j <= lim.j_max+1e-8,js)
    actual,vmax,vmin,amax,amin = measure(start,ts,js)
    @assert lim.v_min-1e-6 <= vmin <= vmax <= lim.v_max+1e-6
    @assert lim.a_min-1e-6 <= amin <= amax <= lim.a_max+1e-6
    error = max(abs(actual.p-goal.p),isnan(goal.a) ? 0. : abs(actual.a-goal.a))
    @assert error <= 1e-6
    return error
end

function audit_free(n)
    for fixed in (false,true)
        worst = 0.
        for kind in 1:10
            rng = MersenneTwister(526+kind)
            for i in 1:n
                start,endpoint,lim,duration = fixture(rng,kind)
                goal = PVA(endpoint.p,NaN,fixed ? endpoint.a : NaN)
                try
                    base = solve_totg(start,goal,lim;brake=false)
                    @assert sum(base.profile.times)<=duration+1e-6
                    worst = max(worst,verify_free(start,goal,lim,base))
                    timed = solve_totg_timed(start,goal,lim,duration;base)
                    @assert abs(sum(timed.profile.times)-duration)<=1e-6
                    worst = max(worst,verify_free(start,goal,lim,timed))
                catch
                    @error "partial endpoint audit" fixed kind i start goal lim duration
                    rethrow()
                end
            end
        end
        println("seeds=527:536 fixed_acceleration=$fixed passed=$(10n) worst_endpoint_error=$worst")
    end
end

function audit_recovery(n)
    rng = MersenneTwister(17812)
    initial_excursions = 0
    for _ in 1:n
        lim = Limits(0.2+4rand(rng),-0.2-4rand(rng),0.1+2rand(rng),-0.1-2rand(rng),
                     0.15+10rand(rng),-0.15-10rand(rng))
        start = PVA(randn(rng),5randn(rng),3randn(rng))
        goal = PVA(3randn(rng),0.,0.)
        base = solve_totg(start,goal,lim)
        @assert base.feasible && endpoint_within_tol(base,goal)
        initial_excursions += !within_limits(base,lim;tol=1e-6)
        @assert solve_totg_timed(start,goal,lim,profile_duration(base.profile);base) === base
    end
    println("seed=17812 recovery_reuses=$n initial_excursions=$initial_excursions")
end

isempty(ARGS) || ARGS in (["--stress"],["--smoke"]) || error("use --stress or --smoke")
println("Julia=",VERSION)
audit_free(ARGS==["--stress"] ? 50_000 : ARGS==["--smoke"] ? 10 : 300)
audit_recovery(ARGS==["--stress"] ? 10_000 : ARGS==["--smoke"] ? 10 : 500)
