# julia --startup-file=no --project=traj benchmarks/plateau_trajectory.jl
# Optional --smoke, --stress or --compare. Comparison needs Git history
# containing c3363cd and a Julia version supported by that baseline (1.12).
using Random, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "..", "traj", "traj_final.jl"))
using .JuliaFunTraj

module PreviousTraj end

function load_previous()
    root = dirname(@__DIR__)
    revision = "c3363cd4378cfb55742dfa149f15207c190406de:traj/traj_final.jl"
    Base.include_string(PreviousTraj, read(`git -C $root show $revision`,String), revision)
end

include("motion_fixtures.jl")

function inputs(api,sample)
    s,g,lim,_ = sample
    return (api.PVA(s.p,s.v,s.a), api.PVA(g.p,g.v,g.a),
            api.Limits(lim.v_max,lim.v_min,lim.a_max,lim.a_min,lim.j_max,lim.j_min))
end

function evaluate(api, sample)
    s,g,lim,duration = sample
    tr = api.solve_totg(inputs(api,sample)...; brake=false)
    tr.feasible || return :missing,Inf
    ts,js = tr.profile.times,tr.profile.jerks
    @assert length(ts)==length(js) && all(h->isfinite(h) && h>=0,ts)
    @assert all(j->lim.j_min-1e-8 <= j <= lim.j_max+1e-8,js)
    actual,vmax,vmin,amax,amin = measure(s,ts,js)
    @assert lim.v_min-1e-6 <= vmin <= vmax <= lim.v_max+1e-6
    @assert lim.a_min-1e-6 <= amin <= amax <= lim.a_max+1e-6
    @assert max(abs(actual.p-g.p),abs(actual.v-g.v),abs(actual.a-g.a)) <= 1e-6
    return (sum(ts)>duration+1e-6 ? :late : :ok), sum(ts)
end

function audit(n,seed,compare,kinds=1:4)
    names = ("one cap", "two caps", "cruise", "six pulses", "multiple roots",
             "bounded switches", "tight switches", "one-signed acceleration",
             "one-signed speed", "tight six pulses")
    matched = typeof(fixture(MersenneTwister(0),1))[]
    for kind in kinds
        before = length(matched)
        rng = MersenneTwister(seed+kind)
        missing = late = faster = 0
        for i in 1:n
            sample = fixture(rng,kind)
            status,time = evaluate(JuliaFunTraj,sample)
            @assert status==:ok "kind=$kind i=$i input=$sample result=$status duration=$time"
            if compare
                old,baseline = evaluate(PreviousTraj.JuliaFunTraj,sample)
                missing += old==:missing
                late += old==:late
                faster += isfinite(baseline) && time < baseline-1e-6
                @assert time <= baseline+1e-6 "kind=$kind i=$i current=$time baseline=$baseline"
                if length(matched)-before<256 && old==:ok && abs(time-baseline)<=1e-6
                    push!(matched,sample)
                end
            end
        end
        println(names[kind]," seed=",seed+kind," passed=",n,
                compare ? " previous_missing=$missing previous_late=$late shorter=$faster" : "")
    end
    return matched
end

function solve_all(solve,problems)
    for (s,g,lim) in problems
        tr = solve(s,g,lim; brake=false)
        @assert tr.feasible
    end
end

function measure_cost(samples,previous)
    # Select the first 256 matching solutions of each type. Exclude all
    # newly solved or substantially shortened moves from the timing.
    @assert length(samples)==1024
    old = map(sample -> inputs(previous,sample),samples)
    new = map(sample -> inputs(JuliaFunTraj,sample),samples)
    baseline() = solve_all(previous.solve_totg,old)
    current() = solve_all(solve_totg,new)
    for _ in 1:3
        baseline()
        current()
    end
    GC.gc()
    observations = zeros(12,4)
    for i in axes(observations,1)
        if isodd(i)
            a = @timed baseline()
            b = @timed current()
        else
            b = @timed current()
            a = @timed baseline()
        end
        observations[i,:] .= (a.time,b.time,a.bytes,b.bytes)
    end
    t0,t1,b0,b1 = median(observations; dims=1)
    println("matched=1024 repeats=12 threads=",Threads.nthreads()," BLAS=",BLAS.get_num_threads())
    println("c3363cd median_ms=",1e3t0," median_bytes=",Int(b0))
    println("current median_ms=",1e3t1," median_bytes=",Int(b1)," speedup=",t0/t1)
end

isempty(ARGS) || ARGS in (["--compare"],["--stress"],["--smoke"]) ||
    error("pass --smoke, --stress or --compare")
ARGS == ["--compare"] && load_previous()
BLAS.set_num_threads(1)
println("Julia ",VERSION)
samples = audit(ARGS == ["--smoke"] ? 50 : ARGS == ["--stress"] ? 50_000 : 5_000,
                ARGS == ["--stress"] ? 30054 : 9064, ARGS == ["--compare"])
ARGS == ["--compare"] && measure_cost(samples,PreviousTraj.JuliaFunTraj)
ARGS == ["--stress"] && audit(100_000,498,false,5:10)
