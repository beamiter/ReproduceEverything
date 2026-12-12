# julia --startup-file=no --project=traj benchmarks/position_extrema.jl [--smoke]
# Independent reference in a truncated-power basis. Express all changes
# of jerk as shifted cubics, then bisect velocity on monotone intervals.
using Random
include(joinpath(@__DIR__, "..", "traj", "traj_final.jl"))
using .JuliaFunTraj

function reference(sr, weights)
    p = v = a = BigFloat(0)
    changes = Tuple{BigFloat,BigFloat}[]
    for (axis, w) in zip(sr.trajectories, BigFloat.(weights))
        s = first(axis.knots)
        p += s.p*w
        v += s.v*w
        a += s.a*w
        t = BigFloat(0)
        for (h,j) in zip(axis.profile.times, axis.profile.jerks)
            push!(changes, (t, w*j))
            t += h
            push!(changes, (t, -w*j))
        end
    end
    function at(t)
        x, y, z = p + t*v + t^2*a/2, v + t*a, a
        for (k, j) in changes
            t > k || continue
            u = t-k
            x += j*u^3/6
            y += j*u^2/2
            z += j*u
        end
        return x, y, z
    end
    knots = sort!(unique!(vcat(BigFloat[0, sr.duration], first.(changes))))
    divisions = copy(knots)
    for (l,r) in zip(knots, @view knots[2:end])
        al, ar = at(l)[3], at(r)[3]
        al*ar < 0 && push!(divisions, l - (r-l)*al/(ar-al))
    end
    sort!(divisions)
    candidates = copy(divisions)
    for (l,r) in zip(divisions, @view divisions[2:end])
        vl, vr = at(l)[2], at(r)[2]
        vl*vr < 0 || continue
        # Acceleration is one-signed, so velocity is monotone here.
        for _ in 1:70
            m = (l+r)/2
            vm = at(m)[2]
            if signbit(vl) == signbit(vm)
                l = m
            else
                r = m
            end
        end
        push!(candidates, (l+r)/2)
    end
    extrema(t -> at(t)[1], candidates), at
end

function fixture(rng, scale)
    s = PVA(randn(rng), randn(rng)/scale, randn(rng)/scale^2)
    n = rand(rng, 1:7)
    # Dyadic lengths make the segment horizon unambiguous. Vary the
    # magnitude of jerk inversely with pulse length on selected commands.
    times = rand(rng, 0:16, n) .* (scale/32)
    jerks = randn(rng, n) ./ scale^3
    if n > 1 && rand(rng, Bool)
        k = rand(rng, 1:n)
        times[k] *= 2.0^-30
        jerks[k] *= 2.0^30
    end
    pr = Profile(times, jerks)
    return TrajectoryResult(pr, integrate_profile(s, pr), 0, 1, true)
end

function audit(cases)
    rng = MersenneTwister(1757)
    max_value_error = max_witness_error = 0.
    for i in 1:cases
        scale = 2.0^rand(rng, -20:20)
        axes = [fixture(rng, scale) for _ in 1:rand(rng, 1:4)]
        horizon = maximum(tr -> profile_duration(tr.profile), axes) + rand(rng, 0:4)*scale/16
        sr = SyncResult(axes, horizon)
        weights = randn(rng, length(axes))
        (lo, hi), at = reference(sr, weights)
        ex = position_extrema(sr, weights)
        @assert 0 <= ex.t_min <= horizon && 0 <= ex.t_max <= horizon
        delta = max(abs(ex.p_min-lo), abs(ex.p_max-hi))
        witness = max(abs(at(BigFloat(ex.t_min))[1]-lo), abs(at(BigFloat(ex.t_max))[1]-hi))
        @assert max(delta, witness) <= 1e-11 "case $i, value error $delta, time witness error $witness"
        max_value_error = max(max_value_error, Float64(delta))
        max_witness_error = max(max_witness_error, Float64(witness))
    end
    println("Projected positions seed=1757 cases=$cases precision=$(precision(BigFloat))",
            " max_value_error=$max_value_error max_witness_error=$max_witness_error")
end

isempty(ARGS) || ARGS == ["--smoke"] || error("only --smoke is supported")
setprecision(BigFloat, 256) do
    audit(isempty(ARGS) ? 2000 : 30)
end
