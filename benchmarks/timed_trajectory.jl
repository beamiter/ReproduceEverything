# julia --startup-file=no --project=traj benchmarks/timed_trajectory.jl [--smoke]
# Generate endpoints from bounded motions, then ask the planner for a shortest
# candidate and an exact-duration trajectory. Neither solver sees the witness.
using Random
include(joinpath(@__DIR__, "..", "traj", "traj_final.jl"))
using .JuliaFunTraj

const SEED = 471
const TOL = 1e-6

function integrate_checked(s, times, jerks, lim)
    p, v, a = s.p, s.v, s.a
    @assert length(times) == length(jerks)
    for (dt, j) in zip(times, jerks)
        @assert isfinite(dt) && dt >= 0 && lim.j_min <= j <= lim.j_max
        if j != 0 && 0 < -a/j < dt
            @assert lim.v_min - TOL <= v - a^2/(2j) <= lim.v_max + TOL
        end
        p += v*dt + a*dt^2/2 + j*dt^3/6
        v += a*dt + j*dt^2/2
        a += j*dt
        @assert lim.v_min - TOL <= v <= lim.v_max + TOL
        @assert lim.a_min - TOL <= a <= lim.a_max + TOL
    end
    return PVA(p, v, a)
end

function check_endpoint(start, tr, lim, goal)
    actual = integrate_checked(start, tr.profile.times, tr.profile.jerks, lim)
    err = max(abs(actual.p - goal.p), abs(actual.v - goal.v), abs(actual.a - goal.a))
    @assert err <= TOL
    return err
end

function audit(n)
    rng = MersenneTwister(SEED)
    too_slow = failed_base = failed_timed = 0
    worst = 0.
    for _ in 1:n
        lim = Limits(3., -3., 2., -2., 1 + 3rand(rng), -1 - 3rand(rng))
        start = PVA(0., rand(rng)-0.5, rand(rng)-0.5)
        times = 0.1 .+ 0.4rand(rng, 4)
        jerks = 1.6rand(rng, 4) .- 0.8
        goal = integrate_checked(start, times, jerks, lim)
        duration = sum(times)
        base = solve_totg(start, goal, lim)
        if !base.feasible
            failed_base += 1
            continue
        end
        worst = max(worst, check_endpoint(start, base, lim, goal))
        if sum(base.profile.times) > duration + TOL
            too_slow += 1
            continue
        end
        tr = solve_totg_timed(start, goal, lim, duration; base)
        if !tr.feasible
            failed_timed += 1
            continue
        end
        @assert abs(sum(tr.profile.times) - duration) <= TOL
        worst = max(worst, check_endpoint(start, tr, lim, goal))
    end
    println("Julia=", VERSION, " seed=", SEED, " samples=", n, " failed_base=", failed_base,
            " slower_than_witness=", too_slow, " failed_timed=", failed_timed, " worst_error=", worst)
    @assert failed_base == too_slow == failed_timed == 0
end

# Probe tiny outer and inner pulses with widths across six orders of magnitude.
# At large coordinates, check the solver's native absolute tolerance as well
# as the duration of the known command that produced the terminal state.
function audit_switches(n)
    rng = MersenneTwister(15)
    for i in 1:n
        jh, jl = 10.0^(4rand(rng)-2), -10.0^(4rand(rng)-2)
        scale = 10.0^(6rand(rng)-3)
        times = scale .* [rand(rng), rand(rng), rand(rng)]
        i % 3 == 0 && (times[1] *= 1e-7)
        i % 5 == 0 && (times[2] *= 1e-7)
        jerks = rand(rng, Bool) ? [jh, jl, jh] : [jl, jh, jl]
        start = PVA(0., scale^2*(rand(rng)-0.5), scale*(rand(rng)-0.5))
        goal = last(integrate_profile(start, Profile(times, jerks)))
        lim = Limits(1e20, -1e20, 1e20, -1e20, jh, jl)
        tr = solve_totg(start, goal, lim; brake=false)
        @assert tr.feasible && within_limits(tr, lim)
        @assert maximum(endpoint_error(tr, goal)) <= TOL
        @assert profile_duration(tr.profile) <= sum(times)*(1+1e-4) + 1e-7
    end
    println("Switching boundaries: seed=15 passed=", n)
end

function audit_brakes(n)
    rng = MersenneTwister(731)
    # Under the fastest return to zero acceleration, speed peaks at a=0.
    function viable(s, l, tol)
        extreme = s.v - s.a^2 / (2 * (s.a > 0 ? l.j_min : l.j_max))
        return l.v_min-tol <= s.v <= l.v_max+tol &&
               l.a_min-tol <= s.a <= l.a_max+tol && l.v_min-tol <= extreme <= l.v_max+tol
    end
    for _ in 1:n
        lim = Limits(0.1+3rand(rng), -0.1-3rand(rng), 0.1+2rand(rng),
                     -0.1-2rand(rng), 0.1+8rand(rng), -0.1-8rand(rng))
        s = PVA(0., 12rand(rng)-6, 6rand(rng)-3)
        pr, recovered = brake_to_feasible(s, lim)
        @assert viable(recovered, lim, 1e-8)
        @assert viable(last(integrate_profile(s, pr)), lim, 1e-8)
        @assert all(j -> lim.j_min <= j <= lim.j_max, pr.jerks)
        @assert !viable(s, lim, 0) || iszero(profile_duration(pr))
    end
    println("Initial-state recovery: seed=731 passed=", n)
end

function audit_asymmetric(n)
    rng = MersenneTwister(109)
    for _ in 1:n
        lim = Limits(1+4rand(rng), -1-4rand(rng), 1+2rand(rng), -1-2rand(rng),
                     0.8+10rand(rng), -0.8-10rand(rng))
        start = PVA(2rand(rng)-1, 2rand(rng)-1, rand(rng)-0.5)
        goal = PVA(6rand(rng)-3, 2rand(rng)-1, rand(rng)-0.5)
        tr = solve_totg(start, goal, lim; brake=false)
        @assert tr.feasible
        check_endpoint(start, tr, lim, goal)
    end
    println("Asymmetric limits: seed=109 passed=", n)
end

isempty(ARGS) || ARGS == ["--smoke"] || error("only --smoke is supported")
audit(isempty(ARGS) ? 3000 : 120)
audit_switches(isempty(ARGS) ? 5000 : 100)
audit_brakes(isempty(ARGS) ? 10000 : 100)
audit_asymmetric(isempty(ARGS) ? 10000 : 100)
