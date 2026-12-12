# julia --startup-file=no --project=traj benchmarks/intercept.jl [--smoke]
# Deterministic interception audit. Run the same script beside another revision
# of traj/traj_final.jl to compare solver coverage on identical inputs.
using Random
include(joinpath(@__DIR__, "..", "traj", "traj_final.jl"))
using .JuliaFunTraj

const SEED = 20261212
const TOL = 1e-6

# Reintegrate the commands, independently of the solver's knots and helpers.
# Velocity can have an interior extremum only where acceleration crosses zero.
function audit(start, profile, lim)
    p, v, a = start.p, start.v, start.a
    @assert length(profile.times) == length(profile.jerks)
    for (dt, j) in zip(profile.times, profile.jerks)
        @assert isfinite(dt) && dt >= 0
        @assert lim.j_min <= j <= lim.j_max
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

function problem(rng, accelerating)
    vmax, amax, jmax = 0.5 + 4.5rand(rng), 0.5 + 4.5rand(rng), 1 + 19rand(rng)
    lim = Limits(vmax, -vmax, amax, -amax, jmax, -jmax)
    start = PVA(0., vmax*(rand(rng)-0.5), 0.)
    if !accelerating
        return start, PVA(6rand(rng)-3, vmax*(rand(rng)-0.5), 0.), lim, Inf
    end
    # Construct a legal four-phase motion and back-propagate a waypoint
    # through its terminal PVA. Its duration is a witnessed upper bound.
    times = 0.4 .* rand(rng, 4) .+ 0.1
    t = sum(times)
    jerks = 2 .* rand(rng, 4) .- 1
    jerks .*= min(jmax, amax/t, 0.5vmax/t^2)
    pr = Profile(times, jerks)
    goal = audit(start, pr, lim)
    v = goal.v - goal.a*t
    p = goal.p - v*t - goal.a*t^2/2
    return start, PVA(p, v, goal.a), lim, t
end

function run_cases(n, accelerating)
    rng = MersenneTwister(SEED)
    missed = invalid = late = 0
    worst = 0.0
    for _ in 1:n
        start, w, lim, bound = problem(rng, accelerating)
        tr, t = solve_intercept(start, w.p, w.v, w.a, lim)
        if tr === nothing
            missed += 1
            continue
        end
        s = audit(start, tr.profile, lim)
        err = max(abs(s.p - (w.p + w.v*t + w.a*t^2/2)), abs(s.v - (w.v + w.a*t)), abs(s.a - w.a))
        worst = max(worst, err)
        invalid += !(tr.feasible && isfinite(t) && t >= 0 && err <= TOL &&
                     abs(sum(tr.profile.times) - t) <= TOL * max(1, t))
        late += t > bound + TOL
    end
    println("accelerating=$accelerating n=$n missed=$missed invalid=$invalid late=$late worst_error=$worst")
    return missed + invalid + late
end

isempty(ARGS) || ARGS == ["--smoke"] || error("only --smoke is supported")
n = isempty(ARGS) ? 3000 : 50
println("Julia=", VERSION, " seed=", SEED)
failures = run_cases(n, false) + run_cases(n, true)
iszero(failures) || error("interception checks failed: $failures")
