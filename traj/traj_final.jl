"""
    JuliaFunTraj

Time-optimal jerk-limited trajectory generation (TOTG) and multi-axis
synchronization (TOPICO), evolved toward / past recent OTG practice:

* **Ruckig** (Berscheid & Kröger, RSS 2021) — arbitrary target states, timed
  sync by reducing V/A/J, brake pre-phase, **phase (straight-line) sync**,
  order reduction.
* **TopiCo** (AIS-Bonn) — `b_sync_V/A/J` vs `b_sync_W`, partial targets,
  global accel bias, **interception** of dynamic waypoints.
* Analytic jerk switches and acceleration/speed plateaus with a seven-phase Newton fallback.

## Profile

Phases use piecewise-constant jerk
`[j₁, 0, j₃, 0, j₅, 0, j₇]` with `(j₁,j₃,j₅,j₇) = ±(j_max, j_min, j_min, j_max)`
depending on polarity. Intermediate acceleration at the cruise knot satisfies
`a₃ ≈ 0`. Cases pin peak accel / cruise velocity / zero-duration coasts.
"""
module JuliaFunTraj

using LinearAlgebra: norm, istril, istriu, BlasFloat, BlasInt, LAPACK

export
    Limits,
    PVA,
    Profile,
    TrajectoryResult,
    SyncResult,
    SyncMode,
    SyncWait,
    SyncLimits,
    SyncPhase,
    step_pva,
    integrate_profile,
    sample_profile,
    sample_trajectory,
    at_time,
    profile_duration,
    phase_boundaries,
    simplify_segments,
    compensate_global,
    evolve_waypoints,
    predict_state,
    rotate_state,
    max_v_from_a,
    max_a_from_v,
    feasibility_code,
    brake_to_feasible,
    scale_limits,
    evaluate_segments,
    evaluate_at_time,
    cut_segments_to_time,
    solve_totg,
    solve_totg_timed,
    solve_rest_to_rest_analytic,
    solve_second_order,
    synchronize_axes,
    synchronize_phase,
    solve_intercept,
    stress_random_totg,
    duration_discretize,
    blocked_duration_intervals,
    safe_newton_root,
    endpoint_error,
    position_extrema,
    closest_approach,
    contact_windows,
    sampling_coverage,
    JerkBasis,
    jerk_dimension,
    jerk_plan,
    jerk_coordinates,
    bounded_jerk_plan,
    peak_states,
    within_limits,
    limit_margins,
    signed_jerk_impulse,
    abs_jerk_impulse,
    endpoint_within_tol,
    active_phase_count,
    coast_duration,
    jerk_sign_changes,
    accel_sign_changes,
    velocity_sign_changes,
    profile_metrics,
    motion_metrics,
    MotionMetricIndex,
    topico

const N_PHASES = 7
const T_TOL = 1e-9
const RES_TOL = 1e-9
const TIME_EPS = 1e-12
const REST_EPS = 1e-9
const HUGE_JERK = 1e12  # stand-in for order reduction (J → ∞)

"""
Multi-axis / timed synchronization strategy (TopiCo + Ruckig).

| mode | meaning |
| --- | --- |
| `SyncWait` | Append zero-jerk dwell (`b_sync_W`); exact endpoint; rest endpoints only. |
| `SyncLimits` | Binary-search scaled V/A/J limits so duration hits `T_target` (Ruckig / `b_sync_V/A/J`). |
| `SyncPhase` | Geometric phase sync: shared scalar path → straight line in config space (Ruckig `Phase`). |
"""
@enum SyncMode begin
    SyncWait
    SyncLimits
    SyncPhase
end

"""Velocity / acceleration / jerk box limits for one axis.

Pass `j_max = Inf` (and `j_min = -Inf`) to request second-order (acceleration-limited)
profiles — Ruckig/TopiCo order reduction.
"""
struct Limits{T<:AbstractFloat}
    v_max::T
    v_min::T
    a_max::T
    a_min::T
    j_max::T
    j_min::T

    # Inner validation also covers homogeneous floating inputs and explicit
    # Limits{T} calls, which bypassed the generic promoting constructor.
    function Limits{T}(v_max, v_min, a_max, a_min, j_max, j_min) where {T<:AbstractFloat}
        vals = T.((v_max, v_min, a_max, a_min, j_max, j_min))
        all(isfinite, vals[1:4]) || throw(ArgumentError("velocity and acceleration limits must be finite"))
        vals[1] >= vals[2] || throw(ArgumentError("v_max < v_min"))
        vals[3] >= vals[4] || throw(ArgumentError("a_max < a_min"))
        vals[5] > 0 || throw(ArgumentError("j_max must be positive or +Inf"))
        vals[6] < 0 || throw(ArgumentError("j_min must be negative or -Inf"))
        return new{T}(vals...)
    end
end

function Limits(v_max, v_min, a_max, a_min, j_max, j_min)
    nums = (v_max, v_min, a_max, a_min, j_max, j_min)
    T = promote_type(typeof.(float.(nums))...)
    T <: AbstractFloat || throw(ArgumentError("limits must be floating-point"))
    return Limits{T}(nums...)
end

is_second_order(lim::Limits) = isinf(lim.j_max) && isinf(lim.j_min)

"""Finite jerk limits for solvers; Inf → `HUGE_JERK` stand-in."""
function finite_jerk_limits(lim::Limits{T}) where {T}
    jmax = isinf(lim.j_max) ? T(HUGE_JERK) : lim.j_max
    jmin = isinf(lim.j_min) ? T(-HUGE_JERK) : lim.j_min
    return Limits(lim.v_max, lim.v_min, lim.a_max, lim.a_min, jmax, jmin)
end

"""Position / velocity / acceleration sample."""
struct PVA{T<:AbstractFloat}
    p::T
    v::T
    a::T
end

PVA(p, v, a) = PVA(promote(float(p), float(v), float(a))...)

"""Piecewise-constant jerk setpoint: phase durations and jerk values."""
struct Profile{T<:AbstractFloat}
    times::Vector{T}
    jerks::Vector{T}

    function Profile{T}(times, jerks) where {T<:AbstractFloat}
        length(times) == length(jerks) || throw(ArgumentError("times/jerks length mismatch"))
        t = convert(Vector{T}, times)
        j = convert(Vector{T}, jerks)
        all(x -> isfinite(x) && x >= 0, t) || throw(ArgumentError("phase times must be finite and ≥ 0"))
        all(isfinite, j) || throw(ArgumentError("jerks must be finite"))
        return new{T}(t, j)
    end
end

function Profile(times::AbstractVector, jerks::AbstractVector)
    T = float(promote_type(eltype(times), eltype(jerks)))
    return Profile{T}(times, jerks)
end

profile_duration(pr::Profile) = sum(pr.times)

"""
Cumulative phase-boundary times `[0, t₁, t₁+t₂, …, T]` for plotting ticks or
segment lookups.  Zero-duration phases still advance the knot index but do not
move the clock.
"""
function phase_boundaries(pr::Profile{T}) where {T}
    edges = Vector{T}(undef, length(pr.times) + 1)
    edges[1] = zero(T)
    acc = zero(T)
    @inbounds for i in eachindex(pr.times)
        acc += pr.times[i]
        edges[i + 1] = acc
    end
    return edges
end

"""Single-axis solve result."""
struct TrajectoryResult{T<:AbstractFloat}
    profile::Profile{T}
    knots::Vector{PVA{T}}   # length = n_phases + 1
    case::Int
    polarity::Int           # +1 or -1
    feasible::Bool
end

"""
Absolute `(Δp, Δv, Δa)` at the terminal knot. A free terminal velocity
or acceleration (NaN in the goal) contributes zero for a finite result.
"""
function endpoint_error(tr::TrajectoryResult, sf::PVA)
    sN = tr.knots[end]
    error(x, goal) = isnan(goal) && isfinite(x) ? zero(x) : abs(x-goal)
    return abs(sN.p-sf.p), error(sN.v,sf.v), error(sN.a,sf.a)
end

"""
Extremal velocity / acceleration across trajectory phases, plus commanded jerk
extrema from the profile. Velocity extrema include interior acceleration zeros;
linear acceleration extrema occur on the knots. No dense resampling is needed.
"""
function peak_states(tr::TrajectoryResult{T}) where {T}
    return _peak_states(tr.knots, tr.profile)
end

function _peak_states(knots::Vector{PVA{T}}, profile::Profile{T}) where {T}
    isempty(knots) && throw(ArgumentError("trajectory has no knots"))
    vmin = vmax = knots[1].v
    amin = amax = knots[1].a
    @inbounds for i in 2:length(knots)
        s = knots[i]
        vmin = min(vmin, s.v); vmax = max(vmax, s.v)
        amin = min(amin, s.a); amax = max(amax, s.a)
    end
    for i in eachindex(profile.times)
        duration = profile.times[i]
        jerk = profile.jerks[i]
        # A zero-duration phase has no interior, including failed-solve
        # sentinels whose profile is zero but whose only knot is the start.
        duration > 0 && jerk != 0 || continue
        start = knots[i]
        t_extremum = -start.a / jerk
        if 0 < t_extremum < duration
            _, velocity, _ = step_pva(start.p, start.v, start.a, jerk, t_extremum)
            vmin = min(vmin, velocity); vmax = max(vmax, velocity)
        end
    end
    if isempty(profile.jerks)
        jmin = jmax = zero(T)
    else
        jmin = minimum(profile.jerks)
        jmax = maximum(profile.jerks)
    end
    return (; v_min = vmin, v_max = vmax, a_min = amin, a_max = amax,
              j_min = jmin, j_max = jmax)
end

"""
Return `true` when continuous-phase velocity/acceleration extrema and every
commanded jerk lie inside `lim` (expanded by `tol`). Infinite jerk limits always
pass the jerk check.
"""
function within_limits(tr::TrajectoryResult, lim::Limits; tol::Real = 0)
    tolT = float(tol)
    tolT >= 0 || throw(ArgumentError("tol must be nonnegative"))
    return _inside_box(peak_states(tr), lim, tolT, tolT, tolT)
end

function _inside_box(peaks, lim, vt, at, jt)
    return lim.v_min - vt <= peaks.v_min && peaks.v_max <= lim.v_max + vt &&
           lim.a_min - at <= peaks.a_min && peaks.a_max <= lim.a_max + at &&
           lim.j_min - jt <= peaks.j_min && peaks.j_max <= lim.j_max + jt
end

"""
Signed headroom from attained extrema to each box face.  Positive means the
trajectory still has room; negative means a limit was breached (same `tol`
semantics as [`within_limits`](@ref) are left to the caller).  Infinite jerk
limits report `Inf` headroom on that face.
"""
function limit_margins(tr::TrajectoryResult, lim::Limits)
    peaks = peak_states(tr)
    j_lo = isfinite(lim.j_min) ? peaks.j_min - lim.j_min : oftype(peaks.j_min, Inf)
    j_hi = isfinite(lim.j_max) ? lim.j_max - peaks.j_max : oftype(peaks.j_max, Inf)
    return (;
        v_lo = peaks.v_min - lim.v_min,
        v_hi = lim.v_max - peaks.v_max,
        a_lo = peaks.a_min - lim.a_min,
        a_hi = lim.a_max - peaks.a_max,
        j_lo = j_lo,
        j_hi = j_hi,
    )
end

"""
    signed_jerk_impulse(pr) -> number

Net jerk×time impulse `Σ jᵢ Δtᵢ`, equal to the net acceleration change across
the profile (`a_final − a_initial` for a continuous knot chain).
"""
function signed_jerk_impulse(pr::Profile{T}) where {T}
    length(pr.times) == length(pr.jerks) ||
        throw(ArgumentError("times/jerks length mismatch"))
    s = zero(T)
    @inbounds for i in eachindex(pr.times)
        s += pr.jerks[i] * pr.times[i]
    end
    return s
end

"""
    abs_jerk_impulse(pr) -> number

Total absolute jerk effort `Σ |jᵢ| Δtᵢ` (always nonnegative).
"""
function abs_jerk_impulse(pr::Profile{T}) where {T}
    length(pr.times) == length(pr.jerks) ||
        throw(ArgumentError("times/jerks length mismatch"))
    s = zero(T)
    @inbounds for i in eachindex(pr.times)
        s += abs(pr.jerks[i]) * pr.times[i]
    end
    return s
end

"""
    endpoint_within_tol(tr, sf; atol=1e-6) -> Bool

`true` when each component of [`endpoint_error`](@ref) is ≤ `atol`.
"""
function endpoint_within_tol(tr::TrajectoryResult, sf::PVA; atol::Real = 1e-6)
    atolT = float(atol)
    atolT >= 0 || throw(ArgumentError("atol must be nonnegative"))
    dp, dv, da = endpoint_error(tr, sf)
    return all(isfinite,(dp,dv,da)) && dp <= atolT && dv <= atolT && da <= atolT
end

"""
    active_phase_count(pr; time_eps=TIME_EPS) -> Int

Number of phases whose duration exceeds `time_eps` (zero-duration pins from
order reduction / simplification are ignored).
"""
function active_phase_count(pr::Profile; time_eps::Real = TIME_EPS)
    epsT = float(time_eps)
    epsT >= 0 || throw(ArgumentError("time_eps must be nonnegative"))
    n = 0
    @inbounds for t in pr.times
        t > epsT && (n += 1)
    end
    return n
end

"""
    coast_duration(pr; jerk_atol=0, time_eps=TIME_EPS) -> number

Total time spent in near-zero-jerk phases (`|j| ≤ jerk_atol`), excluding
zero-duration pins.
"""
function coast_duration(pr::Profile{T}; jerk_atol::Real = 0, time_eps::Real = TIME_EPS) where {T}
    length(pr.times) == length(pr.jerks) ||
        throw(ArgumentError("times/jerks length mismatch"))
    jtol = float(jerk_atol)
    epsT = float(time_eps)
    jtol >= 0 || throw(ArgumentError("jerk_atol must be nonnegative"))
    epsT >= 0 || throw(ArgumentError("time_eps must be nonnegative"))
    s = zero(T)
    @inbounds for i in eachindex(pr.times)
        if pr.times[i] > epsT && abs(pr.jerks[i]) <= jtol
            s += pr.times[i]
        end
    end
    return s
end

"""
    jerk_sign_changes(pr; time_eps=TIME_EPS, jerk_atol=0) -> Int

Count consecutive nonzero jerk sign flips across phases with duration
`> time_eps` and `|j| > jerk_atol` (comfort / switching audit; same idea as
A* `path_jerk_sign_changes`).
"""
function jerk_sign_changes(pr::Profile; time_eps::Real = TIME_EPS, jerk_atol::Real = 0)
    length(pr.times) == length(pr.jerks) ||
        throw(ArgumentError("times/jerks length mismatch"))
    epsT = float(time_eps)
    jtol = float(jerk_atol)
    epsT >= 0 || throw(ArgumentError("time_eps must be nonnegative"))
    jtol >= 0 || throw(ArgumentError("jerk_atol must be nonnegative"))
    changes = 0
    prev_sign = 0
    @inbounds for i in eachindex(pr.times)
        pr.times[i] > epsT || continue
        j = pr.jerks[i]
        abs(j) <= jtol && continue
        s = j > 0 ? 1 : -1
        if prev_sign != 0 && s != prev_sign
            changes += 1
        end
        prev_sign = s
    end
    return changes
end

"""
    accel_sign_changes(knots; atol=0) -> Int
    accel_sign_changes(tr::TrajectoryResult; atol=0) -> Int

Count consecutive nonzero acceleration sign flips along PVA knots (comfort
proxy aligned with A* [`path_accel_sign_changes`](@ref)-style audits).
Zero-|a| samples (within `atol`) do not flip the remembered sign.
"""
function accel_sign_changes(knots::AbstractVector{<:PVA}; atol::Real = 0)
    atol_f = float(atol)
    atol_f >= 0 || throw(ArgumentError("atol must be nonnegative"))
    length(knots) <= 1 && return 0
    changes = 0
    prev_sign = 0
    @inbounds for s in knots
        a = s.a
        abs(a) <= atol_f && continue
        sg = a > 0 ? 1 : -1
        if prev_sign != 0 && sg != prev_sign
            changes += 1
        end
        prev_sign = sg
    end
    return changes
end

accel_sign_changes(tr::TrajectoryResult; atol::Real = 0) =
    accel_sign_changes(tr.knots; atol = atol)

"""
    velocity_sign_changes(knots; atol=0) -> Int
    velocity_sign_changes(tr::TrajectoryResult; atol=0) -> Int

Count consecutive nonzero velocity sign flips along PVA knots (direction
reversal audit).  Zero-|v| samples (within `atol`) do not flip the remembered
sign.
"""
function velocity_sign_changes(knots::AbstractVector{<:PVA}; atol::Real = 0)
    atol_f = float(atol)
    atol_f >= 0 || throw(ArgumentError("atol must be nonnegative"))
    length(knots) <= 1 && return 0
    changes = 0
    prev_sign = 0
    @inbounds for s in knots
        v = s.v
        abs(v) <= atol_f && continue
        sg = v > 0 ? 1 : -1
        if prev_sign != 0 && sg != prev_sign
            changes += 1
        end
        prev_sign = sg
    end
    return changes
end

velocity_sign_changes(tr::TrajectoryResult; atol::Real = 0) =
    velocity_sign_changes(tr.knots; atol = atol)

"""
    profile_metrics(pr) -> NamedTuple

Comfort / effort summary for a jerk profile: duration, absolute jerk impulse,
time-weighted mean `|j|`, coast time, active phase count, and jerk sign flips
(aligned in spirit with A* `path_metrics`).
"""
function profile_metrics(pr::Profile{T}) where {T}
    length(pr.times) == length(pr.jerks) ||
        throw(ArgumentError("times/jerks length mismatch"))
    dur = profile_duration(pr)
    abs_j = abs_jerk_impulse(pr)
    mean_j = dur == zero(T) ? zero(T) : abs_j / dur
    return (;
        n_phases = length(pr.times),
        duration = dur,
        abs_jerk_impulse = abs_j,
        mean_abs_jerk = mean_j,
        coast_duration = coast_duration(pr),
        active_phases = active_phase_count(pr),
        jerk_sign_changes = jerk_sign_changes(pr),
    )
end

"""Multi-axis synchronized result."""
struct SyncResult{T<:AbstractFloat}
    trajectories::Vector{TrajectoryResult{T}}
    duration::T
end

# --------------------------- kinematics ---------------------------------

@inline function step_pva(p, v, a, j, t)
    p, v, a, j, t = promote(float(p), float(v), float(a), float(j), float(t))
    # Multiply each coefficient before another power of time. In particular,
    # a large finite coast time must not form Inf * 0 through t^2 or t^3.
    ta, tj = t * a, t * j
    t2j = t * tj
    p2 = p + t * (v + ta / 2 + t2j / 6)
    v2 = v + ta + t2j / 2
    a2 = a + tj
    return p2, v2, a2
end

"""Integrate a jerk profile from `s0`; returns knot PVA including the start."""
function integrate_profile(s0::PVA{T}, pr::Profile{T}) where {T}
    n = length(pr.times)
    knots = Vector{PVA{T}}(undef, n + 1)
    knots[1] = s0
    p, v, a = s0.p, s0.v, s0.a
    @inbounds for i in 1:n
        p, v, a = step_pva(p, v, a, pr.jerks[i], pr.times[i])
        knots[i + 1] = PVA{T}(p, v, a)
    end
    return knots
end

function _sample_budget(limit::Integer)
    !(limit isa Bool) && 1 <= limit <= typemax(Int) ||
        throw(ArgumentError("max_samples must be a positive platform integer"))
    return Int(limit)
end

# Count in floating point before converting to Int. A tiny positive spacing
# can overflow even the count, well before the caller could allocate a grid.
function _sample_steps(duration, spacing, available)
    ratio = duration / spacing
    isfinite(ratio) && ratio < typemax(Int) && ratio <= available && available >= 1 ||
        throw(ArgumentError("requested sampling exceeds max_samples"))
    return max(1, ceil(Int, ratio))
end

"""
Sample (t, p, v, a, j) at spacing `dt` including every knot. Optional
`max_samples` bounds the grid including its initial state before allocation.
"""
function sample_profile(s0::PVA{T}, pr::Profile{T}; dt::Real = 0.01,
                        max_samples::Integer = typemax(Int)) where {T}
    dtT = T(dt)
    isfinite(dtT) && dtT > 0 || throw(ArgumentError("dt must be finite and positive"))
    remaining = _sample_budget(max_samples) - 1
    subdivisions = map(pr.times) do duration
        steps = _sample_steps(duration, dtT, remaining)
        remaining -= steps
        steps
    end
    ts = T[0]
    ps = T[s0.p]
    vs = T[s0.v]
    as_ = T[s0.a]
    js = T[isempty(pr.jerks) ? zero(T) : pr.jerks[1]]
    p, v, a = s0.p, s0.v, s0.a
    t_abs = zero(T)
    @inbounds for i in eachindex(pr.times)
        ti = pr.times[i]
        ji = pr.jerks[i]
        n_steps = subdivisions[i]
        # Evaluate from the phase origin. Repeated additions of a small h
        # can move the timestamp and state off the exact integrated knot.
        for k in 1:n_steps
            local_time = k == n_steps ? ti : ti * T(k / n_steps)
            pk, vk, ak = step_pva(p, v, a, ji, local_time)
            push!(ts, t_abs + local_time)
            push!(ps, pk)
            push!(vs, vk)
            push!(as_, ak)
            push!(js, ji)
        end
        t_abs += ti
        p, v, a = ps[end], vs[end], as_[end]
    end
    return ts, ps, vs, as_, js
end

"""
Evaluate `(p, v, a, j)` at absolute time `t` on a single-axis profile
(Ruckig-style online query; clamps to `[0, duration]`).
"""
function at_time(s0::PVA{T}, pr::Profile{T}, t::Real) where {T}
    tt = T(t)
    isnan(tt) && throw(ArgumentError("query time cannot be NaN"))
    tt < 0 && (tt = zero(T))
    dur = profile_duration(pr)
    tt > dur && (tt = dur)
    p, v, a = s0.p, s0.v, s0.a
    j_last = zero(T)
    elapsed = zero(T)
    @inbounds for i in eachindex(pr.times)
        ti, ji = pr.times[i], pr.jerks[i]
        iszero(ti) && continue
        boundary = elapsed + ti
        if tt < dur && tt < boundary
            # At an interior knot this API returns the finishing jerk.
            # Compare absolute times before subtracting the phase origin.
            if tt == elapsed && tt > 0
                return PVA{T}(p, v, a), j_last
            end
            p, v, a = step_pva(p, v, a, ji, min(ti, tt - elapsed))
            return PVA{T}(p, v, a), ji
        end
        # At the summed endpoint include even pulses shorter than an ulp
        # of the accumulated time. Their acceleration change can be large.
        p, v, a = step_pva(p, v, a, ji, ti)
        elapsed = boundary
        j_last = ji
    end
    return PVA{T}(p, v, a), j_last
end

"""Merge adjacent phases with near-zero duration or equal jerk."""
function simplify_segments(times::AbstractVector{T}, jerks::AbstractVector{T};
                           t_tol::Real = T_TOL) where {T<:AbstractFloat}
    length(times) == length(jerks) || throw(ArgumentError("length mismatch"))
    tt = T[]
    jj = T[]
    @inbounds for i in eachindex(times)
        ti = times[i]
        ti <= t_tol && continue
        if !isempty(tt) && jj[end] == jerks[i]
            tt[end] += ti
        else
            push!(tt, ti)
            push!(jj, jerks[i])
        end
    end
    if isempty(tt)
        push!(tt, zero(T))
        push!(jj, zero(T))
    end
    return tt, jj
end

# --------------------------- TOPICO helpers -----------------------------

"""Shift absolute acceleration by a constant gravity / bias vector."""
function compensate_global(state_in::AbstractMatrix, a_global::AbstractVector,
                           a_max_in::AbstractMatrix, a_min_in::AbstractMatrix)
    size(state_in, 2) >= 3 || throw(ArgumentError("state needs columns [P V A]"))
    size(state_in, 1) == length(a_global) || throw(ArgumentError("a_global length"))
    size(a_max_in) == size(a_min_in) || throw(ArgumentError("A_max/A_min shape"))
    size(a_max_in, 1) == size(state_in, 1) || throw(ArgumentError("axis mismatch"))

    Base.require_one_based_indexing(state_in, a_global, a_max_in, a_min_in)
    S = _evaluation_float_type(state_in, a_global, a_max_in, a_min_in)
    state_out = S.(state_in)
    bias = S.(a_global)
    state_out[:, 3] .+= bias
    return state_out, S.(a_max_in) .+ bias, S.(a_min_in) .+ bias
end

# Derive a common floating output type before allocating integration results.
# Integer state arrays must not force fractional motion back into integer slots.
function _evaluation_float_type(arrays...)
    type = Union{}
    for array in arrays
        type = promote_type(type, float(eltype(array)))
    end
    return type === Union{} ? Float64 : type
end

"""
Evolve a waypoint that carries tangential velocity / acceleration
columns `[P V A VP AP]` forward by per-axis time `T`.
Does **not** alias the input (notebook bug: `Waypoints_evolved = Waypoints`).
"""
function evolve_waypoints(waypoints::AbstractMatrix, T::AbstractVecOrMat)
    size(waypoints, 2) >= 5 || throw(ArgumentError("waypoints need 5 columns"))
    Base.require_one_based_indexing(waypoints, T)
    t = vec(T)
    size(waypoints, 1) == length(t) || throw(ArgumentError("T length must match axes"))
    all(isfinite, t) || throw(ArgumentError("waypoint times must be finite"))
    S = _evaluation_float_type(waypoints, T)
    out = S.(waypoints)
    @inbounds for ax in axes(out, 1)
        p, v, _ = step_pva(S(waypoints[ax,1]), S(waypoints[ax,4]),
            S(waypoints[ax,5]), zero(S), S(t[ax]))
        out[ax,1] = p
        out[ax,4] = v
    end
    return out
end

"""Subtract waypoint-frame velocity / acceleration bias (prediction frame)."""
function predict_state(p_init, v_init, a_init, p_wayp, v_wayp, a_wayp,
                       vp_wayp, ap_wayp, v_max, v_min, a_max, a_min)
    return (
        p_init,
        v_init .- vp_wayp,
        a_init .- ap_wayp,
        p_wayp,
        v_wayp .- vp_wayp,
        a_wayp .- ap_wayp,
        v_max .- vp_wayp,
        v_min .- vp_wayp,
        a_max .- ap_wayp,
        a_min .- ap_wayp,
    )
end

"""Rotate a 2-vector by `alpha` without mutating the input."""
function rotate_state(alpha::Real, input::AbstractVector)
    length(input) == 2 || throw(ArgumentError("rotate_state requires 2 axes"))
    c, s = cos(alpha), sin(alpha)
    return [c * input[1] + s * input[2], c * input[2] - s * input[1]]
end

"""Velocity reachable after braking from acceleration `a` with jerk `j`."""
max_v_from_a(a, v, j) = a^2 / (2 * j) + v

"""Peak |acceleration| needed to change velocity under constant |j|."""
function max_a_from_v(v, v_target, j)
    delta = 2 * j * (v_target - v)
    delta < 0 && return oftype(v, NaN)
    return sqrt(delta)
end

"""
Feasibility code for a (V, A) sample against box limits (TOPICO semantics).

| code | meaning |
| --- | --- |
| 0 | feasible |
| 1/2 | A above/below limits |
| 3/4 | V above/below limits |
| 5/6 | forward braking would cross the upper/lower speed bound |
| 7/8 | backward integration would cross the lower/upper speed bound |

Use the default `direction=:forward` for an initial state and `:backward`
for a terminal state. Only the acceleration pointing toward a bound can
cause a future violation of that bound.
"""
function feasibility_code(v, a, lim::Limits; slack::Real = 1e-12,
                          direction::Symbol = :forward)
    isfinite(v) && isfinite(a) || throw(ArgumentError("velocity and acceleration must be finite"))
    isfinite(slack) && slack >= 0 || throw(ArgumentError("slack must be finite and nonnegative"))
    direction in (:forward, :backward) || throw(ArgumentError("direction must be :forward or :backward"))
    vmax = lim.v_max + slack * max(one(lim.v_max), abs(lim.v_max))
    vmin = lim.v_min - slack * max(one(lim.v_min), abs(lim.v_min))
    amax = lim.a_max + slack * max(one(lim.a_max), abs(lim.a_max))
    amin = lim.a_min - slack * max(one(lim.a_min), abs(lim.a_min))
    a > amax && return 0x01
    a < amin && return 0x02
    v > vmax && return 0x03
    v < vmin && return 0x04
    if direction === :forward
        a > 0 && v + (a / (-lim.j_min)) * (a / 2) > vmax && return 0x05
        a < 0 && v - (a / lim.j_max) * (a / 2) < vmin && return 0x06
    else
        a > 0 && v - (a / lim.j_max) * (a / 2) < vmin && return 0x07
        a < 0 && v + (a / (-lim.j_min)) * (a / 2) > vmax && return 0x08
    end
    return 0x00
end

"""
Scale box limits toward zero by factors `σv, σa, σj ∈ (0, 1]`
(TopiCo `b_sync_V/A/J` / Ruckig resource reduction for timed sync).
"""
function scale_limits(lim::Limits{T}, σv::Real, σa::Real, σj::Real) where {T}
    (0 < σv <= 1 && 0 < σa <= 1 && 0 < σj <= 1) ||
        throw(ArgumentError("scale factors must lie in (0, 1]"))
    return Limits(
        T(σv) * lim.v_max,
        T(σv) * lim.v_min,
        T(σa) * lim.a_max,
        T(σa) * lim.a_min,
        T(σj) * lim.j_max,
        T(σj) * lim.j_min,
    )
end

"""
Ruckig-style brake pre-trajectory: bring `(v, a)` into the feasible box with
bounded jerk, returning `(profile, state_after)`. Identity when already feasible.
The bounded ramps can include a constant acceleration phase. A restricted
`max_phases` or missing acceleration authority can leave a partial recovery.
Check `feasibility_code(state_after.v, state_after.a, lim)` before continuing.
"""
function brake_to_feasible(s0::PVA{T}, lim::Limits{T}; max_phases::Int = 8) where {T}
    all(isfinite, (s0.p, s0.v, s0.a)) ||
        throw(ArgumentError("brake initial state must be finite"))
    max_phases >= 0 || throw(ArgumentError("max_phases must be nonnegative"))
    times, jerks = T[], T[]
    state = s0
    limF = finite_jerk_limits(lim)
    function emit!(j, t)
        t = T(t)
        j = T(j)
        t <= zero(T) && return true
        length(times) < max_phases || return false
        isfinite(t) && isfinite(j) || return false
        p, v, a = step_pva(state.p, state.v, state.a, j, t)
        all(isfinite, (p, v, a)) || return false
        push!(times, t)
        push!(jerks, j)
        state = PVA{T}(p, v, a)
        return true
    end
    function result()
        isempty(times) && return Profile(T[zero(T)], T[zero(T)]), state
        tt, jj = simplify_segments(times, jerks; t_tol=0)
        return Profile(tt, jj), state
    end
    feasibility_code(state.v, state.a, limF) == 0x00 && return result()
    # First remove any acceleration violation with the fastest inward jerk.
    if state.a > limF.a_max
        emit!(limF.j_min, (limF.a_max - state.a) / limF.j_min) || return result()
    elseif state.a < limF.a_min
        emit!(limF.j_max, (limF.a_min - state.a) / limF.j_max) || return result()
    end
    feasibility_code(state.v, state.a, limF) == 0x00 && return result()
    # A lasting recovery at constant velocity needs zero acceleration to be
    # admissible. Retain the partial recovery for boxes without that state.
    limF.a_min <= 0 <= limF.a_max || return result()
    a, v = state.a, state.v
    jzero = a > 0 ? limF.j_min : limF.j_max
    tzero = -a / jzero
    v_after = v + a * tzero / 2
    isfinite(v_after) || return result()
    if limF.v_min <= v_after <= limF.v_max
        emit!(jzero, tzero)
        return result()
    end
    target = clamp(v_after, limF.v_min, limF.v_max)
    d = target > v_after ? one(T) : -one(T)
    jr = d > 0 ? limF.j_max : -limF.j_min
    jf = d > 0 ? -limF.j_min : limF.j_max
    a_in = d * a
    delta = d * (target - v)
    peak_limit = d > 0 ? limF.a_max : -limF.a_min
    peak_limit > 0 || return result()
    r = (inv(jr) + inv(jf)) / 2
    radicand = (delta + a_in * (a_in / (2jr))) / r
    isfinite(radicand) && radicand >= 0 || return result()
    peak = min(peak_limit, sqrt(radicand))
    peak > 0 || return result()
    t1 = (peak - a_in) / jr
    t3 = peak / jf
    ramp_delta = (peak - a_in) * ((peak + a_in) / (2jr)) + peak * (peak / (2jf))
    hold = max(zero(T), (delta - ramp_delta) / peak)
    emit!(d * jr, t1) || return result()
    emit!(zero(T), hold) || return result()
    emit!(-d * jf, t3)
    return result()
end

"""Forward-integrate segment lists (row = axis) from initial PVA."""
function evaluate_segments(times::AbstractMatrix, jerks::AbstractMatrix,
                           p0::AbstractVector, v0::AbstractVector, a0::AbstractVector)
    n_axes = length(p0)
    length(v0) == length(a0) == n_axes || throw(ArgumentError("initial-state axis count mismatch"))
    size(times, 1) == n_axes || throw(ArgumentError("times rows"))
    size(jerks) == size(times) || throw(ArgumentError("jerks shape"))
    Base.require_one_based_indexing(times, jerks, p0, v0, a0)
    all(t -> isfinite(t) && t >= 0, times) || throw(ArgumentError("phase times must be finite and nonnegative"))
    all(isfinite, jerks) || throw(ArgumentError("jerks must be finite"))
    S = _evaluation_float_type(times, jerks, p0, v0, a0)
    n = size(times, 2)
    P, V, A = (zeros(S, n_axes, n) for _ in 1:3)
    @inbounds for ax in 1:n_axes
        p, v, a = S(p0[ax]), S(v0[ax]), S(a0[ax])
        for k in 1:n
            p, v, a = step_pva(p, v, a, S(jerks[ax,k]), S(times[ax,k]))
            P[ax,k], V[ax,k], A[ax,k] = p, v, a
        end
    end
    return P, V, A
end

"""
Trim / pad per-axis segment lists so each axis ends at time `T[ax]`.
"""
function cut_segments_to_time(times::Vector{<:AbstractVector},
                              jerks::Vector{<:AbstractVector},
                              T::AbstractVector)
    n = length(times)
    length(jerks) == n == length(T) || throw(ArgumentError("axis count mismatch"))
    Base.require_one_based_indexing(times, jerks, T)
    for ax in 1:n
        length(times[ax]) == length(jerks[ax]) ||
            throw(ArgumentError("phase time/jerk length mismatch on axis $ax"))
        Base.require_one_based_indexing(times[ax], jerks[ax])
        all(t -> isfinite(t) && t >= 0, times[ax]) ||
            throw(ArgumentError("phase times must be finite and nonnegative"))
        all(isfinite, jerks[ax]) || throw(ArgumentError("jerks must be finite"))
    end
    all(t -> isfinite(t) && t >= 0, T) ||
        throw(ArgumentError("target times must be finite and nonnegative"))
    S = _evaluation_float_type(T, times..., jerks...)
    t_out, j_out = [S[] for _ in 1:n], [S[] for _ in 1:n]
    @inbounds for ax in 1:n
        target = S(T[ax])
        promoted_duration = sum(S, times[ax]; init=zero(S))
        nominal_duration = eltype(times[ax]) <: AbstractFloat ?
            S(sum(times[ax])) : promoted_duration
        if !isempty(times[ax]) && (target == nominal_duration || target >= promoted_duration)
            # Never shorten the profile at its own (possibly rounded) end.
            t_out[ax] = S.(times[ax])
            j_out[ax] = S.(jerks[ax])
            if target != nominal_duration && target > promoted_duration
                push!(t_out[ax], target - promoted_duration)
                push!(j_out[ax], zero(S))
            end
            continue
        end
        elapsed = zero(S)
        for k in eachindex(times[ax])
            duration = S(times[ax][k])
            boundary = elapsed + duration
            push!(j_out[ax], S(jerks[ax][k]))
            if target < boundary
                # Include a zero-duration marker at an interior switch so
                # evaluate_at_time retains its right-hand jerk convention.
                push!(t_out[ax], min(duration, target - elapsed))
                break
            end
            push!(t_out[ax], duration)
            elapsed = boundary
        end
        if isempty(t_out[ax])
            push!(t_out[ax], target)
            push!(j_out[ax], zero(S))
        end
    end
    return t_out, j_out
end

"""
Evaluate state at absolute times `T` given per-axis profiles.
Fixes the notebook bug that wrote `P = J_remaining[end]`.
"""
function evaluate_at_time(p0::AbstractVector, v0::AbstractVector, a0::AbstractVector,
                          times::Vector{<:AbstractVector}, jerks::Vector{<:AbstractVector},
                          T::AbstractVector)
    n = length(p0)
    length(v0) == length(a0) == length(times) == length(jerks) == length(T) == n ||
        throw(ArgumentError("axis count mismatch"))
    Base.require_one_based_indexing(p0, v0, a0, T)
    t_cut, j_cut = cut_segments_to_time(times, jerks, T)
    S = _evaluation_float_type(p0, v0, a0, T, t_cut..., j_cut...)
    P, V, A, J = (zeros(S, n) for _ in 1:4)
    @inbounds for ax in 1:n
        p, v, a = S(p0[ax]), S(v0[ax]), S(a0[ax])
        j_last = zero(S)
        for k in eachindex(t_cut[ax])
            j_last = S(j_cut[ax][k])
            p, v, a = step_pva(p, v, a, j_last, S(t_cut[ax][k]))
        end
        P[ax], V[ax], A[ax], J[ax] = p, v, a, j_last
    end
    return P, V, A, J
end

# --------------------------- TOTG Newton solver -------------------------

@inline function jerk_program(polarity::Int, lim::Limits{T}) where {T}
    # polarity +1: accelerate first with +j_max; -1: mirrored
    if polarity >= 0
        return T[lim.j_max, 0, lim.j_min, 0, lim.j_min, 0, lim.j_max]
    else
        return T[lim.j_min, 0, lim.j_max, 0, lim.j_max, 0, lim.j_min]
    end
end

"""Case id 1..8 — same saturation pattern as `totg_test.jl`.

Polarity `-1` mirrors the pinned faces along with the jerk program: the first
ramp saturates `a_min`, the second `a_max`, and the cruise sits at `v_min`.
"""
function case_residuals(case::Int, knots::Vector{PVA{T}}, times::AbstractVector{T},
                        lim::Limits{T}, polarity::Int = 1) where {T}
    return _case_residuals(case, knots[2].a, knots[4].v, knots[6].a, times, lim, polarity)
end

@inline function _case_residuals(case::Int, a1::T, v3::T, a5::T, times::AbstractVector{T},
                                 lim::Limits{T}, polarity::Int) where {T}
    case in 1:8 || throw(ArgumentError("case must be 1..8"))
    pos = polarity >= 0
    a1 -= pos ? lim.a_max : lim.a_min
    a5 -= pos ? lim.a_min : lim.a_max
    v3 -= pos ? lim.v_max : lim.v_min
    t2, t4, t6 = times[2], times[4], times[6]
    if case == 1
        return (a1, a5, v3)
    elseif case == 2
        return (a1, a5, t4)
    elseif case == 3
        return (t2, a5, v3)
    elseif case == 4
        return (a1, t6, v3)
    elseif case == 5
        return (t2, t6, v3)
    elseif case == 6
        return (t2, a5, t4)
    elseif case == 7
        return (a1, t6, t4)
    else
        return (t2, t6, t4)
    end
end

"""
Endpoint, `a₃ ≈ 0` and case residuals of a 7-phase program. Steps the knots
exactly like [`integrate_profile`](@ref) but keeps only the ones the residuals
read, so Newton's inner loop does not allocate a `Profile` or knot vector.
"""
function profile_residuals(times::AbstractVector{T}, s0::PVA{T}, sf::PVA{T},
                           lim::Limits{T}, case::Int, jerks::AbstractVector{T}) where {T}
    length(times) == length(jerks) == N_PHASES ||
        throw(ArgumentError("expected $N_PHASES phase times and jerks"))
    p, v, a = s0.p, s0.v, s0.a
    a1 = v3 = a3 = a5 = zero(T)
    @inbounds for i in 1:N_PHASES
        p, v, a = step_pva(p, v, a, jerks[i], times[i])
        if i == 1
            a1 = a
        elseif i == 3
            v3, a3 = v, a
        elseif i == 5
            a5 = a
        end
    end
    # `jerk_program` starts with j_max (> 0) for polarity +1, j_min (< 0) for -1.
    c1, c2, c3 = _case_residuals(case, a1, v3, a5, times, lim, jerks[1] < 0 ? -1 : 1)
    return (p - sf.p, v - sf.v, a - sf.a, a3, c1, c2, c3)
end

function fd_jacobian!(J::Matrix{T}, times::Vector{T}, s0, sf, lim, case, jerks;
                      eps::T = cbrt(eps(T))) where {T}
    r0 = profile_residuals(times, s0, sf, lim, case, jerks)
    @inbounds for j in 1:N_PHASES
        tj = times[j]
        h = eps * max(abs(tj), one(T))
        times[j] = tj + h
        rp = profile_residuals(times, s0, sf, lim, case, jerks)
        times[j] = tj
        for i in 1:N_PHASES
            J[i, j] = (rp[i] - r0[i]) / h
        end
    end
    return r0
end

"""
Analytical Jacobian of the 7 residuals w.r.t. phase times via the chain rule
through constant-jerk integration (faster / more stable than FD near coasts).
"""
function analytic_jacobian!(J::Matrix{T}, times::Vector{T}, s0::PVA{T}, sf::PVA{T},
                            lim::Limits{T}, case::Int, jerks::AbstractVector{T}) where {T}
    r0 = profile_residuals(times, s0, sf, lim, case, jerks)
    # Column k: the end of phase k moves with ∂(p,v,a)/∂t_k = (v + t a + t² j/2,
    # a + t j, j) taken at the knot starting phase k; later phases (fixed times)
    # propagate it linearly. The pinned knots a₁, (v₃, a₃) and a₅ read the same
    # propagation as it passes the end of phases 1, 3 and 5 (zero before k).
    v, a = s0.v, s0.a   # knot starting phase k
    @inbounds for k in 1:N_PHASES
        tk = times[k]
        jk = jerks[k]
        dp = v + tk * a + (tk * tk) * jk / 2
        dv = a + tk * jk
        da = jk
        da1 = dv3 = da3 = da5 = zero(T)
        k == 1 && (da1 = da)
        k == 3 && (dv3 = dv; da3 = da)
        k == 5 && (da5 = da)
        for i in (k + 1):N_PHASES
            ti = times[i]
            # p' = p + t v + t²/2 a + t³/6 j  →  dp' = dp + t dv + t²/2 da
            # v' = v + t a + t²/2 j            →  dv' = dv + t da
            # a' = a + t j                     →  da' = da
            dp, dv, da = (dp + ti * dv + (ti * ti) / 2 * da, dv + ti * da, da)
            i == 3 && (dv3 = dv; da3 = da)
            i == 5 && (da5 = da)
        end
        # Residual derivatives: r = (pN-pf, vN-vf, aN-af, a3, c1, c2, c3)
        J[1, k] = dp
        J[2, k] = dv
        J[3, k] = da
        J[4, k] = da3
        c1, c2, c3 = _case_residual_derivs(case, k, da1, dv3, da5)
        J[5, k] = c1
        J[6, k] = c2
        J[7, k] = c3
        _, v, a = step_pva(zero(T), v, a, jk, tk)
    end
    return r0
end

@inline function _case_residual_derivs(case::Int, k::Int, da1::T, dv3::T, da5::T) where {T}
    dt2 = k == 2 ? one(T) : zero(T)
    dt4 = k == 4 ? one(T) : zero(T)
    dt6 = k == 6 ? one(T) : zero(T)
    if case == 1
        return da1, da5, dv3
    elseif case == 2
        return da1, da5, dt4
    elseif case == 3
        return dt2, da5, dv3
    elseif case == 4
        return da1, dt6, dv3
    elseif case == 5
        return dt2, dt6, dv3
    elseif case == 6
        return dt2, da5, dt4
    elseif case == 7
        return da1, dt6, dt4
    else
        return dt2, dt6, dt4
    end
end

"""
Newton step `δ = (J + 1e-8 I) \\ r` in preallocated storage. BLAS floats use the
LAPACK `getrf`/`getrs` pair that `\\` dispatches to, so steps match it bit for
bit; returns `false` wherever `\\` would throw (singular or non-finite matrix).
"""
function _damped_solve!(δ::Vector{T}, A::Matrix{T}, ipiv::Vector{BlasInt},
                        J::Matrix{T}, r) where {T}
    copyto!(A, J)
    @inbounds for i in 1:N_PHASES
        A[i, i] += T(1e-8)
        δ[i] = r[i]
    end
    if T <: BlasFloat && !istril(A) && !istriu(A)
        all(isfinite, A) || return false
        # Julia 1.10 allocates pivots itself. Newer versions accept the
        # reusable buffer. In both cases solve with the pivots from getrf!.
        _, pivots, info = applicable(LAPACK.getrf!, A, ipiv) ?
            LAPACK.getrf!(A, ipiv; check=false) : LAPACK.getrf!(A; check=false)
        iszero(info) || return false
        LAPACK.getrs!('N', A, pivots, δ)
    else
        # Triangular systems / non-BLAS element types: the generic `\` path.
        try
            copyto!(δ, A \ δ)
        catch
            return false
        end
    end
    return true
end

function project_nonnegative!(t::Vector{T}) where {T}
    @inbounds for i in eachindex(t)
        t[i] < 0 && (t[i] = zero(T))
    end
    return t
end

# An absolute residual threshold must not create acceleration or speed
# authority larger than the actual interval. Public within_limits keeps its
# explicitly requested absolute tolerance for independent audits.
_solver_tol(lo, hi, tol) = min(tol, (hi-lo)*1e-6)

function _solver_limits(tr, lim; tol=1e-6)
    return _inside_box(peak_states(tr), lim,
                       _solver_tol(lim.v_min, lim.v_max, tol),
                       _solver_tol(lim.a_min, lim.a_max, tol),
                       _solver_tol(lim.j_min, lim.j_max, tol))
end

function _goal_met(terminal, goal, lim; tol=1e-6)
    return abs(terminal.p - goal.p) <= tol &&
           (isnan(goal.v) || abs(terminal.v-goal.v) <= _solver_tol(lim.v_min, lim.v_max, tol)) &&
           (isnan(goal.a) || abs(terminal.a-goal.a) <= _solver_tol(lim.a_min, lim.a_max, tol))
end

function knots_respect_limits(knots::Vector{PVA{T}}, lim::Limits{T};
                              tol::Real = 1e-6,
                              profile::Union{Nothing,Profile{T}} = nothing) where {T}
    if profile !== nothing
        peaks = _peak_states(knots, profile)
        return peaks.v_max <= lim.v_max + tol && peaks.v_min >= lim.v_min - tol &&
               peaks.a_max <= lim.a_max + tol && peaks.a_min >= lim.a_min - tol
    end
    @inbounds for s in knots
        s.v > lim.v_max + tol && return false
        s.v < lim.v_min - tol && return false
        s.a > lim.a_max + tol && return false
        s.a < lim.a_min - tol && return false
    end
    return true
end

function initial_guess(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}, case::Int,
                       polarity::Int) where {T}
    # Heuristic durations from limit saturations; zeros where the case forces them.
    jamax = max(abs(lim.j_max), abs(lim.j_min))
    apeak = max(abs(lim.a_max), abs(lim.a_min))
    t_acc = apeak / jamax
    dp = abs(sf.p - s0.p)
    v_parts = T[abs(lim.v_max), abs(lim.v_min), abs(s0.v), one(T)]
    isfinite(sf.v) && push!(v_parts, abs(sf.v))
    v_ref = maximum(v_parts)
    t_cruise = dp / v_ref
    t = fill(max(t_acc, T(1e-3)), N_PHASES)
    t[2] = max(t_cruise / 3, T(1e-3))
    t[4] = max(t_cruise / 3, T(1e-3))
    t[6] = max(t_cruise / 3, T(1e-3))
    # Soft-zero coasts required by the case so Newton starts near the manifold.
    if case in (3, 5, 6, 8)
        t[2] = zero(T)
    end
    if case in (2, 6, 7, 8)
        t[4] = zero(T)
    end
    if case in (4, 5, 7, 8)
        t[6] = zero(T)
    end
    # Mild polarity-dependent bias on short moves.
    if polarity < 0
        reverse!(t)
    end
    return t
end

function newton_solve_case(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}, case::Int,
                           polarity::Int; max_iter::Int = 40,
                           analytic::Bool = true,
                           t0::Union{Nothing,AbstractVector} = nothing) where {T}
    jerks = jerk_program(polarity, lim)
    t = t0 === nothing ? initial_guess(s0, sf, lim, case, polarity) : project_nonnegative!(Vector{T}(t0))
    length(t) == N_PHASES || throw(ArgumentError("t0 must have length $N_PHASES"))
    J = Matrix{T}(undef, N_PHASES, N_PHASES)
    # Iteration workspace: factorized step matrix, pivots, step, line-search trial.
    A = similar(J)
    ipiv = Vector{BlasInt}(undef, N_PHASES)
    δ = Vector{T}(undef, N_PHASES)
    trial = similar(δ)
    best_t = copy(t)
    best_res = typemax(T)
    for _ in 1:max_iter
        r = if analytic
            try
                analytic_jacobian!(J, t, s0, sf, lim, case, jerks)
            catch
                fd_jacobian!(J, t, s0, sf, lim, case, jerks)
            end
        else
            fd_jacobian!(J, t, s0, sf, lim, case, jerks)
        end
        res = norm(r)
        if res < best_res
            best_res = res
            best_t .= t
        end
        res < RES_TOL && break
        _damped_solve!(δ, A, ipiv, J, r) || break
        α = one(T)
        accepted = false
        for _ in 1:8
            trial .= t .- α .* δ
            project_nonnegative!(trial)
            r_trial = norm(profile_residuals(trial, s0, sf, lim, case, jerks))
            if r_trial < res
                t .= trial
                accepted = true
                break
            end
            α *= T(0.5)
        end
        accepted || break
    end
    t .= best_t
    pr = Profile(t, jerks)
    knots = integrate_profile(s0, pr)
    res = norm(profile_residuals(t, s0, sf, lim, case, jerks))
    ok = res < 1e-6 && all(≥(-TIME_EPS), t) && _goal_met(knots[end], sf, lim) &&
         _solver_limits(TrajectoryResult(pr, knots, case, polarity, true), lim)
    return TrajectoryResult(pr, knots, case, polarity, ok), res
end

"""Multi-start Newton over cases × polarities × seed guesses (Ruckig-style robustness)."""
function _solve_totg_newton(s0::PVA{T}, sf::PVA{T}, lim::Limits{T};
                            cases = 1:8, polarities = (1, -1)) where {T}
    seeds = Vector{Vector{T}}()
    push!(seeds, fill(T(1e-3), N_PHASES))
    push!(seeds, fill(T(0.05), N_PHASES))
    push!(seeds, fill(T(0.2), N_PHASES))
    push!(seeds, fill(T(1.0), N_PHASES))
    best = nothing
    best_T = typemax(T)
    best_res = typemax(T)
    fallback = nothing
    for case in cases
        for pol in polarities
            g0 = initial_guess(s0, sf, lim, Int(case), Int(pol))
            for seed in (g0, seeds...)
                tr, res = newton_solve_case(s0, sf, lim, Int(case), Int(pol); t0 = seed)
                if fallback === nothing || res < best_res
                    best_res = res
                    fallback = tr
                end
                if tr.feasible
                    dur = profile_duration(tr.profile)
                    if dur < best_T
                        best_T = dur
                        best = tr
                    end
                end
            end
        end
    end
    return best === nothing ? fallback : best
end

"""Concatenate two feasible profiles end-to-end."""
function _concat_results(s0::PVA{T}, tr1::TrajectoryResult{T}, tr2::TrajectoryResult{T}) where {T}
    times = vcat(tr1.profile.times, tr2.profile.times)
    jerks = vcat(tr1.profile.jerks, tr2.profile.jerks)
    tt, jj = simplify_segments(times, jerks; t_tol=0)
    pr = Profile(tt, jj)
    knots = integrate_profile(s0, pr)
    ok = tr1.feasible && tr2.feasible
    return TrajectoryResult(pr, knots, tr1.case, tr1.polarity, ok)
end

# A single guessed rest position may be unreachable for one of the two
# Newton subproblems. Stop once from each end and connect the resulting
# rest states analytically. Time reversal negates velocity and jerk only.
function _two_stop_bridge(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}) where {T}
    lim.v_min <= 0 <= lim.v_max && lim.a_min < 0 < lim.a_max || return nothing
    left_box = Limits(zero(T), zero(T), lim.a_max, lim.a_min, lim.j_max, lim.j_min)
    right_box = Limits(zero(T), zero(T), lim.a_max, lim.a_min, -lim.j_min, -lim.j_max)
    left, a = brake_to_feasible(s0, left_box)
    right, b = brake_to_feasible(PVA(sf.p, -sf.v, sf.a), right_box)
    _is_rest(a) && _is_rest(b) || return nothing
    # A computed stop can have a tiny residual velocity pointing away from
    # the other stop. Plan the middle piece between the two nominal rests.
    # The actual joined commands are reintegrated from s0 below.
    middle = solve_rest_to_rest_analytic(PVA(a.p, zero(T), zero(T)),
                                         PVA(b.p, zero(T), zero(T)), lim)
    middle.feasible || return nothing
    times = vcat(left.times, middle.profile.times, reverse(right.times))
    jerks = vcat(left.jerks, middle.profile.jerks, -reverse(right.jerks))
    pr = Profile(simplify_segments(times, jerks; t_tol=0)...)
    tr = TrajectoryResult(pr, integrate_profile(s0, pr), middle.case, middle.polarity, true)
    return endpoint_within_tol(tr, sf) && _solver_limits(tr, lim; tol=1e-6) ? tr : nothing
end

"""
Robust bridge: stop to rest at an intermediate position, then continue to the
goal. Not always time-optimal, but recovers many Newton failures (OTG practice).
"""
function _solve_totg_bridge(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}) where {T}
    best = nothing
    best_T = typemax(T)
    δ = sf.p - s0.p
    for α in T[0.0, 0.25, 0.5, 0.75, 1.0, -0.25, 1.25]
        p_mid = s0.p + α * δ
        mid = PVA{T}(p_mid, zero(T), zero(T))
        tr1 = _solve_totg_newton(s0, mid, lim)
        (tr1 === nothing || !tr1.feasible) && continue
        tr2 = if _is_rest(sf)
            tr_cf = solve_rest_to_rest_analytic(mid, sf, lim)
            tr_cf.feasible ? tr_cf : _solve_totg_newton(mid, sf, lim)
        else
            _solve_totg_newton(mid, sf, lim)
        end
        (tr2 === nothing || !tr2.feasible) && continue
        tr = _concat_results(s0, tr1, tr2)
        dur = profile_duration(tr.profile)
        if tr.feasible && dur < best_T && endpoint_within_tol(tr, sf) && _solver_limits(tr, lim; tol=1e-6)
            best_T = dur
            best = tr
        end
    end
    return best === nothing ? _two_stop_bridge(s0, sf, lim) : best
end

# Real roots of a*x² + b*x + c. Normalize before forming the discriminant
# and obtain the smaller root via their product to avoid cancellation.
# An absent root is represented by Inf, outside any finite search interval.
function _quadratic_roots(a, b, c)
    scale = max(abs(a), abs(b), abs(c))
    inf = oftype(scale, Inf)
    isfinite(scale) && scale > 0 || return inf, inf
    a, b, c = a/scale, b/scale, c/scale
    iszero(a) && return (iszero(b) ? inf : -c/b), inf
    d = muladd(b, b, -4a*c)
    d < 0 && return inf, inf
    iszero(d) && return -b/(2a), inf
    q = -(b + copysign(sqrt(d), b)) / 2
    return minmax(q/a, c/q)
end

include("plateau.jl")
include("profile_validation.jl")
include("free_endpoint.jl")
include("free_acceleration.jl")
include("free_timed.jl")

# For u = (jerk - jl)/(jh - jl) in [0,1] with fixed mass m and first
# moment b, the least second moment fills one interval centered at b/m.
# The greatest fills the complementary mass (1-u) into one interval.
@inline function _moment_switches(d0, d1, d2, jl, jh)
    span = jh - jl
    m = (d0 - jl)/span
    0 < m < 1 || return nothing
    b = (d1 - jl/2)/span
    m*m/2 <= b <= m*(1-m/2) || return nothing
    c = (d2 - jl/3)/span
    r = 1 - m
    low = b^2/m + m^3/12
    high = one(m)/3 - ((one(m)/2 - b)^2/r + r^3/12)
    low <= c <= high || return nothing
    return c - low <= high - c ? (b/m, m, -1) : ((one(m)/2 - b)/r, r, 1)
end

# Positive roots of A*w⁴ + B*w² + C*w - D² = 0. After scaling w, all
# roots are below 2. Dividing by w gives g(x) = x³ + b*x + c - d/x,
# whose positive turning points solve a quadratic in x². Bracket each
# monotone piece separately, including narrow intervals near a double root.
function _pulse_widths(A, B, C, D)
    roots = Float64[]
    A > 0 || return roots
    scale = max(sqrt(abs(B/A)), cbrt(abs(C/A)), sqrt(abs(D)/sqrt(A)))
    isfinite(scale) && scale > 0 || return roots
    b = B/A/scale/scale
    c = C/A/scale/scale/scale
    d = (D/sqrt(A)/scale/scale)^2
    g(x) = iszero(x) ? (iszero(d) ? c : -Inf) : x*(x*x+b) + c - d/x
    first = second = 0.0
    if b < 0 && b^2 > 12d
        y = (-b + sqrt(b^2 - 12d))/6
        first, second = sqrt(d/(3y)), sqrt(y)
    end
    lo = 0.0
    for hi in (first, second, 2.0)
        hi > lo || continue
        left, right = lo, hi
        gl, gh = g(left), g(right)
        if signbit(gl) != signbit(gh) && !iszero(gl) && !iszero(gh)
            while true
                mid = left + (right-left)/2
                left < mid < right || break
                if signbit(g(mid)) == signbit(gl)
                    left = mid
                else
                    right = mid
                end
            end
            push!(roots, scale*right)
        end
        abs(gh) <= 32eps(Float64) && push!(roots, scale*hi)
        lo = hi
    end
    return roots
end

# Correct roundoff in a root by using the terminal state of the actual
# profile. Moving a switch by δ adds a jerk impulse Δj*δ at that switch,
# whose contributions to final (p,v,a) are (r²/2,r,1) times that impulse,
# with r the time left. Eliminate the two impulses to solve for Δduration.
function _polish_switches(tr::TrajectoryResult{T}, sf::PVA{T}) where {T}
    s0 = tr.knots[1]
    for _ in 1:3
        endpoint_within_tol(tr, sf; atol=1e-6) && break
        s = tr.knots[end]
        dp, dv, da = sf.p - s.p, sf.v - s.v, sf.a - s.a
        t1, width, t3 = tr.profile.times
        outer, inner = tr.profile.jerks
        middle = t3 + width/2
        product = (width+t3)*t3/2
        denom = s.v - middle*s.a + product*outer
        iszero(denom) && break
        dt = (dp - middle*dv + product*da) / denom
        dw = (da - outer*dt) / (inner - outer)
        shift = (dv - s.a*dt - t3*(da-outer*dt)) / ((outer-inner)*width)
        times = T[t1 + shift, width + dw, t3 + dt - shift - dw]
        all(x -> isfinite(x) && x >= 0, times) && times[2] > 0 || break
        pr = Profile(times, tr.profile.jerks)
        tr = TrajectoryResult(pr, integrate_profile(s0, pr), tr.case, tr.polarity, true)
    end
    # For large coordinates a single ulp can exceed the absolute endpoint
    # tolerance. Try adjacent representable switch durations before rejecting
    # the root. Keep the same physical endpoint and limit tests.
    err = maximum(endpoint_error(tr, sf))
    if 1e-6 < err <= 8eps(sf.p)
        times = tr.profile.times
        for shifts in Iterators.product(-1:1, -1:1, -1:1)
            trial = nextfloat.(times, shifts)
            all(x -> isfinite(x) && x >= 0, trial) || continue
            pr = Profile(trial, tr.profile.jerks)
            candidate = TrajectoryResult(pr, integrate_profile(s0, pr), tr.case, tr.polarity, true)
            endpoint_within_tol(candidate, sf; atol=1e-6) && return candidate
        end
    end
    return tr
end

# With no active speed/acceleration plateau, an extremal jerk command has
# the form (outer, inner, outer). In reverse time x = t - τ the inner pulse
# is an interval. Its zeroth, first and second moments w, b, c must satisfy
# w*c = b² + w⁴/12. Use w itself as the unknown. Subtracting two nearly
# identical total durations to recover w loses short pulses.
function _moving_extrema(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}, polarities) where {T}
    T in (Float32, Float64) || return nothing, false
    dp = Float64(sf.p) - Float64(s0.p)
    v0, vf, a0, af = Float64.((s0.v, sf.v, s0.a, sf.a))
    best = nothing
    best_time = first_time = T(Inf)
    for polarity in polarities
        outer, inner = polarity > 0 ? (lim.j_max, lim.j_min) : (lim.j_min, lim.j_max)
        j = Float64(outer)
        span = Float64(inner) - j
        # At t = t0 + k*w the final acceleration is exact. With only the
        # outer jerk, t0 brings us to relative position p and speed v.
        t0, k = (af-a0)/j, -span/j
        p, v, _ = step_pva(0., v0, a0, j, t0)
        if 0 < t0 <= floatmax(T) && abs(p-dp) <= 1e-9 && abs(v-vf) <= 1e-9
            pr = Profile(T[t0], T[outer])
            tr = TrajectoryResult(pr, integrate_profile(s0, pr), 8, polarity, true)
            _goal_met(tr.knots[end], sf, lim) && _solver_limits(tr, lim) && return tr, true
        end
        # b = b0 + b1*w + k*w²/2
        # c = c0 + c1*w + k*b1*w² + k²*w³/3
        b0, b1 = (vf-v)/span, af/j
        c0, c1 = 2*(dp-p)/span, 2v/j
        for w in _pulse_widths((k^2-1)/12, c1-b1^2-k*b0, c0-2b0*b1, b0)
            t = t0 + k*w
            0 < w <= t*(1+1e-9) || continue
            center = b0/w + b1 + k*w/2
            first, last = t-center-w/2, center-w/2
            # With asymmetric jerk, t0 and k*w may be large and cancel.
            # Permit a near-zero initial guess here. Only a nonnegative,
            # reintegrated profile may pass the endpoint and limit checks.
            min(first, last) >= -sqrt(eps(Float64))*max(t, abs(t0), k*w) || continue
            times = T[max(0, first), w, max(0, last)]
            duration = sum(times)
            duration < best_time || continue
            pr = Profile(times, T[outer, inner, outer])
            tr = TrajectoryResult(pr, integrate_profile(s0, pr), 8, polarity, true)
            tr = _polish_switches(tr, sf)
            _goal_met(tr.knots[end], sf, lim) || continue
            duration = profile_duration(tr.profile)
            first_time = min(first_time, duration)
            duration < best_time && _solver_limits(tr, lim) || continue
            best_time, best = duration, tr
        end
    end
    # A bound can rule out the first two roots while the third is legal.
    # Only a feasible first root can skip comparison with the plateau cases.
    return best, best !== nothing && best_time == first_time
end

# First solve a stop with jerk bounds alone. Unlike the seven-phase Newton
# program, the middle jerk need not cross a = 0. An acceleration or velocity
# violation sends the caller back to the constrained solver.
function _jerk_only_stop(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}) where {T}
    dp = sf.p - s0.p
    jl, jh = lim.j_min, lim.j_max
    span = jh - jl
    jl < 0 < jh && isfinite(span) || return nothing

    # Degenerate boundary: the shortest velocity stop already hits the
    # requested position. Solve for the switching acceleration directly.
    # This avoids losing a nearly zero outer phase in the moment test.
    for (first_j, last_j, polarity) in ((jh, jl, 1), (jl, jh, -1))
        switch_sq = (s0.a^2 - 2first_j*s0.v) * (last_j / (last_j - first_j))
        isfinite(switch_sq) && switch_sq >= 0 || continue
        switch_a = polarity * sqrt(switch_sq)
        t1, t2 = (switch_a - s0.a) / first_j, -switch_a / last_j
        isfinite(t1) && isfinite(t2) && t1 >= 0 || continue
        p, v, a = step_pva(s0.p, s0.v, s0.a, first_j, t1)
        p, v, a = step_pva(p, v, a, last_j, t2)
        max(abs(p - sf.p), abs(v), abs(a)) <= T(1e-8) || continue
        pr = Profile(T[t1, t2], T[first_j, last_j])
        tr = TrajectoryResult(pr, integrate_profile(s0, pr), 8, polarity, true)
        _solver_limits(tr, lim; tol=1e-8) && return tr
    end

    function switches(t)
        return _moment_switches(-s0.a/t, (-s0.v/t - s0.a)/t,
                                (2*(dp/t - s0.v)/t - s0.a)/t, jl, jh)
    end

    # A stop can always be extended by waiting, so feasibility is monotone.
    j = min(-jl, jh)
    lo = zero(T)
    hi = max(abs(s0.a)/j, sqrt(abs(s0.v)/j), cbrt(abs(dp)/j))
    hi > 0 || return nothing
    while isfinite(hi) && switches(hi) === nothing
        lo, hi = hi, 2hi
    end
    isfinite(hi) || return nothing
    while true
        mid = lo + (hi - lo)/2
        lo < mid < hi || break
        if switches(mid) === nothing
            lo = mid
        else
            hi = mid
        end
    end
    center, width, polarity = switches(hi)
    outer, inner = polarity > 0 ? (jh, jl) : (jl, jh)
    times = hi .* T[max(0, 1-center-width/2), width, max(0, center-width/2)]
    pr = Profile(times, T[outer, inner, outer])
    tr = TrajectoryResult(pr, integrate_profile(s0, pr), 8, polarity, true)
    # Reintegrate even at the boundary: near zero-width phases the moments
    # may lose precision, and a jerk-only solution may exceed other limits.
    return endpoint_within_tol(tr, sf; atol=1e-8) && _solver_limits(tr, lim; tol=1e-8) ? tr : nothing
end

_fixed_axis(lim::Limits) = lim.v_min == lim.v_max || lim.a_min == lim.a_max

function _cannot_move(s, g, lim)
    # These follow directly from integrating v and a and are independent
    # of the numerical tolerance used to check a particular candidate.
    return (lim.v_min >= 0 && g.p < s.p) || (lim.v_max <= 0 && g.p > s.p) ||
           (lim.a_min >= 0 && g.v < s.v) || (lim.a_max <= 0 && g.v > s.v)
end

function _no_motion(s::PVA{T}) where {T}
    return TrajectoryResult(Profile(T[0], T[0]), [s, s], 0, 1, false)
end

# Fixed velocity implies a=0. Fixed acceleration implies j=0. No numerical
# optimization can enlarge these sets, even for a very long duration.
function _constant_motion(s::PVA{T}, g::PVA{T}, lim::Limits{T}; duration=nothing) where {T}
    lim.v_min <= s.v <= lim.v_max && lim.a_min <= s.a <= lim.a_max ||
        return _no_motion(s)
    (isnan(g.a) || s.a == g.a) || return _no_motion(s)
    dp = g.p - s.p
    isfinite(dp) || return _no_motion(s)
    times = if duration !== nothing
        (T(duration),)
    elseif iszero(s.a)
        iszero(s.v) && !iszero(dp) && return _no_motion(s)
        (iszero(s.v) ? zero(T) : dp/s.v,)
    elseif !isnan(g.v)
        ((g.v - s.v)/s.a,)
    else
        # Both nonnegative roots can be valid when velocity changes sign.
        # Recover the smaller root without subtracting nearly equal speeds.
        discriminant = s.v*s.v + 2s.a*dp
        discriminant >= 0 || return _no_motion(s)
        q = -s.v - copysign(sqrt(discriminant), s.v)
        iszero(q) ? (zero(T),) : minmax(q/s.a, -2dp/q)
    end
    for t in times
        isfinite(t) && t >= 0 || continue
        t > 0 && lim.v_min == lim.v_max && !iszero(s.a) && continue
        movement, v, a = step_pva(zero(T), s.v, s.a, zero(T), t)
        isfinite(movement) && lim.v_min <= v <= lim.v_max || continue
        # Bound rounding by the travel terms, not the world origin.
        scale = max(abs(dp), abs(s.v*t), abs(s.a*t*t/2))
        abs(movement - dp) <= 16eps(T)*scale || continue
        (isnan(g.v) || isapprox(v, g.v; rtol=16eps(T), atol=16eps(T)*abs(s.v))) || continue
        pr = Profile(T[t], T[0])
        return TrajectoryResult(pr, integrate_profile(s, pr), 8, 1, true)
    end
    return _no_motion(s)
end

"""
    solve_totg(s0, sf, lim; cases=1:8, polarities=(+1,-1), brake=true,
               free_acceleration=false)

Time-optimal (shortest feasible among enumerated cases) single-axis solve.

* Forward motion with zero boundary accelerations uses a scalar peak-speed solve.
* Fixed velocity or acceleration uses a constant-motion solution.
* Other moving boundaries first try jerk-only extrema and check all other limits.
* Active acceleration and velocity plateaus use separate analytic candidates.
* Unbounded jerk in both directions triggers second-order reduction via [`solve_second_order`](@ref).
* `sf.v = NaN` leaves terminal velocity free. Prescribe `sf.a` or set
  both derivatives to NaN for a position-only target. A specified speed
  with unspecified acceleration retains the zero-acceleration default.
* Set `free_acceleration=true` for a finite terminal speed and `sf.a=NaN`
  to allow the fastest verified candidate to end at nonzero acceleration.
  A prescribed acceleration is always honored. The opt-in solver promotes
  Float16/32 input states, limits, and returned profiles to Float64.
* `brake=true` prepends a Ruckig-style brake if `(s0.v, s0.a)` is infeasible.
"""
function solve_totg(s0::PVA, sf::PVA, lim::Limits;
                    cases = 1:8, polarities = (1, -1), brake::Bool = true,
                    free_acceleration::Bool = false)
    input_type = promote_type(typeof(s0.p), typeof(sf.p), typeof(lim.v_max))
    free_a_only = free_acceleration && isnan(sf.a) && isfinite(sf.v)
    T = free_a_only ? promote_type(Float64,input_type) : input_type
    s0T = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
    sf_raw = PVA{T}(T(sf.p), T(sf.v), T(sf.a))

    same_speed = isnan(sf_raw.v) || s0T.v == sf_raw.v
    same_accel = isnan(sf_raw.a) ? (free_acceleration || isnan(sf_raw.v) || iszero(s0T.a)) : s0T.a == sf_raw.a
    if same_speed && same_accel && s0T.p == sf_raw.p && isfinite(s0T.p) &&
       lim.v_min <= s0T.v <= lim.v_max && lim.a_min <= s0T.a <= lim.a_max
        return TrajectoryResult(Profile(T[0], T[0]), [s0T, s0T], 8, 1, true)
    end
    if !_fixed_axis(lim) && is_second_order(lim) && isfinite(sf.v) && isfinite(sf.a)
        return solve_second_order(s0T, sf_raw, lim; brake = brake)
    end

    limT = finite_jerk_limits(Limits(T(lim.v_max), T(lim.v_min), T(lim.a_max), T(lim.a_min),
                                     T(lim.j_max), T(lim.j_min)))

    needs_brake = brake && feasibility_code(s0T.v, s0T.a, limT) != 0x00
    partial = isnan(sf_raw.v) || (free_acceleration && isnan(sf_raw.a))
    if needs_brake && partial && limT.v_min <= s0T.v <= limT.v_max &&
       limT.a_min <= s0T.a <= limT.a_max
        # A future speed excursion can be unavoidable even though the
        # requested finite trajectory ends before it. Prefer a verified
        # in-box arrival to an excursion during a longer recovery.
        early = solve_totg(s0T, sf_raw, limT; cases, polarities, brake=false, free_acceleration)
        early.feasible && _solver_limits(early, limT) &&
            _command_reaches(early, sf_raw, limT) && return early
    end
    if !needs_brake
        _cannot_move(s0T, sf_raw, limT) && return _no_motion(s0T)
        _fixed_axis(limT) && return _constant_motion(s0T, sf_raw, limT)
    end

    # A forward S-curve can have unequal, nonzero boundary speeds.
    if !needs_brake && iszero(s0T.a) && iszero(sf_raw.a) && isfinite(sf_raw.v)
        tr_cf = _cruise_profile(s0T, sf_raw, limT)
        tr_cf.feasible && return tr_cf
    end

    brake_pr = nothing
    if needs_brake
        initial = s0T
        brake_pr, s0T = brake_to_feasible(initial,limT)
        if free_a_only && !_fixed_axis(limT)
            s0T = _pv_recovery_start(initial,brake_pr,s0T,limT)
        end
        _cannot_move(s0T, sf_raw, limT) && return _no_motion(PVA{T}(s0.p, s0.v, s0.a))
        if _fixed_axis(limT)
            coast = _constant_motion(s0T, sf_raw, limT)
            initial = PVA{T}(s0.p, s0.v, s0.a)
            prefix = TrajectoryResult(brake_pr, integrate_profile(initial, brake_pr), 8, 1, true)
            return _concat_results(initial, prefix, coast)
        end
    end

    free_v = isnan(sf.v)
    free_a = isnan(sf.a)
    a_target = free_a ? zero(T) : T(sf.a)

    function solve_fixed(vf)
        sfT = PVA{T}(T(sf.p), T(vf), a_target)
        later = nothing
        if 8 in cases
            if iszero(sfT.v) && iszero(sfT.a)
                direct = _jerk_only_stop(s0T, sfT, limT)
                direct !== nothing && direct.polarity in polarities && return direct
            else
                later, first_feasible = _moving_extrema(s0T, sfT, limT, polarities)
                first_feasible && return later
            end
        end
        capped = _bounded_extremum(s0T, sfT, limT, cases, polarities)
        if later !== nothing && (capped === nothing ||
                profile_duration(later.profile) < profile_duration(capped.profile))
            return later
        end
        capped !== nothing && return capped
        best = _solve_totg_newton(s0T, sfT, limT; cases = cases, polarities = polarities)
        if best === nothing || !best.feasible
            bridged = _solve_totg_bridge(s0T, sfT, limT)
            if bridged !== nothing && bridged.feasible
                best = bridged
            end
        end
        return best
    end

    free = nothing
    if free_a_only && T === Float64 &&
       limT.v_min<=s0T.v<=limT.v_max && limT.a_min<=s0T.a<=limT.a_max
        free = _free_acceleration(s0T,sf_raw,limT,polarities,cases)
    elseif free_v && T in (Float32,Float64) &&
       limT.v_min<=s0T.v<=limT.v_max && limT.a_min<=s0T.a<=limT.a_max
        dir = sf_raw.p>=s0T.p ? 1 : -1
        if free_a && dir in polarities
            free = _position_only(s0T, sf_raw, limT, dir)
        elseif !free_a
            free = _free_velocity(s0T, sf_raw, limT, polarities)
        end
        if free !== nothing && (!(free.case in cases) || !(free.polarity in polarities))
            free = nothing
        end
    end
    best = if free!==nothing
        free
    elseif free_v
        cand = unique(T[
            zero(T),
            limT.v_max,
            limT.v_min,
            T(0.5) * limT.v_max,
            T(0.5) * limT.v_min,
            s0T.v,
        ])
        filter!(isfinite, cand)
        local_best = nothing
        local_T = typemax(T)
        for vf in cand
            tr = solve_fixed(vf)
            if tr !== nothing && tr.feasible
                dur = profile_duration(tr.profile)
                if dur < local_T
                    local_T = dur
                    local_best = tr
                end
            end
        end
        local_best
    else
        solve_fixed(T(sf.v))
    end

    if best === nothing || !best.feasible
        fallback = _solve_totg_newton(s0T, PVA{T}(T(sf.p), free_v ? zero(T) : T(sf.v), a_target), limT)
        best = fallback === nothing ? best : fallback
    end
    best === nothing && (best = newton_solve_case(s0T, PVA{T}(T(sf.p), free_v ? zero(T) : T(sf.v), a_target), limT, 8, 1)[1])

    if free_a_only && !needs_brake && best !== nothing && best.feasible &&
       _pv_excursion(s0T,limT,profile_duration(best.profile))
        return _no_motion(s0T)
    end
    if brake_pr !== nothing && profile_duration(brake_pr) > (free_a_only ? 0 : TIME_EPS) &&
       best !== nothing
        times = vcat(brake_pr.times, best.profile.times)
        jerks = vcat(brake_pr.jerks, best.profile.jerks)
        tt, jj = simplify_segments(times, jerks; t_tol=0)
        pr = Profile(tt, jj)
        s_orig = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
        knots = integrate_profile(s_orig, pr)
        best = TrajectoryResult(pr, knots, best.case, best.polarity, best.feasible)
        if free_a_only && best.feasible &&
           !(_base_limits(best,limT) && _command_reaches(best,sf_raw,limT))
            return _no_motion(s_orig)
        end
    end
    return best
end

_is_rest(s::PVA) = abs(s.v) <= REST_EPS && abs(s.a) <= REST_EPS
_is_rest_goal(s::PVA) = (isnan(s.v) || abs(s.v) <= REST_EPS) &&
    (isnan(s.a) || abs(s.a) <= REST_EPS)

"""
Rest-to-rest 7-segment S-curve with asymmetric box limits and a scalar peak-speed solve.

Case tree mirrors the classical bang–coast–bang construction (saturated a / v /
short-move coast-free), returning a feasible [`TrajectoryResult`](@ref) or
`feasible=false` when the displacement is inconsistent with the oriented limits.
"""
function solve_rest_to_rest_analytic(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}) where {T}
    _is_rest(s0) && _is_rest(sf) || return _no_motion(s0)
    return _cruise_profile(s0, sf, finite_jerk_limits(lim))
end

function _cruise_profile(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}) where {T}
    d = sf.p - s0.p
    isfinite(d) || throw(ArgumentError("displacement must be finite"))
    if iszero(d)
        pr = Profile(T[zero(T)], T[zero(T)])
        k = [s0, s0]
        ok = _is_rest(s0) && _is_rest(sf) && knots_respect_limits(k, lim; tol=0)
        return TrajectoryResult(pr, k, 8, 1, ok)
    end
    dir = d > 0 ? one(T) : -one(T)
    D = abs(d)
    entry, exit = dir*s0.v, dir*sf.v
    min(entry, exit) >= 0 || return _no_motion(s0)
    base = max(entry, exit)
    # Oriented positive magnitudes for the travel direction.
    vmax = dir > 0 ? lim.v_max : -lim.v_min
    amax = dir > 0 ? lim.a_max : -lim.a_min
    amin = dir > 0 ? -lim.a_min : lim.a_max   # decel magnitude > 0
    jmax = dir > 0 ? lim.j_max : -lim.j_min
    jmin = dir > 0 ? -lim.j_min : lim.j_max   # |j| for decel ramps > 0
    if vmax <= 0 || amax <= 0 || amin <= 0 || jmax <= 0 || jmin <= 0
        pr = Profile(T[zero(T)], T[zero(T)])
        return TrajectoryResult(pr, [s0], 0, Int(dir), false)
    end

    base <= vmax || return _no_motion(s0)
    # A triangular jerk ramp reaching acceleration h gains velocity
    # h²(1/jmax + 1/jmin)/2. Apply the two acceleration caps independently:
    # either half may have a plateau while the other is still triangular.
    ramp_factor = (inv(jmax) + inv(jmin)) / 2
    function ramp(gain, cap)
        h = sqrt(gain / ramp_factor)
        hold = h > cap ? max(zero(T), gain/cap - cap*ramp_factor) : zero(T)
        return min(h, cap), hold
    end
    function times_at(extra)
        # Search in excess speed above the faster boundary. Small gains
        # then survive even when adding them to base would round away.
        ap, ta = ramp(extra + (base-entry), amax)
        ad, td = ramp(extra + (base-exit), amin)
        return (ap / jmax, ta, ap / jmin, zero(T), ad / jmin, td, ad / jmax)
    end

    jprog = (jmax, zero(T), -jmin, zero(T), -jmin, zero(T), jmax)
    function distance_at(extra)
        times = times_at(extra)
        p, v, a = zero(T), entry, zero(T)
        for i in eachindex(times)
            p, v, a = step_pva(p, v, a, jprog[i], times[i])
        end
        return p
    end

    # Distance without cruise increases with peak speed. Reaching and then
    # leaving that speed each require at least v²/(2a) distance, even with
    # instantaneous jerk. There is no fixed time cap on acceleration.
    # If even the direct speed transition overshoots, a reversal or
    # valley may be needed. Leave those cases to the general solver.
    entry != exit && distance_at(zero(T)) > D && return _no_motion(s0)
    extra = min(vmax-base, sqrt(D) * sqrt(2 * min(amax, amin)))
    dist = distance_at(extra)
    tc = zero(T)
    if dist <= D
        tc = (D - dist) / (base + extra)
        isfinite(tc) || return _no_motion(s0)
    else
        lo, hi = zero(T), extra
        while true
            mid = lo + (hi - lo) / 2
            lo < mid < hi || break
            if distance_at(mid) < D
                lo = mid
            else
                hi = mid
            end
        end
        extra = hi
    end
    times = collect(times_at(extra))
    times[4] = tc
    # Match the case numbering used by _case_residuals.
    case = if tc > 0
        times[2] > 0 ? (times[6] > 0 ? 1 : 4) : (times[6] > 0 ? 3 : 5)
    else
        times[2] > 0 ? (times[6] > 0 ? 2 : 7) : (times[6] > 0 ? 6 : 8)
    end
    # Even a sub-nanosecond pulse can carry a finite acceleration change
    # in the second-order approximation.
    tt, jj = simplify_segments(times, dir .* collect(jprog); t_tol=0)
    pr = Profile(tt, jj)
    knots = integrate_profile(s0, pr)
    ok = _goal_met(knots[end], sf, lim) &&
         _solver_limits(TrajectoryResult(pr, knots, case, Int(dir), true), lim)
    return TrajectoryResult(pr, knots, case, Int(dir), ok)
end

"""
Second-order (acceleration-limited) point-to-point: bang–coast–bang on accel.
Order reduction when both jerk limits are infinite (Ruckig/TopiCo). Encoded with huge finite jerk.
"""
function solve_second_order(s0::PVA, sf::PVA, lim::Limits; brake::Bool = true)
    T = promote_type(typeof(s0.p), typeof(sf.p), typeof(lim.v_max))
    s0T = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
    sfT = PVA{T}(T(sf.p), T(sf.v), T(sf.a))
    _fixed_axis(lim) && return solve_totg(s0T, sfT, lim; brake)
    if !brake || feasibility_code(s0T.v, s0T.a, lim) == 0x00
        _cannot_move(s0T, sfT, lim) && return _no_motion(s0T)
    end
    # A single infinite bound still leaves a finite directional jerk cap.
    if xor(isinf(lim.j_max), isinf(lim.j_min))
        return solve_totg(s0T, sfT, finite_jerk_limits(lim); brake)
    end
    limF = Limits(T(lim.v_max), T(lim.v_min), T(lim.a_max), T(lim.a_min),
                  T(HUGE_JERK), T(-HUGE_JERK))
    if iszero(s0T.a) && iszero(sfT.a) && isfinite(sfT.v)
        tr = _cruise_profile(s0T, sfT, limF)
        tr.feasible && return tr
    end
    # Direct Newton path (avoid re-entering Inf → second-order dispatch).
    brake_pr = nothing
    if brake && feasibility_code(s0T.v, s0T.a, limF) != 0x00
        brake_pr, s0T = brake_to_feasible(s0T, limF)
    end
    best = nothing
    best_T = typemax(T)
    for case in 1:8, pol in (1, -1)
        tr, _ = newton_solve_case(s0T, sfT, limF, case, pol)
        if tr.feasible
            dur = profile_duration(tr.profile)
            if dur < best_T
                best_T = dur
                best = tr
            end
        end
    end
    best === nothing && (best = newton_solve_case(s0T, sfT, limF, 8, 1)[1])
    if brake_pr !== nothing && profile_duration(brake_pr) > TIME_EPS
        times = vcat(brake_pr.times, best.profile.times)
        jerks = vcat(brake_pr.jerks, best.profile.jerks)
        tt, jj = simplify_segments(times, jerks; t_tol=0)
        pr = Profile(tt, jj)
        knots = integrate_profile(PVA{T}(T(s0.p), T(s0.v), T(s0.a)), pr)
        best = TrajectoryResult(pr, knots, best.case, best.polarity, best.feasible)
    end
    return best
end

# At a fixed duration the boundary conditions specify the first three
# moments of jerk in normalized reverse time. Given a scale of the allowed
# jerk box, test whether those moments fit. Unlike duration, the scale is
# monotone even for moving endpoints. At the smallest feasible scale one
# of the two extremal interval constructions is tight.
function _timed_jerk(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}, duration::T) where {T}
    duration > 0 && isfinite(sf.v) && isfinite(sf.a) || return nothing
    R = promote_type(Float64, T)
    t = R(duration)
    d0 = (R(sf.a) - s0.a)/t
    d1 = ((R(sf.v) - s0.v)/t - s0.a)/t
    d2 = (2*((R(sf.p) - s0.p)/t - s0.v)/t - s0.a)/t
    all(isfinite, (d0, d1, d2)) || return nothing
    function checked(times, jerks)
        pr = Profile(T.(times), T.(jerks))
        tr = TrajectoryResult(pr, integrate_profile(s0, pr), 8, jerks[1] < 0 ? -1 : 1, true)
        abs(profile_duration(pr) - duration) <= T(1e-6) * max(one(T), duration) &&
            _command_reaches(tr, sf, lim) && _solver_limits(tr, lim) || return nothing
        return tr
    end

    # A constant jerk includes the all-zero solution and the zero-width
    # limits where dividing by the mass of either pulse would be singular.
    if lim.j_min <= d0 <= lim.j_max
        tr = checked([duration], [d0])
        tr !== nothing && return tr
    end
    jl, jh = R(lim.j_min), R(lim.j_max)
    isfinite(jh-jl) || return nothing
    function switches(σ)
        return _moment_switches(d0, d1, d2, σ*jl, σ*jh)
    end
    lo, hi = zero(R), one(R)
    solution = switches(hi)
    solution === nothing && return nothing
    for _ in 1:precision(R)
        mid = (lo + hi)/2
        candidate = switches(mid)
        if candidate === nothing
            lo = mid
        else
            hi, solution = mid, candidate
        end
    end
    center, width, polarity = solution
    outer, inner = polarity > 0 ? (hi*jh, hi*jl) : (hi*jl, hi*jh)
    return checked(t .* [max(0, 1-center-width/2), width, max(0, center-width/2)],
                   [outer, inner, outer])
end

"""Duration obtained by re-solving with scaled V/A/J limits."""
function _duration_at_scale(s0::PVA{T}, sf::PVA{T}, lim::Limits{T},
                            σv::T, σa::T, σj::T; free_acceleration=false) where {T}
    lim_s = scale_limits(finite_jerk_limits(lim), σv, σa, σj)
    # A scaled box that excludes a prescribed endpoint cannot work.
    for state in (s0, sf)
        (isnan(state.v) || lim_s.v_min <= state.v <= lim_s.v_max) || return typemax(T), nothing
        (isnan(state.a) || lim_s.a_min <= state.a <= lim_s.a_max) || return typemax(T), nothing
    end
    tr = solve_totg(s0, sf, lim_s; brake=false, free_acceleration)
    tr.feasible || return typemax(T), tr
    return profile_duration(tr.profile), tr
end

"""
Binary-search limit scales so the re-solved profile duration matches `T_target`
(Ruckig timed sync / TopiCo `b_sync_V/A/J`). Tries enabled sync channels and
keeps the feasible solution whose duration is closest to `T_target` with the
mildest scale reduction.
"""
function _timed_via_limits(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}, T_target::T,
                           base::TrajectoryResult{T};
                           sync_v::Bool = true, sync_a::Bool = true,
                           sync_j::Bool = true, n_bisect::Int = 28,
                           free_acceleration::Bool = false) where {T}
    # Candidate channel masks (prefer milder: V-only, then A, then J, then combos)
    masks = Tuple{Bool,Bool,Bool}[]
    sync_v && push!(masks, (true, false, false))
    sync_a && push!(masks, (false, true, false))
    sync_j && push!(masks, (false, false, true))
    sync_v && sync_a && push!(masks, (true, true, false))
    sync_v && sync_j && push!(masks, (true, false, true))
    sync_a && sync_j && push!(masks, (false, true, true))
    sync_v && sync_a && sync_j && push!(masks, (true, true, true))
    isempty(masks) && return nothing

    best = nothing
    best_score = typemax(T)  # |T - T_target| + penalty on (1-σ)
    for (uv, ua, uj) in masks
        lo, hi = T(1e-3), one(T)
        tr_hi = base
        # Ensure σ=lo can reach beyond T_target
        d_lo, _ = _duration_at_scale(s0, sf, lim,
                                     uv ? lo : one(T), ua ? lo : one(T), uj ? lo : one(T);
                                     free_acceleration)
        d_lo < T_target && continue  # cannot stretch enough on this channel
        tr_best = tr_hi
        σ_best = one(T)
        for _ in 1:n_bisect
            mid = (lo + hi) / 2
            σv = uv ? mid : one(T)
            σa = ua ? mid : one(T)
            σj = uj ? mid : one(T)
            d, tr = _duration_at_scale(s0, sf, lim, σv, σa, σj; free_acceleration)
            if tr === nothing || !tr.feasible
                lo = mid  # too aggressive
                continue
            end
            if d > T_target
                lo = mid  # still too slow → raise scale
            else
                hi = mid
                tr_best = tr
                σ_best = mid
            end
        end
        # Refine: accept tr at hi (largest scale with d ≤ T_target), then dwell pad
        d_hi = profile_duration(tr_best.profile)
        if d_hi <= T_target + T(1e-6) && tr_best.feasible
            # Pad remaining slack with dwell if rest-ish, else accept closest
            slack = T_target - d_hi
            tr_final = tr_best
            if slack > TIME_EPS
                sN = tr_best.knots[end]
                if abs(sN.v) <= 1e-6 && abs(sN.a) <= 1e-6
                    times = copy(tr_best.profile.times)
                    jerks = copy(tr_best.profile.jerks)
                    push!(times, slack)
                    push!(jerks, zero(T))
                    tt, jj = simplify_segments(times, jerks; t_tol=0)
                    pr = Profile(tt, jj)
                    knots = integrate_profile(s0, pr)
                    tr_final = TrajectoryResult(pr, knots, tr_best.case, tr_best.polarity, true)
                end
            end
            dur = profile_duration(tr_final.profile)
            # A jump in duration over σ (blocked interval) leaves the bisection
            # short of the horizon; without a rest dwell that is not a timed solve.
            abs(dur - T_target) <= T(1e-6) * max(one(T), T_target) || continue
            _solver_limits(tr_final, lim; tol=1e-6) || continue
            _command_reaches(tr_final, sf, lim) || continue
            score = abs(dur - T_target) + T(0.05) * (one(T) - σ_best)
            if score < best_score
                best_score = score
                best = tr_final
            end
        end
    end
    return best
end

"""
Stretch a feasible profile so its duration equals `T_target` (≥ unconstrained
optimum) while preserving the endpoint when possible. A supplied feasible
`base` must have the same initial and terminal conditions, consistent knots
and legal commands. An initial recovery is allowed for a start outside the
limits. An incompatible base raises `ArgumentError`, even at equal duration.
For `PVA(p,v,NaN)`, pass `free_acceleration=true` to match position and
velocity while choosing the final acceleration within its limits.

* `SyncWait` — zero-jerk dwell (TopiCo `b_sync_W`); requires near-rest endpoint.
* `SyncLimits` — solve fixed-time jerk moments when enabled, then try scaled V/A/J.
* `SyncPhase` — uniform time scale with jerk scaled by `s⁻³`; exact from a rest
  start, otherwise `feasible=false` when the scaled profile misses the goal.
"""
function solve_totg_timed(s0::PVA, sf::PVA, lim::Limits, T_target::Real;
                          base::Union{Nothing,TrajectoryResult} = nothing,
                          sync_mode::SyncMode = SyncLimits,
                          sync_v::Bool = true, sync_a::Bool = true,
                          sync_j::Bool = true, free_acceleration::Bool = false)
    isfinite(T_target) && T_target >= 0 || throw(ArgumentError("T_target must be finite and ≥ 0"))
    tr = base === nothing ? solve_totg(s0,sf,lim;free_acceleration) : base
    tr.feasible || return tr
    base === nothing || _check_timed_base(s0, sf, lim, tr)
    T0 = profile_duration(tr.profile)
    Tt = oftype(T0, T_target)
    isfinite(Tt) || throw(ArgumentError("T_target exceeds profile precision"))
    slack = Tt - T0
    # A small time difference need not be a small displacement. In
    # particular a fixed nonzero velocity cannot wait for even one tick.
    iszero(slack) && return tr
    if free_acceleration && isnan(sf.a) && isfinite(sf.v) && typeof(T0) in (Float16,Float32)
        # A caller can supply a narrow result from the legacy zero-acceleration
        # solve. Keep equal-time reuse but recompute new commands in Float64.
        return solve_totg_timed(s0,sf,lim,T_target;sync_mode,sync_v,sync_a,sync_j,free_acceleration)
    end
    T = typeof(T0)
    s0T = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
    sfT = PVA{T}(T(sf.p), T(sf.v), T(sf.a))
    limT = Limits{T}(lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max, lim.j_min)
    if _fixed_axis(limT)
        slack < 0 && throw(ArgumentError("T_target shorter than available base duration"))
        last_state = tr.knots[end]
        if sync_mode == SyncWait && !(iszero(last_state.v) && iszero(last_state.a))
            return TrajectoryResult(tr.profile, tr.knots, tr.case, tr.polarity, false)
        end
        extra = _constant_motion(last_state, sfT, limT; duration=slack)
        return _concat_results(s0T, tr, extra)
    end
    if sync_mode == SyncLimits && sync_j &&
       (isnan(sfT.v) || (free_acceleration && isnan(sfT.a))) &&
       !(iszero(T0) && iszero(s0T.v) && iszero(s0T.a))
        if slack > 0 && feasibility_code(s0T.v,s0T.a,limT) != 0x00
            recovered = _retime_free_suffix(tr,sfT,limT,Tt)
            recovered !== nothing && return recovered
        end
        timed = _timed_free(s0T, sfT, limT, Tt)
        timed !== nothing && return timed
    end
    if sync_mode == SyncLimits && sync_j && (slack < 0 || !_is_rest(sfT))
        timed = _timed_jerk(s0T, sfT, limT, Tt)
        timed !== nothing && return timed
    end
    slack < 0 && throw(ArgumentError("T_target shorter than available base duration"))
    sN = tr.knots[end]
    rest_end = abs(sN.v) <= 1e-8 && abs(sN.a) <= 1e-8

    # A moving endpoint cannot wait without changing its requested state.
    # Return the usual failed-solve result rather than raising inside multi-axis
    # synchronization, which may try SyncWait as a fallback.
    if sync_mode == SyncWait && !rest_end
        return TrajectoryResult(tr.profile, tr.knots, tr.case, tr.polarity, false)
    end

    if rest_end && (sync_mode != SyncPhase || iszero(T0))
        # Cheap exact catch-up when terminal state is at rest.
        times = copy(tr.profile.times)
        jerks = copy(tr.profile.jerks)
        push!(times, slack)
        push!(jerks, zero(eltype(jerks)))
        tt, jj = simplify_segments(times, jerks; t_tol=0)
        pr = Profile(tt, jj)
        knots = integrate_profile(s0T, pr)
        # Even near-rest numerical residuals can accumulate over a long dwell.
        # Keep the physical integration and reject a hold that drifts noticeably.
        tolerance = max(T(1e-8), T(32) * eps(T))
        waited = knots[end]
        held = isapprox(waited.p, sN.p; atol=tolerance, rtol=zero(T)) &&
               isapprox(waited.v, sN.v; atol=tolerance, rtol=zero(T)) &&
               isapprox(waited.a, sN.a; atol=tolerance, rtol=zero(T))
        return TrajectoryResult(pr, knots, tr.case, tr.polarity, held)
    end

    if sync_mode == SyncLimits
        timed = _timed_via_limits(s0T, sfT, limT, Tt, tr; sync_v, sync_a, sync_j, free_acceleration)
        timed !== nothing && return timed
        return TrajectoryResult(tr.profile, tr.knots, tr.case, tr.polarity, false)
    end

    # SyncPhase: uniform time scale t → s·t. Jerk must scale by
    # s⁻³ so a rest start keeps its path (v, a shrink by s⁻¹, s⁻²); any other
    # start drifts, and the result is only feasible if the goal is still met.
    iszero(T0) && return TrajectoryResult(tr.profile, tr.knots, tr.case, tr.polarity, false)
    scale = Tt / T0
    times = tr.profile.times .* scale
    jerks = tr.profile.jerks ./ scale^3
    tt, jj = simplify_segments(times, jerks; t_tol=0)
    pr = Profile(tt, jj)
    knots = integrate_profile(s0T, pr)
    tolerance = max(T(1e-8), T(32) * eps(T))
    sM = knots[end]
    # A change of the world origin must not turn position drift into
    # an acceptable error. Scale by travel distance rather than world position.
    position_tol = tolerance * max(one(T), abs(sfT.p - s0T.p))
    kept = abs(sM.p - sfT.p) <= abs(sN.p - sfT.p) + position_tol &&
           (isnan(sfT.v) || abs(sM.v - sfT.v) <= abs(sN.v - sfT.v) + tolerance) &&
           (isnan(sfT.a) || abs(sM.a - sfT.a) <= abs(sN.a - sfT.a) + tolerance)
    candidate = TrajectoryResult(pr, knots, tr.case, tr.polarity, kept)
    kept && _solver_limits(candidate, limT; tol=1e-6) && return candidate
    return TrajectoryResult(pr, knots, tr.case, tr.polarity, false)
end

# --------------------------- multi-axis TOPICO --------------------------

# A SyncResult has one element type, even if callers mix Float32 and
# Float64 axes. Promote before solving so no phase times are rounded back.
function _axis_inputs(starts, goals, limits, free=nothing)
    n = length(starts)
    length(goals) == length(limits) == n || throw(ArgumentError("axis count mismatch"))
    n > 0 || throw(ArgumentError("need at least one axis"))
    T = typeof(starts[1].p)
    for i in 1:n
        T = promote_type(T, typeof(starts[i].p), typeof(goals[i].p), typeof(limits[i].v_max))
        if free !== nothing && free[i] && isnan(goals[i].a) && isfinite(goals[i].v)
            T = promote_type(Float64,T)
        end
    end
    if starts isa Vector{PVA{T}} && goals isa Vector{PVA{T}} && limits isa Vector{Limits{T}}
        return starts, goals, limits
    end
    return ([PVA{T}(s.p, s.v, s.a) for s in starts],
            [PVA{T}(g.p, g.v, g.a) for g in goals],
            [Limits{T}(l.v_max, l.v_min, l.a_max, l.a_min, l.j_max, l.j_min) for l in limits])
end

"""
Ruckig-style geometric **phase synchronization**.

For rest-to-rest multi-DoF motion, positions stay on the straight line
`p(t) = p0 + λ(t) (pf - p0)` with scalar `λ: 0→1` limited by

```
0 ≤ v_λ ≤ min_i (δ_i > 0 ? v_max_i : -v_min_i) / |δ_i|
```

Stationary axes hold position. Falls back to time sync for moving boundaries.
"""
function synchronize_phase(starts::Vector{<:PVA}, goals::Vector{<:PVA},
                           limits::Vector{<:Limits}; free_acceleration=false)
    starts, goals, limits = _axis_inputs(starts, goals, limits)
    n = length(starts)
    T = typeof(starts[1].p)
    fa = _axis_flags(free_acceleration,n,"free_acceleration")
    # Require rest boundaries for true straight-line phase sync.
    if !(all(_is_rest, starts) && all(_is_rest, goals))
        return synchronize_axes(starts,goals,limits; sync=true, sync_mode=SyncLimits, free_acceleration=fa)
    end
    δ = T[goals[i].p - starts[i].p for i in 1:n]
    if all(iszero, δ)
        return synchronize_axes(starts, goals, limits; sync=false)
    end
    # Scalar limits from the tightest axis
    vλ = typemax(T)
    aλ_max = typemax(T)
    aλ_min = typemax(T)  # magnitude for negative
    jλ_max = typemax(T)
    jλ_min = typemax(T)
    for i in 1:n
        di = abs(δ[i])
        iszero(di) && continue
        lim = finite_jerk_limits(limits[i])
        # Direction-aware bound on |λ̇|, |λ̈|, |λ⃛|
        vmax_i = δ[i] > 0 ? lim.v_max : -lim.v_min
        amax_i = δ[i] > 0 ? lim.a_max : -lim.a_min
        amin_i = δ[i] > 0 ? -lim.a_min : lim.a_max
        jmax_i = δ[i] > 0 ? lim.j_max : -lim.j_min
        jmin_i = δ[i] > 0 ? -lim.j_min : lim.j_max
        # λ only increases. The reverse speed limit cannot constrain this move.
        vλ = min(vλ, vmax_i / di)
        aλ_max = min(aλ_max, amax_i / di)
        aλ_min = min(aλ_min, amin_i / di)
        jλ_max = min(jλ_max, jmax_i / di)
        jλ_min = min(jλ_min, jmin_i / di)
    end
    if !(isfinite(vλ) && vλ > 0 && aλ_max > 0 && aλ_min > 0 && jλ_max > 0 && jλ_min > 0)
        return synchronize_axes(starts, goals, limits; sync = true, sync_mode = SyncLimits)
    end
    limλ = Limits(vλ, zero(T), aλ_max, -aλ_min, jλ_max, -jλ_min)
    trλ = solve_totg(PVA(zero(T), zero(T), zero(T)), PVA(one(T), zero(T), zero(T)), limλ)
    if !trλ.feasible
        return synchronize_axes(starts, goals, limits; sync = true, sync_mode = SyncLimits)
    end
    # Map scalar profile to each axis: p_i = p0_i + δ_i * λ, so jerks scale by δ_i.
    trajs = Vector{TrajectoryResult{T}}(undef, n)
    duration = profile_duration(trλ.profile)
    for i in 1:n
        di = δ[i]
        pr = if iszero(di)
            Profile(T[duration], T[zero(T)])
        else
            Profile(copy(trλ.profile.times), trλ.profile.jerks .* di)
        end
        s0 = starts[i]
        knots = integrate_profile(s0, pr)
        candidate = TrajectoryResult(pr, knots, trλ.case, trλ.polarity, true)
        ok = _solver_limits(candidate, limits[i]; tol=1e-6) &&
             _goal_met(last(candidate.knots), goals[i], limits[i])
        trajs[i] = TrajectoryResult(pr, knots, trλ.case, trλ.polarity, ok)
    end
    return SyncResult(trajs, all(tr -> tr.feasible, trajs) ? duration : T(NaN))
end

"""
    solve_intercept(s0, p_wayp, v_wayp, a_wayp, lim; t_lo=0, t_hi=…)

Seek the earliest arrival at or after `t_lo` matching the position, velocity
and acceleration of a constant-acceleration waypoint. Returns `(trajectory, t)`
or `(nothing, Inf)` if no verified solution was found.

In the waypoint frame the target is stationary and jerk is unchanged. For an
accelerating waypoint the relative speed bounds vary with time. Check the
candidate in world coordinates and, if needed, search there using `t_hi` as
an initial horizon. The numerical search does not prove global optimality.
"""
function solve_intercept(s0::PVA, p_wayp::Real, v_wayp::Real, a_wayp::Real,
                         lim::Limits; t_lo::Real = 0, t_hi::Union{Nothing,Real} = nothing,
                         n_bisect::Int = 32)
    T = promote_type(typeof(s0.p), typeof(lim.v_max), typeof(float(p_wayp)),
                     typeof(float(v_wayp)), typeof(float(a_wayp)))
    s0T = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
    limT = finite_jerk_limits(Limits(T(lim.v_max), T(lim.v_min), T(lim.a_max), T(lim.a_min),
                                     T(lim.j_max), T(lim.j_min)))
    pw, vw, aw = T(p_wayp), T(v_wayp), T(a_wayp)
    lo = T(t_lo)
    hi = t_hi === nothing ? max(lo, T(50)) : T(t_hi)
    all(isfinite, (s0T.p, s0T.v, s0T.a, pw, vw, aw)) ||
        throw(ArgumentError("initial state and waypoint must be finite"))
    isfinite(hi) && 0 <= lo <= hi && hi > 0 ||
        throw(ArgumentError("require finite 0 ≤ t_lo ≤ t_hi and t_hi > 0"))
    n_bisect >= 0 || throw(ArgumentError("n_bisect must be nonnegative"))

    missed = (nothing, typemax(T))
    limT.a_min <= aw <= limT.a_max || return missed
    # Only times at which the waypoint velocity is attainable can be arrivals.
    # In particular a failed solve at 50 s says nothing about an earlier catch.
    if iszero(aw)
        limT.v_min <= vw <= limT.v_max || return missed
        last_time = typemax(T)
        last_v = vw
    else
        entry_v, last_v = aw > 0 ? (limT.v_min, limT.v_max) : (limT.v_max, limT.v_min)
        lo = max(lo, (entry_v - vw) / aw)
        last_time = (last_v - vw) / aw
        isfinite(lo) && lo <= last_time || return missed
    end
    target_at(t) = PVA{T}(pw + t * (vw + aw*t/2), vw + aw*t, aw)
    earliest = lo
    function verified(tr, t)
        return tr.feasible && isfinite(t) && earliest <= t <= last_time &&
               abs(profile_duration(tr.profile) - t) <= T(1e-6) * max(one(T), t) &&
               maximum(endpoint_error(tr, target_at(t))) <= T(1e-6) &&
               _solver_limits(tr, limT; tol=1e-6)
    end

    # Envelope of all relative speed boxes over [0, last_time]. For aw = 0
    # this is the exact box. A successful solve costs one fixed-target search.
    relative_limits = Limits(limT.v_max - min(vw, last_v), limT.v_min - max(vw, last_v),
                             limT.a_max - aw, limT.a_min - aw, limT.j_max, limT.j_min)
    relative_start = PVA{T}(s0T.p, s0T.v - vw, s0T.a - aw)
    rel = solve_totg(relative_start, PVA{T}(pw, zero(T), zero(T)), relative_limits; brake=false)
    if rel.feasible
        pr = rel.profile
        duration = profile_duration(pr)
        t = max(lo, duration)
        if duration < lo
            # At a match, zero jerk follows the waypoint until the time floor.
            pr = Profile(vcat(pr.times, lo-duration), vcat(pr.jerks, zero(T)))
        end
        tr = TrajectoryResult(pr, integrate_profile(s0T, pr), rel.case, rel.polarity, true)
        verified(tr, t) && return tr, t
    end

    # The envelope may permit excessive world velocity, e.g. during cruise.
    # Solve directly against world limits inside the attainable time window.
    function feasible_at(t)
        tr = solve_totg(s0T, target_at(t), limT; brake=false)
        return tr.feasible && profile_duration(tr.profile) <= t, tr
    end
    hi = clamp(hi, lo, last_time)
    ok_hi, best_tr = feasible_at(hi)
    for _ in 1:8
        (ok_hi || hi >= last_time) && break
        hi = min(2hi, last_time)
        isfinite(hi) || return missed
        ok_hi, best_tr = feasible_at(hi)
    end
    ok_hi || return missed
    for _ in 1:n_bisect
        mid = lo + (hi - lo) / 2
        ok, tr = feasible_at(mid)
        if ok
            hi, best_tr = mid, tr
        else
            lo = mid
        end
    end
    if profile_duration(best_tr.profile) < hi - T(1e-6) * max(one(T), hi)
        best_tr = solve_totg_timed(s0T, target_at(hi), limT, hi; base=best_tr)
    end
    return verified(best_tr, hi) ? (best_tr, hi) : missed
end

"""
Monte-Carlo stress harness (Ruckig-style robustness probe).

Returns `(n_ok, n_total, worst_pos_err)` for random rest-to-rest and general
state-to-state solves within box limits.
"""
function stress_random_totg(n::Int = 1000; seed::Int = 0, general::Bool = false)
    # Tiny LCG — no Random.jl dependency. Use Ref so nested assign mutates.
    state = Ref(UInt64(seed == 0 ? 0xC0FFEE : seed))
    function rand01()
        state[] = state[] * UInt64(6364136223846793005) + UInt64(1)
        return Float64(state[] >> 11) * (2.0^-53)
    end
    randn_box(lo, hi) = lo + (hi - lo) * rand01()
    n_ok = 0
    worst = 0.0
    for _ in 1:n
        vmax = randn_box(0.5, 5.0)
        amax = randn_box(0.5, 5.0)
        jmax = randn_box(1.0, 20.0)
        lim = Limits(vmax, -vmax, amax, -amax, jmax, -jmax)
        if general
            s0 = PVA(randn_box(-2, 2), randn_box(-0.3vmax, 0.3vmax), randn_box(-0.3amax, 0.3amax))
            sf = PVA(randn_box(-2, 2), randn_box(-0.3vmax, 0.3vmax), randn_box(-0.3amax, 0.3amax))
            if feasibility_code(s0.v, s0.a, lim) != 0x00
                s0 = PVA(s0.p, 0.0, 0.0)
            end
            if feasibility_code(sf.v, sf.a, lim; direction=:backward) != 0x00
                sf = PVA(sf.p, 0.0, 0.0)
            end
        else
            s0 = PVA(0.0, 0.0, 0.0)
            sf = PVA(randn_box(-5, 5), 0.0, 0.0)
        end
        tr = solve_totg(s0, sf, lim)
        if tr.feasible
            err = abs(tr.knots[end].p - sf.p) + abs(tr.knots[end].v - sf.v) +
                  abs(tr.knots[end].a - sf.a)
            worst = max(worst, err)
            err < 5e-3 && (n_ok += 1)
        end
    end
    return n_ok, n, worst
end

"""
Safe Newton–bisection root of scalar `f` on `[lo, hi]` (Ruckig roots.hpp style).
Requires `f(lo)*f(hi) ≤ 0`. Bounded iterations for real-time use.
"""
function safe_newton_root(f, lo::Real, hi::Real; tol::Real = 1e-12, max_iter::Int = 64)
    a, b = float(lo), float(hi)
    fa, fb = f(a), f(b)
    fa * fb > 0 && throw(ArgumentError("root not bracketed"))
    x = (a + b) / 2
    for _ in 1:max_iter
        fx = f(x)
        abs(fx) < tol && return x
        # Newton with numerical derivative, fallback to bisection
        h = max(abs(x) * sqrt(eps(typeof(x))), eps(typeof(x)))
        df = (f(x + h) - fx) / h
        x_new = x
        if abs(df) > tol
            x_n = x - fx / df
            if a < x_n < b
                x_new = x_n
            end
        end
        if x_new == x  # Newton rejected → bisection
            x_new = (a + b) / 2
        end
        fx_new = f(x_new)
        if fa * fx_new <= 0
            b, fb = x_new, fx_new
        else
            a, fa = x_new, fx_new
        end
        x = x_new
        abs(b - a) < tol && return (a + b) / 2
    end
    return (a + b) / 2
end

"""Snap duration up to the next multiple of control cycle `dt` (Ruckig discrete)."""
function duration_discretize(T::Real, dt::Real)
    isfinite(dt) && dt > 0 || throw(ArgumentError("dt must be finite and positive"))
    isfinite(T) && T >= 0 || throw(ArgumentError("T must be finite and ≥ 0"))
    duration, step = promote(float(T), float(dt))
    # Test the reconstructed grid point. Division can round an exact tick
    # above its index or the next representable duration down to that index.
    n = floor(duration / step)
    # Beyond integer precision one control cycle is below the output spacing.
    n >= maxintfloat(typeof(duration)) && return duration
    tick = n * step
    return tick >= duration ? tick : (n + 1) * step
end

"""
Probe blocked duration intervals for timed sync (Ruckig `block.hpp` analogue).

Samples `n_samples` horizons in `[T_opt, T_max]` and returns contiguous gaps
where [`solve_totg_timed`](@ref) with `SyncLimits` fails. Empty ⇒ no blockage
detected on the grid.
"""
function blocked_duration_intervals(s0::PVA, sf::PVA, lim::Limits;
                                    T_max_factor::Real = 3.0, n_samples::Int = 48,
                                    free_acceleration::Bool = false)
    tr0 = solve_totg(s0,sf,lim; free_acceleration)
    !tr0.feasible && return [(0.0, Inf)]
    T0 = profile_duration(tr0.profile)
    T = typeof(T0)
    T_hi = T(T_max_factor) * T0
    ts = range(T0, T_hi; length = n_samples)
    ok = falses(n_samples)
    for (i, Tt) in enumerate(ts)
        tr = solve_totg_timed(s0,sf,lim,Tt; base=tr0, sync_mode=SyncLimits, free_acceleration)
        ok[i] = tr.feasible && abs(profile_duration(tr.profile) - Tt) <= max(T(1e-3), T(0.05) * Tt)
        # Rest endpoints: dwell always works
        if _is_rest(tr0.knots[end])
            ok[i] = tr.feasible
        end
    end
    gaps = Tuple{T,T}[]
    i = 1
    while i <= n_samples
        if !ok[i]
            j = i
            while j <= n_samples && !ok[j]
                j += 1
            end
            push!(gaps, (T(ts[i]), T(ts[min(j, n_samples)])))
            i = j
        else
            i += 1
        end
    end
    return gaps
end

function _axis_flags(value, n, name)
    values = value isa Bool ? fill(value, n) : value
    values isa AbstractVector && length(values) == n ||
        throw(ArgumentError("$name must be a Bool or a vector with one flag per axis"))
    all(x -> x isa Real && isfinite(x) && (x == 0 || x == 1), values) ||
        throw(ArgumentError("$name flags must be Bool or 0/1"))
    return Bool.(values)
end

"""
    synchronize_axes(starts, goals, limits; sync=true, sync_mode=SyncLimits, ...)

Solve each axis with [`solve_totg`](@ref), then stretch faster axes to a
shared duration. `SyncPhase` uses [`synchronize_phase`](@ref). For
`SyncLimits`, if exact catch-up fails (blocked-duration style), the sync
horizon is expanded until every axis succeeds or the retry budget is exhausted.
Each keyword accepts a scalar or a vector of one value per axis. In
particular `free_acceleration` controls only unspecified terminal accelerations
at prescribed terminal speeds. The `sync_a` flag controls limit scaling.
Inactive axes retain their original profiles and still contribute to the horizon.
Only active `SyncPhase` axes share the scalar path. Moving boundaries use
`SyncLimits` as in `synchronize_phase`.
"""
function synchronize_axes(starts::Vector{<:PVA}, goals::Vector{<:PVA},
                          limits::Vector{<:Limits}; sync = true,
                          sync_mode = SyncLimits,
                          sync_v = true, sync_a = true, sync_j = true,
                          free_acceleration = false)
    n = length(starts)
    fa = _axis_flags(free_acceleration,n,"free_acceleration")
    starts, goals, limits = _axis_inputs(starts,goals,limits,fa)
    active = _axis_flags(sync, n, "sync")
    sv = _axis_flags(sync_v, n, "sync_v")
    sa = _axis_flags(sync_a, n, "sync_a")
    sj = _axis_flags(sync_j, n, "sync_j")
    modes = sync_mode isa SyncMode ? fill(sync_mode, n) : sync_mode
    modes isa AbstractVector && length(modes) == n && all(x -> x isa SyncMode, modes) ||
        throw(ArgumentError("sync_mode must contain one SyncMode per axis"))
    modes = collect(modes)

    opts = [solve_totg(starts[i],goals[i],limits[i];free_acceleration=fa[i]) for i in 1:n]
    any(tr -> !tr.feasible, opts) && return SyncResult(opts, oftype(opts[1].profile.times[1], NaN))
    # Phase-synchronized axes share a scalar path. Other axes may use a
    # different synchronization mode or remain independent.
    phase = [i for i in 1:n if active[i] && modes[i] == SyncPhase]
    if !isempty(phase)
        if all(i -> _is_rest(starts[i]) && _is_rest(goals[i]), phase)
            group = synchronize_phase(starts[phase], goals[phase], limits[phase])
            isfinite(group.duration) || return SyncResult(opts, group.duration)
            opts[phase] = group.trajectories
        else
            modes[phase] .= SyncLimits
        end
    end

    T_sync = maximum(profile_duration(tr.profile) for tr in opts)
    !any(active) && return SyncResult(opts, T_sync)
    TT = typeof(T_sync)
    function try_at(horizon)
        return [active[i] ? solve_totg_timed(
                    starts[i], goals[i], limits[i], horizon;
                    base=opts[i], sync_mode=modes[i], sync_v=sv[i],
                    sync_a=sa[i], sync_j=sj[i], free_acceleration=fa[i]) : opts[i] for i in 1:n]
    end
    trajs = try_at(T_sync)
    if any(tr -> !tr.feasible, trajs) &&
       all(i -> trajs[i].feasible || (active[i] && modes[i] == SyncLimits), 1:n)
        horizon = T_sync
        for _ in 1:16
            horizon *= TT(1.15)
            candidate = try_at(horizon)
            if all(tr -> tr.feasible, candidate)
                trajs, T_sync = candidate, horizon
                break
            end
        end
    end
    duration = all(tr -> tr.feasible, trajs) ? T_sync : oftype(T_sync, NaN)
    return SyncResult(trajs, duration)
end

function _failed_segment(starts::Vector{PVA{T}}) where {T}
    failed = [TrajectoryResult(Profile(T[0], T[0]), [s, s], 0, 1, false) for s in starts]
    return SyncResult(failed, T(NaN))
end

# A waypoint must enter the reachable velocity cone at some t ≥ 0.
# For a target accelerating away, the signed distance beyond the cone is
# convex. Evaluate its minimum before attempting a fixed-point iteration.
function _out_of_reach(s, g, lim, vp, ap)
    direction = iszero(ap) ? sign(g.p - s.p) : sign(ap)
    distance = direction * (g.p - s.p)
    distance > 0 || return false
    bound = direction > 0 ? lim.v_max : lim.v_min
    closing = direction * (bound - vp)
    closing > 0 || return true
    return !iszero(ap) && distance > (closing / 2) * (closing / abs(ap))
end

# Work in a frame translating at the waypoint's velocity at segment start.
# This keeps the speed box constant. The only remaining position offset is
# AP*t²/2. V and A specify the requested terminal state in world coordinates.
function _waypoint_segment(starts, goals, limits, vp, ap; kwargs...)
    all(iszero, vp) && all(iszero, ap) && return synchronize_axes(starts, goals, limits; kwargs...)
    for i in eachindex(starts)
        _out_of_reach(starts[i], goals[i], limits[i], vp[i], ap[i]) && return _failed_segment(starts)
    end
    rel_starts = [PVA(s.p, s.v-u, s.a) for (s,u) in zip(starts, vp)]
    rel_limits = [Limits(l.v_max-u, l.v_min-u, l.a_max, l.a_min, l.j_max, l.j_min)
                  for (l,u) in zip(limits, vp)]
    offsets = zero.(ap)
    # A fixed point is needed only for accelerating waypoints. Check every
    # command in the original frame before accepting a horizon.
    for _ in 1:32
        rel_goals = [PVA(g.p+d, g.v-u, g.a) for (g,d,u) in zip(goals, offsets, vp)]
        sr = synchronize_axes(rel_starts, rel_goals, rel_limits; kwargs...)
        T = typeof(sr.duration)
        next_offsets = similar(offsets)
        trajectories = similar(sr.trajectories)
        converged = true
        for i in eachindex(starts)
            tr = sr.trajectories[i]
            dt = profile_duration(tr.profile)
            next_offsets[i] = dt * (ap[i] * dt / 2)
            converged &= abs(next_offsets[i] - offsets[i]) <= T(1e-8)
            s, g = starts[i], goals[i]
            knots = integrate_profile(PVA{T}(s.p, s.v, s.a), tr.profile)
            expected = g.p + dt * (vp[i] + ap[i] * dt / 2)
            final = knots[end]
            candidate = TrajectoryResult(tr.profile, knots, tr.case, tr.polarity, tr.feasible)
            ok = tr.feasible && _solver_limits(candidate, limits[i]; tol=1e-6) &&
                 abs(final.p - expected) <= T(1e-6) &&
                 (isnan(g.v) || abs(final.v - g.v) <= T(1e-6)) &&
                 (isnan(g.a) || abs(final.a - g.a) <= T(1e-6))
            trajectories[i] = TrajectoryResult(tr.profile, knots, tr.case, tr.polarity, ok)
        end
        if converged || !isfinite(sr.duration)
            ok = converged && all(tr -> tr.feasible, trajectories)
            return SyncResult(trajectories, ok ? sr.duration : T(NaN))
        end
        all(isfinite, next_offsets) || break
        offsets = next_offsets
    end
    return _failed_segment(starts)
end

"""
    topico(state_start, waypoints, V_max, V_min, A_max, A_min, J_max, J_min;
           a_global=zeros, sync=true, sync_mode=SyncLimits, ts_rollout=0.01,
           free_acceleration=false)

Set `free_acceleration` by axis or with an axes × waypoints matrix for
targets with specified velocity and unspecified acceleration. The next
segment starts at the actual acceleration reached by the previous one.

Multi-waypoint, multi-axis driver. `state_start` is `(n × 3)` `[P V A]`.
`waypoints` is `(n × 5 × W)` with columns `[P V A VP AP]`. At global
time `t` the target is at `P + VP*t + AP*t²/2` with requested world-frame
terminal velocity `V` and acceleration `A`. Accelerating waypoint positions
use a fixed-point iteration. Failure to converge gives a non-finite duration.
Returns `(results, T_wp, samples)` with one [`SyncResult`](@ref) per segment,
per-axis durations and optionally the sampled trajectories (`ts_rollout > 0`).
A failed segment and its successors have NaN durations and suppress sampling.
All axes share one time vector containing every phase boundary, with spacing
at most `ts_rollout`. Unsynchronized axes continue with zero jerk until the
longest axis finishes. A continuation outside the velocity box fails the segment.
`max_samples` optionally caps the planned grid across all segments, including the
initial state. For planning without samples use `ts_rollout=0`.

The optional flag matrices are indexed by axis and waypoint and accept Bool
or 0/1. A false `b_catch_up` leaves that axis independent. A true `b_sync_W`
forces [`SyncWait`](@ref) for that cell. Under `SyncLimits`, `b_sync_V/A/J`
select the allowed reductions. Disabling all three permits only waiting.
"""
function topico(
    state_start::AbstractMatrix,
    waypoints::AbstractArray{<:Real,3},
    V_max::AbstractMatrix,
    V_min::AbstractMatrix,
    A_max::AbstractMatrix,
    A_min::AbstractMatrix,
    J_max::AbstractMatrix,
    J_min::AbstractMatrix;
    a_global::AbstractVector = zeros(eltype(state_start), size(state_start, 1)),
    sync::Bool = true,
    sync_mode::SyncMode = SyncLimits,
    ts_rollout::Real = 0.01,
    max_samples::Integer = typemax(Int),
    free_acceleration = false,
    b_catch_up::Union{Nothing,AbstractMatrix} = nothing,
    b_sync_V::Union{Nothing,AbstractMatrix} = nothing,
    b_sync_A::Union{Nothing,AbstractMatrix} = nothing,
    b_sync_J::Union{Nothing,AbstractMatrix} = nothing,
    b_sync_W::Union{Nothing,AbstractMatrix} = nothing,
)
    _sample_budget(max_samples)
    isfinite(ts_rollout) || throw(ArgumentError("ts_rollout must be finite"))
    n_axes = size(waypoints, 1)
    n_wp = size(waypoints, 3)
    n_axes > 0 && n_wp > 0 || throw(ArgumentError("need at least one axis and waypoint"))
    size(waypoints, 2) == 5 || throw(ArgumentError("waypoints must have five columns"))
    size(state_start) == (n_axes, 3) || throw(ArgumentError("state_start shape"))
    free = if free_acceleration isa AbstractMatrix
        size(free_acceleration)==(n_axes,n_wp) ||
            throw(ArgumentError("free_acceleration matrix must be axes × waypoints"))
        flags = _axis_flags(vec(free_acceleration),n_axes*n_wp,"free_acceleration")
        reshape(flags,n_axes,n_wp)
    else
        _axis_flags(free_acceleration,n_axes,"free_acceleration")
    end
    for flags in (b_catch_up, b_sync_V, b_sync_A, b_sync_J, b_sync_W)
        flags === nothing && continue
        size(flags) == (n_axes, n_wp) || throw(ArgumentError("sync flag matrix shape"))
        all(x -> x isa Real && isfinite(x) && (x == 0 || x == 1), flags) ||
            throw(ArgumentError("sync flags must be Bool or 0/1"))
    end
    for M in (V_max, V_min, A_max, A_min, J_max, J_min)
        size(M) == (n_axes, n_wp) || throw(ArgumentError("limit matrix shape"))
    end

    T = float(promote_type(eltype(state_start), eltype(waypoints), eltype(a_global),
                           eltype(V_max), eltype(V_min), eltype(A_max), eltype(A_min),
                           eltype(J_max), eltype(J_min)))
    if any(free)
        for w in 1:n_wp, i in 1:n_axes
            enabled = free isa AbstractMatrix ? free[i,w] : free[i]
            if enabled && isnan(waypoints[i,3,w]) && isfinite(waypoints[i,2,w])
                T = promote_type(T,Float64)
                break
            end
        end
    end
    state, A_max_c, A_min_c = compensate_global(T.(state_start), T.(a_global), T.(A_max), T.(A_min))
    P = state[:, 1]
    V = state[:, 2]
    A = state[:, 3]
    T_wp = fill(T(NaN), n_axes, n_wp)
    results = SyncResult{T}[]
    elapsed = zero(T)

    for w in 1:n_wp
        wp = evolve_waypoints(T.(waypoints[:, :, w]), fill(elapsed, n_axes))
        starts = [PVA(P[i], V[i], A[i]) for i in 1:n_axes]
        goals = [PVA(wp[i,1], wp[i,2], wp[i,3]) for i in 1:n_axes]
        lims = [Limits{T}(V_max[i,w], V_min[i,w], A_max_c[i,w], A_min_c[i,w],
                          J_max[i,w], J_min[i,w]) for i in 1:n_axes]

        do_sync = [sync && (b_catch_up === nothing || Bool(b_catch_up[i,w]))
                   for i in 1:n_axes]
        mode = [b_sync_W !== nothing && Bool(b_sync_W[i,w]) ? SyncWait : sync_mode
                for i in 1:n_axes]
        sv = b_sync_V === nothing ? trues(n_axes) : Bool.(b_sync_V[:,w])
        sa = b_sync_A === nothing ? trues(n_axes) : Bool.(b_sync_A[:,w])
        sj = b_sync_J === nothing ? trues(n_axes) : Bool.(b_sync_J[:,w])
        for i in 1:n_axes
            mode[i] == SyncLimits && !sv[i] && !sa[i] && !sj[i] && (mode[i] = SyncWait)
        end
        sr = _waypoint_segment(
            starts, goals, lims, wp[:,4], wp[:,5];
            sync = do_sync, sync_mode = mode, sync_v = sv, sync_a = sa, sync_j = sj,
            free_acceleration = free isa AbstractMatrix ? view(free,:,w) : free,
        )
        if isfinite(sr.duration)
            # A zero-jerk extension keeps the final acceleration. Velocity
            # varies linearly, so only the new endpoint needs another check.
            for (i, tr) in enumerate(sr.trajectories)
                extra = sr.duration - profile_duration(tr.profile)
                extra > 0 || continue
                last_state = tr.knots[end]
                v_end = last_state.v + extra * last_state.a
                if !(lims[i].v_min - 1e-6 <= v_end <= lims[i].v_max + 1e-6)
                    sr.trajectories[i] = TrajectoryResult(tr.profile, tr.knots, tr.case, tr.polarity, false)
                end
            end
            if any(tr -> !tr.feasible, sr.trajectories)
                sr = SyncResult(sr.trajectories, T(NaN))
            end
        end
        push!(results, sr)
        if !isfinite(sr.duration)
            # Later segments have no valid start or global arrival time.
            for _ in (w+1):n_wp
                push!(results, _failed_segment(starts))
            end
            break
        end
        for i in 1:n_axes
            T_wp[i, w] = profile_duration(sr.trajectories[i].profile)
        end
        times = [tr.profile.times for tr in sr.trajectories]
        jerks = [tr.profile.jerks for tr in sr.trajectories]
        P, V, A, _ = evaluate_at_time(P, V, A, times, jerks, fill(sr.duration, n_axes))
        elapsed += sr.duration
    end

    samples = nothing
    if ts_rollout > 0 && !isempty(results) && all(r -> isfinite(r.duration), results)
        samples = sample_trajectory(results; dt=ts_rollout, max_samples)
    end
    return results, T_wp, samples
end

function _plan_dimensions(results)
    isempty(results) && throw(ArgumentError("need at least one trajectory segment"))
    n_axes = length(first(results).trajectories)
    n_axes > 0 || throw(ArgumentError("need at least one axis"))
    T = mapreduce(sr -> typeof(sr.duration), promote_type, results)
    total = zero(T)
    for sr in results
        length(sr.trajectories) == n_axes || throw(DimensionMismatch("segment axis count mismatch"))
        isfinite(sr.duration) && sr.duration >= 0 && all(tr -> tr.feasible, sr.trajectories) ||
            throw(ArgumentError("cannot evaluate an infeasible segment"))
        for tr in sr.trajectories
            _check_knots(tr)
        end
        total += sr.duration
        isfinite(total) || throw(ArgumentError("combined duration must remain finite"))
    end
    return n_axes, T
end

# Continuous audits clip the original commands on the exact elapsed clock.
# A rounded floating-point trim or padding interval can create or erase
# motion at a waypoint. The only exception to clipping is a profile at its
# own nominal duration, where all real pulses must survive. Short axes
# continue with zero jerk in the caller until all retained commands end.
function _audit_schedule(sr::SyncResult{T}) where {T}
    Q = Rational{BigInt}
    target = finish = Q(sr.duration)
    durations = Vector{Q}[]
    jerks = Vector{T}[]
    for tr in sr.trajectories
        pr = tr.profile
        keep_all = profile_duration(pr) == sr.duration
        ts, js = Q[], T[]
        elapsed = zero(Q)
        for k in eachindex(pr.times)
            !keep_all && elapsed >= target && break
            dt = Q(pr.times[k])
            iszero(dt) && continue
            keep_all || (dt = min(dt, target-elapsed))
            push!(ts, dt)
            push!(js, pr.jerks[k])
            elapsed += dt
        end
        finish = max(finish, elapsed)
        push!(durations, ts)
        push!(jerks, js)
    end
    return durations, jerks, finish
end

include("motion_metrics.jl")
include("position_extrema.jl")
include("closest_approach.jl")
include("contact_windows.jl")
include("jerk_basis.jl")

"""
    sample_trajectory(segments; dt=0.01, max_samples=typemax(Int))

Resample a nonempty sequence of feasible TOPICO segments without replanning.
Returns `(t, P, V, A)` on the same shared grid as `topico`. The nominal grid
includes every phase boundary and counts shared endpoints only once.
`max_samples` rejects an oversized grid before sample arrays are allocated.
"""
function sample_trajectory(results::AbstractVector{<:SyncResult}; dt::Real=0.01,
                           max_samples::Integer=typemax(Int))
    n_axes, T = _plan_dimensions(results)
    dt isa Bool && throw(ArgumentError("dt must be a positive time interval"))
    spacing = T(dt)
    isfinite(spacing) && spacing > 0 || throw(ArgumentError("dt must be finite and positive"))
    # Plan the shared grid before allocating any sampled output. Adjacent
    # segments share an endpoint, even for a zero-duration segment.
    remaining = _sample_budget(max_samples) - 1
    grids = map(results) do sr
        edges = T[0, sr.duration]
        for tr in sr.trajectories
            for t in phase_boundaries(tr.profile)
                0 < t < sr.duration && push!(edges, t)
            end
        end
        unique!(sort!(edges))
        steps = Int[1]
        for k in 2:length(edges)
            count = _sample_steps(edges[k]-edges[k-1], spacing, remaining)
            remaining -= count
            push!(steps, count)
        end
        (edges, steps)
    end
    ts = T[]
    Ps = [T[] for _ in 1:n_axes]
    Vs = [T[] for _ in 1:n_axes]
    As = [T[] for _ in 1:n_axes]
    cursor = zero(T)
    for (sr, (edges, divisions)) in zip(results, grids)
        for k in eachindex(edges)
            left = k == 1 ? zero(T) : edges[k-1]
            right = edges[k]
            steps = divisions[k]
            for j in 1:steps
                t = j == steps ? right : left + (right - left) * T(j) / steps
                global_time = cursor + t
                !isempty(ts) && global_time <= last(ts) && continue
                push!(ts, global_time)
                for (i, tr) in enumerate(sr.trajectories)
                    # For unsynchronized axes, continue with zero jerk after
                    # their profile ends, as evaluate_at_time does between waypoints.
                    extra = t - profile_duration(tr.profile)
                    if extra > 0
                        s = tr.knots[end]
                        p, v, a = step_pva(s.p, s.v, s.a, zero(T), extra)
                    else
                        s, _ = at_time(tr.knots[1], tr.profile, t)
                        p, v, a = s.p, s.v, s.a
                    end
                    push!(Ps[i], p)
                    push!(Vs[i], v)
                    push!(As[i], a)
                end
            end
        end
        cursor += sr.duration
    end
    return (t = ts, P = Ps, V = Vs, A = As)
end

end # module
