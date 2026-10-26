"""
    JuliaFunTraj

Time-optimal jerk-limited trajectory generation (TOTG) and multi-axis
synchronization (TOPICO), evolved toward / past recent OTG practice:

* **Ruckig** (Berscheid & Kröger, RSS 2021) — arbitrary target states, timed
  sync by reducing V/A/J, brake pre-phase, **phase (straight-line) sync**,
  order reduction.
* **TopiCo** (AIS-Bonn) — `b_sync_V/A/J` vs `b_sync_W`, partial targets,
  global accel bias, **interception** of dynamic waypoints.
* Classical 7-phase bang-coast-bang — Newton + **closed-form rest-to-rest**.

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
end

function Limits(v_max, v_min, a_max, a_min, j_max, j_min)
    # Allow Inf jerk for order reduction; promote Inf to Float64.
    nums = (v_max, v_min, a_max, a_min, j_max, j_min)
    T = promote_type(typeof.(float.(nums))...)
    T <: AbstractFloat || throw(ArgumentError("limits must be floating-point"))
    vals = T.(float.(nums))
    all(x -> isfinite(x) || isinf(x), vals) || throw(ArgumentError("limits must be finite or ±Inf"))
    for (x, name) in zip(vals[1:4], ("v_max", "v_min", "a_max", "a_min"))
        isfinite(x) || throw(ArgumentError("$name must be finite"))
    end
    vals[1] < vals[2] && throw(ArgumentError("v_max < v_min"))
    vals[3] < vals[4] && throw(ArgumentError("a_max < a_min"))
    # j_max > 0 or +Inf; j_min < 0 or -Inf
    !(vals[5] > 0) && throw(ArgumentError("j_max must be positive or +Inf"))
    !(vals[6] < 0) && throw(ArgumentError("j_min must be negative or -Inf"))
    return Limits{T}(vals...)
end

is_second_order(lim::Limits) = isinf(lim.j_max) || isinf(lim.j_min)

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
end

function Profile(times::AbstractVector, jerks::AbstractVector)
    length(times) == length(jerks) || throw(ArgumentError("times/jerks length mismatch"))
    T = promote_type(eltype(times), eltype(jerks))
    t = Vector{T}(times)
    j = Vector{T}(jerks)
    any(x -> !isfinite(x) || x < -TIME_EPS, t) && throw(ArgumentError("phase times must be finite and ≥ 0"))
    any(!isfinite, j) && throw(ArgumentError("jerks must be finite"))
    return Profile{T}(t, j)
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

"""Absolute `(Δp, Δv, Δa)` between a solve's terminal knot and the requested goal."""
function endpoint_error(tr::TrajectoryResult, sf::PVA)
    sN = tr.knots[end]
    return (abs(sN.p - sf.p), abs(sN.v - sf.v), abs(sN.a - sf.a))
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
    peaks = peak_states(tr)
    peaks.v_min >= lim.v_min - tolT || return false
    peaks.v_max <= lim.v_max + tolT || return false
    peaks.a_min >= lim.a_min - tolT || return false
    peaks.a_max <= lim.a_max + tolT || return false
    if isfinite(lim.j_min)
        peaks.j_min >= lim.j_min - tolT || return false
    end
    if isfinite(lim.j_max)
        peaks.j_max <= lim.j_max + tolT || return false
    end
    return true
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
    return dp <= atolT && dv <= atolT && da <= atolT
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

"""Sample (t, p, v, a, j) along the profile at spacing `dt` (plus every knot)."""
function sample_profile(s0::PVA{T}, pr::Profile{T}; dt::Real = 0.01) where {T}
    dtT = T(dt)
    isfinite(dtT) && dtT > 0 || throw(ArgumentError("dt must be finite and positive"))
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
        n_steps = max(1, ceil(Int, ti / dtT))
        h = ti / n_steps
        for k in 1:n_steps
            p, v, a = step_pva(p, v, a, ji, h)
            t_abs += h
            push!(ts, t_abs)
            push!(ps, p)
            push!(vs, v)
            push!(as_, a)
            push!(js, ji)
        end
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
    remain = tt
    @inbounds for i in eachindex(pr.times)
        ti = pr.times[i]
        ji = pr.jerks[i]
        iszero(ti) && continue
        j_last = ji
        if remain <= ti
            p, v, a = step_pva(p, v, a, ji, remain)
            return PVA{T}(p, v, a), j_last
        end
        p, v, a = step_pva(p, v, a, ji, ti)
        remain -= ti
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

    state_out = copy(state_in)
    state_out[:, 3] .+= a_global
    return state_out, a_max_in .+ a_global, a_min_in .+ a_global
end

"""
Evolve a waypoint that carries tangential velocity / acceleration
columns `[P V A VP AP]` forward by per-axis time `T`.
Does **not** alias the input (notebook bug: `Waypoints_evolved = Waypoints`).
"""
function evolve_waypoints(waypoints::AbstractMatrix, T::AbstractVecOrMat)
    size(waypoints, 2) >= 5 || throw(ArgumentError("waypoints need 5 columns"))
    t = vec(T)
    size(waypoints, 1) == length(t) || throw(ArgumentError("T length must match axes"))
    out = copy(waypoints)
    out[:, 1] = waypoints[:, 1] .+ waypoints[:, 4] .* t .+ 0.5 .* waypoints[:, 5] .* t .^ 2
    out[:, 4] = waypoints[:, 4] .+ waypoints[:, 5] .* t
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
| 5–8 | braking envelope would violate V limits |
"""
function feasibility_code(v, a, lim::Limits; slack::Real = 1e-12)
    vmax = lim.v_max * (1 + slack)
    vmin = lim.v_min * (1 + slack)
    amax = lim.a_max * (1 + slack)
    amin = lim.a_min * (1 + slack)
    a > amax && return 0x01
    a < amin && return 0x02
    v > vmax && return 0x03
    v < vmin && return 0x04
    v_crit1 = max_v_from_a(a, v, -lim.j_min)
    v_crit2 = max_v_from_a(a, v, -lim.j_max)
    v_crit1 > vmax && a >= 0 && return 0x05
    v_crit2 < vmin && a < 0 && return 0x06
    v_crit2 < vmin && a >= 0 && return 0x07
    v_crit1 > vmax && a < 0 && return 0x08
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
extremal jerk, returning `(profile, state_after)`. Identity when already feasible.
"""
function brake_to_feasible(s0::PVA{T}, lim::Limits{T}; max_phases::Int = 8) where {T}
    feasibility_code(s0.v, s0.a, lim) == 0x00 &&
        return Profile(T[zero(T)], T[zero(T)]), s0

    times = T[]
    jerks = T[]
    p, v, a = s0.p, s0.v, s0.a
    for _ in 1:max_phases
        code = feasibility_code(v, a, lim)
        code == 0x00 && break

        j = zero(T)
        t = zero(T)
        if code == 0x01 || (code in (0x05, 0x08) && a > lim.a_max)
            # a too high → negative jerk to a_max
            j = lim.j_min
            t = (lim.a_max - a) / j
        elseif code == 0x02 || (code in (0x06, 0x07) && a < lim.a_min)
            j = lim.j_max
            t = (lim.a_min - a) / j
        elseif code == 0x03 || code == 0x05 || code == 0x08
            # v too high / will overshoot → decelerate
            j = a > 0 ? lim.j_min : (a < 0 ? lim.j_max : lim.j_min)
            # drive acceleration toward a_min (hard brake)
            target_a = lim.a_min
            if abs(j) > TIME_EPS
                t = max((target_a - a) / j, T(1e-6))
            else
                t = T(1e-3)
            end
        elseif code == 0x04 || code == 0x06 || code == 0x07
            j = a < 0 ? lim.j_max : (a > 0 ? lim.j_min : lim.j_max)
            target_a = lim.a_max
            if abs(j) > TIME_EPS
                t = max((target_a - a) / j, T(1e-6))
            else
                t = T(1e-3)
            end
        else
            break
        end
        t = min(max(t, zero(T)), T(10))  # guard runaway
        t <= TIME_EPS && break
        push!(times, t)
        push!(jerks, j)
        p, v, a = step_pva(p, v, a, j, t)
    end
    if isempty(times)
        push!(times, zero(T))
        push!(jerks, zero(T))
    end
    tt, jj = simplify_segments(times, jerks)
    return Profile(tt, jj), PVA{T}(p, v, a)
end

"""Forward-integrate segment lists (row = axis) from initial PVA."""
function evaluate_segments(times::AbstractMatrix, jerks::AbstractMatrix,
                           p0::AbstractVector, v0::AbstractVector, a0::AbstractVector)
    n_axes = length(p0)
    size(times, 1) == n_axes || throw(ArgumentError("times rows"))
    size(jerks) == size(times) || throw(ArgumentError("jerks shape"))
    n = size(times, 2)
    P = zeros(eltype(p0), n_axes, n)
    V = zeros(eltype(v0), n_axes, n)
    A = zeros(eltype(a0), n_axes, n)
    @inbounds for ax in 1:n_axes
        p, v, a = p0[ax], v0[ax], a0[ax]
        for k in 1:n
            p, v, a = step_pva(p, v, a, jerks[ax, k], times[ax, k])
            P[ax, k] = p
            V[ax, k] = v
            A[ax, k] = a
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
    t_out = [copy(times[i]) for i in 1:n]
    j_out = [copy(jerks[i]) for i in 1:n]
    @inbounds for ax in 1:n
        t = t_out[ax]
        j = j_out[ax]
        target = T[ax]
        target < 0 && throw(ArgumentError("T must be ≥ 0"))
        csum = cumsum(t)
        if isempty(csum)
            t_out[ax] = [target]
            j_out[ax] = [zero(eltype(j))]
        elseif abs(target - csum[end]) <= TIME_EPS
            # already ends at T — keep segments as-is (do not append a dummy hold)
            continue
        elseif target > csum[end]
            push!(t_out[ax], target - csum[end])
            push!(j_out[ax], zero(eltype(j)))
        else
            idx = findlast(≤(target), csum)
            keep = idx === nothing ? 0 : idx
            t_cut = keep == 0 ? eltype(t)[] : t[1:keep]
            occupied = isempty(t_cut) ? zero(target) : sum(t_cut)
            t_out[ax] = vcat(t_cut, target - occupied)
            j_keep = keep == 0 ? eltype(j)[] : j[1:keep]
            j_next = j[min(max(keep + 1, 1), length(j))]
            j_out[ax] = vcat(j_keep, j_next)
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
    t_cut, j_cut = cut_segments_to_time(times, jerks, T)
    P = similar(p0)
    V = similar(v0)
    A = similar(a0)
    J = similar(a0)
    @inbounds for ax in 1:n
        p, v, a = p0[ax], v0[ax], a0[ax]
        j_last = zero(a)
        for k in eachindex(t_cut[ax])
            j_last = j_cut[ax][k]
            p, v, a = step_pva(p, v, a, j_last, t_cut[ax][k])
        end
        P[ax] = p
        V[ax] = v
        A[ax] = a
        J[ax] = j_last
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
        LAPACK.getrf!(A, ipiv; check = false)[3] == 0 || return false
        LAPACK.getrs!('N', A, ipiv, δ)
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
    ok = res < 1e-6 && all(≥(-TIME_EPS), t) &&
         knots_respect_limits(knots, lim; profile = pr)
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
    tt, jj = simplify_segments(times, jerks)
    pr = Profile(tt, jj)
    knots = integrate_profile(s0, pr)
    ok = tr1.feasible && tr2.feasible
    return TrajectoryResult(pr, knots, tr1.case, tr1.polarity, ok)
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
        if tr.feasible && dur < best_T
            best_T = dur
            best = tr
        end
    end
    return best
end

"""
    solve_totg(s0, sf, lim; cases=1:8, polarities=(+1,-1), brake=true)

Time-optimal (shortest feasible among enumerated cases) single-axis solve.

* Rest-to-rest uses a **closed-form** 7-segment construction first (SOTA fast path).
* `j_max=Inf` triggers second-order reduction via [`solve_second_order`](@ref).
* `NaN` in `sf.v` / `sf.a` marks a free DoF (TopiCo partial target).
* `brake=true` prepends a Ruckig-style brake if `(s0.v, s0.a)` is infeasible.
"""
function solve_totg(s0::PVA, sf::PVA, lim::Limits;
                    cases = 1:8, polarities = (1, -1), brake::Bool = true)
    T = promote_type(typeof(s0.p), typeof(sf.p), typeof(lim.v_max))
    s0T = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
    sf_raw = PVA{T}(T(sf.p), T(sf.v), T(sf.a))

    if is_second_order(lim) && isfinite(sf.v) && isfinite(sf.a)
        return solve_second_order(s0T, sf_raw, lim; brake = brake)
    end

    limT = finite_jerk_limits(Limits(T(lim.v_max), T(lim.v_min), T(lim.a_max), T(lim.a_min),
                                     T(lim.j_max), T(lim.j_min)))

    # Closed-form rest→rest fast path (asymmetric V/A/J).
    if _is_rest(s0T) && _is_rest_goal(sf_raw) && !isnan(sf.v) && !isnan(sf.a)
        tr_cf = solve_rest_to_rest_analytic(s0T, sf_raw, limT)
        if tr_cf.feasible
            return tr_cf
        end
    end

    brake_pr = nothing
    if brake && feasibility_code(s0T.v, s0T.a, limT) != 0x00
        brake_pr, s0T = brake_to_feasible(s0T, limT)
    end

    free_v = isnan(sf.v)
    free_a = isnan(sf.a)
    a_target = free_a ? zero(T) : T(sf.a)

    function solve_fixed(vf)
        sfT = PVA{T}(T(sf.p), T(vf), a_target)
        best = _solve_totg_newton(s0T, sfT, limT; cases = cases, polarities = polarities)
        if best === nothing || !best.feasible
            bridged = _solve_totg_bridge(s0T, sfT, limT)
            if bridged !== nothing && bridged.feasible
                best = bridged
            end
        end
        return best
    end

    best = if free_v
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

    if brake_pr !== nothing && profile_duration(brake_pr) > TIME_EPS && best !== nothing
        times = vcat(brake_pr.times, best.profile.times)
        jerks = vcat(brake_pr.jerks, best.profile.jerks)
        tt, jj = simplify_segments(times, jerks)
        pr = Profile(tt, jj)
        s_orig = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
        knots = integrate_profile(s_orig, pr)
        best = TrajectoryResult(pr, knots, best.case, best.polarity, best.feasible)
    end
    return best
end

_is_rest(s::PVA) = abs(s.v) <= REST_EPS && abs(s.a) <= REST_EPS
_is_rest_goal(s::PVA) = (isnan(s.v) || abs(s.v) <= REST_EPS) &&
    (isnan(s.a) || abs(s.a) <= REST_EPS)

"""
Closed-form time-optimal rest-to-rest 7-segment S-curve with asymmetric box limits.

Case tree mirrors the classical bang–coast–bang construction (saturated a / v /
short-move coast-free), returning a feasible [`TrajectoryResult`](@ref) or
`feasible=false` when the displacement is inconsistent with the oriented limits.
"""
function solve_rest_to_rest_analytic(s0::PVA{T}, sf::PVA{T}, lim::Limits{T}) where {T}
    lim = finite_jerk_limits(lim)
    d = sf.p - s0.p
    if abs(d) <= TIME_EPS
        pr = Profile(T[zero(T)], T[zero(T)])
        k = [s0, s0]
        return TrajectoryResult(pr, k, 8, 1, true)
    end
    dir = d > 0 ? one(T) : -one(T)
    D = abs(d)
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

    tj_a = amax / jmax          # 0 → +amax
    tj_d = amax / jmin          # +amax → 0
    tj_ad = amin / jmin         # 0 → -amin (decel jerk)
    tj_au = amin / jmax         # -amin → 0

    # Velocity gained by full accel ramp (jerk up + jerk down, no a-coast)
    v_acc_peak = amax * tj_a / 2 + amax * tj_d / 2   # = amax^2/2*(1/jmax+1/jmin)
    v_dec_peak = amin * tj_ad / 2 + amin * tj_au / 2

    # Distance for accel half without a-coast: integrate
    # After tj_a: p = jmax*tj_a^3/6, v = jmax*tj_a^2/2, a = amax
    # After tj_d: …
    function dist_accel_no_coast()
        # Use double step_pva
        p = zero(T); v = zero(T); a = zero(T)
        p, v, a = step_pva(p, v, a, jmax, tj_a)
        p, v, a = step_pva(p, v, a, -jmin, tj_d)
        return p, v
    end
    function dist_decel_no_coast(v_enter)
        p = zero(T); v = v_enter; a = zero(T)
        p, v, a = step_pva(p, v, a, -jmin, tj_ad)
        p, v, a = step_pva(p, v, a, jmax, tj_au)
        return p, v
    end

    d_acc0, v_after_acc0 = dist_accel_no_coast()
    # For decel from v_cruise back to 0 without a-coast on decel side:
    # Mirror of accel with amin, jmin/jmax.
    d_dec0_from = (v) -> begin
        # Scale: time for decel jerks depends only on amin; distance ≈ v*T - d_shape
        p = zero(T); vv = v; a = zero(T)
        p, vv, a = step_pva(p, vv, a, -jmin, tj_ad)
        p, vv, a = step_pva(p, vv, a, jmax, tj_au)
        return p, vv
    end

    # Helper: build profile times/jerks in forward frame then apply dir to jerks.
    function pack(times::Vector{T}, jerks_fwd::Vector{T}, case::Int)
        jerks = dir .* jerks_fwd
        tt, jj = simplify_segments(times, jerks)
        pr = Profile(tt, jj)
        knots = integrate_profile(s0, pr)
        ok = abs(knots[end].p - sf.p) < 1e-5 &&
             abs(knots[end].v) < 1e-5 &&
             abs(knots[end].a) < 1e-5 &&
             knots_respect_limits(knots, lim; tol = 1e-4, profile = pr)
        return TrajectoryResult(pr, knots, case, Int(dir), ok)
    end

    jprog = T[jmax, 0, -jmin, 0, -jmin, 0, jmax]

    # --- Case: reach vmax with a-coasts ---
    # ta = time at +amax; td = time at -amin
    # v_cruise = v_after_acc0 + amax * ta   (if ta>0), need = vmax, then decelerate
    # If v_after_acc0 >= vmax, no a-coast on accel (short / high j)
    if v_after_acc0 < vmax - REST_EPS
        ta = (vmax - v_after_acc0) / amax
        # Distance during accel half with a-coast ta
        p = zero(T); v = zero(T); a = zero(T)
        p, v, a = step_pva(p, v, a, jmax, tj_a)
        p, v, a = step_pva(p, v, a, zero(T), ta)
        p, v, a = step_pva(p, v, a, -jmin, tj_d)
        d_acc = p
        v_cr = v
        # Decel half from v_cr to 0 with possible td
        # First check decel no-coast capacity
        p2, v2 = d_dec0_from(v_cr)
        if abs(v2) > 1e-6
            # Need a-coast on decel: enter with v_cr, after tj_ad at -amin:
            # v_mid = v_cr - 0.5*jmin*tj_ad^2 = v_cr - 0.5*amin*tj_ad
            # then td at -amin, then tj_au to 0
            v_after_jd = v_cr - amin * tj_ad / 2
            # After td: v = v_after_jd - amin*td; after tj_au: subtract amin*tj_au/2
            # Want final v = 0: v_after_jd - amin*td - amin*tj_au/2 = 0
            td = (v_after_jd - amin * tj_au / 2) / amin
            if td < -REST_EPS
                # fall through to short-move logic
            else
                td = max(td, zero(T))
                p3 = zero(T); vv = v_cr; aa = zero(T)
                p3, vv, aa = step_pva(p3, vv, aa, -jmin, tj_ad)
                p3, vv, aa = step_pva(p3, vv, aa, zero(T), td)
                p3, vv, aa = step_pva(p3, vv, aa, jmax, tj_au)
                d_dec = p3
                d_cruise_need = D - d_acc - d_dec
                if d_cruise_need >= -1e-8
                    tc = max(d_cruise_need / vmax, zero(T))
                    times = T[tj_a, ta, tj_d, tc, tj_ad, td, tj_au]
                    return pack(times, jprog, 1)
                end
            end
        else
            d_dec = p2
            d_cruise_need = D - d_acc - d_dec
            if d_cruise_need >= -1e-8
                tc = max(d_cruise_need / vmax, zero(T))
                times = T[tj_a, ta, tj_d, tc, tj_ad, zero(T), tj_au]
                # td=0; adjust jprog phase 6 is 0 duration
                return pack(times, jprog, 2)
            end
        end
    end

    # --- No vmax saturation: triangular / trapezoidal in accel (short move) ---
    # Solve for peak accel ap ∈ (0, amax] and no v-cruise such that distance = D.
    # Symmetric-style: use equal-shaped accel/decel with scaled peak.
    # Binary search peak velocity v_p ∈ (0, min(vmax, v_acc_cap)]
    v_hi = min(vmax, v_after_acc0 + amax * T(10))  # generous
    v_lo = zero(T)
    best_times = nothing
    for _ in 1:40
        vp = (v_lo + v_hi) / 2
        # Build accel to vp then decel to 0 (may use a-coasts)
        ok, times = _profile_to_peak_velocity(vp, amax, amin, jmax, jmin)
        if !ok
            v_hi = vp
            continue
        end
        pr_tmp = Profile(times, jprog)
        # Integrate from 0 to get distance
        knots = integrate_profile(PVA(zero(T), zero(T), zero(T)), pr_tmp)
        dist = knots[end].p
        if dist < D
            v_lo = vp
            best_times = times
        else
            v_hi = vp
            best_times = times
        end
    end
    if best_times !== nothing
        # Final refine: scale-free — recompute at v_hi side for distance match via cruise
        ok, times = _profile_to_peak_velocity(v_hi, amax, amin, jmax, jmin)
        if ok
            pr_tmp = Profile(times, jprog)
            knots = integrate_profile(PVA(zero(T), zero(T), zero(T)), pr_tmp)
            dist = knots[end].p
            if dist <= D + 1e-6
                tc = dist > TIME_EPS ? max((D - dist) / max(v_hi, T(1e-9)), zero(T)) : zero(T)
                # inject cruise at phase 4
                times = copy(times)
                times[4] = tc
                tr = pack(times, jprog, 8)
                tr.feasible && return tr
            end
            # If overshoot, shrink vp
            ok2, times2 = _profile_to_peak_velocity(v_lo, amax, amin, jmax, jmin)
            if ok2
                tr = pack(times2, jprog, 8)
                # Last resort: uniform position scale is invalid; fall back to Newton
                if abs(integrate_profile(s0, tr.profile)[end].p - sf.p) < 5e-4
                    return tr
                end
            end
        end
    end

    # Signal caller to use Newton
    pr = Profile(T[zero(T)], T[zero(T)])
    return TrajectoryResult(pr, [s0], 0, Int(dir), false)
end

"""Build 7-phase times to reach peak velocity `vp` then stop (no v-cruise)."""
function _profile_to_peak_velocity(vp::T, amax::T, amin::T, jmax::T, jmin::T) where {T}
    vp <= 0 && return false, fill(zero(T), 7)
    tj_a = amax / jmax
    tj_d = amax / jmin
    v_no_coast = amax * tj_a / 2 + amax * tj_d / 2
    if vp <= v_no_coast + REST_EPS
        # Reduce peak accel: ap^2/2*(1/jmax+1/jmin) = vp
        denom = (one(T) / jmax + one(T) / jmin) / 2
        ap = sqrt(max(vp / denom, zero(T)))
        ap > amax + REST_EPS && return false, fill(zero(T), 7)
        t1 = ap / jmax
        t3 = ap / jmin
        # Decel with same |peak| if amin allows
        ad = min(ap, amin)
        if abs(ad - ap) > 1e-8
            # asymmetric peaks — use ap for accel, ad for decel and solve td
            # For simplicity require ad==ap path when vp small; else fail to Newton
            ad = ap
            ad > amin + REST_EPS && return false, fill(zero(T), 7)
        end
        t5 = ad / jmin
        t7 = ad / jmax
        times = T[t1, zero(T), t3, zero(T), t5, zero(T), t7]
        return true, times
    else
        ta = (vp - v_no_coast) / amax
        ta < 0 && return false, fill(zero(T), 7)
        # Decel from vp
        tj_ad = amin / jmin
        tj_au = amin / jmax
        v_dec_no = amin * tj_ad / 2 + amin * tj_au / 2
        if vp <= v_dec_no + REST_EPS
            denom = (one(T) / jmin + one(T) / jmax) / 2
            ad = sqrt(max(vp / denom, zero(T)))
            t5 = ad / jmin
            t7 = ad / jmax
            times = T[tj_a, ta, tj_d, zero(T), t5, zero(T), t7]
            return true, times
        else
            td = (vp - v_dec_no) / amin
            td < 0 && return false, fill(zero(T), 7)
            times = T[tj_a, ta, tj_d, zero(T), tj_ad, td, tj_au]
            return true, times
        end
    end
end

"""
Second-order (acceleration-limited) point-to-point: bang–coast–bang on accel.
Order reduction when `j_max = Inf` (Ruckig/TopiCo). Encoded with huge finite jerk.
"""
function solve_second_order(s0::PVA, sf::PVA, lim::Limits; brake::Bool = true)
    T = promote_type(typeof(s0.p), typeof(sf.p), typeof(lim.v_max))
    s0T = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
    sfT = PVA{T}(T(sf.p), T(sf.v), T(sf.a))
    limF = Limits(T(lim.v_max), T(lim.v_min), T(lim.a_max), T(lim.a_min),
                  T(HUGE_JERK), T(-HUGE_JERK))
    if _is_rest(s0T) && _is_rest(sfT)
        tr = solve_rest_to_rest_analytic(s0T, sfT, limF)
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
        tt, jj = simplify_segments(times, jerks)
        pr = Profile(tt, jj)
        knots = integrate_profile(PVA{T}(T(s0.p), T(s0.v), T(s0.a)), pr)
        best = TrajectoryResult(pr, knots, best.case, best.polarity, best.feasible)
    end
    return best
end

"""Duration obtained by re-solving with scaled V/A/J limits."""
function _duration_at_scale(s0::PVA{T}, sf::PVA{T}, lim::Limits{T},
                            σv::T, σa::T, σj::T) where {T}
    lim_s = scale_limits(finite_jerk_limits(lim), σv, σa, σj)
    tr = solve_totg(s0, sf, lim_s; brake = false)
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
                           sync_j::Bool = true, n_bisect::Int = 28) where {T}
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
                                     uv ? lo : one(T), ua ? lo : one(T), uj ? lo : one(T))
        d_lo < T_target && continue  # cannot stretch enough on this channel
        tr_best = tr_hi
        σ_best = one(T)
        for _ in 1:n_bisect
            mid = (lo + hi) / 2
            σv = uv ? mid : one(T)
            σa = ua ? mid : one(T)
            σj = uj ? mid : one(T)
            d, tr = _duration_at_scale(s0, sf, lim, σv, σa, σj)
            if !tr.feasible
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
                    tt, jj = simplify_segments(times, jerks)
                    pr = Profile(tt, jj)
                    knots = integrate_profile(s0, pr)
                    tr_final = TrajectoryResult(pr, knots, tr_best.case, tr_best.polarity, true)
                end
            end
            dur = profile_duration(tr_final.profile)
            # A jump in duration over σ (blocked interval) leaves the bisection
            # short of the horizon; without a rest dwell that is not a timed solve.
            abs(dur - T_target) <= T(1e-6) * max(one(T), T_target) || continue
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
optimum) while preserving the endpoint when possible.

* `SyncWait` — zero-jerk dwell (TopiCo `b_sync_W`); requires near-rest endpoint.
* `SyncLimits` — re-solve under scaled V/A/J (Ruckig / `b_sync_V/A/J`); exact endpoint.
* `SyncPhase` — uniform time scale with jerk scaled by `s⁻³`; exact from a rest
  start, otherwise `feasible=false` when the scaled profile misses the goal.
"""
function solve_totg_timed(s0::PVA, sf::PVA, lim::Limits, T_target::Real;
                          base::Union{Nothing,TrajectoryResult} = nothing,
                          sync_mode::SyncMode = SyncLimits,
                          sync_v::Bool = true, sync_a::Bool = true,
                          sync_j::Bool = true)
    isfinite(T_target) && T_target >= 0 || throw(ArgumentError("T_target must be finite and ≥ 0"))
    tr = base === nothing ? solve_totg(s0, sf, lim) : base
    tr.feasible || return tr
    T0 = profile_duration(tr.profile)
    Tt = oftype(T0, T_target)
    Tt + TIME_EPS < T0 && throw(ArgumentError("T_target shorter than time-optimal duration"))
    slack = Tt - T0
    slack <= TIME_EPS && return tr

    T = typeof(T0)
    s0T = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
    sfT = PVA{T}(T(sf.p), T(sf.v), T(sf.a))
    limT = Limits(T(lim.v_max), T(lim.v_min), T(lim.a_max), T(lim.a_min),
                  T(lim.j_max), T(lim.j_min))
    sN = tr.knots[end]
    rest_end = abs(sN.v) <= 1e-8 && abs(sN.a) <= 1e-8

    # A moving endpoint cannot wait without changing its requested state.
    # Return the usual failed-solve result rather than raising inside multi-axis
    # synchronization, which may try SyncWait as a fallback.
    if sync_mode == SyncWait && !rest_end
        return TrajectoryResult(tr.profile, tr.knots, tr.case, tr.polarity, false)
    end

    if sync_mode == SyncWait || (sync_mode == SyncLimits && rest_end)
        # Cheap exact catch-up when terminal state is at rest.
        times = copy(tr.profile.times)
        jerks = copy(tr.profile.jerks)
        push!(times, slack)
        push!(jerks, zero(eltype(jerks)))
        tt, jj = simplify_segments(times, jerks)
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
        timed = _timed_via_limits(s0T, sfT, limT, Tt, tr; sync_v, sync_a, sync_j)
        timed !== nothing && return timed
        # Fall through to phase scale if limit sync fails
    end

    # SyncPhase (or fallback): uniform time scale t → s·t. Jerk must scale by
    # s⁻³ so a rest start keeps its path (v, a shrink by s⁻¹, s⁻²); any other
    # start drifts, and the result is only feasible if the goal is still met.
    scale = Tt / T0
    times = tr.profile.times .* scale
    jerks = tr.profile.jerks ./ scale^3
    tt, jj = simplify_segments(times, jerks)
    pr = Profile(tt, jj)
    knots = integrate_profile(s0T, pr)
    tolerance = max(T(1e-8), T(32) * eps(T))
    sM = knots[end]
    kept = all(zip((sM.p, sM.v, sM.a), (sN.p, sN.v, sN.a), (sfT.p, sfT.v, sfT.a))) do (x, x0, g)
        isnan(g) || abs(x - g) <= abs(x0 - g) + tolerance * max(one(T), abs(g))
    end
    return TrajectoryResult(pr, knots, tr.case, tr.polarity, kept)
end

# --------------------------- multi-axis TOPICO --------------------------

"""
Ruckig-style geometric **phase synchronization**.

For rest-to-rest multi-DoF motion, positions stay on the straight line
`p(t) = p0 + λ(t) (pf - p0)` with scalar `λ: 0→1` limited by

```
v_λ ≤ min_i v_max_i / |δ_i|,   a_λ ≤ min_i a_max_i / |δ_i|,   j_λ ≤ …
```

Falls back to time sync when boundary velocities/accelerations are not rest
(or any `|δ_i|` is tiny while others move).
"""
function synchronize_phase(starts::Vector{<:PVA}, goals::Vector{<:PVA},
                           limits::Vector{<:Limits})
    n = length(starts)
    length(goals) == length(limits) == n || throw(ArgumentError("axis count mismatch"))
    T = promote_type(typeof(starts[1].p), typeof(limits[1].v_max))
    # Require rest boundaries for true straight-line phase sync.
    if !(all(_is_rest, starts) && all(_is_rest, goals))
        return synchronize_axes(starts, goals, limits; sync = true, sync_mode = SyncLimits)
    end
    δ = T[goals[i].p - starts[i].p for i in 1:n]
    # Degenerate: all zeros
    if all(x -> abs(x) <= TIME_EPS, δ)
        opts = [solve_totg(starts[i], goals[i], limits[i]) for i in 1:n]
        return SyncResult(opts, zero(T))
    end
    # Scalar limits from the tightest axis
    vλ = typemax(T)
    aλ_max = typemax(T)
    aλ_min = typemax(T)  # magnitude for negative
    jλ_max = typemax(T)
    jλ_min = typemax(T)
    for i in 1:n
        di = abs(δ[i])
        di <= TIME_EPS && continue  # stationary axis: must stay put (δ=0 already)
        lim = finite_jerk_limits(limits[i])
        # Direction-aware bound on |λ̇|, |λ̈|, |λ⃛|
        vmax_i = δ[i] > 0 ? lim.v_max : -lim.v_min
        vmin_i = δ[i] > 0 ? -lim.v_min : lim.v_max
        amax_i = δ[i] > 0 ? lim.a_max : -lim.a_min
        amin_i = δ[i] > 0 ? -lim.a_min : lim.a_max
        jmax_i = δ[i] > 0 ? lim.j_max : -lim.j_min
        jmin_i = δ[i] > 0 ? -lim.j_min : lim.j_max
        vλ = min(vλ, vmax_i / di, vmin_i / di)
        aλ_max = min(aλ_max, amax_i / di)
        aλ_min = min(aλ_min, amin_i / di)
        jλ_max = min(jλ_max, jmax_i / di)
        jλ_min = min(jλ_min, jmin_i / di)
    end
    if !(isfinite(vλ) && vλ > 0 && aλ_max > 0 && aλ_min > 0 && jλ_max > 0 && jλ_min > 0)
        return synchronize_axes(starts, goals, limits; sync = true, sync_mode = SyncLimits)
    end
    limλ = Limits(vλ, -vλ, aλ_max, -aλ_min, jλ_max, -jλ_min)
    trλ = solve_totg(PVA(zero(T), zero(T), zero(T)), PVA(one(T), zero(T), zero(T)), limλ)
    if !trλ.feasible
        return synchronize_axes(starts, goals, limits; sync = true, sync_mode = SyncLimits)
    end
    # Map scalar profile to each axis: p_i = p0_i + δ_i * λ, so jerks scale by δ_i.
    trajs = Vector{TrajectoryResult{T}}(undef, n)
    for i in 1:n
        di = δ[i]
        if abs(di) <= TIME_EPS
            pr = Profile(T[profile_duration(trλ.profile)], T[zero(T)])
            s0 = PVA{T}(T(starts[i].p), zero(T), zero(T))
            knots = integrate_profile(s0, pr)
            trajs[i] = TrajectoryResult(pr, knots, trλ.case, trλ.polarity, true)
        else
            jerks = trλ.profile.jerks .* di
            times = copy(trλ.profile.times)
            pr = Profile(times, jerks)
            s0 = PVA{T}(T(starts[i].p), zero(T), zero(T))
            knots = integrate_profile(s0, pr)
            trajs[i] = TrajectoryResult(pr, knots, trλ.case, trλ.polarity, true)
        end
    end
    return SyncResult(trajs, profile_duration(trλ.profile))
end

"""
    solve_intercept(s0, p_wayp, v_wayp, a_wayp, lim; t_lo=0, t_hi=…)

TopiCo-style interception: find the smallest arrival time `t*` such that a
feasible TOTG from `s0` to the predicted waypoint state
`p + v t + ½ a t²` (with matching `v,a`) has duration `≤ t*`.
The returned trajectory arrives at `t*` (a time-optimal profile that would
arrive early is stretched with [`solve_totg_timed`](@ref)); `(nothing, typemax)`
when no such arrival is found.
"""
function solve_intercept(s0::PVA, p_wayp::Real, v_wayp::Real, a_wayp::Real,
                         lim::Limits; t_lo::Real = 0, t_hi::Union{Nothing,Real} = nothing,
                         n_bisect::Int = 32)
    T = promote_type(typeof(s0.p), typeof(lim.v_max), typeof(float(p_wayp)))
    s0T = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
    limT = finite_jerk_limits(Limits(T(lim.v_max), T(lim.v_min), T(lim.a_max), T(lim.a_min),
                                     T(lim.j_max), T(lim.j_min)))
    pw, vw, aw = T(p_wayp), T(v_wayp), T(a_wayp)
    lo = T(t_lo)
    hi = t_hi === nothing ? T(50) : T(t_hi)
    function target_at(t)
        p = pw + vw * t + T(0.5) * aw * t * t
        v = vw + aw * t
        return PVA{T}(p, v, aw)
    end
    function feasible_at(t)
        tr = solve_totg(s0T, target_at(t), limT; brake = true)
        return tr.feasible && profile_duration(tr.profile) <= t + T(1e-6), tr
    end
    # Expand hi until feasible
    ok_hi, _ = feasible_at(hi)
    expand = 0
    while !ok_hi && expand < 8
        hi *= T(2)
        ok_hi, _ = feasible_at(hi)
        expand += 1
    end
    ok_hi || return nothing, typemax(T)
    best_tr = nothing
    for _ in 1:n_bisect
        mid = (lo + hi) / 2
        ok, tr = feasible_at(mid)
        if ok
            hi = mid
            best_tr = tr
        else
            lo = mid
        end
    end
    best_tr === nothing && ((_, best_tr) = feasible_at(hi))
    # The bisection brackets the earliest t with d(t) ≤ t. Where the optimal
    # duration d(t) jumps, the time-optimal profile reaches target_at(hi) early
    # and, moving with the waypoint, never meets it: arrive exactly at `hi`.
    if profile_duration(best_tr.profile) < hi - T(1e-6) * max(one(T), hi)
        best_tr = solve_totg_timed(s0T, target_at(hi), limT, hi; base = best_tr)
        best_tr.feasible || return nothing, typemax(T)
    end
    return best_tr, hi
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
            if feasibility_code(sf.v, sf.a, lim) != 0x00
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
    dt > 0 || throw(ArgumentError("dt must be positive"))
    T < 0 && throw(ArgumentError("T must be ≥ 0"))
    T <= 0 && return zero(float(T))
    n = ceil(Int, T / dt - 1e-15)
    return n * float(dt)
end

"""
Probe blocked duration intervals for timed sync (Ruckig `block.hpp` analogue).

Samples `n_samples` horizons in `[T_opt, T_max]` and returns contiguous gaps
where [`solve_totg_timed`](@ref) with `SyncLimits` fails. Empty ⇒ no blockage
detected on the grid.
"""
function blocked_duration_intervals(s0::PVA, sf::PVA, lim::Limits;
                                    T_max_factor::Real = 3.0, n_samples::Int = 48)
    tr0 = solve_totg(s0, sf, lim)
    !tr0.feasible && return [(0.0, Inf)]
    T0 = profile_duration(tr0.profile)
    T = typeof(T0)
    T_hi = T(T_max_factor) * T0
    ts = range(T0, T_hi; length = n_samples)
    ok = falses(n_samples)
    for (i, Tt) in enumerate(ts)
        tr = solve_totg_timed(s0, sf, lim, Tt; base = tr0, sync_mode = SyncLimits)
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

"""
    synchronize_axes(starts, goals, limits; sync=true, sync_mode=SyncLimits, ...)

Solve each axis with [`solve_totg`](@ref), then stretch faster axes to a
shared duration. `SyncPhase` uses [`synchronize_phase`](@ref). For
`SyncLimits`, if exact catch-up fails (blocked-duration style), the sync
horizon is expanded until every axis succeeds.
"""
function synchronize_axes(starts::Vector{<:PVA}, goals::Vector{<:PVA},
                          limits::Vector{<:Limits}; sync::Bool = true,
                          sync_mode::SyncMode = SyncLimits,
                          sync_v::Bool = true, sync_a::Bool = true,
                          sync_j::Bool = true)
    n = length(starts)
    length(goals) == length(limits) == n || throw(ArgumentError("axis count mismatch"))
    n == 0 && throw(ArgumentError("need at least one axis"))

    if sync && sync_mode == SyncPhase
        return synchronize_phase(starts, goals, limits)
    end

    opts = [solve_totg(starts[i], goals[i], limits[i]) for i in 1:n]
    any(tr -> !tr.feasible, opts) && return SyncResult(opts, oftype(opts[1].profile.times[1], NaN))

    T_sync = maximum(profile_duration(tr.profile) for tr in opts)
    !sync && return SyncResult(opts, T_sync)

    TT = typeof(T_sync)
    function try_at(T★)
        out = Vector{TrajectoryResult{TT}}(undef, n)
        for i in 1:n
            out[i] = solve_totg_timed(
                starts[i], goals[i], limits[i], T★;
                base = opts[i], sync_mode = sync_mode, sync_v = sync_v,
                sync_a = sync_a, sync_j = sync_j,
            )
            out[i].feasible || return nothing
        end
        return out
    end

    trajs = try_at(T_sync)
    # Blocked-interval style: grow horizon until all axes can meet it.
    if trajs === nothing && sync_mode == SyncLimits
        T_try = T_sync
        for _ in 1:16
            T_try *= TT(1.15)
            trajs = try_at(T_try)
            if trajs !== nothing
                T_sync = T_try
                break
            end
        end
    end
    if trajs === nothing
        trajs = Vector{TrajectoryResult{TT}}(undef, n)
        for i in 1:n
            trajs[i] = solve_totg_timed(
                starts[i], goals[i], limits[i], T_sync;
                base = opts[i], sync_mode = SyncWait,
            )
        end
    end
    duration = all(tr -> tr.feasible, trajs) ? T_sync : oftype(T_sync, NaN)
    return SyncResult(trajs, duration)
end

"""
    topico(state_start, waypoints, V_max, V_min, A_max, A_min, J_max, J_min;
           a_global=zeros, sync=true, sync_mode=SyncLimits, ts_rollout=0.01)

Multi-waypoint, multi-axis driver. `state_start` is `(n × 3)` `[P V A]`.
`waypoints` is `(n × 5 × W)` with columns `[P V A VP AP]`.
Returns a vector of [`SyncResult`](@ref) (one per waypoint segment) and the
concatenated sampled trajectories when `ts_rollout > 0`.

Optional `b_sync_V/A/J/W` matrices mirror TopiCo flags (per axis × waypoint).
`b_sync_W=true` forces [`SyncWait`](@ref) for that cell.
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
    b_catch_up::Union{Nothing,AbstractMatrix} = nothing,
    b_sync_V::Union{Nothing,AbstractMatrix} = nothing,
    b_sync_A::Union{Nothing,AbstractMatrix} = nothing,
    b_sync_J::Union{Nothing,AbstractMatrix} = nothing,
    b_sync_W::Union{Nothing,AbstractMatrix} = nothing,
)
    n_axes = size(waypoints, 1)
    n_wp = size(waypoints, 3)
    size(state_start) == (n_axes, 3) || throw(ArgumentError("state_start shape"))
    for M in (V_max, V_min, A_max, A_min, J_max, J_min)
        size(M) == (n_axes, n_wp) || throw(ArgumentError("limit matrix shape"))
    end

    state, A_max_c, A_min_c = compensate_global(state_start, a_global, A_max, A_min)
    P = state[:, 1]
    V = state[:, 2]
    A = state[:, 3]
    T_wp = zeros(eltype(state), n_axes, n_wp)
    results = SyncResult[]

    for w in 1:n_wp
        T_prev = w == 1 ? zeros(eltype(state), n_axes) : vec(sum(T_wp[:, 1:(w - 1)]; dims = 2))
        wp = evolve_waypoints(waypoints[:, :, w], T_prev)
        Pw, Vw, Aw = wp[:, 1], wp[:, 2], wp[:, 3]
        VPw, APw = wp[:, 4], wp[:, 5]

        Pp, Vp, Ap, Pwp, Vwp, Awp, vmax, vmin, amax, amin = predict_state(
            P, V, A, Pw, Vw, Aw, VPw, APw,
            V_max[:, w], V_min[:, w], A_max_c[:, w], A_min_c[:, w],
        )

        starts = [PVA(Pp[i], Vp[i], Ap[i]) for i in 1:n_axes]
        goals = [PVA(Pwp[i], Vwp[i], Awp[i]) for i in 1:n_axes]
        lims = [
            Limits(vmax[i], vmin[i], amax[i], amin[i], J_max[i, w], J_min[i, w]) for
            i in 1:n_axes
        ]

        do_sync = sync
        if b_catch_up !== nothing
            do_sync = do_sync && any(b_catch_up[:, w])
        end
        mode = sync_mode
        sv, sa, sj = true, true, true
        if b_sync_W !== nothing && any(b_sync_W[:, w])
            mode = SyncWait
        else
            sv = b_sync_V === nothing ? true : any(b_sync_V[:, w])
            sa = b_sync_A === nothing ? true : any(b_sync_A[:, w])
            sj = b_sync_J === nothing ? true : any(b_sync_J[:, w])
            if !sv && !sa && !sj && mode == SyncLimits
                mode = SyncWait
            end
        end
        sr = synchronize_axes(
            starts, goals, lims;
            sync = do_sync, sync_mode = mode, sync_v = sv, sync_a = sa, sync_j = sj,
        )
        push!(results, sr)
        for i in 1:n_axes
            T_wp[i, w] = profile_duration(sr.trajectories[i].profile)
        end

        if isfinite(sr.duration)
            times = [sr.trajectories[i].profile.times for i in 1:n_axes]
            jerks = [sr.trajectories[i].profile.jerks for i in 1:n_axes]
            P, V, A, _ = evaluate_at_time(Pp, Vp, Ap, times, jerks, fill(sr.duration, n_axes))
            V = V .+ VPw
            A = A .+ APw
        end
    end

    samples = nothing
    if ts_rollout > 0 && !isempty(results) && all(r -> isfinite(r.duration), results)
        samples = _rollout_samples(state_start, results, ts_rollout)
    end
    return results, T_wp, samples
end

function _rollout_samples(state_start, results::Vector{<:SyncResult}, dt)
    n_axes = size(state_start, 1)
    T = float(eltype(state_start))
    ts = T[]
    Ps = [T[] for _ in 1:n_axes]
    Vs = [T[] for _ in 1:n_axes]
    As = [T[] for _ in 1:n_axes]
    t_cursor = zero(T)
    for sr in results
        for i in 1:n_axes
            tr = sr.trajectories[i]
            s0 = tr.knots[1]
            ti, pi, vi, ai, _ = sample_profile(s0, tr.profile; dt = dt)
            if i == 1
                append!(ts, t_cursor .+ ti)
            end
            append!(Ps[i], pi)
            append!(Vs[i], vi)
            append!(As[i], ai)
        end
        t_cursor += sr.duration
    end
    return (t = ts, P = Ps, V = Vs, A = As)
end

end # module
