"""
    JuliaFunTraj

Time-optimal jerk-limited trajectory generation (TOTG) and multi-axis
synchronization (TOPICO), evolved toward recent OTG practice:

* **Ruckig** (Berscheid & Kröger, RSS 2021) — arbitrary target states, timed
  sync by reducing V/A/J resources, brake pre-phase for out-of-limit starts.
* **TopiCo** (AIS-Bonn) — `b_sync_V/A/J` vs `b_sync_W` (wait), partial targets,
  global accel bias compensation.
* Classical 7-phase bang-coast-bang S-curves (TOTG case enumeration).

## Profile

Phases use piecewise-constant jerk
`[j₁, 0, j₃, 0, j₅, 0, j₇]` with `(j₁,j₃,j₅,j₇) = ±(j_max, j_min, j_min, j_max)`
depending on polarity. Intermediate acceleration at the cruise knot satisfies
`a₃ ≈ 0`. Cases pin peak accel / cruise velocity / zero-duration coasts.
"""
module JuliaFunTraj

using LinearAlgebra: norm, I, lu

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
    synchronize_axes,
    topico

const N_PHASES = 7
const T_TOL = 1e-9
const RES_TOL = 1e-9
const TIME_EPS = 1e-12

"""
Multi-axis / timed synchronization strategy (TopiCo + Ruckig).

| mode | meaning |
| --- | --- |
| `SyncWait` | Append zero-jerk dwell (`b_sync_W`); exact endpoint; rest endpoints only. |
| `SyncLimits` | Binary-search scaled V/A/J limits so duration hits `T_target` (Ruckig / `b_sync_V/A/J`). |
| `SyncPhase` | Uniform phase-time scale (cheap heuristic; endpoint drifts for non-rest goals). |
"""
@enum SyncMode begin
    SyncWait
    SyncLimits
    SyncPhase
end

"""Velocity / acceleration / jerk box limits for one axis."""
struct Limits{T<:AbstractFloat}
    v_max::T
    v_min::T
    a_max::T
    a_min::T
    j_max::T
    j_min::T
end

function Limits(v_max, v_min, a_max, a_min, j_max, j_min)
    T = promote_type(typeof.((v_max, v_min, a_max, a_min, j_max, j_min))...)
    T <: AbstractFloat || throw(ArgumentError("limits must be floating-point"))
    vals = T.((v_max, v_min, a_max, a_min, j_max, j_min))
    all(isfinite, vals) || throw(ArgumentError("limits must be finite"))
    v_max < v_min && throw(ArgumentError("v_max < v_min"))
    a_max < a_min && throw(ArgumentError("a_max < a_min"))
    j_max <= 0 && throw(ArgumentError("j_max must be positive"))
    j_min >= 0 && throw(ArgumentError("j_min must be negative"))
    return Limits{T}(vals...)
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

"""Single-axis solve result."""
struct TrajectoryResult{T<:AbstractFloat}
    profile::Profile{T}
    knots::Vector{PVA{T}}   # length = n_phases + 1
    case::Int
    polarity::Int           # +1 or -1
    feasible::Bool
end

"""Multi-axis synchronized result."""
struct SyncResult{T<:AbstractFloat}
    trajectories::Vector{TrajectoryResult{T}}
    duration::T
end

# --------------------------- kinematics ---------------------------------

@inline function step_pva(p, v, a, j, t)
    p2 = p + t * v + (t * t) * a / 2 + (t * t * t) * j / 6
    v2 = v + t * a + (t * t) * j / 2
    a2 = a + t * j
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
    dtT > 0 || throw(ArgumentError("dt must be positive"))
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
    tt < 0 && (tt = zero(T))
    dur = profile_duration(pr)
    tt > dur && (tt = dur)
    p, v, a = s0.p, s0.v, s0.a
    j_last = isempty(pr.jerks) ? zero(T) : pr.jerks[1]
    remain = tt
    @inbounds for i in eachindex(pr.times)
        ti = pr.times[i]
        ji = pr.jerks[i]
        j_last = ji
        if remain <= ti + TIME_EPS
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

"""Case id 1..8 — same saturation pattern as `totg_test.jl`."""
function case_residuals(case::Int, knots::Vector{PVA{T}}, times::AbstractVector{T},
                        lim::Limits{T}) where {T}
    case in 1:8 || throw(ArgumentError("case must be 1..8"))
    a1 = knots[2].a
    a5 = knots[6].a
    v3 = knots[4].v
    t2, t4, t6 = times[2], times[4], times[6]
    if case == 1
        return (a1 - lim.a_max, a5 - lim.a_min, v3 - lim.v_max)
    elseif case == 2
        return (a1 - lim.a_max, a5 - lim.a_min, t4)
    elseif case == 3
        return (t2, a5 - lim.a_min, v3 - lim.v_max)
    elseif case == 4
        return (a1 - lim.a_max, t6, v3 - lim.v_max)
    elseif case == 5
        return (t2, t6, v3 - lim.v_max)
    elseif case == 6
        return (t2, a5 - lim.a_min, t4)
    elseif case == 7
        return (a1 - lim.a_max, t6, t4)
    else
        return (t2, t6, t4)
    end
end

function profile_residuals(times::AbstractVector{T}, s0::PVA{T}, sf::PVA{T},
                           lim::Limits{T}, case::Int, jerks::AbstractVector{T}) where {T}
    pr = Profile(times, jerks)
    knots = integrate_profile(s0, pr)
    sN = knots[end]
    c1, c2, c3 = case_residuals(case, knots, times, lim)
    return (
        sN.p - sf.p,
        sN.v - sf.v,
        sN.a - sf.a,
        knots[4].a,          # a3 ≈ 0
        c1, c2, c3,
    )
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
    # Forward pass storing knots
    knots = Vector{PVA{T}}(undef, N_PHASES + 1)
    knots[1] = s0
    p, v, a = s0.p, s0.v, s0.a
    @inbounds for i in 1:N_PHASES
        p, v, a = step_pva(p, v, a, jerks[i], times[i])
        knots[i + 1] = PVA{T}(p, v, a)
    end
    r0 = profile_residuals(times, s0, sf, lim, case, jerks)

    # Sensitivity of final (p,v,a) and of intermediate knots to each t_k:
    # For phase k, ∂(p,v,a)_after_k / ∂t_k = (v_after_local, a_after_local, j_k)
    # then propagate through subsequent phases with the state-transition Jacobian.
    @inbounds for k in 1:N_PHASES
        # Local end-of-phase derivatives just after integrating phase k
        tk = times[k]
        jk = jerks[k]
        pk = knots[k]  # start of phase k
        # state at end of phase k as function of tk
        # dp/dtk = v_k + tk*a_k + tk^2*jk/2
        # dv/dtk = a_k + tk*jk
        # da/dtk = jk
        dp = pk.v + tk * pk.a + (tk * tk) * jk / 2
        dv = pk.a + tk * jk
        da = jk

        # Propagate (dp,dv,da) through phases k+1..N (linearised map for fixed later times)
        for i in (k + 1):N_PHASES
            ti = times[i]
            ji = jerks[i]
            # p' = p + t v + t²/2 a + t³/6 j  →  dp' = dp + t dv + t²/2 da
            # v' = v + t a + t²/2 j            →  dv' = dv + t da
            # a' = a + t j                     →  da' = da
            dp, dv, da = (dp + ti * dv + (ti * ti) / 2 * da, dv + ti * da, da)
        end
        # Residual derivatives: r = (pN-pf, vN-vf, aN-af, a3, c1, c2, c3)
        J[1, k] = dp
        J[2, k] = dv
        J[3, k] = da

        # a3 = knots[4].a (after phases 1..3)
        _, _, da3 = _sens_after_phase(3, k, times, knots, jerks)
        J[4, k] = da3

        # Case residuals involving a1, a5, v3, t2, t4, t6
        c1, c2, c3 = _case_residual_derivs(case, k, times, knots, jerks)
        J[5, k] = c1
        J[6, k] = c2
        J[7, k] = c3
    end
    return r0
end

function _sens_after_phase(k_end::Int, k_var::Int, times, knots, jerks)
    # Sensitivity of state at end of phase k_end w.r.t. times[k_var]
    T = eltype(times)
    k_var > k_end && return zero(T), zero(T), zero(T)
    pk = knots[k_var]
    tk = times[k_var]
    jk = jerks[k_var]
    dp = pk.v + tk * pk.a + (tk * tk) * jk / 2
    dv = pk.a + tk * jk
    da = jk
    for i in (k_var + 1):k_end
        ti = times[i]
        dp, dv, da = (dp + ti * dv + (ti * ti) / 2 * da, dv + ti * da, da)
    end
    return dp, dv, da
end

function _case_residual_derivs(case::Int, k::Int, times, knots, jerks)
    T = eltype(times)
    _, _, da1 = _sens_after_phase(1, k, times, knots, jerks)
    _, dv3, _ = _sens_after_phase(3, k, times, knots, jerks)
    _, _, da5 = _sens_after_phase(5, k, times, knots, jerks)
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

function project_nonnegative!(t::Vector{T}) where {T}
    @inbounds for i in eachindex(t)
        t[i] < 0 && (t[i] = zero(T))
    end
    return t
end

function knots_respect_limits(knots::Vector{PVA{T}}, lim::Limits{T};
                              tol::Real = 1e-6) where {T}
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
                           analytic::Bool = true) where {T}
    jerks = jerk_program(polarity, lim)
    t = initial_guess(s0, sf, lim, case, polarity)
    J = Matrix{T}(undef, N_PHASES, N_PHASES)
    best_t = copy(t)
    best_res = typemax(T)
    for _ in 1:max_iter
        r_nt = if analytic
            try
                analytic_jacobian!(J, t, s0, sf, lim, case, jerks)
            catch
                fd_jacobian!(J, t, s0, sf, lim, case, jerks)
            end
        else
            fd_jacobian!(J, t, s0, sf, lim, case, jerks)
        end
        r = collect(r_nt)
        res = norm(r)
        if res < best_res
            best_res = res
            best_t .= t
        end
        res < RES_TOL && break
        # Damped least-squares step (handles near-singular case manifolds).
        δ = try
            (J + T(1e-8) * I) \ r
        catch
            break
        end
        α = one(T)
        accepted = false
        for _ in 1:8
            trial = project_nonnegative!(t .- α .* δ)
            r_trial = norm(collect(profile_residuals(trial, s0, sf, lim, case, jerks)))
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
    r = collect(profile_residuals(t, s0, sf, lim, case, jerks))
    ok = norm(r) < 1e-6 && all(≥(-TIME_EPS), t) && knots_respect_limits(knots, lim)
    return TrajectoryResult(pr, knots, case, polarity, ok), norm(r)
end

"""
    solve_totg(s0, sf, lim; cases=1:8, polarities=(+1,-1), brake=true)

Time-optimal (shortest feasible among enumerated cases) single-axis solve.

* `NaN` in `sf.v` / `sf.a` marks a free DoF (TopiCo partial target): free accel
  defaults to `0`; free velocity is scanned over a bound grid for min duration.
* `brake=true` prepends a Ruckig-style brake if `(s0.v, s0.a)` is infeasible.
"""
function solve_totg(s0::PVA, sf::PVA, lim::Limits;
                    cases = 1:8, polarities = (1, -1), brake::Bool = true)
    T = promote_type(typeof(s0.p), typeof(sf.p), typeof(lim.v_max))
    s0T = PVA{T}(T(s0.p), T(s0.v), T(s0.a))
    limT = Limits(T(lim.v_max), T(lim.v_min), T(lim.a_max), T(lim.a_min),
                  T(lim.j_max), T(lim.j_min))

    brake_pr = nothing
    if brake && feasibility_code(s0T.v, s0T.a, limT) != 0x00
        brake_pr, s0T = brake_to_feasible(s0T, limT)
    end

    free_v = isnan(sf.v)
    free_a = isnan(sf.a)
    a_target = free_a ? zero(T) : T(sf.a)

    function solve_fixed(vf)
        sfT = PVA{T}(T(sf.p), T(vf), a_target)
        best = nothing
        best_T = typemax(T)
        for case in cases
            for pol in polarities
                tr, _ = newton_solve_case(s0T, sfT, limT, Int(case), Int(pol))
                if tr.feasible
                    dur = profile_duration(tr.profile)
                    if dur < best_T
                        best_T = dur
                        best = tr
                    end
                end
            end
        end
        return best
    end

    best = if free_v
        # Scan candidate terminal velocities (TopiCo free-DoF speed-up).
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
            if tr !== nothing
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

    if best === nothing
        fallback, _ = newton_solve_case(s0T, PVA{T}(T(sf.p), free_v ? zero(T) : T(sf.v), a_target),
                                        limT, 8, 1)
        best = fallback
    end

    if brake_pr !== nothing && profile_duration(brake_pr) > TIME_EPS
        # Prepend brake phases and shift knots.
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

"""Duration obtained by re-solving with scaled V/A/J limits."""
function _duration_at_scale(s0::PVA{T}, sf::PVA{T}, lim::Limits{T},
                            σv::T, σa::T, σj::T) where {T}
    lim_s = scale_limits(lim, σv, σa, σj)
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
* `SyncPhase` — uniform phase-time scale (heuristic; may drift non-rest endpoints).
"""
function solve_totg_timed(s0::PVA, sf::PVA, lim::Limits, T_target::Real;
                          base::Union{Nothing,TrajectoryResult} = nothing,
                          sync_mode::SyncMode = SyncLimits,
                          sync_v::Bool = true, sync_a::Bool = true,
                          sync_j::Bool = true)
    T_target >= 0 || throw(ArgumentError("T_target must be ≥ 0"))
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

    if sync_mode == SyncWait || (sync_mode == SyncLimits && rest_end)
        # Cheap exact catch-up when terminal state is at rest.
        times = copy(tr.profile.times)
        jerks = copy(tr.profile.jerks)
        push!(times, slack)
        push!(jerks, zero(eltype(jerks)))
        tt, jj = simplify_segments(times, jerks)
        pr = Profile(tt, jj)
        knots = integrate_profile(s0T, pr)
        return TrajectoryResult(pr, knots, tr.case, tr.polarity, true)
    end

    if sync_mode == SyncLimits
        timed = _timed_via_limits(s0T, sfT, limT, Tt, tr; sync_v, sync_a, sync_j)
        timed !== nothing && return timed
        # Fall through to phase scale if limit sync fails
    end

    # SyncPhase (or fallback): uniform time scale
    scale = Tt / T0
    times = tr.profile.times .* scale
    jerks = copy(tr.profile.jerks)
    tt, jj = simplify_segments(times, jerks)
    pr = Profile(tt, jj)
    knots = integrate_profile(s0T, pr)
    return TrajectoryResult(pr, knots, tr.case, tr.polarity, true)
end

# --------------------------- multi-axis TOPICO --------------------------

"""
    synchronize_axes(starts, goals, limits; sync=true, sync_mode=SyncLimits, ...)

Solve each axis with [`solve_totg`](@ref), then stretch faster axes to the
slowest duration when `sync` is true.
"""
function synchronize_axes(starts::Vector{<:PVA}, goals::Vector{<:PVA},
                          limits::Vector{<:Limits}; sync::Bool = true,
                          sync_mode::SyncMode = SyncLimits,
                          sync_v::Bool = true, sync_a::Bool = true,
                          sync_j::Bool = true)
    n = length(starts)
    length(goals) == length(limits) == n || throw(ArgumentError("axis count mismatch"))
    n == 0 && throw(ArgumentError("need at least one axis"))

    opts = [solve_totg(starts[i], goals[i], limits[i]) for i in 1:n]
    any(tr -> !tr.feasible, opts) && return SyncResult(opts, oftype(opts[1].profile.times[1], NaN))

    T_sync = maximum(profile_duration(tr.profile) for tr in opts)
    trajs = if sync
        [
            solve_totg_timed(
                starts[i],
                goals[i],
                limits[i],
                T_sync;
                base = opts[i],
                sync_mode = sync_mode,
                sync_v = sync_v,
                sync_a = sync_a,
                sync_j = sync_j,
            ) for i in 1:n
        ]
    else
        opts
    end
    return SyncResult(trajs, T_sync)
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

        # Advance current state to the end of this segment (synced duration).
        if isfinite(sr.duration)
            times = [sr.trajectories[i].profile.times for i in 1:n_axes]
            jerks = [sr.trajectories[i].profile.jerks for i in 1:n_axes]
            P, V, A, _ = evaluate_at_time(Pp, Vp, Ap, times, jerks, fill(sr.duration, n_axes))
            # undo predict_state bias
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
