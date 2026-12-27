# Dormand–Prince 5(4) coefficients and the quartic continuous extension.
# Keep the fractions until conversion to the working precision. Order
# conditions and both dense-output endpoints are checked in test_adaptive.jl.
const _DP_C = [0//1, 1//5, 3//10, 4//5, 8//9, 1//1, 1//1]
const _DP_A = Rational{Int64}[
    0          0            0           0        0           0       0
    1//5       0            0           0        0           0       0
    3//40      9//40        0           0        0           0       0
    44//45     -56//15      32//9       0        0           0       0
    19372//6561 -25360//2187 64448//6561 -212//729 0          0       0
    9017//3168 -355//33     46732//5247 49//176  -5103//18656 0      0
    35//384    0            500//1113   125//192 -2187//6784 11//84 0
]
const _DP_E = [71//57600, 0//1, -71//16695, 71//1920, -17253//339200, 22//525, -1//40]
const _DP_P = Rational{Int64}[
    1 -8048581381//2820520608     8663915743//2820520608      -12715105075//11282082432
    0 0                           0                            0
    0 131558114200//32700410799  -68118460800//10900136933    87487479700//32700410799
    0 -1754552775//470086768      14199869525//1410260304      -10690763975//1880347072
    0 127303824393//49829197408  -318862633887//49829197408   701980252875//199316789632
    0 -282668133//205662961       2019193451//616988883        -1453857185//822651844
    0 40617522//29380423         -110615467//29380423         69997945//29380423
]

"""An adaptive solve could not reach its endpoint. Counts exclude unstarted trials."""
struct FlowIntegrationError{T} <: Exception
    reason::Symbol
    time::T
    accepted::Int
    rejected::Int
    evaluations::Int
end

function Base.showerror(io::IO, e::FlowIntegrationError)
    print(io, "Flow integration stopped at t=", e.time, " (", e.reason,
          ", accepted=", e.accepted, ", rejected=", e.rejected,
          ", evaluations=", e.evaluations, ")")
end

# Segment zero is the original, continuous field interface.
function _flow_slope!(out, field, x, times, t, inplace, segment)
    fill!(times, t)
    if inplace
        fill!(out, oftype(t, NaN))
        iszero(segment) ? field(out, x, times) : field(out, x, times, segment)
    else
        y = iszero(segment) ? field(x, times) : field(x, times, segment)
        y isa AbstractMatrix && size(y) == size(x) ||
            throw(DimensionMismatch("field output must match state shape"))
        copyto!(out, y)
    end
    return all(isfinite, out)
end

function _flow_first_step(t::T, target, initial, piecewise) where T
    initial === nothing || return T(initial)
    # A short segment can start just one representable time from its end.
    # Only the automatic initial guess may be raised to this spacing.
    smallest = piecewise && t != target ?
        abs((target > t ? nextfloat(t) : prevfloat(t)) - t) : nextfloat(zero(T))
    return max(abs(target-t)/T(10), smallest)
end

# Coefficients in each row sum to c. Writing the stage around the first
# slope avoids subtracting several large multiples of a constant velocity.
function _dp_stage!(trial, x, k, step, row, a, c)
    @inbounds for i in eachindex(x)
        first = k[1][i]
        slope = c[row] * first
        for j in 2:row-1
            slope = muladd(a[row,j], k[j][i]-first, slope)
        end
        trial[i] = muladd(step, slope, x[i])
    end
end

# Tolerances broadcast over features × batch. Snapshot compact rows and
# columns once, without expanding each to the size of the solver state.
const _FlowTolerance = Union{Real,AbstractVecOrMat{<:Real}}

function _flow_tolerance(::Type{T}, value::Real, dims) where T
    converted = T(value)
    isfinite(value) && value >= 0 && isfinite(converted) && converted >= 0 ||
        throw(ArgumentError("tolerances must be finite and nonnegative in the working type"))
    return converted
end

function _flow_tolerance(::Type{T}, values::AbstractVecOrMat, dims) where T
    rows, cols = size(values, 1), size(values, 2)
    rows in (1, dims[1]) && cols in (1, dims[2]) ||
        throw(DimensionMismatch("tolerance must broadcast to the feature × batch state"))
    out = Matrix{T}(undef, rows, cols)
    for (i, value) in enumerate(values)
        out[i] = _flow_tolerance(T, value, dims)
    end
    return out
end

@inline _tol_at(value::Real, i, j) = value
@inline _tol_at(values::Matrix, i, j) =
    @inbounds values[size(values,1) == 1 ? 1 : i, size(values,2) == 1 ? 1 : j]

function _dp_error(x, trial, k, step, e, atol, rtol)
    worst = zero(step)
    @inbounds for col in axes(x,2), row in axes(x,1)
        # The embedded difference coefficients sum to zero.
        # Round each multiply-add once. With muladd, LLVM can choose
        # different contractions for scalar and array tolerances.
        delta = zero(step)
        for j in 3:7
            delta = fma(e[j], k[j][row,col]-k[1][row,col], delta)
        end
        err = abs(step * delta)
        isfinite(err) || return oftype(step, Inf)
        if !iszero(err)
            magnitude = max(abs(x[row,col]), abs(trial[row,col]))
            scale = _tol_at(atol,row,col) + _tol_at(rtol,row,col) * magnitude
            worst = max(worst, err/scale)
        end
    end
    return worst
end

function _dp_sample!(out, x, trial, k, t, stop, sample, p)
    sample == t && return copyto!(out, x)
    sample == stop && return copyto!(out, trial)
    step = stop - t
    u = (sample - t) / step
    weight(j) = u^2 * (p[j,2] + u * (p[j,3] + u * p[j,4]))
    weights = ntuple(weight, 7)
    @inbounds for i in eachindex(x)
        first = k[1][i]
        v = u * first
        for j in 3:7
            v = muladd(weights[j], k[j][i]-first, v)
        end
        out[i] = muladd(step, v, x[i])
    end
    return out
end

function _flow_sampling(::Type{T}, tspan, saveat) where T
    length(tspan) == 2 && all(t -> t isa Real && isfinite(t), tspan) ||
        throw(ArgumentError("tspan must have two finite endpoints"))
    t0, t1 = T.(tspan)
    isfinite(t1 - t0) || throw(ArgumentError("time span must be finite in the working type"))
    t0 == t1 && first(tspan) != last(tspan) &&
        throw(ArgumentError("time span collapses in the working type"))
    times = T[]
    previous = t0
    for t in saveat
        t isa Real && isfinite(t) || throw(ArgumentError("save times must be finite"))
        s = T(t)
        (t1 >= t0 ? previous <= s <= t1 : t1 <= s <= previous) ||
            throw(ArgumentError("save times must follow the integration interval in order"))
        push!(times, s)
        previous = s
    end
    return t0, t1, times
end

# A save time can be interpolated. A requested step boundary must remain
# distinct from its neighbours after conversion to the solver precision.
function _flow_stops(::Type{T}, tspan, tstops) where T
    start, finish = tspan
    previous = start
    stops = T[]
    for t in tstops
        t isa Real && !(t isa Bool) && isfinite(t) ||
            throw(ArgumentError("step boundaries must be finite real times"))
        t == previous && continue
        (start <= finish ? previous < t <= finish : finish <= t < previous) ||
            throw(ArgumentError("step boundaries must follow the integration interval in order"))
        at = T(t)
        (at == T(previous) || (t != finish && at == T(finish))) &&
            throw(ArgumentError("step boundaries collapse in the working type"))
        t == finish || push!(stops, at)
        previous = t
    end
    return stops
end

"""
    adaptive_integrate_field(field, x0; tspan=(0,1), rtol=1e-5, atol=1e-7,
        initial_step=nothing, max_step=nothing, max_steps=10_000,
        saveat=(), tstops=(), piecewise=false, inplace=false, on_sample=nothing)

Integrate a CPU batch with the embedded Dormand–Prince 5(4) pair. Each
column follows the same time grid. Accept a step only if every component
has estimated local error at most `atol + rtol*max(abs(old),abs(new))`.
The estimate is local and does not bound the final global error.

For an `F × B` state, either tolerance may be a scalar, length-`F` feature
vector, `F × 1` column, `1 × B` batch row, or `F × B` matrix. Tolerances
broadcast as in Julia. Use a row matrix to distinguish samples even when
`F == B`. Each component needs finite, nonnegative tolerances with at least
one positive in the working precision.

Use `field(x,times)` or, with `inplace=true`, `field(out,x,times)`.
Only `out` may be modified. The field must be deterministic and defined
at both endpoints. The output may reuse a scratch array. Computation uses
a dense matrix with at least Float32 precision, selected from `x0`.

The returned named tuple contains the final `state`, `time`, ordered
`times` requested via `saveat`, a `saved[feature,batch,index]` array,
`accepted`, `rejected`, `evaluations`, and `max_error_ratio` over accepted
steps. Sampling uses a fourth-order continuous extension without additional
field calls. Reverse intervals require descending save times. Step sizes
are positive magnitudes in either direction. Both accepted and rejected
trials count towards `max_steps`. Failure raises a `FlowIntegrationError`.

Use `tstops` to force accepted step boundaries at known times, e.g. the
edges of a narrow pulse. List them in integration order. Repeated times
and endpoints are allowed. Distinct times must remain distinct in the
working precision. Only `saveat` controls the returned sample grid. The
step budget spans all intervals. By default, the field must be continuous
at each boundary because the solver reuses the endpoint slope.

For a continuous state driven by a field with known jumps, set
`piecewise=true` and pass `field(x,times,segment)` or, in place,
`field(out,x,times,segment)`. The distinct interior `tstops` partition
the time span. Segment 1 is always the earliest interval in physical
time, including during reverse integration. At a switch both segments
evaluate at the exact same time, each using its own field. The solver
restarts the step size in each interval with `initial_step` (default:
one tenth of that interval, at least one time increment in the direction
of integration). Samples at a switch see the shared state.

Pass `on_sample(index, time, sample)` to consume samples as they become
available instead of storing the full history. The callback runs once per
`saveat` entry in order, including repeats, with a one-based index. The
matrix is separate from the solver state and reused. Copy it to retain a
sample. The returned `times` still contains the requested grid and `saved`
has shape `F × B × 0`. Callback errors propagate immediately. A failed
solve may have already emitted a prefix of the samples.
"""
function adaptive_integrate_field(field, x0::AbstractMatrix{<:Real};
        tspan=(0,1), rtol::_FlowTolerance=1e-5, atol::_FlowTolerance=1e-7,
        initial_step::Union{Nothing,Real}=nothing,
        max_step::Union{Nothing,Real}=nothing, max_steps::Integer=10_000,
        saveat=(), tstops=(), piecewise::Bool=false, inplace::Bool=false, on_sample=nothing)
    T = promote_type(Float32, float(eltype(x0)))
    t, goal, times = _flow_sampling(T, tspan, saveat)
    stops = _flow_stops(T, tspan, tstops)
    span = abs(goal-t)
    cap = max_step === nothing ? span : T(max_step)
    first_target = piecewise && !isempty(stops) ? first(stops) : goal
    step = _flow_first_step(t, first_target, initial_step, piecewise)
    (max_step === nothing || isfinite(cap) && cap > 0) &&
        isfinite(step) && step > 0 || throw(ArgumentError("step sizes must be positive and finite"))
    max_steps isa Bool && throw(ArgumentError("max_steps must be an integer count"))
    0 < max_steps <= typemax(Int) || throw(ArgumentError("invalid trial budget"))
    !isempty(x0) && all(isfinite,x0) || throw(ArgumentError("state must be nonempty and finite"))
    rel = _flow_tolerance(T, rtol, size(x0))
    abs_tol = _flow_tolerance(T, atol, size(x0))
    for col in 1:size(x0,2), row in 1:size(x0,1)
        _tol_at(rel,row,col) > 0 || _tol_at(abs_tol,row,col) > 0 ||
            throw(ArgumentError("need a positive tolerance at feature $row, sample $col"))
    end
    x = Matrix{T}(x0)
    all(isfinite,x) || throw(ArgumentError("initial state overflow"))
    tmat = Matrix{T}(undef, 1, size(x,2))
    if piecewise && t != goal
        valid = inplace ? applicable(field, x, x, tmat, 1) : applicable(field, x, tmat, 1)
        valid || throw(ArgumentError("piecewise field must accept a final segment index"))
    end
    stream = on_sample !== nothing
    stream && !applicable(on_sample, 1, t, x) &&
        throw(ArgumentError("on_sample must accept (index, time, sample)"))
    saved = Array{T}(undef, size(x)..., stream ? 0 : length(times))
    buffer = stream && !isempty(times) ? similar(x) : nothing
    idx = 1
    while idx <= length(times) && times[idx] == t
        out = stream ? buffer : view(saved,:,:,idx)
        copyto!(out, x)
        stream && on_sample(idx, times[idx], out)
        idx += 1
    end
    accepted = rejected = evaluations = 0
    max_error_ratio = zero(T)
    t == goal && return (; state=x, time=t, times, saved, accepted, rejected, evaluations, max_error_ratio)

    # Rejected trials retain k1 and leave x, t, saved and idx untouched.
    # The final derivative starts the next trial unless the field switches.
    a, c, e = T.(_DP_A), T.(_DP_C), T.(_DP_E)
    p = isempty(times) ? nothing : T.(_DP_P)
    direction = sign(goal-t)
    time_correction = zero(T)
    next_stop = 1
    target = isempty(stops) ? goal : first(stops)
    interval = abs(target-t)
    trial = similar(x)
    k = let state = x
        ntuple(_ -> similar(state), 7)
    end
    segment = piecewise ? (direction > 0 ? 1 : length(stops)+1) : 0
    need_slope = true
    while t != goal
        accepted + rejected < max_steps ||
            throw(FlowIntegrationError(:budget, t, accepted, rejected, evaluations))
        if need_slope
            evaluations += 1
            _flow_slope!(k[1], field, x, tmat, t, inplace, segment) ||
                throw(FlowIntegrationError(:nonfinite, t, accepted, rejected, evaluations))
            need_slope = false
        end
        step = min(step, cap)
        # Compensate repeated additions under a step cap. A trailing
        # rounding residue must not consume an extra entire trial.
        increment = direction * step - time_correction
        slack = min(4eps(T)*interval, sqrt(eps(T))*step)
        candidate = t + increment
        stop = abs(target-t) - step <= slack || direction*(candidate-target) >= 0 ? target : candidate
        h = stop - t
        direction*h > 0 ||
            throw(FlowIntegrationError(:stalled, t, accepted, rejected, evaluations))
        finite = true
        for row in 2:7
            _dp_stage!(trial, x, k, h, row, a, c)
            if !all(isfinite, trial)
                finite = false
                break
            end
            at = row >= 6 ? stop : muladd(c[row], h, t)
            evaluations += 1
            if !_flow_slope!(k[row], field, trial, tmat, at, inplace, segment)
                finite = false
                break
            end
        end
        ratio = finite ? _dp_error(x, trial, k, h, e, abs_tol, rel) : T(Inf)
        if ratio <= one(T)
            while idx <= length(times) && direction*(times[idx]-stop) <= 0
                out = stream ? buffer : view(saved,:,:,idx)
                _dp_sample!(out, x, trial, k, t, stop, times[idx], p)
                all(isfinite, out) ||
                    throw(FlowIntegrationError(:interpolation, t, accepted, rejected, evaluations))
                stream && on_sample(idx, times[idx], out)
                idx += 1
            end
            accepted += 1
            max_error_ratio = max(max_error_ratio, ratio)
            x, trial = trial, x
            k = (k[7], k[2], k[3], k[4], k[5], k[6], k[1])
            time_correction = h - increment
            t = stop
            if t == target && next_stop <= length(stops)
                # A clipped step ends this interval. Its unused increment
                # is not rounding error to carry into the next one.
                time_correction = zero(T)
                next_stop += 1
                target = next_stop <= length(stops) ? stops[next_stop] : goal
                interval = abs(target-t)
                if piecewise
                    # The previous endpoint derivative and error estimate
                    # belong to the other side of this exact boundary.
                    segment += direction > 0 ? 1 : -1
                    need_slope = true
                    step = _flow_first_step(t, target, initial_step, piecewise)
                    continue
                end
            end
        else
            rejected += 1
        end
        factor = iszero(ratio) ? T(5) : clamp(T(0.9)*ratio^(-one(T)/5), T(0.2), T(5))
        step = min(abs(h), step) * factor
        if ratio > one(T) && !(zero(T) < step < abs(h))
            throw(FlowIntegrationError(:stalled, t, accepted, rejected, evaluations))
        end
    end
    return (; state=x, time=t, times, saved, accepted, rejected, evaluations, max_error_ratio)
end
