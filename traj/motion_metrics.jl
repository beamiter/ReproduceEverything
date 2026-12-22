const _MotionQ = Rational{BigInt}

struct _MetricKnot
    time::_MotionQ
    velocity::_MotionQ
    acceleration::_MotionQ
    jerk::_MotionQ
    prefix::NTuple{3,_MotionQ}
end

# Over x in [-1/2,1/2], the orthogonal polynomials
# 1, x, x²-1/12 have squared norms 1, 1/12 and 1/180.
# v(c+hx) = vm + am*h*x + j*h²*x²/2.
function _phase_integrals(v, a, j, offset, h)
    c = offset + h/2
    vm = v + c*(a + j*c/2)
    am = a + j*c
    curvature = j*h^2/2
    v2 = h*((vm+curvature/12)^2 + (am*h)^2/12 + curvature^2/180)
    a2 = h*(am^2 + (j*h)^2/12)
    return v2, a2, h*j^2
end

# Integrate each axis separately. For a one-off window, retain no history.
# During indexing, scan the whole segment and record the prefix at each
# strictly positive phase, carrying totals across segment boundaries.
function _integrate_axis!(s, times, jerks, lo, hi; history=nothing,
                          origin=zero(lo), total=ntuple(_ -> zero(lo), 3))
    v, a = _MotionQ(s.v), _MotionQ(s.a)
    t = zero(lo)
    for k in 1:(length(times)+1)
        t >= hi && break
        # The last interval continues the terminal acceleration if needed.
        dt = k <= length(times) ? times[k] : hi - t
        j = k <= length(jerks) ? _MotionQ(jerks[k]) : zero(t)
        left, right = max(lo,t), min(hi,t+dt)
        if left < right
            if !isnothing(history)
                push!(history, _MetricKnot(origin+t, v, a, j, total))
            end
            total = total .+ _phase_integrals(v, a, j, left-t, right-left)
        end
        v += dt*(a + j*dt/2)
        a += j*dt
        t += dt
    end
    return total
end

function _motion_summary(integrals, duration, ::Type{T}) where {T}
    # Take the root before rounding to the output type. Even an integral
    # outside the Float64 range can yield a representable RMS.
    rms(x) = iszero(duration) ? zero(T) : T(sqrt(BigFloat(x/duration)))
    v2, a2, j2 = integrals
    return (integral_v2=T(v2), integral_a2=T(a2), integral_j2=T(j2),
            rms_velocity=rms(v2), rms_acceleration=rms(a2), rms_jerk=rms(j2))
end

function _window_time(t)
    t isa Real && !(t isa Bool) && isfinite(t) ||
        throw(ArgumentError("window bounds must be finite non-Boolean times"))
    return _MotionQ(t isa Irrational ? Float64(t) : t)
end

function _metric_window(t_start, t_stop)
    start = _window_time(t_start)
    stop = isnothing(t_stop) ? nothing : _window_time(t_stop)
    isnothing(stop) || start <= stop || throw(ArgumentError("reversed time window"))
    return start, stop
end

function _metric_result(totals, duration, T)
    per_axis = [_motion_summary(column, duration, T) for column in eachcol(totals)]
    combined = _motion_summary(sum(totals; dims=2), duration, T)
    return (; duration=T(duration), combined..., per_axis)
end

"""
    motion_metrics(plan; t_start=0, t_stop=nothing)
    motion_metrics(index::MotionMetricIndex; t_start=0, t_stop=nothing)

Analytically integrate squared velocity, acceleration and jerk over a time
window of a trajectory, synchronized segment or vector of segments. Clip
the window to the plan. Omit `t_stop` to retain every command, including
pulses shorter than the spacing of the rounded terminal time. Explicit
times use the exact elapsed clock of [`closest_approach`](@ref).

Returns `duration`, `integral_v2`, `integral_a2`, `integral_j2`,
`rms_velocity`, `rms_acceleration`, `rms_jerk` and `per_axis`. Each
integral sums all axes before division by duration and square root for
the RMS. The vector `per_axis` gives those six statistics for each axis.
Empty intersections return zero for every statistic. Reversed windows
are invalid. Each segment starts from its own initial states.

Uses exact rational integration offline. Results use Float64 or BigFloat
for BigFloat trajectories. RMS values are computed before conversion, even
when individual squared integrals round to zero or infinity. For repeated
queries over one plan, build a [`MotionMetricIndex`](@ref) once.
"""
function motion_metrics(plan::AbstractVector{<:SyncResult}; t_start=0, t_stop=nothing)
    n, S = _plan_dimensions(plan)
    T = promote_type(Float64, S)
    start, stop = _metric_window(t_start, t_stop)
    Q = _MotionQ
    origin = duration = zero(Q)
    totals = zeros(Q, 3, n)
    for sr in plan
        !isnothing(stop) && origin >= stop && break
        times, jerks, finish = _audit_schedule(sr)
        lo = max(zero(Q), start - origin)
        hi = isnothing(stop) ? finish : min(finish, stop - origin)
        if lo < hi
            duration += hi - lo
            for (i, tr) in enumerate(sr.trajectories)
                totals[:,i] .+= _integrate_axis!(first(tr.knots), times[i], jerks[i], lo, hi)
            end
        end
        origin += finish
    end
    return _metric_result(totals, duration, T)
end

motion_metrics(sr::SyncResult; kwargs...) = motion_metrics([sr]; kwargs...)
motion_metrics(tr::TrajectoryResult; kwargs...) =
    motion_metrics(SyncResult([tr], profile_duration(tr.profile)); kwargs...)

"""
    index = MotionMetricIndex(plan)

Snapshot a trajectory, synchronized segment or vector of segments for
repeated [`motion_metrics`](@ref) queries. Validation and exact integration
run once. Each axis stores its phase starts and cumulative integrals.
Each query searches two boundaries per axis and integrates at most two
partial phases. The storage cost is linear in the number of retained phases.

`index.duration` is the exact elapsed duration as a `Rational{BigInt}`.
Changes to the source plan do not affect the snapshot. Build a new index
to analyze an edited plan. Leave the internal arrays unchanged.
"""
struct MotionMetricIndex{T<:AbstractFloat}
    duration::_MotionQ
    _axes::Vector{Vector{_MetricKnot}}

    function MotionMetricIndex(plan::AbstractVector{<:SyncResult})
        n, S = _plan_dimensions(plan)
        histories = [_MetricKnot[] for _ in 1:n]
        z = zero(_MotionQ)
        prefixes = fill((z,z,z), n)
        origin = z
        for sr in plan
            times, jerks, finish = _audit_schedule(sr)
            for (i, tr) in enumerate(sr.trajectories)
                prefixes[i] = _integrate_axis!(first(tr.knots), times[i], jerks[i],
                    z, finish; history=histories[i], origin, total=prefixes[i])
            end
            origin += finish
        end
        for i in 1:n
            # A terminal prefix also represents an entirely empty axis.
            push!(histories[i], _MetricKnot(origin, z, z, z, prefixes[i]))
        end
        return new{promote_type(Float64,S)}(origin, histories)
    end
end

MotionMetricIndex(sr::SyncResult) = MotionMetricIndex([sr])
MotionMetricIndex(tr::TrajectoryResult) =
    MotionMetricIndex(SyncResult([tr], profile_duration(tr.profile)))

_metric_time(k::_MetricKnot) = k.time
_metric_time(t::_MotionQ) = t

function _metric_prefix(history, t)
    iszero(t) && return first(history).prefix
    t == last(history).time && return last(history).prefix
    k = history[searchsortedlast(history, t; by=_metric_time)]
    t == k.time && return k.prefix
    return k.prefix .+ _phase_integrals(k.velocity, k.acceleration, k.jerk, zero(t), t-k.time)
end

function motion_metrics(index::MotionMetricIndex{T}; t_start=0, t_stop=nothing) where {T}
    start, stop = _metric_window(t_start, t_stop)
    lo = clamp(start, zero(start), index.duration)
    hi = isnothing(stop) ? index.duration : clamp(stop, zero(stop), index.duration)
    totals = zeros(_MotionQ, 3, length(index._axes))
    if lo < hi
        for (i, history) in enumerate(index._axes)
            # Subtract exactly, even if a very large earlier prefix would
            # round both endpoint integrals to the same floating value.
            totals[:,i] .= _metric_prefix(history, hi) .- _metric_prefix(history, lo)
        end
    end
    return _metric_result(totals, hi-lo, T)
end

"""
    motion_metrics(index::MotionMetricIndex, edges::AbstractVector)

Return metrics for each adjacent pair of nondecreasing time edges. Edges
are clipped to the snapshot horizon using the same rules as a scalar query.
Repeated edges produce zero-duration windows. An empty vector or one edge
produces no windows. Every edge must be a finite non-Boolean real number.
Shared boundaries are evaluated once per axis, which is useful for dividing
an entire motion into reporting intervals.
"""
function motion_metrics(index::MotionMetricIndex{T}, edges::AbstractVector) where {T}
    times = [_window_time(t) for t in edges]
    issorted(times) || throw(ArgumentError("reversed time window edges"))
    times = clamp.(times, zero(index.duration), index.duration)
    n = length(index._axes)
    totals = zeros(_MotionQ, 3, n)
    result = typeof(_metric_result(totals, zero(index.duration), T))[]
    length(times) < 2 && return result
    previous = [_metric_prefix(history, first(times)) for history in index._axes]
    for k in 2:length(times)
        for (i, history) in enumerate(index._axes)
            current = _metric_prefix(history, times[k])
            totals[:,i] .= current .- previous[i]
            previous[i] = current
        end
        push!(result, _metric_result(totals, times[k]-times[k-1], T))
    end
    return result
end
