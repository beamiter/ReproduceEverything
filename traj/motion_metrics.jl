# Integrate each axis separately. The squared Euclidean norm is additive
# across axes, so their jerk switches need no common refinement.
function _axis_integrals(s, times, jerks, lo, hi)
    Q = Rational{BigInt}
    v, a = Q(s.v), Q(s.a)
    t = v2 = a2 = j2 = zero(Q)
    for k in 1:(length(times)+1)
        t >= hi && break
        # The last interval continues the terminal acceleration if needed.
        dt = k <= length(times) ? times[k] : hi - t
        j = k <= length(times) ? Q(jerks[k]) : zero(Q)
        left, right = max(lo,t), min(hi,t+dt)
        if left < right
            h = right - left
            c = left - t + h/2
            vm = v + c*(a + j*c/2)
            am = a + j*c
            # Over x in [-1/2,1/2], the orthogonal polynomials
            # 1, x, x²-1/12 have squared norms 1, 1/12 and 1/180.
            # v(c+hx) = vm + am*h*x + j*h²*x²/2.
            curvature = j*h^2/2
            v2 += h*((vm+curvature/12)^2 + (am*h)^2/12 + curvature^2/180)
            a2 += h*(am^2 + (j*h)^2/12)
            j2 += h*j^2
        end
        v += dt*(a + j*dt/2)
        a += j*dt
        t += dt
    end
    return v2, a2, j2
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
    return Rational{BigInt}(t isa Irrational ? Float64(t) : t)
end

"""
    motion_metrics(plan; t_start=0, t_stop=nothing)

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
when individual squared integrals round to zero or infinity.
"""
function motion_metrics(plan::AbstractVector{<:SyncResult}; t_start=0, t_stop=nothing)
    n, S = _plan_dimensions(plan)
    T = promote_type(Float64, S)
    start = _window_time(t_start)
    stop = isnothing(t_stop) ? nothing : _window_time(t_stop)
    isnothing(stop) || start <= stop || throw(ArgumentError("reversed time window"))

    Q = Rational{BigInt}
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
                totals[:,i] .+= _axis_integrals(first(tr.knots), times[i], jerks[i], lo, hi)
            end
        end
        origin += finish
    end
    per_axis = [_motion_summary(column, duration, T) for column in eachcol(totals)]
    combined = _motion_summary(sum(totals; dims=2), duration, T)
    return (; duration=T(duration), combined..., per_axis)
end

motion_metrics(sr::SyncResult; kwargs...) = motion_metrics([sr]; kwargs...)
motion_metrics(tr::TrajectoryResult; kwargs...) =
    motion_metrics(SyncResult([tr], profile_duration(tr.profile)); kwargs...)
