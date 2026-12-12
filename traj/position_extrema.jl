# Solve v + a*h*u + j*h²*u²/2 = 0 for u in (0,1).
function _turning_points(v, a, j, h)
    b = a * h
    c = (j * h) * h / 2
    isfinite(b) && isfinite(c) || throw(ArgumentError("non-finite projected velocity coefficients"))
    return _quadratic_roots(c, b, v)
end

# Sweep local phase lengths. Absolute timestamps can coincide even when a
# very short pulse following a long coast produces a large displacement.
# At each event at least one axis advances to the next phase. Each state
# is evaluated from the phase origin, independent of other axes' switches.
function _segment_extrema(sr, w::Vector{T}) where {T}
    axes = sr.trajectories
    n = length(axes)
    times, jerks = cut_segments_to_time([tr.profile.times for tr in axes],
                                        [tr.profile.jerks for tr in axes],
                                        fill(sr.duration, n))
    origin = [PVA{T}(s.p, s.v, s.a) for s in (first(tr.knots) for tr in axes)]
    phase = ones(Int, n)
    local_t = zeros(T, n)
    lo, hi = T(Inf), T(-Inf)
    tlo = thi = t = zero(T)
    while true
        h = T(Inf)
        p = v = a = j = zero(T)
        for i in 1:n
            k = phase[i]
            while k <= length(times[i]) && iszero(times[i][k])
                k += 1
            end
            phase[i] = k
            finished = k > length(times[i])
            if !finished
                h = min(h, T(times[i][k]) - local_t[i])
            end
            jerk = finished ? zero(T) : T(jerks[i][k])
            s = origin[i]
            pi, vi, ai = step_pva(s.p, s.v, s.a, jerk, local_t[i])
            p += w[i] * pi
            v += w[i] * vi
            a += w[i] * ai
            j += w[i] * jerk
        end
        all(isfinite, (p, v, a, j)) || throw(ArgumentError("non-finite projected state"))
        done = isinf(h)
        if done
            t = T(sr.duration)
            h = zero(T)
        end
        u1, u2 = _turning_points(v, a, j, h)
        for u in (zero(T), u1, u2)
            0 <= u < 1 || continue
            dt = h * u
            x = iszero(dt) ? p : first(step_pva(p, v, a, j, dt))
            isfinite(x) || throw(ArgumentError("non-finite projected position"))
            if x < lo
                lo, tlo = x, min(t + dt, T(sr.duration))
            end
            if x > hi
                hi, thi = x, min(t + dt, T(sr.duration))
            end
        end
        done && break
        t += h
        for i in 1:n
            k = phase[i]
            k > length(times[i]) && continue
            duration = T(times[i][k])
            if h >= duration - local_t[i]
                s = origin[i]
                origin[i] = PVA{T}(step_pva(s.p, s.v, s.a, T(jerks[i][k]), duration)...)
                phase[i] += 1
                local_t[i] = zero(T)
            else
                local_t[i] += h
            end
        end
    end
    return lo, hi, tlo, thi
end

"""
    position_extrema(segments, weights)
    position_extrema(segment::SyncResult, weights)
    position_extrema(trajectory::TrajectoryResult)

Find the continuous minimum and maximum of the weighted sum of axis
positions, or of one trajectory. Returns `p_min`, `p_max`, global times
`t_min`, `t_max` and one-based `segment_min`, `segment_max`. Exact ties
retain the first occurrence. A short independent axis continues with zero
jerk until the segment ends, including its terminal acceleration.

Checks all phase boundaries and all interior reversals of the projected
velocity. Uses floating-point polynomial evaluation, without a sample grid.
"""
function position_extrema(results::AbstractVector{<:SyncResult}, weights::AbstractVector{<:Real})
    n, S = _plan_dimensions(results)
    length(weights) == n || throw(DimensionMismatch("need one weight per axis"))
    all(x -> !(x isa Bool) && isfinite(x), weights) ||
        throw(ArgumentError("weights must be finite non-Boolean values"))
    T = promote_type(Float64, S, mapreduce(x -> typeof(float(x)), promote_type, weights))
    w = T[x for x in weights]
    lo, hi = T(Inf), T(-Inf)
    tlo = thi = cursor = zero(T)
    ilo = ihi = 1
    for (index, sr) in enumerate(results)
        low, high, tmin, tmax = _segment_extrema(sr, w)
        if low < lo
            lo, tlo, ilo = low, cursor + tmin, index
        end
        if high > hi
            hi, thi, ihi = high, cursor + tmax, index
        end
        cursor += sr.duration
    end
    return (p_min=lo, p_max=hi, t_min=tlo, t_max=thi, segment_min=ilo, segment_max=ihi)
end

position_extrema(segment::SyncResult, weights::AbstractVector{<:Real}) =
    position_extrema([segment], weights)
position_extrema(tr::TrajectoryResult) =
    position_extrema(SyncResult([tr], profile_duration(tr.profile)), [1])
