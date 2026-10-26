module GeometryHelpers

export nearest_segment_index, get_line_segments_points, revise_id

function validate_polyline(xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real})
    Base.require_one_based_indexing(xs, ys)
    length(xs) == length(ys) || throw(DimensionMismatch("polyline x/y lengths must match"))
    length(xs) >= 2 || throw(ArgumentError("a polyline needs at least two vertices"))
    all(isfinite, xs) && all(isfinite, ys) ||
        throw(ArgumentError("polyline coordinates must be finite"))
    any(i -> xs[i] != xs[i+1] || ys[i] != ys[i+1], 1:length(xs)-1) ||
        throw(ArgumentError("a polyline needs a nonzero-length segment"))
    return nothing
end

coordinate_difference(x, y) = float(x - y)

function coordinate_difference(x::Integer, y::Integer)
    T = promote_type(typeof(float(x)), typeof(float(y)))
    difference = try
        Base.Checked.checked_sub(x, y)
    catch error
        error isa Union{OverflowError,InexactError} || rethrow()
        big(x) - big(y)
    end
    return T(difference)
end

@inline function segment_basis(xs, ys, i)
    dx = coordinate_difference(xs[i+1], xs[i])
    dy = coordinate_difference(ys[i+1], ys[i])
    return dx, dy, dx * dx + dy * dy
end

@inline function square_distance(distance)
    squared = distance * distance
    if isfinite(squared) && (squared > 0 || iszero(distance))
        return squared
    end
    # The rare wider key keeps ordering when a finite distance cannot be
    # squared in its normal storage type. Regular paths stay allocation-free.
    return isfinite(distance) ? BigFloat(distance)^2 : distance
end

@inline function projection_residual(xs, ys, i, x, y, qx, qy, dx, dy, fraction)
    if fraction >= 1
        # Compute shared-endpoint distances from that endpoint directly, so
        # adjacent segments have identical rounding and preserve first ties.
        return coordinate_difference(x, xs[i+1]), coordinate_difference(y, ys[i+1])
    elseif fraction <= 0
        return qx, qy
    end
    return qx - fraction * dx, qy - fraction * dy
end

@inline function segment_distance_fast(xs, ys, i, x, y, basis)
    dx, dy, length_squared = basis
    iszero(dx) && iszero(dy) && return oftype(length_squared, Inf)
    isfinite(length_squared) && length_squared > 0 || return oftype(length_squared, NaN)
    qx, qy = coordinate_difference(x, xs[i]), coordinate_difference(y, ys[i])
    if qx == dx && qy == dy
        return zero(length_squared)
    end
    fraction = clamp((qx * dx + qy * dy) / length_squared, zero(length_squared), one(length_squared))
    rx, ry = projection_residual(xs, ys, i, x, y, qx, qy, dx, dy, fraction)
    squared = rx * rx + ry * ry
    if isfinite(squared) && (squared > 0 || (iszero(rx) && iszero(ry)))
        return squared
    end
    return oftype(squared, NaN)
end

@inline function segment_distance_squared(xs, ys, i, x, y)
    dx, dy, length_squared = segment_basis(xs, ys, i)
    iszero(dx) && iszero(dy) && return oftype(length_squared, Inf)
    if !isfinite(length_squared) && !isfinite(hypot(dx, dy))
        throw(ArgumentError("polyline coordinate scale is too large"))
    end
    qx, qy = coordinate_difference(x, xs[i]), coordinate_difference(y, ys[i])
    isfinite(qx) && isfinite(qy) || throw(ArgumentError("query coordinate scale is too large"))
    # Preserve exact shared-vertex ties even on the normalized fallback path.
    if (iszero(qx) && iszero(qy)) || (qx == dx && qy == dy)
        return zero(length_squared)
    end
    if isfinite(length_squared) && length_squared > 0
        fraction = clamp((qx * dx + qy * dy) / length_squared, zero(length_squared), one(length_squared))
        if isfinite(fraction)
            rx, ry = projection_residual(xs, ys, i, x, y, qx, qy, dx, dy, fraction)
            squared = rx * rx + ry * ry
            if isfinite(squared) && squared > 0
                return squared
            elseif iszero(rx) && iszero(ry)
                return zero(squared)
            end
            return square_distance(hypot(rx, ry))
        end
    end
    # Squaring can collapse a tiny segment or overflow a long one. Normalize
    # its direction only on this exceptional path and compare true distances.
    length = hypot(dx, dy)
    isfinite(length) || throw(ArgumentError("polyline coordinate scale is too large"))
    ux, uy = dx / length, dy / length
    projection = clamp(qx * ux + qy * uy, zero(length), length)
    if projection >= length
        rx, ry = coordinate_difference(x, xs[i+1]), coordinate_difference(y, ys[i+1])
    elseif projection <= 0
        rx, ry = qx, qy
    else
        rx, ry = qx - projection * ux, qy - projection * uy
    end
    return square_distance(hypot(rx, ry))
end

function nearest_segment_wide(xs, ys, x, y)
    best_index = 0
    best_distance = Inf
    @inbounds for i in 1:length(xs)-1
        distance = segment_distance_squared(xs, ys, i, x, y)
        if distance < best_distance
            best_index = i
            best_distance = distance
        end
    end
    best_index != 0 || throw(ArgumentError("no finite nonzero segment distance"))
    return best_index
end

function nearest_segment_unchecked(xs, ys, x, y)
    best_index = 0
    best_distance = Inf
    @inbounds for i in 1:length(xs)-1
        basis = segment_basis(xs, ys, i)
        distance = segment_distance_fast(xs, ys, i, x, y, basis)
        # Keep wide arithmetic out of the common loop's inferred value type.
        isnan(distance) && return nearest_segment_wide(xs, ys, x, y)
        if distance < best_distance
            best_index, best_distance = i, distance
        end
    end
    best_index != 0 || throw(ArgumentError("no finite nonzero segment distance"))
    return best_index
end

"""
    nearest_segment_index(xs, ys, x, y)

Return the index of the closest polyline segment to `(x, y)` using clamped
orthogonal projection. Ties choose the first segment. Repeated vertices are
skipped; a completely degenerate polyline and non-finite inputs are rejected.
"""
function nearest_segment_index(xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real},
                               x::Real, y::Real)
    validate_polyline(xs, ys)
    isfinite(x) && isfinite(y) || throw(ArgumentError("query coordinates must be finite"))
    return nearest_segment_unchecked(xs, ys, x, y)
end

"""
    revise_id(xs, ys, id, x, y)

Compatibility helper: choose the closest nondegenerate segment adjacent to vertex
`id`. New code should use `nearest_segment_index` to examine the entire polyline.
"""
function revise_id(xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real},
                   id::Integer, x::Real, y::Real)
    validate_polyline(xs, ys)
    1 <= id <= length(xs) || throw(BoundsError(xs, id))
    isfinite(x) && isfinite(y) || throw(ArgumentError("query coordinates must be finite"))
    lo, hi = max(1, id - 1), min(id, length(xs) - 1)
    best = lo
    distance = segment_distance_squared(xs, ys, lo, x, y)
    if hi != lo
        other = segment_distance_squared(xs, ys, hi, x, y)
        if other < distance
            best, distance = hi, other
        end
    end
    isfinite(distance) || throw(ArgumentError("vertex has no nonzero adjacent segment"))
    return best
end

function segment_record(::Type{T}, xs, ys, i) where {T}
    x1, y1, x2, y2 = T(xs[i]), T(ys[i]), T(xs[i+1]), T(ys[i+1])
    return T[x1, y1, x2, y2, hypot(x2 - x1, y2 - y1)]
end

"""
    get_line_segments_points(xs, ys, states; l=2.0)

Sample the closest boundary segment at each state `[x, y, heading, ...]` and at
its forward offset `l`. Return two vectors of `[x1, y1, x2, y2, length]` records,
as expected by the existing vehicle constraints. Inputs are never modified.
Records widen to `BigFloat` when ordinary storage would collapse endpoints;
the active `BigFloat` precision must represent every polyline endpoint exactly.
"""
function get_line_segments_points(xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real},
                                  states; l::Real=2.0)
    validate_polyline(xs, ys)
    isfinite(l) || throw(ArgumentError("forward offset must be finite"))
    base_type = promote_type(float(eltype(xs)), float(eltype(ys)), typeof(float(l)))
    # A Float64 record cannot encode adjacent integers beyond 2^53. Widen
    # only when necessary so its endpoints and length still describe one edge.
    T = if any(x -> base_type(x) != x, xs) || any(y -> base_type(y) != y, ys)
        promote_type(base_type, BigFloat)
    else
        base_type
    end
    if T === BigFloat
        all(x -> T(x) == x, xs) && all(y -> T(y) == y, ys) ||
            throw(ArgumentError("current BigFloat precision cannot represent the segment endpoints exactly"))
    end
    rear = Vector{Vector{T}}()
    front = Vector{Vector{T}}()
    if Base.IteratorSize(typeof(states)) isa Base.HasLength
        sizehint!(rear, length(states))
        sizehint!(front, length(states))
    end
    for state in states
        length(state) >= 3 || throw(DimensionMismatch("each state needs x, y, and heading"))
        x, y, heading = state[1], state[2], state[3]
        all(v -> v isa Real && isfinite(v), (x, y, heading)) ||
            throw(ArgumentError("state x, y, and heading must be finite real values"))
        sn, cs = sincos(heading)
        xf, yf = if iszero(l)
            x, y
        elseif T === BigFloat
            T(x) + T(l) * cs, T(y) + T(l) * sn
        else
            x + l * cs, y + l * sn
        end
        isfinite(xf) && isfinite(yf) || throw(ArgumentError("forward offset overflows"))
        i = nearest_segment_unchecked(xs, ys, x, y)
        j = iszero(l) ? i : nearest_segment_unchecked(xs, ys, xf, yf)
        push!(rear, segment_record(T, xs, ys, i))
        push!(front, segment_record(T, xs, ys, j))
    end
    return rear, front
end

end
