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

@inline function segment_distance_squared(xs, ys, i, x, y)
    # Floating subtraction also prevents overflow for integer coordinate arrays.
    dx = float(xs[i+1]) - float(xs[i])
    dy = float(ys[i+1]) - float(ys[i])
    len2 = dx * dx + dy * dy
    iszero(len2) && return oftype(len2, Inf)
    isfinite(len2) || throw(ArgumentError("polyline coordinate scale is too large"))
    qx, qy = x - float(xs[i]), y - float(ys[i])
    t = clamp((qx * dx + qy * dy) / len2, zero(len2), one(len2))
    return (qx - t * dx)^2 + (qy - t * dy)^2
end

function nearest_segment_unchecked(xs, ys, x, y)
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
    return nearest_segment_unchecked(xs, ys, float(x), float(y))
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
    distance = segment_distance_squared(xs, ys, lo, float(x), float(y))
    if hi != lo
        other = segment_distance_squared(xs, ys, hi, float(x), float(y))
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
"""
function get_line_segments_points(xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real},
                                  states; l::Real=2.0)
    validate_polyline(xs, ys)
    isfinite(l) || throw(ArgumentError("forward offset must be finite"))
    T = promote_type(float(eltype(xs)), float(eltype(ys)), typeof(float(l)))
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
        xf, yf = x + l * cs, y + l * sn
        isfinite(xf) && isfinite(yf) || throw(ArgumentError("forward offset overflows"))
        i = nearest_segment_unchecked(xs, ys, float(x), float(y))
        j = nearest_segment_unchecked(xs, ys, float(xf), float(yf))
        push!(rear, segment_record(T, xs, ys, i))
        push!(front, segment_record(T, xs, ys, j))
    end
    return rear, front
end

end
