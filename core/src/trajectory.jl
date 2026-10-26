module TrajectoryHelpers

export compensate_global, evolve_waypoints, rotate_state, simplify_setp, construct_setp_struct

"""
    compensate_global(state, acceleration, a_max, a_min)

Add a per-axis global acceleration to an `axes × 3` position/velocity/acceleration
state and `axes × waypoints` acceleration limits. `acceleration` may be a vector
or an `axes × 1` column. Returns independent arrays and never changes inputs.
"""
function compensate_global(state::AbstractMatrix{<:Real}, acceleration::AbstractArray{<:Real},
                           a_max::AbstractMatrix{<:Real}, a_min::AbstractMatrix{<:Real})
    size(state, 2) == 3 || throw(DimensionMismatch("state must have three columns: position, velocity, acceleration"))
    m = size(state, 1)
    (acceleration isa AbstractVector || (ndims(acceleration) == 2 && size(acceleration, 2) == 1)) ||
        throw(DimensionMismatch("global acceleration must be a vector or a column"))
    length(acceleration) == m || throw(DimensionMismatch("global acceleration must have one value per axis"))
    size(a_max) == size(a_min) && size(a_max, 1) == m ||
        throw(DimensionMismatch("acceleration limits must have matching axes × waypoints dimensions"))
    all(isfinite, state) && all(isfinite, acceleration) ||
        throw(ArgumentError("state and global acceleration must be finite"))
    any(isnan, a_max) || any(isnan, a_min) ? throw(ArgumentError("acceleration limits cannot contain NaN")) : nothing
    global_column = reshape(acceleration, m, 1)
    T = promote_type(eltype(state), eltype(acceleration))
    result = Matrix{T}(state)
    result[:, 3] = state[:, 3] .+ vec(acceleration)
    return result, a_max .+ global_column, a_min .+ global_column
end

"""
    evolve_waypoints(waypoints, time)

Advance moving targets with constant target acceleration. Input columns are
`[position, velocity, acceleration, target_velocity, target_acceleration]`;
`waypoints` has shape `axes × 5` or `axes × 5 × targets`. `time` is a scalar,
a per-axis vector/column, or an `axes × targets` matrix. Every target evolves
independently; input arrays are unchanged.
"""
function evolve_waypoints(waypoints::AbstractArray{<:Real}, time)
    ndims(waypoints) in (2, 3) && size(waypoints, 2) == 5 ||
        throw(DimensionMismatch("waypoints must have shape axes × 5 or axes × 5 × targets"))
    m, n = size(waypoints, 1), size(waypoints, 3)
    times = if time isa Real
        fill(time, m, n)
    elseif time isa AbstractVector{<:Real}
        length(time) == m || throw(DimensionMismatch("time must have one value per axis"))
        repeat(reshape(time, m, 1), 1, n)
    elseif time isa AbstractMatrix{<:Real}
        size(time, 1) == m && size(time, 2) in (1, n) ||
            throw(DimensionMismatch("time must have shape axes × 1 or axes × targets"))
        size(time, 2) == n ? time : repeat(time, 1, n)
    else
        throw(ArgumentError("time must be a real scalar, vector, or matrix"))
    end
    all(isfinite, waypoints) && all(isfinite, times) ||
        throw(ArgumentError("waypoints and times must be finite"))
    T = float(promote_type(eltype(waypoints), eltype(times)))
    result = Array{T}(waypoints)
    for target in 1:n, axis in 1:m
        # Convert operands before arithmetic, not just on assignment: integer
        # multiplication and t^2 can wrap even when the result is floating point.
        t = T(times[axis, target])
        velocity = result[axis, 4, target]
        acceleration = result[axis, 5, target]
        result[axis, 1, target] += velocity * t + (acceleration * t / 2) * t
        result[axis, 4, target] = velocity + acceleration * t
    end
    return result
end

"""
    rotate_state(angle, state)

Rotate two-axis coordinates clockwise by `angle` radians (the convention used by
the TOPP notebooks). Accepts a length-two vector or a `2 × samples` matrix.
The input is unchanged, and integer coordinates are promoted as needed.
"""
function rotate_state(angle::Real, input::Union{AbstractVector{<:Real},AbstractMatrix{<:Real}})
    size(input, 1) == 2 || throw(DimensionMismatch("rotation requires exactly two axes"))
    isfinite(angle) && all(isfinite, input) || throw(ArgumentError("angle and coordinates must be finite"))
    s, c = sincos(angle)
    output = c .* input
    if input isa AbstractVector
        x, y = input[1], input[2]
        output[1] = c * x + s * y
        output[2] = c * y - s * x
    else
        for column in axes(input, 2)
            x, y = input[1, column], input[2, column]
            output[1, column] = c * x + s * y
            output[2, column] = c * y - s * x
        end
    end
    return output
end

function _setpoint_vector(input::AbstractArray{<:Real}, name)
    (input isa AbstractVector || (ndims(input) == 2 && (size(input, 1) == 1 || size(input, 2) == 1))) ||
        throw(DimensionMismatch("$name must be a vector, row, or column"))
    return float.(vec(input))
end

"""
    simplify_setp(durations, jerks; t_tol=1e-7)

Remove durations no greater than `t_tol`, then merge adjacent equal constant
jerks in one pass. Vector, row, and column inputs yield vectors. An empty
profile returns `[0.0], [0.0]`, the notebooks' zero-duration sentinel. Inputs
are unchanged. Non-finite values or durations below `-t_tol` are rejected.
"""
function simplify_setp(durations::AbstractArray{<:Real}, jerks::AbstractArray{<:Real}; t_tol::Real=1e-7)
    isfinite(t_tol) && t_tol >= 0 || throw(ArgumentError("t_tol must be finite and nonnegative"))
    times = _setpoint_vector(durations, "durations")
    values = _setpoint_vector(jerks, "jerks")
    length(times) == length(values) || throw(DimensionMismatch("durations and jerks must have equal lengths"))
    all(isfinite, times) && all(isfinite, values) || throw(ArgumentError("durations and jerks must be finite"))
    all(t -> t >= -t_tol, times) || throw(ArgumentError("durations cannot be negative beyond t_tol"))
    t_out, j_out = similar(times, 0), similar(values, 0)
    sizehint!(t_out, length(times))
    sizehint!(j_out, length(values))
    for (duration, jerk) in zip(times, values)
        duration <= t_tol && continue
        if !isempty(j_out) && jerk == j_out[end]
            t_out[end] += duration
        else
            push!(t_out, duration)
            push!(j_out, jerk)
        end
    end
    if isempty(t_out)
        push!(t_out, zero(eltype(times)))
        push!(j_out, zero(eltype(values)))
    end
    return t_out, j_out
end

"""
    construct_setp_struct(durations, jerks)

Construct a `1 × axes` array of `(time, signals=(values,))` named tuples from
`axes × segments` matrices. Each `time` is a column `[0; cumsum(durations)]`;
`values` is a row containing each segment's actual jerk followed by terminal
zero. Jerks are levels, not increments. This layout matches the notebooks'
`destruct_setp_struct` consumer.
"""
function construct_setp_struct(durations::AbstractMatrix{<:Real}, jerks::AbstractMatrix{<:Real})
    size(durations) == size(jerks) || throw(DimensionMismatch("durations and jerks must have identical dimensions"))
    size(durations, 1) > 0 || throw(ArgumentError("at least one axis is required"))
    profiles = map(axes(durations, 1)) do axis
        times, values = simplify_setp(view(durations, axis, :), view(jerks, axis, :))
        time = reshape(vcat(zero(eltype(times)), cumsum(times)), :, 1)
        levels = reshape(vcat(values, zero(eltype(values))), 1, :)
        (; time, signals=(values=levels,))
    end
    return reshape(profiles, 1, :)
end

end # module TrajectoryHelpers
