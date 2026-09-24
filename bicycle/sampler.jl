const MAX_LINE_SEGMENT_POINTS = 1_000_000
const MAX_SAMPLED_TRAJECTORY_STATES = 1_000_000
const MAX_SEGMENT_DISTANCE_EVALUATIONS = 10_000_000

function _validate_sampler_work(state_count::Integer, segment_count::Integer)
  state_count >= 0 && segment_count > 0 || throw(ArgumentError(
    "sampler work dimensions must be nonnegative states and positive segments",
  ))
  # Each state independently scans the path for the rear and offset points.
  comparisons_per_state = 2 * segment_count
  state_count <= div(MAX_SEGMENT_DISTANCE_EVALUATIONS, comparisons_per_state) ||
    throw(ArgumentError(
      "segment sampling exceeds the $MAX_SEGMENT_DISTANCE_EVALUATIONS distance-evaluation budget",
    ))
  return nothing
end

function revise_id(
  line_segments_x::AbstractVector{<:Real},
  line_segments_y::AbstractVector{<:Real},
  id::Integer,
  x0::Real,
  y0::Real,
)
  _validate_line_segments(line_segments_x, line_segments_y)
  _is_finite_real(x0) && _is_finite_real(y0) || throw(ArgumentError(
    "query point must contain finite non-Boolean real values",
  ))
  !(id isa Bool) || throw(ArgumentError("segment id must be an integer index"))
  1 <= id < length(line_segments_x) || throw(BoundsError(line_segments_x, id))
  id == 1 && return 1
  previous_distance = _point_segment_distance_squared(
    line_segments_x[id-1],
    line_segments_y[id-1],
    line_segments_x[id],
    line_segments_y[id],
    x0,
    y0,
  )
  current_distance = _point_segment_distance_squared(
    line_segments_x[id],
    line_segments_y[id],
    line_segments_x[id+1],
    line_segments_y[id+1],
    x0,
    y0,
  )
  return previous_distance <= current_distance ? Int(id) - 1 : Int(id)
end

function _validate_line_segments(line_segments_x, line_segments_y)
  length(line_segments_y) == length(line_segments_x) || throw(DimensionMismatch(
    "line segment x/y coordinates must have equal lengths",
  ))
  length(line_segments_x) >= 2 || throw(ArgumentError(
    "at least two line segment points are required",
  ))
  length(line_segments_x) <= MAX_LINE_SEGMENT_POINTS || throw(ArgumentError(
    "line segment path exceeds the $MAX_LINE_SEGMENT_POINTS point safety limit",
  ))
  _validate_finite_real_values(line_segments_x, "line segment x coordinates")
  _validate_finite_real_values(line_segments_y, "line segment y coordinates")
  for id in 1:(length(line_segments_x)-1)
    _geometric_segment_length(
      line_segments_x[id], line_segments_y[id],
      line_segments_x[id+1], line_segments_y[id+1],
    )
  end
  return nothing
end

function _scaled_point_segment_distance_squared(x1, y1, x2, y2, x0, y0)
  x_delta = x2 - x1
  y_delta = y2 - y1
  all(isfinite, (x_delta, y_delta)) || return nothing
  scale = max(abs(x_delta), abs(y_delta))
  isfinite(scale) && scale > zero(scale) || return nothing
  query_x_delta = x0 - x1
  query_y_delta = y0 - y1
  all(isfinite, (query_x_delta, query_y_delta)) || return nothing

  unit_x = x_delta / scale
  unit_y = y_delta / scale
  query_x = query_x_delta / scale
  query_y = query_y_delta / scale
  denominator = unit_x^2 + unit_y^2
  numerator = query_x * unit_x + query_y * unit_y
  all(isfinite, (denominator, numerator)) && denominator > zero(denominator) ||
    return nothing
  projection = clamp(numerator / denominator, zero(denominator), one(denominator))
  isfinite(projection) || return nothing
  residual_x = query_x - projection * unit_x
  residual_y = query_y - projection * unit_y
  scaled_distance = hypot(residual_x, residual_y)
  distance = scale * scaled_distance
  distance_squared = distance^2
  normalized_nonzero_to_zero = scaled_distance == zero(scaled_distance) && (
    (x_delta != zero(x_delta) && unit_x == zero(unit_x)) ||
    (y_delta != zero(y_delta) && unit_y == zero(unit_y)) ||
    (query_x_delta != zero(query_x_delta) && query_x == zero(query_x)) ||
    (query_y_delta != zero(query_y_delta) && query_y == zero(query_y))
  )
  normalized_nonzero_to_zero && return nothing
  if scaled_distance > zero(scaled_distance) &&
     (distance == zero(distance) || distance_squared == zero(distance_squared))
    return nothing
  end
  return isfinite(distance_squared) ? distance_squared : nothing
end

function _point_segment_distance_squared(x1, y1, x2, y2, x0, y0)
  _validate_finite_real_values((x1, y1, x2, y2, x0, y0), "point and segment coordinates")
  values = promote(float(x1), float(y1), float(x2), float(y2), float(x0), float(y0))
  result = _scaled_point_segment_distance_squared(values...)
  result !== nothing && return result

  # Widen only the exceptional overflow/underflow path; ordinary sampling
  # remains allocation-free in the input floating-point type.
  wide_values = _wide_geometry_values((x1, y1, x2, y2, x0, y0))
  result = _scaled_point_segment_distance_squared(wide_values...)
  result !== nothing && return result
  throw(ArgumentError("line segment must have a positive geometric length"))
end

function _closest_segment_id(line_segments_x, line_segments_y, x0, y0)
  _is_finite_real(x0) && _is_finite_real(y0) || throw(ArgumentError(
    "query point must contain finite non-Boolean real values",
  ))
  best_id = 1
  best_distance = _point_segment_distance_squared(
    line_segments_x[1], line_segments_y[1],
    line_segments_x[2], line_segments_y[2], x0, y0,
  )
  for id in 2:(length(line_segments_x)-1)
    distance = _point_segment_distance_squared(
      line_segments_x[id], line_segments_y[id],
      line_segments_x[id+1], line_segments_y[id+1], x0, y0,
    )
    if distance < best_distance
      best_id = id
      best_distance = distance
    end
  end
  return best_id
end

function _segment_output_type(line_segments_x, line_segments_y, l)
  base_type = _floating_storage_type(line_segments_x, line_segments_y)
  output_type = float(promote_type(base_type, typeof(l)))
  isconcretetype(output_type) || throw(ArgumentError(
    "line segment inputs must promote to a concrete floating-point type",
  ))
  for id in 1:(length(line_segments_x)-1)
    segment_length = _geometric_segment_length(
      line_segments_x[id], line_segments_y[id],
      line_segments_x[id+1], line_segments_y[id+1],
    )
    converted = try
      converted_endpoints = output_type.((
        line_segments_x[id], line_segments_y[id],
        line_segments_x[id+1], line_segments_y[id+1],
      ))
      converted_geometry = _geometric_segment_length(converted_endpoints...)
      converted_length = convert(output_type, segment_length)
      isapprox(
        converted_geometry,
        converted_length;
        rtol = sqrt(eps(output_type)),
        atol = zero(output_type),
      ) ? converted_length : nothing
    catch
      nothing
    end
    converted !== nothing && isfinite(converted) && converted > zero(converted) ||
      return BigFloat
  end
  return output_type
end

function _segment_output_precision(output_type, line_segments_x, line_segments_y, l)
  output_type === BigFloat || return nothing
  return _wide_geometry_precision(
    Iterators.flatten((line_segments_x, line_segments_y, (l,))),
  )
end

@inline function _sampler_convert(::Type{T}, value, precision_bits) where {T}
  return T === BigFloat ? BigFloat(value; precision = precision_bits) : convert(T, value)
end

function _sampler_segment(
  ::Type{T}, precision_bits, x1, y1, x2, y2, segment_length,
) where {T}
  return SVector{5,T}(
    _sampler_convert(T, x1, precision_bits),
    _sampler_convert(T, y1, precision_bits),
    _sampler_convert(T, x2, precision_bits),
    _sampler_convert(T, y2, precision_bits),
    _sampler_convert(T, segment_length, precision_bits),
  )
end

function get_line_segments_points(
  line_segments_x::AbstractVector{<:Real},
  line_segments_y::AbstractVector{<:Real},
  X,
  ;
  l::Real = 2.0,
)
  _validate_line_segments(line_segments_x, line_segments_y)
  _is_finite_real(l) || throw(ArgumentError("offset l must be a finite real value"))
  output_type = _segment_output_type(line_segments_x, line_segments_y, l)
  path_precision = _segment_output_precision(
    output_type, line_segments_x, line_segments_y, l,
  )
  line_segments_points = SVector{5,output_type}[]
  line_segments_points_l = SVector{5,output_type}[]
  if Base.IteratorSize(typeof(X)) isa Union{Base.HasLength,Base.HasShape}
    trajectory_length = length(X)
    trajectory_length <= MAX_SAMPLED_TRAJECTORY_STATES || throw(ArgumentError(
      "trajectory exceeds the $MAX_SAMPLED_TRAJECTORY_STATES state safety limit",
    ))
    _validate_sampler_work(trajectory_length, length(line_segments_x) - 1)
    sizehint!(line_segments_points, trajectory_length)
    sizehint!(line_segments_points_l, trajectory_length)
  end
  for (state_index, x) in enumerate(X)
    state_index <= MAX_SAMPLED_TRAJECTORY_STATES || throw(ArgumentError(
      "trajectory exceeds the $MAX_SAMPLED_TRAJECTORY_STATES state safety limit",
    ))
    _validate_sampler_work(state_index, length(line_segments_x) - 1)
    length(x) >= 3 || throw(DimensionMismatch("each trajectory state needs x, y, and heading"))
    _validate_finite_real_values(x[1:3], "trajectory states")
    precision_bits = output_type === BigFloat ? max(
      path_precision,
      _wide_geometry_precision((x[1], x[2], x[3], l)),
    ) : nothing
    x0 = _sampler_convert(output_type, x[1], precision_bits)
    y0 = _sampler_convert(output_type, x[2], precision_bits)
    θ = _sampler_convert(output_type, x[3], precision_bits)
    _validate_finite_real_values((x0, y0, θ), "trajectory states")
    offset = _sampler_convert(output_type, l, precision_bits)
    xl = x0 + offset * cos(θ)
    yl = y0 + offset * sin(θ)
    all(isfinite, (xl, yl)) || throw(ArgumentError(
      "offset trajectory points must be finite",
    ))
    id = _closest_segment_id(line_segments_x, line_segments_y, x0, y0)
    id_l = _closest_segment_id(line_segments_x, line_segments_y, xl, yl)
    x_1, y_1 = line_segments_x[id], line_segments_y[id]
    x_2, y_2 = line_segments_x[id+1], line_segments_y[id+1]
    len = _geometric_segment_length(x_1, y_1, x_2, y_2)
    push!(line_segments_points, _sampler_segment(
      output_type, precision_bits, x_1, y_1, x_2, y_2, len,
    ))

    x_1, y_1 = line_segments_x[id_l], line_segments_y[id_l]
    x_2, y_2 = line_segments_x[id_l+1], line_segments_y[id_l+1]
    len = _geometric_segment_length(x_1, y_1, x_2, y_2)
    push!(line_segments_points_l, _sampler_segment(
      output_type, precision_bits, x_1, y_1, x_2, y_2, len,
    ))
  end
  return line_segments_points, line_segments_points_l
end

function generate_constraints(n, m, N, tf, xf; i::Integer = 1, X0 = SA_F64[])
  n isa Integer && !(n isa Bool) || throw(ArgumentError(
    "state dimension must be a non-Boolean integer",
  ))
  m isa Integer && !(m isa Bool) || throw(ArgumentError(
    "control dimension must be a non-Boolean integer",
  ))
  0 <= n <= typemax(Int) && 0 <= m <= typemax(Int) || throw(ArgumentError(
    "state and control dimensions must fit the platform Int type",
  ))
  n = Int(n)
  m = Int(m)
  n == 6 || throw(DimensionMismatch("bicycle constraints require state dimension 6"))
  m == 2 || throw(DimensionMismatch("bicycle constraints require control dimension 2"))
  N, final_time, dt = _validated_bicycle_horizon(N, tf)
  tf = final_time
  !(i isa Bool) && 1 <= i <= typemax(Int) || throw(ArgumentError(
    "iteration i must be a positive platform integer",
  ))
  i = Int(i)
  xf = _validate_bicycle_state(xf, "goal state")
  X0 = _validate_trajectory_states(X0, N, n)

  cons = ConstraintList(n, m, N)
  l = 2.0

  ######## bound constraint
  bnd_x_l = [-1, -2.4, -Inf, -deg2rad(45), 0.0, -3]
  bnd_x_u = [20, 2.4, Inf, deg2rad(45), 6.0, 3]
  bnd_u_l = [-3, -deg2rad(45)]
  bnd_u_u = [3, deg2rad(45)]
  bnd = BoundConstraint(n, m, x_min = bnd_x_l, x_max = bnd_x_u, u_min = bnd_u_l, u_max = bnd_u_u)
  add_constraint!(cons, bnd, 1:N-1)

  ######## line segment constraint
  line_segments_x = Vector{Float64}([0.0, 5.0, 10.0, 15.0])
  line_segments_y = Vector{Float64}([1.2, 1.2, 0.0, 0.0])
  line_segment_points, line_segment_points_l =
    get_line_segments_points(line_segments_x, line_segments_y, X0, l = l)

  if !isempty(line_segment_points)
    # @show line_segment_points
    for (j, line_segment) in enumerate(line_segment_points)
      line_segment = SMatrix{1,5}(line_segment)
      line_seg = LineSegmentConstraint(n, m, line_segment, dist = 1.1)
      # add_constraint!(cons, line_seg, j)
    end
  end
  points = [0 -2.4 25 -2.4 25;]
  line_seg = LineSegmentConstraint(n, m, points, side = :upper)
  # add_constraint!(cons, line_seg, 1:N)

  if !isempty(line_segment_points_l)
    # @show line_segment_points_l
    for (j, line_segment) in enumerate(line_segment_points_l)
      line_segment = SMatrix{1,5}(line_segment)
      off_line_seg = OffsetLineSegmentConstraint(n, m, line_segment, l, dist = 1.1)
      # add_constraint!(cons, off_line_seg, j)
    end
  end
  points = [0 -2.4 25 -2.4 25;]
  off_line_seg = OffsetLineSegmentConstraint(n, m, points, l, side = :upper, dist = 1.1)
  # add_constraint!(cons, off_line_seg, 1:N)

  ######## linear constraint
  p = 2
  A = zeros(p, n + m)
  A[1, 7] = 1.0
  A[2, 7] = -1.0
  A = SMatrix{p,m + n,Float64}(A)
  b = zeros(p)
  b[1] = 4.0
  b[2] = 4.0
  b = SVector{p,Float64}(b)
  lin = LinearConstraint(n, m, A, b, Inequality())
  # add_constraint!(cons, lin, 1:N)

  p = 2
  A = zeros(p, n + m)
  A[1, 5] = 1.0
  A[2, 5] = -1.0
  A = SMatrix{p,m + n,Float64}(A)
  b = zeros(p)
  b[1] = 4.0
  b[2] = -0.01
  b = SVector{p,Float64}(b)
  lin = LinearConstraint(n, m, A, b, Inequality())
  # add_constraint!(cons, lin, 2:N)

  p = 2
  A = zeros(p, 2)
  b = zeros(p)
  A[2] = -1.0
  b[1] = 2.4
  l = 2.0
  off_lin = OffsetLinearConstraint(n, m, A, b, Inequality(), l)
  # add_constraint!(cons, off_lin, 1:N)

  ######## ellipse constraint
  obstacle_step = 2.0 * dt
  iteration_shift = Float64(i - 1) * obstacle_step
  dist = 7.0 + iteration_shift
  all(isfinite, (dt, obstacle_step, iteration_shift, dist)) || throw(ArgumentError(
    "horizon and iteration produce non-finite obstacle geometry",
  ))
  for j = 1:N
    xc = SA[dist]
    yc = SA[1.2]
    a = SA[4.0]
    b = SA[2.0]
    ψ = SA[deg2rad(0.0)]
    elli = EllipseConstraint(n, m, xc, yc, a, b, ψ)
    # add_constraint!(cons, elli, j:j)
    dist -= obstacle_step
    off_elli = OffsetEllipseConstraint(n, m, xc, yc, a, b, ψ, l)
    # add_constraint!(cons, off_elli, j:j)
  end

  ######## circle constraint
  xc = SA[7]
  yc = SA[0.5]
  r = SA[1.0]
  cir = CircleConstraint(n, xc, yc, r)
  # add_constraint!(cons, cir, 1:N)

  l = 2.0
  off_cir = OffsetCircleConstraint(n, m, xc, yc, r, l)
  # add_constraint!(cons, off_cir, 1:N)

  ######## goal constraint
  goal = GoalConstraint(xf)
  # add_constraint!(cons, goal, N)

  cons
end
