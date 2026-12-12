_is_finite_real(value) = value isa Real && !(value isa Bool) && isfinite(value)

const MAX_GEOMETRY_PRECISION_BITS = 16_384

function _validate_constraint_dimensions(n::Integer, m::Integer)
  !(n isa Bool) && 1 <= n <= typemax(Int) || throw(ArgumentError(
    "state dimension must be a positive integer",
  ))
  !(m isa Bool) && 0 <= m <= typemax(Int) || throw(ArgumentError(
    "control dimension must be a nonnegative integer",
  ))
  return Int(n), Int(m)
end

function _finite_float64(value, label::AbstractString)
  _is_finite_real(value) || throw(ArgumentError("$label must be a finite real value"))
  converted = Float64(value)
  isfinite(converted) || throw(ArgumentError(
    "$label must remain finite after Float64 conversion",
  ))
  return converted
end

function _validate_finite_real_values(values, label::AbstractString)
  all(_is_finite_real, values) || throw(ArgumentError(
    "$label must contain only finite non-Boolean real values",
  ))
  return nothing
end

function _floating_storage_type(collections...)
  element_types = map(eltype, collections)
  all(type -> type <: Real && type !== Bool && isconcretetype(type), element_types) ||
    throw(ArgumentError(
      "constraint arrays must have concrete, non-Boolean real element types",
    ))
  storage_type = float(promote_type(element_types...))
  storage_type <: AbstractFloat && isconcretetype(storage_type) || throw(ArgumentError(
    "constraint arrays must promote to a concrete floating-point type",
  ))
  return storage_type
end

function _validate_constraint_storage_type(::Type{T}) where {T<:AbstractFloat}
  isconcretetype(T) || throw(ArgumentError(
    "constraint storage type must be a concrete floating-point type",
  ))
  return nothing
end

function _wide_geometry_precision(values)
  required = precision(BigFloat)
  for value in values
    if value isa Integer
      required = max(required, ndigits(abs(big(value)); base = 2))
    elseif value isa Rational
      exact = big(value)
      required = max(
        required,
        ndigits(abs(numerator(exact)); base = 2) +
        ndigits(denominator(exact); base = 2),
      )
    elseif value isa BigFloat
      required = max(required, precision(value))
    end
  end
  required <= MAX_GEOMETRY_PRECISION_BITS - 64 || throw(ArgumentError(
    "geometry precision exceeds the $(MAX_GEOMETRY_PRECISION_BITS)-bit safety limit",
  ))
  return required + 64
end

function _wide_geometry_values(values)
  required = _wide_geometry_precision(values)
  return map(value -> BigFloat(value; precision = required), values)
end

function _geometric_segment_length(x1, y1, x2, y2)
  _validate_finite_real_values((x1, y1, x2, y2), "segment endpoints")
  values = promote(float(x1), float(y1), float(x2), float(y2))
  x_delta = values[3] - values[1]
  y_delta = values[4] - values[2]
  if isfinite(x_delta) && isfinite(y_delta)
    geometric_length = hypot(x_delta, y_delta)
    geometric_length > zero(geometric_length) && return geometric_length
  end

  # Build the fallback from the original values at enough precision to retain
  # adjacent exact integers/rationals. Going through Float64 or the default
  # 256-bit BigFloat first can collapse distinct endpoints.
  wide = _wide_geometry_values((x1, y1, x2, y2))
  geometric_length = hypot(wide[3] - wide[1], wide[4] - wide[2])
  isfinite(geometric_length) && geometric_length > zero(geometric_length) ||
    throw(ArgumentError("segment geometric length must be finite and positive"))
  return geometric_length
end

@inline function _signed_segment_distance(x, y, x1, y1, x2, y2, len, side::Symbol)
  # Divide the direction first.  This is algebraically equivalent to the
  # cross-product-over-length formula but avoids overflowing its numerator for
  # large, otherwise representable coordinates.
  unit_x = (x2 - x1) / len
  unit_y = (y2 - y1) / len
  query_x = x - x1
  query_y = y - y1
  value = side == :lower ? unit_x * query_y - unit_y * query_x :
          unit_y * query_x - unit_x * query_y
  isfinite(value) || throw(ArgumentError(
    "line-segment evaluation produced a non-finite signed distance",
  ))
  return value
end

function constraint_state_indices(n::Int, inds, expected::Int)
  !(n isa Bool) && n > 0 || throw(ArgumentError("state dimension must be positive"))
  length(inds) == expected || throw(DimensionMismatch(
    "constraint requires $expected state indices",
  ))
  all(index -> index isa Integer && !(index isa Bool), inds) || throw(ArgumentError(
    "constraint state indices must be integers",
  ))
  all(index -> 1 <= index <= n, inds) || throw(ArgumentError(
    "constraint state indices must lie in 1:$n",
  ))
  values = SVector{expected,Int}(inds)
  length(unique(values)) == expected || throw(ArgumentError(
    "constraint state indices must be unique",
  ))
  return values
end

function validate_segment_points(points)
  size(points, 2) == 5 || throw(DimensionMismatch(
    "segment points must have five columns (x1, y1, x2, y2, length)",
  ))
  _validate_finite_real_values(points, "segment points")
  for row in axes(points, 1)
    geometric_length = _geometric_segment_length(
      points[row, 1], points[row, 2], points[row, 3], points[row, 4],
    )
    isapprox(
      points[row, 5],
      geometric_length;
      rtol = sqrt(eps(float(one(eltype(points))))),
      atol = zero(float(geometric_length)),
    ) || throw(ArgumentError("segment length column must match its endpoints"))
  end
  return nothing
end

# Work in the obstacle-local frame before rotation. Rotating world positions
# first can lose a small separation between a vehicle and a distant obstacle.
@inline function _ellipse_local_coordinates(x, y, h, k, sn, cn, Δx=zero(x), Δy=zero(y))
  dx = (x - h) + Δx
  dy = (y - k) + Δy
  return cn * dx + sn * dy, -sn * dx + cn * dy
end

@inline function _ellipse_axis_gradient(coordinate, semiaxis)
  scaled = coordinate / semiaxis
  doubled = -2 * scaled
  return isfinite(doubled) ? doubled / semiaxis : -2 * (scaled / semiaxis)
end

struct OffsetEllipseConstraint{P,T<:AbstractFloat} <: StageConstraint
  n::Int
  m::Int
  x::SVector{P,T}
  y::SVector{P,T}
  a::SVector{P,T}
  b::SVector{P,T}
  ψ::SVector{P,T}
  l::Float64
  inds::SVector{3,Int}
  function OffsetEllipseConstraint{P,T}(
    n::Int,
    m::Int,
    xc::AbstractVector,
    yc::AbstractVector,
    a::AbstractVector,
    b::AbstractVector,
    ψ::AbstractVector,
    l::Float64,
    inds = 1:3,
  ) where {P,T}
    _validate_constraint_storage_type(T)
    _validate_constraint_dimensions(n, m)
    P > 0 || throw(ArgumentError("at least one ellipse is required"))
    length(xc) == length(yc) == length(a) == length(b) == length(ψ) == P ||
      throw(DimensionMismatch("xc, yc, a, b, and ψ must have equal lengths"))
    xc = SVector{P,T}(xc)
    yc = SVector{P,T}(yc)
    a = SVector{P,T}(a)
    b = SVector{P,T}(b)
    ψ = SVector{P,T}(ψ)
    _validate_finite_real_values(a, "ellipse axes a")
    _validate_finite_real_values(b, "ellipse axes b")
    all(>(0), a) || throw(ArgumentError("ellipse axes a must be positive"))
    all(>(0), b) || throw(ArgumentError("ellipse axes b must be positive"))
    _validate_finite_real_values(xc, "ellipse x centers")
    _validate_finite_real_values(yc, "ellipse y centers")
    _validate_finite_real_values(ψ, "ellipse rotations")
    isfinite(l) || throw(ArgumentError("ellipse offset must be finite"))
    inds = constraint_state_indices(n, inds, 3)
    new{P,T}(n, m, xc, yc, a, b, ψ, l, inds)
  end
end

function OffsetEllipseConstraint(
  n::Integer,
  m::Integer,
  xc::AbstractVector,
  yc::AbstractVector,
  a::AbstractVector,
  b::AbstractVector,
  ψ::AbstractVector,
  l::Real,
  inds = 1:3,
)
  n, m = _validate_constraint_dimensions(n, m)
  offset = _finite_float64(l, "ellipse offset")
  T = _floating_storage_type(xc, yc, a, b, ψ)
  P = length(xc)
  OffsetEllipseConstraint{P,T}(n, m, xc, yc, a, b, ψ, offset, inds)
end

@inline TO.sense(::OffsetEllipseConstraint) = Inequality()
@inline RD.state_dim(con::OffsetEllipseConstraint) = con.n
@inline RD.control_dim(con::OffsetEllipseConstraint) = con.m
@inline RD.output_dim(::OffsetEllipseConstraint{P}) where {P} = P
@inline RD.functioninputs(::OffsetEllipseConstraint) = RD.StateOnly()

function RD.evaluate(con::OffsetEllipseConstraint{P}, X::RD.DataVector) where {P}
  xc = con.x
  yc = con.y
  a = con.a
  b = con.b
  ψ = con.ψ
  R = promote_type(eltype(X), eltype(con.x), typeof(con.l))
  c = Vector{R}(undef, P)
  xi, yi, θi = con.inds
  x = X[xi]
  y = X[yi]
  θ = X[θi]
  Δx = con.l * cos(θ)
  Δy = con.l * sin(θ)
  for i = 1:P
    sn, cn = sincos(ψ[i])
    h = xc[i]
    k = yc[i]
    x′, y′ = _ellipse_local_coordinates(x, y, h, k, sn, cn, Δx, Δy)
    c[i] = -(x′ / a[i])^2 - (y′ / b[i])^2 + 1
  end
  c
end

function RD.evaluate!(con::OffsetEllipseConstraint{P}, c, X::RD.DataVector) where {P}
  xc = con.x
  yc = con.y
  a = con.a
  b = con.b
  ψ = con.ψ
  xi, yi, θi = con.inds
  x = X[xi]
  y = X[yi]
  θ = X[θi]
  Δx = con.l * cos(θ)
  Δy = con.l * sin(θ)
  for i = 1:P
    sn, cn = sincos(ψ[i])
    h = xc[i]
    k = yc[i]
    x′, y′ = _ellipse_local_coordinates(x, y, h, k, sn, cn, Δx, Δy)
    c[i] = -(x′ / a[i])^2 - (y′ / b[i])^2 + 1
  end
  return nothing
end

function RD.jacobian!(con::OffsetEllipseConstraint{P}, ∇c, c, z::RD.AbstractKnotPoint) where {P}
  fill!(∇c, zero(eltype(∇c)))
  X = RD.state(z)
  xc = con.x
  yc = con.y
  a = con.a
  b = con.b
  ψ = con.ψ
  xi, yi, θi = con.inds
  x = X[xi]
  y = X[yi]
  θ = X[θi]
  Δx = con.l * cos(θ)
  Δy = con.l * sin(θ)
  for i = 1:P
    sn, cn = sincos(ψ[i])
    h = xc[i]
    k = yc[i]
    x′, y′ = _ellipse_local_coordinates(x, y, h, k, sn, cn, Δx, Δy)
    gx = _ellipse_axis_gradient(x′, a[i])
    gy = _ellipse_axis_gradient(y′, b[i])
    ∇c[i, xi] = gx * cn - gy * sn
    ∇c[i, yi] = gx * sn + gy * cn
    dx′dθ = -cn * Δy + sn * Δx
    dy′dθ = sn * Δy + cn * Δx
    ∇c[i, θi] = gx * dx′dθ + gy * dy′dθ
  end
  return nothing
end

################################################
struct EllipseConstraint{P,T<:AbstractFloat} <: StageConstraint
  n::Int
  m::Int
  x::SVector{P,T}
  y::SVector{P,T}
  a::SVector{P,T}
  b::SVector{P,T}
  ψ::SVector{P,T}
  inds::SVector{2,Int}
  function EllipseConstraint{P,T}(
    n::Int,
    m::Int,
    xc::AbstractVector,
    yc::AbstractVector,
    a::AbstractVector,
    b::AbstractVector,
    ψ::AbstractVector,
    inds = 1:2,
  ) where {P,T}
    _validate_constraint_storage_type(T)
    _validate_constraint_dimensions(n, m)
    P > 0 || throw(ArgumentError("at least one ellipse is required"))
    length(xc) == length(yc) == length(a) == length(b) == length(ψ) == P ||
      throw(DimensionMismatch("xc, yc, a, b, and ψ must have equal lengths"))
    xc = SVector{P,T}(xc)
    yc = SVector{P,T}(yc)
    a = SVector{P,T}(a)
    b = SVector{P,T}(b)
    ψ = SVector{P,T}(ψ)
    _validate_finite_real_values(a, "ellipse axes a")
    _validate_finite_real_values(b, "ellipse axes b")
    all(>(0), a) || throw(ArgumentError("ellipse axes a must be positive"))
    all(>(0), b) || throw(ArgumentError("ellipse axes b must be positive"))
    _validate_finite_real_values(xc, "ellipse x centers")
    _validate_finite_real_values(yc, "ellipse y centers")
    _validate_finite_real_values(ψ, "ellipse rotations")
    inds = constraint_state_indices(n, inds, 2)
    new{P,T}(n, m, xc, yc, a, b, ψ, inds)
  end
end

function EllipseConstraint(
  n::Integer,
  m::Integer,
  xc::AbstractVector,
  yc::AbstractVector,
  a::AbstractVector,
  b::AbstractVector,
  ψ::AbstractVector,
  inds = 1:2,
)
  n, m = _validate_constraint_dimensions(n, m)
  T = _floating_storage_type(xc, yc, a, b, ψ)
  P = length(xc)
  EllipseConstraint{P,T}(n, m, xc, yc, a, b, ψ, inds)
end

@inline TO.sense(::EllipseConstraint) = Inequality()
@inline RD.state_dim(con::EllipseConstraint) = con.n
@inline RD.control_dim(con::EllipseConstraint) = con.m
@inline RD.output_dim(::EllipseConstraint{P}) where {P} = P
@inline RD.functioninputs(::EllipseConstraint) = RD.StateOnly()

function RD.evaluate(con::EllipseConstraint{P}, X::RD.DataVector) where {P}
  xc = con.x
  yc = con.y
  a = con.a
  b = con.b
  ψ = con.ψ
  R = promote_type(eltype(X), eltype(con.x))
  c = Vector{R}(undef, P)
  xi, yi = con.inds
  x = X[xi]
  y = X[yi]
  for i = 1:P
    sn, cn = sincos(ψ[i])
    h = xc[i]
    k = yc[i]
    x′, y′ = _ellipse_local_coordinates(x, y, h, k, sn, cn)
    c[i] = -(x′ / a[i])^2 - (y′ / b[i])^2 + 1
  end
  c
end

function RD.evaluate!(con::EllipseConstraint{P}, c, X::RD.DataVector) where {P}
  xc = con.x
  yc = con.y
  a = con.a
  b = con.b
  ψ = con.ψ
  xi, yi = con.inds
  x = X[xi]
  y = X[yi]
  for i = 1:P
    sn, cn = sincos(ψ[i])
    h = xc[i]
    k = yc[i]
    x′, y′ = _ellipse_local_coordinates(x, y, h, k, sn, cn)
    c[i] = -(x′ / a[i])^2 - (y′ / b[i])^2 + 1
  end
  return nothing
end

function RD.jacobian!(con::EllipseConstraint{P}, ∇c, c, z::RD.AbstractKnotPoint) where {P}
  fill!(∇c, zero(eltype(∇c)))
  X = RD.state(z)
  xc = con.x
  yc = con.y
  a = con.a
  b = con.b
  ψ = con.ψ
  xi, yi = con.inds
  x = X[xi]
  y = X[yi]
  for i = 1:P
    sn, cn = sincos(ψ[i])
    h = xc[i]
    k = yc[i]
    x′, y′ = _ellipse_local_coordinates(x, y, h, k, sn, cn)
    gx = _ellipse_axis_gradient(x′, a[i])
    gy = _ellipse_axis_gradient(y′, b[i])
    ∇c[i, xi] = gx * cn - gy * sn
    ∇c[i, yi] = gx * sn + gy * cn
  end
  return nothing
end

#####################################################
struct OffsetCircleConstraint{P,T<:AbstractFloat} <: StageConstraint
  n::Int
  m::Int
  x::SVector{P,T}
  y::SVector{P,T}
  radius::SVector{P,T}
  l::Float64
  inds::SVector{3,Int}
  function OffsetCircleConstraint{P,T}(
    n::Int,
    m::Int,
    xc::AbstractVector,
    yc::AbstractVector,
    radius::AbstractVector,
    l::Float64,
    inds = 1:3,
  ) where {P,T}
    _validate_constraint_storage_type(T)
    _validate_constraint_dimensions(n, m)
    P > 0 || throw(ArgumentError("at least one circle is required"))
    length(xc) == length(yc) == length(radius) == P ||
      throw(DimensionMismatch("xc, yc, and radius must have equal lengths"))
    xc = SVector{P,T}(xc)
    yc = SVector{P,T}(yc)
    radius = SVector{P,T}(radius)
    _validate_finite_real_values(radius, "circle radii")
    all(>(0), radius) || throw(ArgumentError("circle radii must be positive"))
    _validate_finite_real_values(xc, "circle x centers")
    _validate_finite_real_values(yc, "circle y centers")
    isfinite(l) || throw(ArgumentError("circle offset must be finite"))
    inds = constraint_state_indices(n, inds, 3)
    new{P,T}(n, m, xc, yc, radius, l, inds)
  end
end

function OffsetCircleConstraint(
  n::Integer,
  m::Integer,
  xc::AbstractVector,
  yc::AbstractVector,
  radius::AbstractVector,
  l::Real,
  inds = 1:3,
)
  n, m = _validate_constraint_dimensions(n, m)
  offset = _finite_float64(l, "circle offset")
  T = _floating_storage_type(xc, yc, radius)
  P = length(xc)
  OffsetCircleConstraint{P,T}(n, m, xc, yc, radius, offset, inds)
end

@inline TO.sense(::OffsetCircleConstraint) = Inequality()
@inline RD.state_dim(con::OffsetCircleConstraint) = con.n
@inline RD.control_dim(con::OffsetCircleConstraint) = con.m
@inline RD.output_dim(::OffsetCircleConstraint{P}) where {P} = P
@inline RD.functioninputs(::OffsetCircleConstraint) = RD.StateOnly()

function RD.evaluate(con::OffsetCircleConstraint, X::RD.DataVector)
  xc = con.x
  yc = con.y
  r = con.radius
  xi, yi, θi = con.inds
  x = X[xi]
  y = X[yi]
  θ = X[θi]
  l = con.l
  -(x + l * cos(θ) .- xc) .^ 2 - (y + l * sin(θ) .- yc) .^ 2 + r .^ 2
end

function RD.evaluate!(con::OffsetCircleConstraint{P}, c, X::RD.DataVector) where {P}
  xc = con.x
  yc = con.y
  r = con.radius
  xi, yi, θi = con.inds
  x = X[xi]
  y = X[yi]
  θ = X[θi]
  l = con.l
  for i = 1:P
    c[i] = -(x + l * cos(θ) - xc[i])^2 - (y + l * sin(θ) - yc[i])^2 + r[i]^2
  end
  return nothing
end

function RD.jacobian!(con::OffsetCircleConstraint{P}, ∇c, c, z::RD.AbstractKnotPoint) where {P}
  fill!(∇c, zero(eltype(∇c)))
  X = RD.state(z)
  xc = con.x
  yc = con.y
  xi, yi, θi = con.inds
  x = X[xi]
  y = X[yi]
  θ = X[θi]
  l = con.l
  s, c = sincos(θ)
  for i = 1:P
    ∇c[i, xi] = -2 * (x + l * c - xc[i])
    ∇c[i, yi] = -2 * (y + l * s - yc[i])
    ∇c[i, θi] = l * dot((∇c[i, xi], ∇c[i, yi]), (-s, c))
  end
  return nothing
end
#########################################################
struct OffsetLineSegmentConstraint{P,W,T<:AbstractFloat} <: StageConstraint
  n::Int
  m::Int
  points::SizedMatrix{P,W,T,2,Matrix{T}}
  l::Float64
  inds::SVector{3,Int}
  dist::Float64
  side::Symbol
  function OffsetLineSegmentConstraint{P,W,T}(
    n::Int,
    m::Int,
    points::StaticMatrix{P,W,T},
    l::Float64,
    inds = 1:3;
    dist = 1.1,
    side::Symbol = :lower,
  ) where {P,W,T}
    _validate_constraint_storage_type(T)
    _validate_constraint_dimensions(n, m)
    P > 0 || throw(ArgumentError("at least one line segment is required"))
    W == 5 || throw(DimensionMismatch(
      "segment points must have five columns (x1, y1, x2, y2, length)",
    ))
    validate_segment_points(points)
    side ∈ (:lower, :upper) || throw(ArgumentError("side must be :lower or :upper"))
    offset = _finite_float64(l, "segment offset")
    distance = _finite_float64(dist, "segment distance")
    inds = constraint_state_indices(n, inds, 3)
    new{P,W,T}(n, m, points, offset, inds, distance, side)
  end
end

function OffsetLineSegmentConstraint(
  n::Integer,
  m::Integer,
  points::AbstractMatrix,
  l::Real,
  inds = 1:3;
  dist = 1.0,
  side = :lower,
)
  n, m = _validate_constraint_dimensions(n, m)
  size(points, 2) == 5 || throw(DimensionMismatch(
    "segment points must have five columns (x1, y1, x2, y2, length)",
  ))
  side ∈ (:lower, :upper) || throw(ArgumentError("side must be :lower or :upper"))
  offset = _finite_float64(l, "segment offset")
  distance = _finite_float64(dist, "segment distance")
  p, q = size(points)
  T = _floating_storage_type(points)
  points = SizedMatrix{p,q,T}(points)
  OffsetLineSegmentConstraint{p,q,T}(
    n, m, points, offset, inds, dist = distance, side = side,
  )
end

@inline TO.sense(::OffsetLineSegmentConstraint) = Inequality()
@inline RD.output_dim(::OffsetLineSegmentConstraint{P}) where {P} = P
@inline RD.state_dim(con::OffsetLineSegmentConstraint) = con.n
@inline RD.control_dim(con::OffsetLineSegmentConstraint) = con.m
RD.functioninputs(::OffsetLineSegmentConstraint) = RD.StateOnly()

function RD.evaluate(con::OffsetLineSegmentConstraint, X::RD.DataVector)
  x, y, θ = X[con.inds]
  x0 = x + con.l * cos(θ)
  y0 = y + con.l * sin(θ)
  R = promote_type(eltype(X), eltype(con.points), typeof(con.l))
  values = Vector{R}(undef, RD.output_dim(con))
  for i in eachindex(values)
    values[i] = _signed_segment_distance(
      x0, y0, con.points[i, 1], con.points[i, 2], con.points[i, 3],
      con.points[i, 4], con.points[i, 5], con.side,
    ) + con.dist
  end
  return values
end

function RD.evaluate!(con::OffsetLineSegmentConstraint{P}, c, X::RD.DataVector) where {P}
  x, y, θ = X[con.inds]
  x0 = x + con.l * cos(θ)
  y0 = y + con.l * sin(θ)
  for i = 1:P
    x1 = con.points[i, 1]
    y1 = con.points[i, 2]
    x2 = con.points[i, 3]
    y2 = con.points[i, 4]
    len = con.points[i, 5]
    c[i] = _signed_segment_distance(x0, y0, x1, y1, x2, y2, len, con.side) +
           con.dist
  end
  return nothing
end

function RD.jacobian!(con::OffsetLineSegmentConstraint{P}, ∇c, c, z::RD.AbstractKnotPoint) where {P}
  fill!(∇c, zero(eltype(∇c)))
  l = con.l
  θ = z[con.inds[end]]
  x1 = con.points[:, 1]
  y1 = con.points[:, 2]
  x2 = con.points[:, 3]
  y2 = con.points[:, 4]
  len = con.points[:, 5]
  if con.side == :lower
    @. ∇c[:, con.inds[1]] = (y1 - y2) / len
    @. ∇c[:, con.inds[2]] = (x2 - x1) / len
    @. ∇c[:, con.inds[3]] = l * ((x2 - x1) * cos(θ) + (y2 - y1) * sin(θ)) / len
  else
    @. ∇c[:, con.inds[1]] = (y2 - y1) / len
    @. ∇c[:, con.inds[2]] = (x1 - x2) / len
    @. ∇c[:, con.inds[3]] = l * ((x1 - x2) * cos(θ) + (y1 - y2) * sin(θ)) / len
  end

  return nothing
end

#########################################################
struct LineSegmentConstraint{P,W,T<:AbstractFloat} <: StageConstraint
  n::Int
  m::Int
  points::SizedMatrix{P,W,T,2,Matrix{T}}
  dist::Float64
  inds::SVector{2,Int}
  side::Symbol
  function LineSegmentConstraint{P,W,T}(
    n::Int,
    m::Int,
    points::StaticMatrix{P,W,T},
    inds = 1:2;
    dist = 1.1,
    side::Symbol = :lower,
  ) where {P,W,T}
    _validate_constraint_storage_type(T)
    _validate_constraint_dimensions(n, m)
    P > 0 || throw(ArgumentError("at least one line segment is required"))
    W == 5 || throw(DimensionMismatch(
      "segment points must have five columns (x1, y1, x2, y2, length)",
    ))
    validate_segment_points(points)
    side ∈ (:lower, :upper) || throw(ArgumentError("side must be :lower or :upper"))
    distance = _finite_float64(dist, "segment distance")
    inds = constraint_state_indices(n, inds, 2)
    new{P,W,T}(n, m, points, distance, inds, side)
  end
end

function LineSegmentConstraint(
  n::Integer,
  m::Integer,
  points::AbstractMatrix,
  inds = 1:2;
  dist = 1.0,
  side = :lower,
)
  n, m = _validate_constraint_dimensions(n, m)
  size(points, 2) == 5 || throw(DimensionMismatch(
    "segment points must have five columns (x1, y1, x2, y2, length)",
  ))
  side ∈ (:lower, :upper) || throw(ArgumentError("side must be :lower or :upper"))
  distance = _finite_float64(dist, "segment distance")
  p, q = size(points)
  T = _floating_storage_type(points)
  points = SizedMatrix{p,q,T}(points)
  LineSegmentConstraint{p,q,T}(n, m, points, inds, dist = distance, side = side)
end

@inline TO.sense(::LineSegmentConstraint) = Inequality()
@inline RD.output_dim(::LineSegmentConstraint{P}) where {P} = P
@inline RD.state_dim(con::LineSegmentConstraint) = con.n
@inline RD.control_dim(con::LineSegmentConstraint) = con.m
RD.functioninputs(::LineSegmentConstraint) = RD.StateOnly()

function RD.evaluate(con::LineSegmentConstraint, X::RD.DataVector)
  x, y = X[con.inds]
  R = promote_type(eltype(X), eltype(con.points), typeof(con.dist))
  values = Vector{R}(undef, RD.output_dim(con))
  for i in eachindex(values)
    values[i] = _signed_segment_distance(
      x, y, con.points[i, 1], con.points[i, 2], con.points[i, 3],
      con.points[i, 4], con.points[i, 5], con.side,
    ) + con.dist
  end
  return values
end

function RD.evaluate!(con::LineSegmentConstraint{P}, c, X::RD.DataVector) where {P}
  x, y = X[con.inds]
  for i = 1:P
    x1 = con.points[i, 1]
    y1 = con.points[i, 2]
    x2 = con.points[i, 3]
    y2 = con.points[i, 4]
    len = con.points[i, 5]
    c[i] = _signed_segment_distance(x, y, x1, y1, x2, y2, len, con.side) +
           con.dist
  end
  return nothing
end

function RD.jacobian!(con::LineSegmentConstraint{P}, ∇c, c, z::RD.AbstractKnotPoint) where {P}
  fill!(∇c, zero(eltype(∇c)))
  x1 = con.points[:, 1]
  y1 = con.points[:, 2]
  x2 = con.points[:, 3]
  y2 = con.points[:, 4]
  len = con.points[:, 5]
  if con.side == :lower
    @. ∇c[:, con.inds[1]] = (y1 - y2) / len
    @. ∇c[:, con.inds[2]] = (x2 - x1) / len
  else
    @. ∇c[:, con.inds[1]] = (y2 - y1) / len
    @. ∇c[:, con.inds[2]] = (x1 - x2) / len
  end

  return nothing
end

#########################################################
struct OffsetLinearConstraint{S,P,W,T<:AbstractFloat} <: StageConstraint
  n::Int
  m::Int
  A::SizedMatrix{P,W,T,2,Matrix{T}}
  b::SVector{P,T}
  sense::S
  l::Float64
  inds::SVector{3,Int}
  function OffsetLinearConstraint{S,P,W,T}(
    n::Int,
    m::Int,
    A::StaticMatrix{P,W,T},
    b::StaticVector{P,T},
    sense::S,
    l::Float64,
    inds = 1:3,
  ) where {S<:ConstraintSense,P,W,T}
    _validate_constraint_storage_type(T)
    _validate_constraint_dimensions(n, m)
    P > 0 || throw(ArgumentError("at least one linear constraint row is required"))
    size(A, 1) == length(b) == P || throw(DimensionMismatch(
      "A rows and b length must be equal",
    ))
    W == 2 || throw(DimensionMismatch("A must have exactly two columns"))
    _validate_finite_real_values(A, "linear matrix A")
    _validate_finite_real_values(b, "linear vector b")
    offset = _finite_float64(l, "linear constraint offset")
    inds = constraint_state_indices(n, inds, 3)
    new{S,P,W,T}(n, m, A, b, sense, offset, inds)
  end
end

function OffsetLinearConstraint(
  n::Integer,
  m::Integer,
  A::AbstractMatrix,
  b::AbstractVector,
  sense::S,
  l::Real,
  inds = 1:3,
) where {S<:ConstraintSense}
  n, m = _validate_constraint_dimensions(n, m)
  size(A, 1) == length(b) || throw(DimensionMismatch(
    "A rows and b length must be equal",
  ))
  size(A, 2) == 2 || throw(DimensionMismatch("A must have exactly two columns"))
  _validate_finite_real_values(A, "linear matrix A")
  _validate_finite_real_values(b, "linear vector b")
  offset = _finite_float64(l, "linear constraint offset")
  p, q = size(A)
  T = _floating_storage_type(A, b)
  A = SizedMatrix{p,q,T}(A)
  b = SVector{p,T}(b)
  OffsetLinearConstraint{S,p,q,T}(n, m, A, b, sense, offset, inds)
end

Base.copy(con::OffsetLinearConstraint) = OffsetLinearConstraint(
  con.n,
  con.m,
  copy(con.A),
  copy(con.b),
  con.sense,
  con.l,
  con.inds,
)

@inline TO.sense(con::OffsetLinearConstraint) = con.sense
@inline RD.output_dim(::OffsetLinearConstraint{<:Any,P}) where {P} = P
@inline RD.state_dim(con::OffsetLinearConstraint) = con.n
@inline RD.control_dim(con::OffsetLinearConstraint) = con.m
RD.functioninputs(::OffsetLinearConstraint) = RD.StateOnly()

function RD.evaluate(con::OffsetLinearConstraint{S,P}, X::RD.DataVector) where {S,P}
  A = con.A
  b = con.b
  l = con.l
  x, y, θ = X[con.inds]
  x0 = x + l * cos(θ)
  y0 = y + l * sin(θ)
  R = promote_type(eltype(X), eltype(con.A), typeof(con.l))
  c = Vector{R}(undef, P)
  for i = 1:P
    c[i] = dot(A[i, 1:2], (x0, y0))
  end
  c .-= b
end

function RD.evaluate!(con::OffsetLinearConstraint{<:Any,P}, c, X::RD.DataVector) where {P}
  A = con.A
  b = con.b
  l = con.l
  x, y, θ = X[con.inds]
  x0 = x + l * cos(θ)
  y0 = y + l * sin(θ)
  for i = 1:P
    c[i] = dot(A[i, 1:2], (x0, y0))
  end
  c .-= b
  return nothing
end

function RD.jacobian!(
  con::OffsetLinearConstraint{<:Any,P},
  ∇c,
  c,
  z::RD.AbstractKnotPoint,
) where {P}
  fill!(∇c, zero(eltype(∇c)))
  X = RD.state(z)
  A = con.A
  l = con.l
  xi, yi, θi = con.inds
  θ = X[θi]
  s, c = sincos(θ)
  for i = 1:P
    ∇c[i, xi] = A[i, 1]
    ∇c[i, yi] = A[i, 2]
    ∇c[i, θi] = l * dot(A[i, 1:2], (-s, c))
  end
  return nothing
end
