
RD.@autodiff struct MyBicycleModel <: RD.ContinuousDynamics
  ref::Symbol
  L::Float64
  lr::Float64
  function MyBicycleModel(; ref = :rear, L::Real = 2.7, lr::Real = 1.5)
    ref isa Symbol || throw(ArgumentError("ref must be a Symbol"))
    ref ∈ (:cg, :front, :rear) || throw(ArgumentError(
      "ref must be one of :cg, :front, or :rear",
    ))
    !(L isa Bool) && !(lr isa Bool) || throw(ArgumentError(
      "wheelbase parameters must be non-Boolean real values",
    ))
    wheelbase = Float64(L)
    rear_to_cg = Float64(lr)
    isfinite(wheelbase) && wheelbase > 0 || throw(ArgumentError(
      "wheelbase L must be finite and positive after Float64 conversion",
    ))
    isfinite(rear_to_cg) && 0 <= rear_to_cg < wheelbase || throw(ArgumentError(
      "rear-to-CG distance lr must be finite and satisfy 0 <= lr < L",
    ))
    new(ref, wheelbase, rear_to_cg)
  end
end

"""Front axle distance from CG: `L - lr` (also `front_to_cg`)."""
front_overhang(m::MyBicycleModel) = m.L - m.lr
front_to_cg(m::MyBicycleModel) = front_overhang(m)
wheelbase(m::MyBicycleModel) = m.L
rear_to_cg(m::MyBicycleModel) = m.lr

"""
Bicycle kinematic sideslip at the CG reference:

`β = atan((lr / L) * tan(δ))`.

For `:rear` / `:front` reference frames the planar model does not apply this
β to the heading; callers still use it when converting CG quantities.
"""
function sideslip_angle(m::MyBicycleModel, δ::Real)
  !(δ isa Bool) || throw(ArgumentError("steer angle must be a non-Boolean real"))
  δf = float(δ)
  isfinite(δf) || throw(ArgumentError("steer angle must be finite"))
  return atan((m.lr / m.L) * tan(δf))
end

"""
Instantaneous path curvature `κ = ω / v` of the kinematic bicycle at steer `δ`
(independent of speed).  At `δ = 0` the result is `0`.
"""
function path_curvature(m::MyBicycleModel, δ::Real)
  !(δ isa Bool) || throw(ArgumentError("steer angle must be a non-Boolean real"))
  δf = float(δ)
  isfinite(δf) || throw(ArgumentError("steer angle must be finite"))
  if m.ref == :rear
    return tan(δf) / m.L
  elseif m.ref == :cg
    β = sideslip_angle(m, δf)
    return cos(β) * tan(δf) / m.L
  else  # :front
    return sin(δf) / m.L
  end
end

"""
Signed turning radius `1/κ`.  Returns `±Inf` when `|κ|` is below `atol`
(straight-line motion).
"""
function turning_radius(m::MyBicycleModel, δ::Real; atol::Real = 1e-12)
  atol >= 0 || throw(ArgumentError("atol must be nonnegative"))
  κ = path_curvature(m, δ)
  abs(κ) <= atol && return copysign(Inf, κ == 0 ? one(κ) : κ)
  return 1 / κ
end

"""
    yaw_rate(model, v, δ) -> ω

Instantaneous yaw rate `ω = v · κ(δ)` of the kinematic bicycle (same formula
as the heading channel of [`RobotDynamics.dynamics`](@ref)).  Speed may be
negative (reverse); boolean inputs are rejected.
"""
function yaw_rate(m::MyBicycleModel, v::Real, δ::Real)
  !(v isa Bool) || throw(ArgumentError("speed must be a non-Boolean real"))
  vf = float(v)
  isfinite(vf) || throw(ArgumentError("speed must be finite"))
  return vf * path_curvature(m, δ)
end

"""
    steer_for_yaw_rate(model, v, ω) -> δ

Invert [`yaw_rate`](@ref): steer realizing yaw rate `ω` at speed `v` via
`κ = ω / v` and [`steer_for_curvature`](@ref).  Requires `|v| > 0`.
"""
function steer_for_yaw_rate(m::MyBicycleModel, v::Real, ω::Real)
  !(v isa Bool) || throw(ArgumentError("speed must be a non-Boolean real"))
  !(ω isa Bool) || throw(ArgumentError("yaw rate must be a non-Boolean real"))
  vf = float(v)
  ωf = float(ω)
  isfinite(vf) || throw(ArgumentError("speed must be finite"))
  isfinite(ωf) || throw(ArgumentError("yaw rate must be finite"))
  abs(vf) > 0 || throw(ArgumentError("speed must be nonzero to invert yaw rate"))
  return steer_for_curvature(m, ωf / vf)
end

"""
    steer_for_curvature(model, κ) -> δ

Invert [`path_curvature`](@ref): steer angle that realizes path curvature `κ`
in the model's reference frame.

* `:rear` — `δ = atan(κ · L)`
* `:front` — `δ = asin(κ · L)` when `|κ · L| ≤ 1`
* `:cg` — closed form from `κ = cos(β) tan(δ) / L` with `β = atan((lr/L) tan(δ))`

Throws when the curvature is unreachable (front axle `|κ L| > 1`, or CG
`|κ lr| ≥ 1`).
"""
function steer_for_curvature(m::MyBicycleModel, κ::Real)
  !(κ isa Bool) || throw(ArgumentError("curvature must be a non-Boolean real"))
  κf = float(κ)
  isfinite(κf) || throw(ArgumentError("curvature must be finite"))
  if m.ref == :rear
    return atan(κf * m.L)
  elseif m.ref == :front
    arg = κf * m.L
    abs(arg) <= 1 || throw(ArgumentError(
      "front-ref curvature unreachable: |κ·L| = $(abs(arg)) > 1",
    ))
    return asin(arg)
  else  # :cg
    # κ L = u / √(1 + γ² u²), u = tan(δ), γ = lr/L
    # → u² = (κ L)² / (1 − γ² (κ L)²)
    γ = m.lr / m.L
    kL = κf * m.L
    denom = 1 - (γ * kL)^2
    denom > 0 || throw(ArgumentError(
      "CG-ref curvature unreachable: |κ·lr| = $(abs(κf * m.lr)) ≥ 1",
    ))
    u = copysign(sqrt(kL^2 / denom), kL)
    return atan(u)
  end
end

"""
    course_angle(model, θ, δ) -> ψ

Instantaneous velocity heading used by the planar kinematics:

* `:rear` — `ψ = θ`
* `:cg` — `ψ = θ + β(δ)` with [`sideslip_angle`](@ref)
* `:front` — `ψ = θ + δ`

Matches the `sincos` argument in [`RobotDynamics.dynamics`](@ref).
"""
function course_angle(m::MyBicycleModel, θ::Real, δ::Real)
  !(θ isa Bool) || throw(ArgumentError("heading must be a non-Boolean real"))
  !(δ isa Bool) || throw(ArgumentError("steer angle must be a non-Boolean real"))
  θf = float(θ)
  δf = float(δ)
  isfinite(θf) || throw(ArgumentError("heading must be finite"))
  isfinite(δf) || throw(ArgumentError("steer angle must be finite"))
  if m.ref == :rear
    return θf
  elseif m.ref == :cg
    return θf + sideslip_angle(m, δf)
  else  # :front
    return θf + δf
  end
end

"""
    lateral_acceleration(model, v, δ) -> a_y

Centripetal lateral acceleration `a_y = v² · κ(δ)` in the body/path frame
of the kinematic bicycle (independent of heading).
"""
function lateral_acceleration(m::MyBicycleModel, v::Real, δ::Real)
  !(v isa Bool) || throw(ArgumentError("speed must be a non-Boolean real"))
  vf = float(v)
  isfinite(vf) || throw(ArgumentError("speed must be finite"))
  return vf * vf * path_curvature(m, δ)
end

"""
    steer_for_lateral_acceleration(model, v, a_y) -> δ

Invert [`lateral_acceleration`](@ref): steer realizing centripetal `a_y` at
speed `v` via `κ = a_y / v²` and [`steer_for_curvature`](@ref).  Requires
`|v| > 0`.
"""
function steer_for_lateral_acceleration(m::MyBicycleModel, v::Real, a_y::Real)
  !(v isa Bool) || throw(ArgumentError("speed must be a non-Boolean real"))
  !(a_y isa Bool) || throw(ArgumentError("lateral acceleration must be a non-Boolean real"))
  vf = float(v)
  ay = float(a_y)
  isfinite(vf) || throw(ArgumentError("speed must be finite"))
  isfinite(ay) || throw(ArgumentError("lateral acceleration must be finite"))
  abs(vf) > 0 || throw(ArgumentError("speed must be nonzero to invert lateral acceleration"))
  return steer_for_curvature(m, ay / (vf * vf))
end

"""
    max_speed_for_lateral_acceleration(model, δ, a_y_max) -> v_max

Largest nonnegative speed whose centripetal `|a_y| = v²·|κ(δ)|` does not
exceed `|a_y_max|`.  Returns `+Inf` when `|κ|` is below `atol` (straight-line
steer).  Requires `a_y_max` finite; uses absolute value so the bound is a
comfort / tire budget magnitude.
"""
function max_speed_for_lateral_acceleration(
    m::MyBicycleModel,
    δ::Real,
    a_y_max::Real;
    atol::Real = 1e-12,
)
  !(a_y_max isa Bool) || throw(ArgumentError("lateral acceleration must be a non-Boolean real"))
  ay = float(a_y_max)
  isfinite(ay) || throw(ArgumentError("lateral acceleration must be finite"))
  atol_f = float(atol)
  atol_f >= 0 || throw(ArgumentError("atol must be nonnegative"))
  κ = path_curvature(m, δ)
  absκ = abs(κ)
  absκ <= atol_f && return oftype(float(κ), Inf)
  return sqrt(abs(ay) / absκ)
end

"""
    min_turning_radius_for_speed(model, v, a_y_max) -> R_min

Smallest nonnegative turning radius compatible with speed `v` under a
lateral-acceleration budget `|a_y| ≤ |a_y_max|`: `R = v² / |a_y_max|`.
Returns `+Inf` when the budget is zero.  (`model` is unused; kept for API
symmetry with other bicycle helpers.)
"""
function min_turning_radius_for_speed(::MyBicycleModel, v::Real, a_y_max::Real)
  !(v isa Bool) || throw(ArgumentError("speed must be a non-Boolean real"))
  !(a_y_max isa Bool) || throw(ArgumentError("lateral acceleration must be a non-Boolean real"))
  vf = float(v)
  ay = float(a_y_max)
  isfinite(vf) || throw(ArgumentError("speed must be finite"))
  isfinite(ay) || throw(ArgumentError("lateral acceleration must be finite"))
  abs_ay = abs(ay)
  abs_ay == 0 && return oftype(vf, Inf)
  return (vf * vf) / abs_ay
end

const MAX_BICYCLE_HORIZON = 1_000_000

function _validated_bicycle_horizon(N, tf)
  N isa Integer && !(N isa Bool) && 2 <= N <= MAX_BICYCLE_HORIZON || throw(ArgumentError(
    "horizon N must be an integer in 2:$MAX_BICYCLE_HORIZON",
  ))
  final_time = tf isa Real && !(tf isa Bool) ? Float64(tf) : NaN
  isfinite(final_time) && final_time > 0 || throw(ArgumentError(
    "horizon tf must be finite and positive after Float64 conversion",
  ))
  count = Int(N)
  step = final_time / (count - 1)
  isfinite(step) && step > 0 || throw(ArgumentError(
    "horizon tf must produce a finite positive Float64 time step",
  ))
  return count, final_time, step
end

body = quote
  da = u[1]
  ϕ = u[2]

  θ = x[3]
  δ = x[4]
  v = x[5]
  a = x[6]
  if model.ref == :cg
    β = atan((model.lr / model.L) * tan(δ))
    s, c = sincos(θ + β)
    ω = v * cos(β) * tan(δ) / model.L
  elseif model.ref == :rear
    s, c = sincos(θ)
    ω = v * tan(δ) / model.L
  elseif model.ref == :front
    s, c = sincos(θ + δ)
    ω = v * sin(δ) / model.L
  end
  ẋ = v * c
  ẏ = v * s
end

@eval function RD.dynamics(model::MyBicycleModel, x, u)
  $body
  return SA[ẋ, ẏ, ω, ϕ, a, da]
end
@eval function RD.dynamics!(model::MyBicycleModel, xdot, x, u)
  $body
  xdot[1] = ẋ
  xdot[2] = ẏ
  xdot[3] = ω
  xdot[4] = ϕ
  xdot[5] = a
  xdot[6] = da
  return nothing
end
RD.state_dim(::MyBicycleModel) = 6
RD.control_dim(::MyBicycleModel) = 2

function _validate_bicycle_state(state, label::AbstractString)
  state isa Union{AbstractVector,Tuple} || throw(DimensionMismatch(
    "$label must be a length-6 vector",
  ))
  length(state) == 6 || throw(DimensionMismatch("$label must have length 6"))
  all(value -> value isa Real && !(value isa Bool) && isfinite(value), state) || throw(ArgumentError(
    "$label must contain only finite non-Boolean real values",
  ))
  converted = SVector{6,Float64}(state)
  all(isfinite, converted) || throw(ArgumentError(
    "$label must remain finite after Float64 conversion",
  ))
  return converted
end

function _validate_trajectory_states(X, N::Integer, n::Integer; allow_empty::Bool = true)
  if isempty(X)
    allow_empty && return SVector{n,Float64}[]
    throw(DimensionMismatch("a trajectory with $N states is required"))
  end
  length(X) == N || throw(DimensionMismatch("trajectory must contain exactly $N states"))
  converted = SVector{n,Float64}[]
  sizehint!(converted, N)
  for state in X
    state isa Union{AbstractVector,Tuple} || throw(DimensionMismatch(
      "each trajectory state must be a vector",
    ))
    length(state) == n || throw(DimensionMismatch("each trajectory state must have length $n"))
    all(value -> value isa Real && !(value isa Bool) && isfinite(value), state) || throw(ArgumentError(
      "trajectory states must contain only finite non-Boolean real values",
    ))
    stored = SVector{n,Float64}(state)
    all(isfinite, stored) || throw(ArgumentError(
      "trajectory states must remain finite after Float64 conversion",
    ))
    push!(converted, stored)
  end
  return converted
end

function _validate_initial_controls(controls, N::Integer)
  controls isa Union{AbstractVector,Tuple} || throw(DimensionMismatch(
    "initial controls must be a vector or trajectory of vectors",
  ))
  if length(controls) == 2 && all(value -> value isa Real, controls)
    all(value -> !(value isa Bool) && isfinite(value), controls) || throw(ArgumentError(
      "initial control must contain only finite non-Boolean values",
    ))
    stored = SVector{2,Float64}(controls)
    all(isfinite, stored) || throw(ArgumentError(
      "initial control must remain finite after Float64 conversion",
    ))
    return stored
  end
  length(controls) == N - 1 || throw(DimensionMismatch(
    "initial controls must be one length-2 control or a trajectory of $(N - 1) controls",
  ))
  converted = SVector{2,Float64}[]
  sizehint!(converted, N - 1)
  for control in controls
    control isa Union{AbstractVector,Tuple} || throw(DimensionMismatch(
      "each initial control must be a vector",
    ))
    length(control) == 2 || throw(DimensionMismatch("each initial control must have length 2"))
    all(value -> value isa Real && !(value isa Bool) && isfinite(value), control) || throw(ArgumentError(
      "initial controls must contain only finite non-Boolean real values",
    ))
    stored = SVector{2,Float64}(control)
    all(isfinite, stored) || throw(ArgumentError(
      "initial controls must remain finite after Float64 conversion",
    ))
    push!(converted, stored)
  end
  return converted
end

function BicycleCar(
  x0,
  xf,
  N,
  tf,
  ;
  constrained::Bool = false,
  i::Integer = 1,
  ref = :cg,
  X0 = SA_F64[],
  U0 = SA_F64[0, 0],
)
  x0 = _validate_bicycle_state(x0, "initial state")
  xf = _validate_bicycle_state(xf, "goal state")
  N, final_time, _ = _validated_bicycle_horizon(N, tf)
  !(i isa Bool) && 1 <= i <= typemax(Int) || throw(ArgumentError(
    "iteration i must be a positive platform integer",
  ))
  tf = final_time
  i = Int(i)
  X0 = _validate_trajectory_states(X0, N, 6; allow_empty = !constrained)
  U0 = _validate_initial_controls(U0, N)
  ref isa Symbol || throw(ArgumentError("ref must be a Symbol"))

  # 1. define model dynamics
  model = MyBicycleModel(; ref = ref)

  # 2. define solver options
  opts = SolverOptions(
    penalty_initial = 1e4,
    verbose = 0,
    cost_tolerance_intermediate = 1e-1,
    projected_newton = false
  )

  # 3. define Q, R matrix
  # x, y, theta, delta, v, a
  Q = Diagonal(SA_F64[10, 10, 50, 1, 1, 1])
  # jerk, phi
  ρ = 1.0
  R = ρ * Diagonal(SA_F64[1, 1])
  Qf = Diagonal(SA_F64[10, 10, 60, 1, 1, 1])
  obj = LQRObjective(Q, R, Qf, xf, N)

  # 4. define problem
  if constrained
    n, m = size(model)
    cons = generate_constraints(n, m, N, tf, xf, i = i, X0 = X0)
    prob = Problem(model, obj, x0, tf, xf = xf, constraints = cons)
  else
    prob = Problem(model, obj, x0, tf, xf = xf)
  end

  # 5. init, can use warm start here
  initial_controls!(prob, U0)
  if !isempty(X0)
    initial_states!(prob, X0)
  else
    rollout!(prob)
  end

  return prob, opts
end
