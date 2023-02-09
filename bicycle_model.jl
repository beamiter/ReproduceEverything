RD.@autodiff struct MyBicycleModel5 <: RD.ContinuousDynamics
  ref::Symbol
  L::Float64
  lr::Float64
  function MyBicycleModel5(; ref::Symbol = :rear, L::Real = 2.7, lr::Real = 1.5)
    @assert ref ∈ (:cg, :front, :rear)
    @assert L > 0 "($L) must be greater than 0"
    @assert L > lr "($L) must be greater than ($lr)"
    new(ref, L, lr)
  end
end

body = quote
  a = u[1]
  ϕ = u[2]

  θ = x[3]
  δ = x[4]
  v = x[5]
  if model.ref == :cg
    β = atan(model.lr * δ, model.L)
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

@eval function RD.dynamics(model::MyBicycleModel5, x, u)
  $body
  return SA[ẋ, ẏ, ω, ϕ, a]
end
@eval function RD.dynamics!(model::MyBicycleModel5, xdot, x, u)
  $body
  xdot[1] = ẋ
  xdot[2] = ẏ
  xdot[3] = ω
  xdot[4] = ϕ
  xdot[5] = a
  return nothing
end
RD.state_dim(::MyBicycleModel5) = 5
RD.control_dim(::MyBicycleModel5) = 2

RD.@autodiff struct MyBicycleModel6 <: RD.ContinuousDynamics
  ref::Symbol
  L::Float64
  lr::Float64
  function MyBicycleModel6(; ref::Symbol = :rear, L::Real = 2.7, lr::Real = 1.5)
    @assert ref ∈ (:cg, :front, :rear)
    @assert L > 0 "($L) must be greater than 0"
    @assert L > lr "($L) must be greater than ($lr)"
    new(ref, L, lr)
  end
end

body = quote
  da = u[1]
  ϕ = u[2]

  θ = x[3]
  δ = x[4]
  v = x[5]
  a = x[6]
  if model.ref == :cg
    β = atan(model.lr * δ, model.L)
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

@eval function RD.dynamics(model::MyBicycleModel6, x, u)
  $body
  return SA[ẋ, ẏ, ω, ϕ, a, da]
end
@eval function RD.dynamics!(model::MyBicycleModel6, xdot, x, u)
  $body
  xdot[1] = ẋ
  xdot[2] = ẏ
  xdot[3] = ω
  xdot[4] = ϕ
  xdot[5] = a
  xdot[6] = da
  return nothing
end
RD.state_dim(::MyBicycleModel6) = 6
RD.control_dim(::MyBicycleModel6) = 2

function BicycleCar(
  x0,
  xf,
  N,
  tf,
  ;
  i = 1,
  ref = :cg,
  X0 = nothing,
  U0 = nothing,
  XX = nothing,
  UU = nothing,
  warm_start::Bool = true,
)
  # 1. define model dynamics
  model = MyBicycleModel5(; ref = ref, L = 2.99, lr = 1.0)

  # 2. define solver options
  opts = SolverOptions(
    penalty_initial = 1e4,
    verbose = 0,
    cost_tolerance_intermediate = 1e-1,
    projected_newton = false,
  )

  # 3. define Q, R matrix
  # x, y, theta, delta, v, a
  Q = Diagonal(SA_F64[10, 10, 50, 1, 1])
  # jerk, phi
  ρ = 1.0
  R = ρ * Diagonal(SA_F64[1, 1])
  Qf = Diagonal(SA_F64[10, 10, 60, 1, 1])
  obj = LQRObjective(Q, R, Qf, xf, N)

  # 4. define problem
  n, m = size(model)
  cons = generate_constraints(n, m, N, tf, xf, i = i, X0 = X0, warm_start = warm_start)
  prob = Problem(model, obj, x0, tf, xf = xf, constraints = cons, integration = RD.RK3(model))

  if XX !== nothing && UU !== nothing
    println("------ Use tracking objective")
    traj = SampledTrajectory(XX, UU, tf = tf)
    obj = TO.TrackingObjective(Q, R, traj, Qf = Qf)
    prob = Problem(model, obj, x0, tf, xf = xf, constraints = cons, integration = RD.RK3(model))
    initial_trajectory!(prob, traj)
    # rollout!(prob)
  end

  # 5. init, can use warm start here
  if X0 !== nothing && U0 !== nothing && warm_start
    initial_states!(prob, X0)
    initial_controls!(prob, U0)
    println("------ Use ilqr result to warm start")
  else
    # rollout!(prob)
  end

  return prob, opts
end
