
RD.@autodiff struct MyBicycleModel <: RD.ContinuousDynamics
  ref::Symbol
  L::Float64
  lr::Float64
  function MyBicycleModel(; ref::Symbol = :rear, L::Real = 2.7, lr::Real = 1.5)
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

function BicycleCar(
  x0,
  xf,
  N,
  tf,
  ;
  constrained,
  i = 1,
  ref = :cg,
  X0 = SA_F64[],
  U0 = SA_F64[0, 0],
)
  # 1. define model dynamics
  model = MyBicycleModel(; ref = ref, L = 2.99, lr = 1.0)

  # 2. define solver options
  opts = SolverOptions(
    penalty_initial = 1e4,
    verbose = 0,
    cost_tolerance_intermediate = 1e-1,
    projected_newton = false,
  )

  # 3. define Q, R matrix
  # x, y, theta, delta, v, a
  Q = Diagonal(SA_F64[10, 10, 50, 1, 1, 1])
  # jerk, phi
  ρ = 1.0
  R = ρ * Diagonal(SA_F64[1, 1])
  Qf = Diagonal(SA_F64[10, 10, 60, 1, 1, 1])
  # obj = LQRObjective(Q, R, Qf, xf, N)

  XX = Vector{SVector{6, Float64}}(undef, N)
  UU = Vector{SVector{2, Float64}}(undef, N)
  for k = 1:N
    # XX[k] = @SVector [k * 0.5, 0, 0, 0, 0, 0]
    # UU[k] = @SVector [0, 0]
    if k <= 1
      XX[k] = @SVector [k * 0.5, 0, 0, 0, 0, 0]
      UU[k] = @SVector [0, 0]
    elseif k > 1 && k <= 8
      XX[k] = @SVector [k * 0.5, 4.85 / 6 * (k - 2), 0, 0, 0, 0]
      UU[k] = @SVector[0, 0]
    elseif k > 8 && k <= 24
      XX[k] = @SVector[k * 0.5, 4.85, 0, 0, 0, 0]
      UU[k] = @SVector[0, 0]
    elseif k > 24 && k <= 40
      XX[k] = @SVector[k * 0.5, 4.85 - 8.7 / 16 * (k - 24), 0, 0, 0, 0]
      UU[k] = @SVector[0, 0]
    elseif k > 40 && k <= 48
      XX[k] = @SVector[k * 0.5, -3.85, 0, 0, 0, 0]
      UU[k], @SVector[0, 0]
    else
      XX[k] = @SVector[k * 0.5, -3.85 + 3.85 / 12 * (k - 48), 0, 0, 0, 0]
      UU[k] = @SVector[0, 0]
    end
  end
  traj = SampledTrajectory(XX, UU, tf = tf)
  obj = TO.TrackingObjective(Q, R, traj, Qf = Qf)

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
  if size(X0)[1] == N
    @show size(X0)
    initial_states!(prob, X0)
    println("Use ilqr result to warm start")
  else
    rollout!(prob)
  end

  return prob, opts
end
