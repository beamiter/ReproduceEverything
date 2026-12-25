# World-frame angular velocity multiplies q on the left. Evaluate both
# coefficients as functions of squared angle near rest, where norm's
# derivative is undefined but the exponential map is differentiable.
function _advance_quat(q, omega, h)
    u = (h/2) * SVector{3}(omega)
    s = dot(u,u)
    c, k = if s < 1e-12
        (1 - s/2 + s^2/24, 1 - s/6 + s^2/120)
    else
        a = sqrt(s)
        (cos(a), sin(a)/a)
    end
    w, v = q[1], SVector(q[2],q[3],q[4])
    xyz = c * v + k * (w * u + cross(u,v))
    return normalize(SVector(c*w - k*dot(u,v), xyz...))
end

function _check_state(model, x)
    length(x) == SM.state_dim(model.task) || throw(DimensionMismatch("invalid state width"))
    all(isfinite,x) && 0 < sum(abs2,view(x,4:7)) < Inf ||
        throw(ArgumentError("expected a finite state and a nonzero quaternion"))
end

function _check_inputs(model, x, target)
    _check_state(model,x)
    length(target) == model.task.joints || throw(DimensionMismatch("invalid joint target width"))
    all(isfinite,target) || throw(ArgumentError("joint targets must be finite"))
end

# PD effort is recomputed and saturated at every physics tick, as in
# SuperMimic's MuJoCo adapter. The constraint solver needs the response
# to impulses along several axes, so share one inverse across all of them.
function _substep(model, x, target)
    n = model.task.joints
    h = Float64(model.task.dt) / model.task.decimation
    s = copy(x)
    normalize!(view(s,4:7))
    (; mass, bias, frames) = dynamics(model,s)
    velocity = view(s,n+8:2n+13)
    force = -bias
    for j in 1:n
        pd = model.stiffness[j]*(target[j]-s[j+7]) - model.damping[j]*velocity[j+6]
        limit = model.effort_limit[j]
        # At the effort boundary take the saturated branch consistently
        # across all AD chunks, independent of their tangent directions.
        value = ForwardDiff.value(pd)
        force[j+6] += value >= limit ? limit : value <= -limit ? -limit : pd
    end
    response = _inverse_mass(mass)
    free = velocity + h * (response * force)
    next = contact_velocity(model, s, frames, free, response, h)
    s[4:7] .= _advance_quat(view(s,4:7), view(next,4:6), h)
    @views s[1:3] .+= h .* next[1:3]
    @views s[8:n+7] .+= h .* next[7:end]
    velocity .= next
    return s
end

_inverse_mass(mass) = Matrix(inv(cholesky(Symmetric(mass))))

# Keep the physics in double precision, even when a Float32 learner is
# collecting experience. Intermediate snapshots are private to a pullback.
function _rollout(model, x, target, tape, start_time=0.0)
    _check_inputs(model,x,target)
    T = promote_type(eltype(x), eltype(target), Float64)
    s, u = Vector{T}(x), Vector{T}(target)
    for tick in 1:model.task.decimation
        isnothing(tape) || push!(tape,s)
        s = _substep(model,s,u)
        all(isfinite,s) || throw(SM.UnstableSimulation(start_time + (tick-1)*Float64(model.task.dt)/model.task.decimation))
    end
    return s
end

"""
    transition(model, x, target)

Advance a single control interval with a constant joint position target in
radians. State order is position, wxyz, joint angles, world linear and angular
velocity, joint rates. Inputs are not mutated. Returns double precision for
ordinary floats. Use `step_vjp` or Zygote to differentiate the discrete update.
"""
transition(model::Model, x::AbstractVector, target::AbstractVector) =
    _rollout(model,x,target,nothing)

"""One stateful SuperMimic stream, initialized at the skeleton's root pose
with neutral joints and zero velocities. Several streams can share a model."""
mutable struct Env
    model::Model
    task::SM.GenCoordTask
    joint_names::Vector{String}
    x::Vector{Float32}
    ticks::Int
    function Env(model::Model)
        x = zeros(Float32,SM.state_dim(model.task))
        tree = model.task.skeleton
        x[1:3] .= tree.body_positions[:,1]
        x[4:7] .= normalize(tree.body_quaternions[:,1])
        x[8:7+model.task.joints] .= model.task.neutral_position
        new(model,model.task,model.joint_names,x,0)
    end
end

Base.close(::Env) = nothing
SM.state(env::Env) = copy(env.x)
SM.simulation_time(env::Env) = env.ticks * Float64(env.task.dt)
function SM.reset!(env::Env, x::AbstractVector)
    s = Vector{Float32}(x)
    _check_state(env.model,s)
    normalize!(view(s,4:7))
    env.x .= s
    env.ticks = 0
    return SM.state(env)
end

function SM.step!(env::Env, target::AbstractVector)
    next = Float32.(_rollout(env.model,env.x,target,nothing,SM.simulation_time(env)))
    all(isfinite,next) || throw(SM.UnstableSimulation(SM.simulation_time(env)))
    env.x .= next
    env.ticks += 1
    return next
end

function SM.load_motion(path::AbstractString, env::Env;
                        python=get(ENV,"PYTHON","python3"), joint_order=nothing)
    return SM._load_motion(path,env.task,env.joint_names; python,joint_order)
end
