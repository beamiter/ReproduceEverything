# Unitree RL Gym deploy/deploy_mujoco/configs/{g1,h1,h1_2}.yaml.
# The policy and controller both use the joint order of the included MJCF.
struct ControlConfig
    robot::Symbol
    n::Int
    nobs::Int
    joint_names::Vector{String}
    default_angles::Vector{Float32}
    kps::Vector{Float32}
    kds::Vector{Float32}
    dt::Float64
    decimation::Int
    period::Float64
    cmd_init::Vector{Float32}
    cmd_scale::Vector{Float32}
    ang_vel_scale::Float64
    dof_pos_scale::Float64
    dof_vel_scale::Float64
    action_scale::Float32
end

"""Return an independent copy of the MuJoCo deployment settings for a robot."""
function config(robot::Symbol)
    if robot === :g1
        joints = ("hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll")
        q = Float32[-0.1,0,0,0.3,-0.2,0]
        kp = Float32[100,100,100,150,40,40]
        kd = Float32[2,2,2,4,2,2]
    elseif robot === :h1
        joints = ("hip_yaw","hip_roll","hip_pitch","knee","ankle")
        q = Float32[0,0,-0.1,0.3,-0.2]
        kp = Float32[150,150,150,200,40]
        kd = Float32[2,2,2,4,2]
    elseif robot === :h1_2
        joints = ("hip_yaw","hip_pitch","hip_roll","knee","ankle_pitch","ankle_roll")
        q = Float32[0,-0.16,0,0.36,-0.2,0]
        kp = Float32[200,200,200,300,40,40]
        kd = Float32[2.5,2.5,2.5,4,2,2]
    else
        throw(ArgumentError("unknown Unitree robot $robot"))
    end
    names = ["$(side)_$(joint)_joint" for side in ("left","right") for joint in joints]
    n = length(names)
    return ControlConfig(robot,n,11+3n,names,repeat(q,2),repeat(kp,2),repeat(kd,2),
                         0.002,10,0.8,Float32[0.5,0,0],Float32[2,2,0.25],0.25,1.0,0.05,0.25f0)
end

@inline function _check_control_input(v,n,label)
    length(v) == n || throw(DimensionMismatch("expected $n entries for $label"))
    all(isfinite,v) || throw(ArgumentError("nonfinite $label"))
end

"""
    observe!(dest, cfg, qpos, qvel, previous_action, command, counter)

Build one policy frame from MuJoCo's free-base state after `counter` physics
steps. The first frame is at step 10 (20 ms). Pass the previous raw policy
output, initially zero, and a (forward, lateral, yaw rate) velocity command.
"""
function observe!(dest::AbstractVector{Float32},cfg::ControlConfig,
                  qpos::AbstractVector,qvel::AbstractVector,previous_action::AbstractVector,
                  command::Union{Tuple,AbstractVector},counter::Integer)
    n = cfg.n
    length(dest) == cfg.nobs || throw(DimensionMismatch("expected $(cfg.nobs) observations"))
    counter >= 0 || throw(ArgumentError("negative simulation step"))
    _check_control_input(qpos,7+n,"qpos")
    _check_control_input(qvel,6+n,"qvel")
    _check_control_input(previous_action,n,"previous action")
    _check_control_input(command,3,"command")

    # Free-joint angular velocity is already local. Project world down
    # into the pelvis frame using MuJoCo's w,x,y,z quaternion order.
    w,x,y,z = qpos[4],qpos[5],qpos[6],qpos[7]
    for i in 1:3
        dest[i] = qvel[3+i]*cfg.ang_vel_scale
        dest[6+i] = Float32(command[i])*cfg.cmd_scale[i]
    end
    dest[4] =  2*(-z*x+w*y)
    dest[5] = -2*( z*y+w*x)
    dest[6] = 1-2*(w*w+z*z)
    for i in 1:n
        dest[9+i] = (qpos[7+i]-cfg.default_angles[i])*cfg.dof_pos_scale
        dest[9+n+i] = qvel[6+i]*cfg.dof_vel_scale
        dest[9+2n+i] = previous_action[i]
    end
    phase = mod(counter*cfg.dt,cfg.period)/cfg.period
    dest[end-1],dest[end] = sincos(2π*phase)
    all(isfinite,dest) || throw(ArgumentError("nonfinite observation"))
    return dest
end

"""Convert a raw policy action to joint angles held for the next ten physics steps."""
function targets!(dest::AbstractVector{Float32},cfg::ControlConfig,action::AbstractVector)
    length(dest) == cfg.n || throw(DimensionMismatch("expected $(cfg.n) targets"))
    _check_control_input(action,cfg.n,"action")
    for i in 1:cfg.n
        dest[i] = Float32(action[i])*cfg.action_scale+cfg.default_angles[i]
    end
    all(isfinite,dest) || throw(ArgumentError("nonfinite target"))
    return dest
end

"""Compute the per-physics-step PD torques. The MJCF applies the joint force limits."""
function pd!(dest::AbstractVector{Float64},cfg::ControlConfig,target::AbstractVector,
             qpos::AbstractVector,qvel::AbstractVector)
    length(dest) == cfg.n || throw(DimensionMismatch("expected $(cfg.n) torques"))
    _check_control_input(target,cfg.n,"target")
    _check_control_input(qpos,7+cfg.n,"qpos")
    _check_control_input(qvel,6+cfg.n,"qvel")
    for i in 1:cfg.n
        dest[i] = (target[i]-qpos[7+i])*cfg.kps[i]-qvel[6+i]*cfg.kds[i]
    end
    all(isfinite,dest) || throw(ArgumentError("nonfinite torque"))
    return dest
end
