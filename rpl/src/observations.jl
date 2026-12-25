# G1 motor order and gains from amazon-far/RPL, rpl_sim2sim/inference_presets.py
# and rpl_training/config_values/robot.py. The waist belongs to the lower policy.
const G1_JOINT_NAMES = let
    paired(parts) = ["$(side)_$(part)_joint" for side in ("left","right") for part in parts]
    legs = paired(("hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll"))
    arms = paired(("shoulder_pitch","shoulder_roll","shoulder_yaw","elbow","wrist_roll","wrist_pitch","wrist_yaw"))
    [legs; "waist_yaw_joint"; "waist_roll_joint"; "waist_pitch_joint"; arms]
end
const DEFAULT_ANGLES = [repeat(Float32[-0.1,0,0,0.3,-0.2,0],2); zeros(Float32,17)]
const MOTOR_KP = [repeat(Float32[100,100,100,150,40,40],2); 200f0; 40f0; 40f0; fill(40f0,14)]
const MOTOR_KD = [repeat(Float32[2,2,2,4,2,2],2); 5f0; 5f0; 5f0; ones(Float32,14)]
const MOTOR_EFFORT = [repeat(Float32[88,139,88,139,35,35],2); 88f0; 35f0; 35f0;
                      repeat(Float32[25,25,25,25,25,5,5],2)]
# Both released experiment presets override the generic robot armature.
const MOTOR_ARMATURE = [repeat([0.0103,0.0251,0.0103,0.0251,0.003597,0.003597],2);
                        fill(0.0103,3); fill(0.003597,14)]

"""Return model indices in policy order. For example, `q_model[order]` is in motor order."""
function joint_order(names)
    length(names) == 29 && Set(names) == Set(G1_JOINT_NAMES) ||
        throw(ArgumentError("expected all 29 distinct G1 joint names"))
    lookup = Dict(name => i for (i,name) in enumerate(names))
    return [lookup[name] for name in G1_JOINT_NAMES]
end

"""Resolved commands at a policy tick. Height is absolute in metres, waist
is yaw/roll/pitch, and upper contains the 14 absolute arm targets in radians.
FALCON's stand flag is 0 for standing, 1 for walking. Any velocity gating
belongs to the command source, before construction of this observation."""
struct Command
    vx::Float32
    vy::Float32
    yaw_rate::Float32
    height::Float32
    stand::Float32
    waist::NTuple{3,Float32}
    upper::NTuple{14,Float32}
    function Command(; vx=0, vy=0, yaw_rate=0, height=0.75, stand=0,
                     waist=(0,0,0), upper=ntuple(_ -> 0f0,14))
        stand in (0,1) || throw(ArgumentError("stand must be 0 or 1"))
        length(waist) == 3 && length(upper) == 14 ||
            throw(DimensionMismatch("expected 3 waist and 14 arm commands"))
        c = new(vx,vy,yaw_rate,height,stand,Tuple(waist),Tuple(upper))
        all(isfinite,(c.vx,c.vy,c.yaw_rate,c.height,c.waist...,c.upper...)) ||
            throw(ArgumentError("nonfinite command"))
        return c
    end
end

"""One independent 50 Hz RPL stream. History columns run from oldest to newest."""
mutable struct ObservationHistory
    order::Vector{Int}
    actor::Matrix{Float32}
    teacher::Matrix{Float32}
    depth::Matrix{Float32}
    tick::Int
    function ObservationHistory(names=G1_JOINT_NAMES)
        new(joint_order(names),zeros(Float32,115,5),zeros(Float32,115,5),zeros(Float32,2592,2),0)
    end
end

"""Restart the depth interval as on an RPL reset. Use `clear=true` for a cold start."""
function reset_history!(h::ObservationHistory; clear::Bool=false)
    h.tick = 0
    if clear
        fill!(h.actor,0)
        fill!(h.teacher,0)
        fill!(h.depth,0)
    end
    return h
end

function _motor_action(action)
    size(action) == (29,) || throw(DimensionMismatch("expected 29 actions in motor order"))
    all(isfinite,action) || throw(ArgumentError("nonfinite policy action"))
    return clamp.(Float32.(action),-100f0,100f0)
end

"""Convert the 29 policy outputs to position servo targets in model order, in radians."""
function joint_targets(h::ObservationHistory, action)
    target = similar(DEFAULT_ANGLES)
    target[h.order] .= DEFAULT_ANGLES .+ 0.25f0 .* _motor_action(action)
    return target
end

"""Convert metric [width,height,camera] depth to one width-fastest RPL frame.
Set `preclipped=true` for a source that clipped before a bicubic resize.
This preserves interpolation overshoot as in the upstream camera manager."""
function normalize_depth(depth; preclipped::Bool=false)
    depth isa AbstractArray && size(depth) == (48,27,2) ||
        throw(DimensionMismatch("expected 48×27×2 depth, front then rear"))
    d = vec(Float32.(depth))
    preclipped || clamp!(d,0.1f0,2f0)
    all(isfinite,d) || throw(ArgumentError("nonfinite camera frame"))
    return (d .- 0.1f0) ./ 1.9f0 .- 0.5f0
end

# Rotate from the world frame into the pelvis frame with the conjugate
# of a unit wxyz quaternion. No linear velocity is part of the actor state.
function _to_pelvis(q,v)
    axis = q[2:4]
    t = 2f0 .* cross(axis,v)
    return v .- q[1] .* t .+ cross(axis,t)
end

# Terms sorted as in rpl_sim2sim/inference_presets.py.
function _state_frame(h, state, cmd, action, local_angular)
    size(state) == (71,) || throw(DimensionMismatch("expected a 71-value G1 state"))
    x = Float32.(state)
    all(isfinite,x) || throw(ArgumentError("nonfinite G1 state"))
    q = x[4:7]
    scale = norm(q)
    0 < scale < Inf || throw(ArgumentError("invalid pelvis quaternion"))
    q ./= scale
    omega = local_angular ? x[40:42] : _to_pelvis(q,x[40:42])
    frame = Vector{Float32}(undef,115)
    frame[1:29] .= _motor_action(action)
    frame[30:32] .= 0.25f0 .* omega
    frame[33:37] .= (cmd.yaw_rate,2f0*cmd.height,cmd.vx,cmd.vy,cmd.stand)
    frame[38:40] .= cmd.waist
    frame[41:69] .= x[7 .+ h.order] .- DEFAULT_ANGLES
    frame[70:98] .= x[42 .+ h.order] # scale after adding student noise
    frame[99:101] .= _to_pelvis(q,Float32[0,0,-1])
    frame[102:115] .= cmd.upper
    return frame
end

function _push_frame!(history, frame)
    n = size(history,1)
    copyto!(history,1,history,n+1,length(history)-n)
    history[:,end] .= frame
end

"""
    observe!(history, state, command, previous_action, depth;
             noise=false, rng, preclipped=false, local_angular=false)

Append one 50 Hz observation. The state is [xyz, wxyz, 29 joint angles,
linear velocity, angular velocity, 29 joint rates] in model order. Angular velocity
is in the world frame unless `local_angular=true` for a pelvis-frame gyro.
Supply the previous unscaled action in motor order and delayed metric depth. Camera frames
are pushed at ticks 0, 5, 10, … and held between pushes. Before the first full
history, absent frames are zero. The returned vectors own their storage.

`noise=true` applies the distillation student's uniform joint position and
velocity noise before scaling. The teacher state always uses clean measurements.
"""
function observe!(h::ObservationHistory, state, cmd::Command, previous_action, depth;
                  noise::Bool=false, rng=Random.default_rng(), preclipped::Bool=false,
                  local_angular::Bool=false)
    frame = _state_frame(h,state,cmd,previous_action,local_angular)
    push_depth = h.tick % 5 == 0
    camera = push_depth ? normalize_depth(depth; preclipped) : nothing
    student = copy(frame)
    if noise
        student[41:69] .+= (2f0 .* rand(rng,Float32,29) .- 1f0) .* 0.01f0
        student[70:98] .+= (2f0 .* rand(rng,Float32,29) .- 1f0) .* 0.1f0
    end
    frame[70:98] .*= 0.05f0
    student[70:98] .*= 0.05f0
    _push_frame!(h.actor,student)
    _push_frame!(h.teacher,frame)
    push_depth && _push_frame!(h.depth,camera)
    h.tick += 1
    return (; actor_state_obs=copy(vec(h.actor)), actor_teacher_state_obs=copy(vec(h.teacher)),
            perception_obs=copy(vec(h.depth)), command_lin_vel_obs=Float32[cmd.vx,cmd.vy])
end

"""Pack the two exported RPL depth student inputs in upstream order."""
function student_inputs(obs)
    return (; actor_obs_lower_body=vcat(obs.actor_state_obs,obs.perception_obs,obs.command_lin_vel_obs),
            actor_obs_upper_body=copy(obs.actor_state_obs))
end
