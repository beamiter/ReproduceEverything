# Same tracking order as motion/src/supermimic/mujoco.jl. The exported MJB
# prefixes body names with "robot/" and also contains the terrain bodies.
const _TRACKED_G1_NAMES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]

"""
    training_task(sim) -> GenCoordTask

Extract the G1 floating-base tree, 29 hinge axes, tracking bodies and soft
limits from the pinned MuJoCo model. All arrays are owned by the Julia task
and remain usable after closing the simulator.
"""
function training_task(s::Simulator)
    _checkopen(s)
    meta = s.meta
    # Offsets from the Linux x86-64 MuJoCo 3.16.0 headers (see simulator.jl).
    GC.@preserve s begin
        nb, nj = _size(s, _MODEL.nbody), _size(s, 88)
        nj == 30 || error("expected a floating joint and 29 hinges")
        hinges = 2:nj
        types = _buffer(s.model, 2104, nj, Cint)
        types[1] == 0 && all(==(3), types[hinges]) || error("unexpected G1 joint types")
        _buffer(s.model, 2112, nj, Cint)[hinges] == meta.joint_qpos_adr ||
            error("joint order differs from the policy")
        root = Int(meta.root_body)
        body_ids = Int.(_buffer(s.model, 2128, nj, Cint))
        body_ids == collect(root:root+nj-1) || error("unexpected G1 body order")
        columns = body_ids .+ 1
        parents = Int.(_buffer(s.model, 1808, nb, Cint)[columns]) .- root .+ 1
        parents[1] = 0
        body_positions = _buffer(s.model, 1912, (3,nb))[:, columns]
        body_quaternions = _buffer(s.model, 1920, (4,nb))[:, columns]
        joint_bodies = body_ids[hinges] .- root .+ 1
        joint_positions = _buffer(s.model, 2192, (3,nj))[:, hinges]
        joint_axes = _buffer(s.model, 2200, (3,nj))[:, hinges]
        limits = _buffer(s.model, 2224, (2,nj))[:, hinges]
        tracked_bodies = map(_TRACKED_G1_NAMES) do name
            id = ccall(_mj(s, :mj_name2id), Cint, (_Ptr, Cint, Cstring),
                       s.model, 1, "robot/" * name)  # mjOBJ_BODY
            id >= root || error("missing G1 body $name")
            Int(id) - root + 1
        end
    end
    skeleton = DifferentiableSkeleton(; parents, body_positions, body_quaternions,
                                      joint_bodies, joint_positions, joint_axes, tracked_bodies)
    # mjlab_research's G1 soft_joint_pos_limit_factor is 0.9.
    margin = 0.05 .* (limits[2,:] .- limits[1,:])
    GenCoordTask(29; dt=Float32(meta.control_dt), decimation=Int(meta.decimation),
                 action_scale=Vector{Float32}(meta.action_scale),
                 neutral_position=Vector{Float32}(meta.default_joint_pos),
                 joint_lower=limits[1,:] .+ margin, joint_upper=limits[2,:] .- margin, skeleton)
end
