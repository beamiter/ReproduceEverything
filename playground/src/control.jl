const HAND_JOINTS = vcat([f * "_" * j for f in ("if", "mf", "rf")
                        for j in ("mcp", "rot", "pip", "dip")],
                        ["th_cmc", "th_axl", "th_mcp", "th_ipl"])

mutable struct Simulator
    physics::Physics
    policy::Policy
    substeps::Int
    home::Vector{Float64}
    joint_ids::Vector{Int}
    phase::Vector{Float64}
    last_action::Vector{Float32}
end

"""Open the official scene and controller. Use close(sim) or the do-block form."""
function Simulator(robot::Symbol; root=assets_root())
    policy = load_policy(robot; root)
    dt = robot == :apollo ? 0.005 : robot == :go1 ? 0.004 : 0.002
    hand = robot == :leap_reorient
    n = round(Int, (hand ? 0.05 : 0.02) / dt)
    p = Physics(root, robot, dt)
    try
        GC.@preserve p begin
            if hand
                ids = [1 + int_at(p.model, 1664, object_id(p, 3, j)) for j in HAND_JOINTS]
                home = Float64[]
            else
                ids = Int[]
                key = object_id(p, 24, robot in (:g1, :apollo) ? "knees_bent" : "home")
                home = copy(vec_at(p.model, 4416, p.nu, key * p.nq + 7))
            end
            reset!(Simulator(p, policy, n, home, ids, [0.0, π], zeros(Float32, p.nu)))
        end
    catch
        close(p)
        rethrow()
    end
end

function Simulator(f::Function, robot::Symbol; kwargs...)
    sim = Simulator(robot; kwargs...)
    try
        f(sim)
    finally
        close(sim)
    end
end

Base.isopen(sim::Simulator) = isopen(sim.physics)
Base.close(sim::Simulator) = close(sim.physics)
function checked(sim)
    isopen(sim) || throw(ArgumentError("simulator has been closed"))
    sim.physics
end

"""Restore the upstream initial state and clear the previous action and gait clock."""
function reset!(sim::Simulator)
    p = checked(sim)
    robot = sim.policy.robot
    GC.@preserve p begin
        if robot == :bh
            # Upstream requests key 1 in a one-key scene. MuJoCo 3.3.7
            # falls back to the model default, not the 'home' keyframe.
            advance(p, :mj_resetData)
        else
            ccall(Libdl.dlsym(p.lib, :mj_resetDataKeyframe), Cvoid,
                  (Ptr{Cvoid}, Ptr{Cvoid}, Cint), p.model, p.data, robot == :g1 ? 1 : 0)
        end
    end
    sim.phase .= (0.0, π)
    fill!(sim.last_action, 0)
    sim
end

"""Snapshot after integration. All returned arrays are independent copies."""
function state(sim::Simulator)
    p = checked(sim)
    GC.@preserve p begin
        (; time=simtime(p), qpos=copy(qpos(p)), qvel=copy(qvel(p)), ctrl=copy(ctrl(p)),
           goal=sim.policy.robot == :leap_reorient ? copy(goal(p)) : Float64[])
    end
end

"""Set LEAP's desired cube orientation using a scalar-first quaternion (w, x, y, z)."""
function set_goal!(sim::Simulator, quat)
    p = checked(sim)
    sim.policy.robot == :leap_reorient || throw(ArgumentError("only LEAP accepts a goal"))
    q = Float64[quat...]
    mag = norm(q)
    length(q) == 4 && isfinite(mag) && mag > 0 || throw(ArgumentError("invalid quaternion"))
    GC.@preserve p goal(p) .= q ./ mag
    sim
end

function hand_obs(sim)
    p = sim.physics
    joints = qpos(p)[sim.joint_ids]
    pos_error = sensor(p, "palm_position") - sensor(p, "cube_position")
    cube = sensor(p, "cube_orientation", 4)
    inv = copy(sensor(p, "cube_goal_orientation", 4))
    inv[2:4] .*= -1
    diff, mat = zeros(4), zeros(9)
    ccall(Libdl.dlsym(p.lib, :mju_mulQuat), Cvoid,
          (Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}), diff, cube, inv)
    ccall(Libdl.dlsym(p.lib, :mju_quat2Mat), Cvoid, (Ptr{Cdouble}, Ptr{Cdouble}), mat, diff)
    Float32[joints; joints - ctrl(p); pos_error; mat[4:9]; sim.last_action]
end

function locomotion_obs(sim, cmd)
    p, robot = sim.physics, sim.policy.robot
    g1 = robot == :g1
    lin = sensor(p, g1 ? "local_linvel_pelvis" : "local_linvel")
    gyro = sensor(p, g1 ? "gyro_pelvis" : "gyro")
    imu = object_id(p, 6, g1 ? "imu_in_pelvis" : "imu")
    gravity = -vec_at(p.data, 161872, 3, 9imu + 6) # -R[3,:], row-major
    angles = qpos(p)[8:end] - sim.home
    velocities = @view qvel(p)[7:end]
    if robot == :go1
        return Float32[lin; gyro; gravity; angles; velocities; sim.last_action; cmd]
    end
    if robot == :t1
        angles[1:2] .= 0
        # The official NumPy controller zeros the neck velocity through a
        # writable qvel slice, which also affects subsequent integration.
        velocities[1:2] .= 0
    end
    ph = robot in (:apollo, :t1) && norm(cmd) < 0.01 ? fill(Float64(π), 2) : sim.phase
    Float32[lin; gyro; gravity; cmd; angles; velocities; sim.last_action; cos.(ph); sin.(ph)]
end

function apply_action!(sim, action, cmd)
    p, robot = sim.physics, sim.policy.robot
    targets = ctrl(p)
    if robot == :leap_reorient
        limits = vec_at(p.model, 4088, 2 * p.nu)
        for i in eachindex(targets)
            targets[i] = clamp(targets[i] + 0.5 * action[i], limits[2i-1], limits[2i])
        end
    else
        scale = robot == :t1 ? 1.0 : 0.5
        targets .= sim.home .+ scale .* action
        if robot != :go1
            speed = norm(cmd)
            hz = robot == :apollo ? 1.25 + (speed < 0.01 ? 0.0 : min(speed, 1.5) / 3) : 1.5
            sim.phase .= rem.(sim.phase .+ (2π * hz * 0.02) .+ π, 2π) .- π
        end
    end
    sim.last_action .= action
end

"""
    step!(sim[, command])

Advance one control interval (20 ms locomotion, 50 ms hand). Supply body-frame
(vx, vy, yaw rate) for locomotion. The observation and action refer to the
control callback on the last physics substep, before its integration.
"""
function step!(sim::Simulator, command=nothing)
    p = checked(sim)
    hand = sim.policy.robot == :leap_reorient
    hand && command !== nothing && throw(ArgumentError("use set_goal! for LEAP"))
    cmd = command === nothing ? zeros(3) : Float64[command...]
    length(cmd) == 3 && all(isfinite ∘ Float32, cmd) || throw(ArgumentError("invalid command"))
    GC.@preserve p begin
        for _ in 1:sim.substeps-1
            advance(p, :mj_step)
        end
        # Avoid a process-global callback while preserving its timing.
        advance(p, :mj_step1)
        obs = hand ? hand_obs(sim) : locomotion_obs(sim, cmd)
        action = predict(sim.policy, obs)
        all(isfinite, action) || error("nonfinite policy output")
        apply_action!(sim, action, cmd)
        advance(p, :mj_step2)
        (; obs, action)
    end
end
