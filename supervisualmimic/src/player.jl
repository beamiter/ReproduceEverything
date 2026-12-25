# Reproduce the official web demo's Robot.step and selftest playthrough,
# with the seeded lag generator used in its repeatable course trials.
function load_tables(root=asset_root())
    JSON3.read(read(_checked(joinpath(root, "courses.json"),
        "ff0efb2a2e3cbe52d427b12322207ccc537dae9ab6000b421a92c38fa9bc100a")))
end

mutable struct Player{P}
    const sim::Simulator
    const camera::DepthCamera
    const policy::P
    const history::Matrix{Float32}
    const images::Vector{Vector{Float32}}
    lag::Int
    seed::UInt32
end

function Player(root=asset_root(); policy=load_policy(joinpath(root,"policy.f32.onnx")))
    s = Simulator(root)
    Player(s, DepthCamera(s.meta), policy, zeros(Float32,93,10), Vector{Float32}[], 0, UInt32(1))
end
Base.close(p::Player) = close(p.sim)

_reset_policy!(policy) = nothing

function reset!(p::Player, course; seed=1)
    reset!(p.sim, course.qpos, course.qvel, course.boxes)
    _reset_policy!(p.policy)
    empty!(p.images)
    fill!(p.history, 0)
    p.lag = 0
    p.seed = UInt32(seed)
    p
end

function _sense_history!(p,initial)
    obs = proprioception(p.sim)
    if initial
        p.history .= obs
    else
        p.history[:,1:9] .= p.history[:,2:10]
        p.history[:,10] .= obs
    end
end

function _sense!(p; robot=true)
    _sense_history!(p,isempty(p.images))
    image = depth(p.sim, p.camera; robot)
    low, high = p.sim.meta.camera.lag
    if isempty(p.images)
        append!(p.images, fill(image, high+1))
    else
        popfirst!(p.images)
        push!(p.images,image)
    end
    p.seed = 0x0019660d * p.seed + 0x3c6ef35f
    p.lag = low + floor(Int, (p.seed / 4294967296.0) * (high - low + 1))
    p.images[end-p.lag]
end

"""Advance one 20 ms control period using only history, delayed pixels and the command ID."""
function step!(p::Player, command::Integer; robot=true)
    0 <= command < 15 || throw(ArgumentError("command must be in 0:14"))
    image = _sense!(p; robot)
    action = policy_action(p.policy, p.history, image, command)
    apply!(p.sim, action)
    action
end

"""
    play!(player, tables, course; mode=:commander, seed=1, record=nothing, web_demo=true)

Run one complete G1 episode. A callback receives (step, command, action, qpos, qvel)
after each step. Reference poses after reset never overwrite the simulated state.
For a full NPZ clip, `web_demo=false` steers along its unquantized path without
the web demo's course-specific roll cue.
"""
function play!(p::Player, tables, course; mode=:commander, seed=1, record=nothing, robot=true, web_demo=true)
    mode in (:clock, :commander) || throw(ArgumentError("choose :clock or :commander"))
    reset!(p, course; seed)
    commands = commands_of(course)
    c = mode == :commander ? Commander(tables, p.sim.meta, course; web_demo) : nothing
    limit = isnothing(c) ? course.frames - 1 : ceil(Int, c.cfg.time_limit * course.frames)
    crossings = Crossings(course)
    q = sim_state(p.sim).qpos
    lowest, taken = Inf, 0
    check_roll = !isnothing(c) && !isnothing(c.guide)
    inverted = recovered = false
    for t in 1:limit
        cmd = isnothing(c) ? commands[t] : route_command!(c, crossings, q)
        !isnothing(c) && c.done && break
        action = step!(p, cmd; robot)
        q, v = sim_state(p.sim)
        update!(crossings, q[1], q[2])
        if check_roll && crossings.entered[1] && !crossings.entered[2]
            up = 1 - 2*(q[5]^2 + q[6]^2)
            inverted |= cmd == 11 && up < 0 && q[3] < 0.7
            recovered |= inverted && up > 0.78 && q[3] > 0.6
        end
        taken = t
        lowest = min(lowest, q[3])
        isnothing(record) || record(t, cmd, action, q, v)
    end
    distance = hypot(q[1] - course.end[1], q[2] - course.end[2])
    height = abs(q[3] - course.end[3])
    crossed, obstacles = crossings.count, length(course.obstacles)
    # selftest.js only checks all crossings for the special guided roll.
    # Keep a stricter second result to avoid equating arrival with clearing.
    arrived = distance < 1 && height < 0.25
    demo_ok = arrived && (!check_roll || (recovered && crossed == obstacles))
    (; name=String(course.name), mode, seed, steps=taken, distance, height, lowest,
       crossed, obstacles, demo_ok, complete=demo_ok && crossed == obstacles,
       roll_recovered=check_roll ? recovered : nothing)
end

"""Compare independent substeps with web_demo/assets/parity.json, including steering."""
function verify(p::Player, tables, root=asset_root(); oracle=nothing)
    fixtures = JSON3.read(read(_checked(joinpath(root,"parity.json"),
        "fc1581eb1bd1e685f0f24880b8a4f98b0aff5cc584cba9a1d68ade1b2c7d874b")))
    proprio = pixels = action = physics = ort = 0.
    different = n = matched = total = 0
    for (i, case) in enumerate(fixtures.cases)
        reset!(p, case)
        # Only gravity, gyro, joint offsets and velocities are measured.
        # Last action in the fixture comes from an earlier simulator state.
        proprio = max(proprio, maximum(abs, proprioception(p.sim)[1:64] .- case.obs[1:64]))
        image = depth(p.sim,p.camera)
        pixels = max(pixels, maximum(abs, image .- case.depth))
        different += count(>(0.01), abs.(image .- case.depth_training))
        n += length(image)
        h = reduce(hcat, [Vector{Float32}(o) for o in case.history])
        a = policy_action(p.policy, h, Vector{Float32}(case.depth_seen), case.command)
        action = max(action, maximum(abs, a .- case.action))
        isnothing(oracle) || (ort = max(ort, maximum(abs, a .- oracle[i])))
        apply!(p.sim, case.action)  # isolate dynamics from the action error
        physics = max(physics, maximum(abs, sim_state(p.sim).qpos .- case.next_qpos))
    end
    for case in fixtures.steering
        course = only(filter(x -> x.name == case.name, tables.courses))
        c = Commander(tables,p.sim.meta,course)
        for (i,position) in enumerate(case.robot)
            cmd = steer!(c,position...)
            matched += (c.frame,cmd) == Tuple(case.answers[i])
            total += 1
        end
    end
    (; cases=length(fixtures.cases), proprio, depth=pixels, training_pixels_off=different,
       pixels=n, action, onnx=isnothing(oracle) ? nothing : ort, physics, matched, total)
end
