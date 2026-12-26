# julia --project=playground playground/scripts/evaluate.jl [output directory]
using PlaygroundSim, LinearAlgebra
import JSON3

const PACKAGE = dirname(@__DIR__)
const OUT = isempty(ARGS) ? joinpath(PACKAGE, "traces") : abspath(only(ARGS))
const REF = JSON3.read(read(joinpath(PACKAGE, "test/reference.json"), String))
const MOVES = (straight=(0.4, 0.0, 0.0), turn=(0.3, 0.0, 0.35), sidestep=(0.0, 0.2, 0.0))
const GOALS = (z90=[1, 0, 0, 1], zminus90=[1, 0, 0, -1], x90=[1, 1, 0, 0],
               xminus90=[1, -1, 0, 0], y90=[1, 0, 1, 0], yminus90=[1, 0, -1, 0])

maxerr(a, b) = maximum(abs.(a .- b))

function parity(sim, robot)
    hand = robot == :leap_reorient
    reset!(sim)
    hand && set_goal!(sim, GOALS.z90)
    errors = map(REF[robot]) do f
        # Evaluate the network on the Python observations independently of dynamics.
        net = predict(sim.policy, Float32.(f.obs))
        a = step!(sim, hand ? nothing : f.command)
        s = state(sim)
        [maxerr(net, f.action), maxerr(a.obs, f.obs), maxerr(a.action, f.action),
         maxerr(s.ctrl, f.ctrl), maxerr(s.qpos, f.qpos)]
    end
    network, obs, action, ctrl, qpos = reduce((a, b) -> max.(a, b), errors)
    (; network, obs, action, ctrl, qpos)
end

function trace(name, robot, states)
    path = joinpath(OUT, "$(robot)_$name.json")
    JSON3.write(path, (; scene=PlaygroundSim.scene(robot), robot, name, goal=first(states).goal,
                        times=[s.time for s in states], qpos=[s.qpos for s in states]))
end

function rollout(sim, n, cmd)
    frames = [state(sim)]
    for i in 1:n
        step!(sim, cmd(i))
        s = state(sim)
        all(isfinite, s.qpos) && all(isfinite, s.qvel) || error("nonfinite state at step $i")
        s.time > frames[end].time || error("simulation restarted at step $i")
        push!(frames, s)
    end
    frames
end

function yaw(q)
    w, x, y, z = q[4:7]
    atan(2(w*z + x*y), 1 - 2(y*y + z*z))
end

function locomotion(sim, robot, name, cmd)
    reset!(sim)
    # 1 s idle, 4 s commanded, 1 s idle. Measure motion separately per phase.
    states = rollout(sim, 300, i -> 51 <= i <= 250 ? cmd : nothing)
    trace(name, robot, states)
    q = [s.qpos for s in states]
    dx, dy = q[251][1:2] - q[51][1:2]
    turn = sum(rem2pi(yaw(q[i+1]) - yaw(q[i]), RoundNearest) for i in 51:250)
    stop_drift = norm(q[end][1:2] - q[251][1:2])
    min_height = minimum(p[3] for p in q)
    max_tilt = maximum(acos(clamp(1 - 2(p[5]^2 + p[6]^2), -1, 1)) for p in q)
    upright = min_height > 0.5q[1][3] && max_tilt < π / 3
    (; cmd, dx, dy, turn, yaw_error=turn - 4cmd[3], stop_drift, min_height, max_tilt, upright)
end

function reorient(sim, name, goal)
    set_goal!(reset!(sim), goal)
    states = rollout(sim, 120, _ -> nothing)
    trace(name, :leap_reorient, states)
    # The last seven coordinates are the cube's free joint. q and -q agree.
    error_rad(s) = 2acos(clamp(abs(dot(s.goal, normalize(s.qpos[end-3:end]))), 0, 1))
    errors = error_rad.(states)
    drop = findfirst(s -> s.qpos[end-4] < -0.05, states)
    hit = findfirst(<(0.1), errors)
    reached = hit !== nothing && (drop === nothing || hit < drop)
    (; goal=states[1].goal, start_rad=first(errors), min_rad=minimum(errors),
       final_rad=last(errors), first_hit_s=reached ? states[hit].time : nothing,
       reached, dropped=drop !== nothing, final_success=drop === nothing && last(errors) < 0.1)
end

function main()
    BLAS.set_num_threads(1)
    mkpath(OUT)
    results = Dict{Symbol,Any}()
    for robot in robots
        Simulator(robot) do sim
            checks = parity(sim, robot)
            runs = if robot == :leap_reorient
                Dict(name => reorient(sim, name, q) for (name, q) in pairs(GOALS))
            else
                Dict(name => locomotion(sim, robot, name, cmd) for (name, cmd) in pairs(MOVES))
            end
            results[robot] = (; max_abs_error=checks, runs)
            println(robot, " ", checks)
            flush(stdout)
        end
    end
    open(joinpath(OUT, "evaluation.json"), "w") do file
        JSON3.pretty(file, (; julia=string(VERSION), mujoco="3.3.7", duration_s=6, results))
        println(file)
    end
end

main()
