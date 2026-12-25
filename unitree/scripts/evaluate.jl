"""Compare independent closed-loop runs with Unitree's original 60-second run."""
module UnitreeEvaluate
using UnitreeRLGym, JSON3, LinearAlgebra
const U = UnitreeRLGym
const REFERENCE = joinpath(@__DIR__,"..","test","data","upstream.json")

function evaluate(root; path_output=nothing)
    upstream = JSON3.read(read(REFERENCE,String))
    paths = NamedTuple[]
    robots = map(U.ROBOTS) do robot
        ref = only(filter(x -> x.robot == string(robot),upstream))
        c = U.Controller(robot)
        sim = U.Simulator(root,robot)
        try
            # Same initial XML pose, clock and zero LSTM state for each run.
            raw = [U.sim_state(sim).qpos[1:2]]
            feedback = copy(raw)
            checkpoints = NamedTuple[]
            function capture(t,x,controller)
                t%50 == 0 && push!(raw,x.qpos[1:2])
                idx = findfirst(p -> p.ticks==t,ref.checkpoints)
                isnothing(idx) && return
                expected = ref.checkpoints[idx]
                push!(checkpoints,(;tick=t,position=x.qpos[1:3],upstream=expected.xyz,
                    position_error=norm(x.qpos[1:3]-expected.xyz),
                    max_action_error=maximum(abs,controller.action.-expected.action)))
            end
            official = U.rollout(sim,c;sample=capture)
            yaw_only = U.rollout(sim,c;heading_gain=1.0)
            guided = U.rollout(sim,c;heading_gain=1.0,lookahead=1.0,
                sample=(t,x,c) -> t%50 == 0 && push!(feedback,x.qpos[1:2]))
            push!(paths,(;robot,raw,feedback))
            return (;robot,mujoco=U.mj_version(sim),command=c.cfg.cmd_init,
                    sha256=U.weights_sha256(robot),official,yaw_only,guided,checkpoints)
        finally
            close(sim)
        end
    end
    if !isnothing(path_output)
        open(path_output,"w") do io
            JSON3.write(io,(;seconds=60,robots=paths))
            println(io)
        end
    end
    return (;julia=string(VERSION),upstream=U.REVISION,robots)
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    1 <= length(ARGS) <= 2 || error("usage: evaluate.jl UNITREE_ROOT [PATHS.json]")
    BLAS.set_num_threads(1)
    JSON3.pretty(evaluate(ARGS[1];path_output=get(ARGS,2,nothing)))
    println()
end
end
