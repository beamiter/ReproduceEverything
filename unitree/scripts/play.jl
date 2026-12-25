"""Replay piecewise-constant velocity commands in an official Unitree scene."""
module UnitreePlay
using UnitreeRLGym, JSON3, LinearAlgebra
const U = UnitreeRLGym

function schedule(segments)
    segments isa AbstractVector && !isempty(segments) || throw(ArgumentError("expected a command sequence"))
    ends = Int[]
    commands = NTuple{3,Float64}[]
    ticks = 0
    for seg in segments
        seg.ticks isa Integer && seg.ticks > 0 || throw(ArgumentError("expected positive segment ticks"))
        cmd = seg.command
        length(cmd)==3 && all(x -> x isa Real && isfinite(x),cmd) ||
            throw(ArgumentError("expected a finite velocity triple"))
        ticks = Base.checked_add(ticks,Int(seg.ticks))
        push!(ends,ticks)
        push!(commands,Tuple(cmd))
    end
    return (;ticks,ends,command=t -> commands[searchsortedfirst(ends,t)])
end

function play(root,robot,segments)
    (;ticks,ends,command) = schedule(segments)
    sim = U.Simulator(root,robot)
    try
        boundaries = NamedTuple[]
        function capture(t,state,c)
            if t == ends[length(boundaries)+1]
                push!(boundaries,(;tick=t,position=state.qpos[1:3],quaternion=state.qpos[4:7]))
            end
        end
        result = U.rollout(sim,U.Controller(robot);ticks,sample=capture,command)
        return (;result,segments,boundaries)
    finally
        close(sim)
    end
end

"""Compare three feedback settings on one time-indexed planar trajectory."""
function compare(root,segments)
    plan = schedule(segments)
    # The last action needs a final PD interval. Hold the final command
    # for that observation only; the resulting action is never applied.
    ticks = Base.checked_add(plan.ticks,1)
    command(t) = plan.command(min(t,plan.ticks))
    # Store paths at 2 Hz, always retaining the last frame. The initial
    # observation precedes the motion requested by the first command.
    keep(t) = (t-1)%25 == 0 || t == ticks
    sample_seconds = Float64[]
    reference_path = NTuple{2,Float64}[]
    robots = map(U.ROBOTS) do robot
        sim = U.Simulator(root,robot)
        try
            c = U.Controller(robot)
            q = U.sim_state(sim).qpos
            initial = (q[1],q[2],U._yaw(q))
            # All three pinned scenes use the same origin and heading.
            all(iszero,initial) || error("expected the official initial planar pose")
            if isempty(reference_path)
                reference = initial
                dt = c.cfg.dt*c.cfg.decimation
                for t in 1:ticks
                    if keep(t)
                        push!(sample_seconds,(t-1)*dt)
                        push!(reference_path,reference[1:2])
                    end
                    t < ticks && (reference = U.reference_step(reference,command(t),dt))
                end
            end
            function run_case(heading_gain,position_gain)
                path = NTuple{2,Float64}[]
                function capture(t,state,ctrl)
                    keep(t) && push!(path,(state.qpos[1],state.qpos[2]))
                end
                result = U.rollout(sim,c;ticks,command,heading_gain,position_gain,sample=capture)
                return (;result...,path)
            end
            raw = run_case(0.,0.)
            heading = run_case(1.,0.)
            tracked = run_case(1.,1.)
            return (;robot,mujoco=U.mj_version(sim),sha256=U.weights_sha256(robot),
                    raw,heading,tracked)
        finally
            close(sim)
        end
    end
    return (;julia=string(VERSION),upstream=U.REVISION,segments,sample_seconds,reference_path,robots)
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    usage = "usage: play.jl UNITREE_ROOT g1|h1|h1_2 [COMMANDS.json] or play.jl UNITREE_ROOT compare COMMANDS.json"
    length(ARGS) in (2,3) || error(usage)
    BLAS.set_num_threads(1)
    robot = Symbol(ARGS[2])
    robot === :compare && length(ARGS)!=3 && error(usage)
    segments = length(ARGS)==3 ? JSON3.read(read(ARGS[3],String)) :
               [(ticks=3000,command=U.config(robot).cmd_init)]
    if robot === :compare
        JSON3.write(stdout,compare(ARGS[1],segments))
    else
        JSON3.pretty(play(ARGS[1],robot,segments))
    end
    println()
end
end
