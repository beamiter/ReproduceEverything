"""Replay piecewise-constant velocity commands in an official Unitree scene."""
module UnitreePlay
using UnitreeRLGym, JSON3, LinearAlgebra
const U = UnitreeRLGym

function play(root,robot,segments)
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
    sim = U.Simulator(root,robot)
    try
        boundaries = NamedTuple[]
        function capture(t,state,c)
            if t == ends[length(boundaries)+1]
                push!(boundaries,(;tick=t,position=state.qpos[1:3],quaternion=state.qpos[4:7]))
            end
        end
        result = U.rollout(sim,U.Controller(robot);ticks,sample=capture,
                           command=t -> commands[searchsortedfirst(ends,t)])
        return (;result,segments,boundaries)
    finally
        close(sim)
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    length(ARGS) in (2,3) || error("usage: play.jl UNITREE_ROOT g1|h1|h1_2 [COMMANDS.json]")
    BLAS.set_num_threads(1)
    robot = Symbol(ARGS[2])
    segments = length(ARGS)==3 ? JSON3.read(read(ARGS[3],String)) :
               [(ticks=3000,command=U.config(robot).cmd_init)]
    JSON3.pretty(play(ARGS[1],robot,segments))
    println()
end
end
