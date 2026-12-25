"""Run one or more time-ordered policy frames without a simulator."""
module UnitreeInfer
using UnitreeRLGym, JSON3, LinearAlgebra
const U = UnitreeRLGym

function inference(robot::Symbol; observations=nothing)
    c = U.Controller(robot)
    if isnothing(observations)
        # A synthetic upright frame, distinct from the post-PD simulator state.
        q = [0.,0.,1.,1.,0.,0.,0.,c.cfg.default_angles...]
        v = zeros(6+c.cfg.n)
        U.update!(c,q,v)
        return (;robot,input="nominal posture",observation=c.observation,action=c.action,target=c.target)
    end
    observations isa AbstractVector && !isempty(observations) ||
        throw(ArgumentError("expected a nonempty sequence of observation vectors"))
    frames = map(observations) do obs
        obs isa AbstractVector && all(v -> v isa Real,obs) ||
            throw(ArgumentError("expected a numeric observation vector per frame"))
        U.act!(c.action,c.memory,c.policy,Float32.(obs))
        U.targets!(c.target,c.cfg,c.action)
        (;action=copy(c.action),target=copy(c.target))
    end
    return (;robot,frames)
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    length(ARGS) in (1,2) || error("usage: infer.jl g1|h1|h1_2 [OBSERVATIONS.json]")
    BLAS.set_num_threads(1)
    observations = length(ARGS)==2 ? JSON3.read(read(ARGS[2],String)) : nothing
    JSON3.pretty(inference(Symbol(ARGS[1]);observations))
    println()
end
end
