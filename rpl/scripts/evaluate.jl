"""Headless G1 control benchmark on the official course."""
module RPLEvaluation
using RPL, JSON3, LinearAlgebra, SHA

function evaluate(root; onstep=nothing)
    paths = RPL.checkpoint_paths(root)
    sim = RPL.Simulator(root)
    try
        results = NamedTuple[]
        for name in (:holosoma,:original)
            net = RPL.load_student(getproperty(paths,name))
            for (task,vx) in ((:stand,0.0),(:forward,0.5),(:backward,-0.5),(:platform,0.0))
                pos = task===:platform ? (2.5,-2.0,1.543) : (0.,0.,0.793)
                RPL.reset_sim!(sim;position=pos)
                commands = (i<=24 || vx==0 ? RPL.Command() : RPL.Command(;vx,stand=1) for i in 1:100)
                callback(s,o,x) = isnothing(onstep) ? nothing : onstep(name,task,s,o,x)
                trial = RPL.simulate(sim,net,commands;callback)
                trial.completed == 100 || error("$name / $task stopped at step $(trial.completed)")
                if vx != 0
                    sign(vx)*trial.displacement[1] > 0.15 || error("$name / $task: wrong displacement")
                end
                push!(results,(;name,task,vx,trial...))
            end
        end
        version = unsafe_string(ccall(RPL._mj(sim,:mj_versionString),Cstring,()))
        return (;julia=string(VERSION),mujoco=version,scene_sha256=bytes2hex(open(sha256,paths.scene)),
                 policy_hz=50,camera_hz=10,physics_hz=200,warmup=15,steps=100,standing_steps=24,results)
    finally
        close(sim)
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    length(ARGS)==1 || error("usage: evaluate.jl RPL_ROOT")
    BLAS.set_num_threads(1)
    JSON3.pretty(evaluate(ARGS[1]))
    println()
end
end
