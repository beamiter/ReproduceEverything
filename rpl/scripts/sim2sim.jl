using RPL, JSON3, LinearAlgebra

"""Run the released scene headlessly with the specified depth student."""
function sim2sim(root; steps=100, model=:holosoma, vx=0.5, position=(0,0,0.793))
    steps > 0 && isfinite(vx) || throw(ArgumentError("invalid steps or speed"))
    paths = RPL.checkpoint_paths(root)
    student = model in (:original,:holosoma) ? RPL.load_student(getproperty(paths,model)) :
              RPL.load_export(string(model);root)
    s = RPL.Simulator(root)
    try
        RPL.reset_sim!(s;position)
        standing = RPL.Command()
        moving = RPL.Command(;vx,stand=!iszero(vx))
        commands = (i <= min(24,steps÷4) ? standing : moving for i in 1:steps)
        result = RPL.simulate(s,student,commands)
        return (;model,vx,steps,result...)
    finally
        close(s)
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    1 <= length(ARGS) <= 4 || error("usage: sim2sim.jl RPL_ROOT [holosoma|original|EXPORTED.onnx] [vx] [steps]")
    BLAS.set_num_threads(1)
    model = get(ARGS,2,"holosoma")
    result = sim2sim(ARGS[1];model=model in ("holosoma","original") ? Symbol(model) : model,
                     vx=parse(Float64,get(ARGS,3,"0.5")),steps=parse(Int,get(ARGS,4,"100")))
    JSON3.pretty(result)
    println()
    result.completed == result.steps || error("episode ended early")
end
