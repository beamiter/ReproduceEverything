"""Forward pass with a G1 stance history or an external observation JSON. No simulator needed."""
module RPLInfer
using RPL, JSON3, LinearAlgebra

function inference(root,model; input=nothing)
    paths = RPL.checkpoint_paths(root)
    if isnothing(input)
        # Five chronological proprioception frames. The two depth frames
        # both show a uniform 1.05 m wall (zero after normalisation).
        x = zeros(Float32,71)
        x[3:4] .= (0.793,1)
        x[8:36] .= RPL.DEFAULT_ANGLES
        history = RPL.ObservationHistory()
        for _ in 1:4
            RPL.observe!(history,x,RPL.Command(),zeros(29),fill(1.05f0,48,27,2))
        end
        obs = RPL.observe!(history,x,RPL.Command(),zeros(29),nothing)
        state,depth,velocity = obs.actor_state_obs,obs.perception_obs,obs.command_lin_vel_obs
        scan = fill(0.093f0,160)
    else
        obs = JSON3.read(read(input,String))
        state = Vector{Float32}(obs.state)
    end
    route = findfirst(==(Symbol(model)),RPL.TERRAINS)
    if isnothing(route)
        if !isnothing(input)
            depth,velocity = Vector{Float32}(obs.depth),Vector{Float32}(obs.velocity)
        end
        net = model in ("holosoma","original") ? RPL.load_student(getproperty(paths,Symbol(model))) :
              RPL.load_export(model;root)
        action = RPL.student_action(net,state,depth,velocity)
    else
        isnothing(input) || (scan=Vector{Float32}(obs.scan))
        action = RPL.expert_action(RPL.load_expert(paths.teachers[route]),state,scan)
    end
    targets = RPL.joint_targets(RPL.ObservationHistory(),action)
    return (;model,example=isnothing(input),joints=RPL.G1_JOINT_NAMES,action,targets)
end
if abspath(PROGRAM_FILE)==(@__FILE__)
    1 <= length(ARGS) <= 3 || error("usage: infer.jl RPL_ROOT [MODEL] [INPUT.json]")
    BLAS.set_num_threads(1)
    JSON3.pretty(inference(ARGS[1],get(ARGS,2,"holosoma");input=get(ARGS,3,nothing)))
    println()
end
end
