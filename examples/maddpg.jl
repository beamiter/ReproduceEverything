# julia -O0 --startup-file=no --project=rl examples/maddpg.jl
module MultiagentTracking
using Flux, Statistics, Printf
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# Two actuators track private reference signals. The joint dynamics
# hold both signals fixed. Each actuator pays for its own tracking error
# and both pay a penalty for the error in their combined output.
function dataset(grid1, grid2)
    cols = [Float32[x,y,u,v] for x in (-1,1) for y in (-1,1) for u in grid1 for v in grid2]
    xyuv = hcat(cols...)
    obs = (xyuv[1:1,:], xyuv[2:2,:])
    actions = (xyuv[3:3,:], xyuv[4:4,:])
    return (;obs, states=xyuv[1:2,:], actions)
end

references(obs) = (0.5f0 .* obs[1], -0.75f0 .* obs[2])

function rewards(obs, actions)
    a,b = references(obs)
    e = actions[1] .- a
    f = actions[2] .- b
    return .-vcat(e.^2, f.^2) .- 0.25f0 .* (e .+ f).^2
end

# Generic quadratic features for the two signs and continuous controls.
# Centering u² and v² on the replay grid makes the feature rows orthogonal.
function features(input)
    x,y = input[1:1,:], input[2:2,:]
    u,v = input[3:3,:], input[4:4,:]
    return vcat(x .* u, y .* v, u.^2 .- 2f0/3, v.^2 .- 2f0/3,
                u .* v, x .* v, y .* u, x .* y)
end

actor() = Dense(zeros(Float32,1,1),false)
critic() = Chain(features, Dense(zeros(Float32,1,8),zeros(Float32,1)))

function run()
    model = (actors=(actor(),actor()), critics=(critic(),critic()))
    target = deepcopy(model)
    opt = Flux.setup(Descent(0.25f0),model)
    (;obs,states,actions) = dataset(-1:1,-1:1)
    r = rewards(obs,actions)
    initial = mean(rewards(obs,maddpg_actions(model.actors,obs)))
    done = falses(size(states,2))
    for _ in 1:240
        maddpg_update!(model,target,opt,obs,states,actions,r,obs,states,done;
                       discount=0.5,tau=0.2)
    end

    # All four sign combinations. Execution uses only the private inputs.
    evaluation = dataset((0,), (0,))
    u = maddpg_actions(model.actors,evaluation.obs)
    errors = map((a,b) -> maximum(abs,a .- b),u,references(evaluation.obs))
    final = mean(rewards(evaluation.obs,u))
    # Every next state admits zero future cost. Therefore Q* equals
    # immediate reward, also at joint actions absent from replay.
    held = dataset((-0.5,0.5),(-0.75,0.75))
    input = vcat(held.states,held.actions...)
    estimates = vcat(map(q -> q(input),model.critics)...)
    q_error = maximum(abs,estimates .- rewards(held.obs,held.actions))
    @printf("replay=%d updates=240 initial_reward=%.8g final_reward=%.8g\n",
            size(states,2),initial,final)
    @printf("actions_at_1=[%.8g, %.8g] max_action_error=%.8g held_out_Q_max_error=%.8g\n",
            u[1][end],u[2][end],maximum(errors),q_error)
    @assert maximum(errors) < 5e-4 && final > -1e-6 && final > initial
    @assert q_error < 1e-3
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && MultiagentTracking.run()
