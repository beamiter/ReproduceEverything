# julia -O0 --startup-file=no --project=rl examples/decision_transformer.jl
module ReturnConditioning
using Flux, Random, LinearAlgebra
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Both stages show the same observation. The first action pays -1 or +1.
# At the second stage switching actions pays +1, repeating pays zero.
first_reward(a) = a == 1 ? -1 : 1

function execute(model,goal)
    states = ones(Float32,1,2)
    a = decision_transformer_action(model,states[:,1:1],Int[],[goal])
    r = first_reward(a)
    b = decision_transformer_action(model,states,[a],[goal,goal-r])
    return [a,b],r+Int(a != b)
end

function run()
    BLAS.set_num_threads(1)
    # Two complete trajectories, one per column. No action ID is in a state.
    states = ones(Float32,1,2,2)
    actions = [1 2; 2 1]
    rtg = Float32[0 2; 1 1]
    model = DecisionTransformer(1,2;hidden_dim=16,nheads=4,max_timestep=2,
                                rng=MersenneTwister(7402))
    opt = Flux.setup(Adam(0.0025f0),model)
    initial = decision_transformer_loss(model,states,actions,rtg)
    for _ in 1:160
        decision_transformer_update!(model,opt,states,actions,rtg)
    end
    final = decision_transformer_loss(model,states,actions,rtg)
    logits = decision_transformer_logits(model,states,actions,rtg)
    p2 = softmax(logits;dims=1)[2,1,:]
    println("trajectories=2 steps=4 updates=160 seed=7402 loss_before=",initial," loss_after=",final)
    for (j,goal) in enumerate((0,2))
        path,total = execute(model,goal)
        println("goal=",goal," first_P(action=2)=",p2[j]," actions=",path," total=",total)
        @assert path == actions[:,j] && total == goal
    end
    @assert final < 0.02 && final < initial
    @assert p2[1] < 0.02 && p2[2] > 0.98
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && ReturnConditioning.run()
