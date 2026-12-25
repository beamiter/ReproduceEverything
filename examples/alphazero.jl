# julia -O0 --startup-file=no --project=rl examples/alphazero.jl
module TakeAway
using Flux, Random
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Take one or two stones. Taking the last stone wins. Global features
# encode the number of stones only, with no information about the solution.
const N = 8
const GAME = (legal=n -> [true,n>=2], play=(n,a) -> n-a,
              outcome=n -> n==0 ? -1 : nothing, encode=n -> Float32.((1:N).==n))

function run()
    rng = MersenneTwister(253)
    model = ActorCriticNetwork(identity,Dense(zeros(Float32,2,N),false),
                              Dense(zeros(Float32,1,N),false,tanh))
    opt = Flux.setup(Adam(0.08f0),model)
    positions = 0
    for round in 1:32
        paths = [alphazero_selfplay(model,GAME,n;simulations=40,root_noise=0.20,rng)
                 for n in 1:N]
        states = hcat((p.states for p in paths)...)
        policies = hcat((p.policies for p in paths)...)
        legal = hcat((p.legal for p in paths)...)
        outcomes = vcat((p.outcomes for p in paths)...)
        positions += length(outcomes)
        for _ in 1:3
            stats = alphazero_update!(model,opt,states,policies,outcomes,legal)
            @assert isfinite(stats.loss)
        end
    end
    # Check the raw policy without search. At multiples of three both
    # moves lose under perfect play, so only score forced wins.
    result = model(stack(GAME.encode(n) for n in 1:N))
    winning = filter(n -> n%3!=0,1:N)
    choices = [argmax(result.logits[1:min(n,2),n]) for n in winning]
    correct = count(choices .== winning .% 3)
    signs = count(sign.(result.values) .== [n%3==0 ? -1 : 1 for n in 1:N])
    println("games=",32*N," positions=",positions," simulations_per_move=40")
    println("winning_piles=",winning," raw_policy=",choices," correct=",correct,"/",length(winning))
    println("value_signs=",signs,"/",N)
    @assert correct==length(winning) && signs==N
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && TakeAway.run()
