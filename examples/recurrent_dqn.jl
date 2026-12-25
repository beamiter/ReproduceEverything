# julia -O0 --startup-file=no --project=rl examples/recurrent_dqn.jl
module CueRecall
using Flux, Random, Printf
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# A private cue, a blank step, a report, then a wait and a fixed payout.
# Only the report action affects reward. The two possible report-time
# observations are identical, so a memoryless policy can score only 1/2.
function episode(cue,report,a,b)
    x = zeros(Float32,4,6)
    x[1,1] = cue == 1 ? -1 : 1
    x[2,3],x[3,4],x[4,5] = 1,1,1
    x[:,6] .= NaN32
    return RecurrentSequence(x,[1,1,report,a,b],[0,0,report==cue ? 1 : -1,0,0.5],
                             Bool[0,0,0,0,1])
end

function recall(model,cue)
    x = episode(cue,1,1,1).observations
    _,h = model(x[:,1])
    _,h = model(x[:,2],h)
    q,_ = model(x[:,3],h)
    reset,_ = model(x[:,3])
    return q,reset
end

function run()
    model = RecurrentQNetwork(4,12,2;rng=MersenneTwister(933))
    target = deepcopy(model)
    opt = Flux.setup(Adam(0.02f0),model)
    buffer = IndexedReplayBuffer{RecurrentSequence}(16;rng=MersenneTwister(934))
    for cue in 1:2, report in 1:2, a in 1:2, b in 1:2
        push!(buffer,episode(cue,report,a,b))
    end
    config = DQNConfig(discount=0.9)
    for step in 1:200
        result = recurrent_dqn_replay_update!(model,target,opt,buffer,16;
                     burn_in=2,n_steps=2,config,eta=0.9,beta=0.4)
        @assert isfinite(result.loss)
        step % 10 == 0 && hard_update!(target,model)
    end
    q1,r1 = recall(model,1)
    q2,r2 = recall(model,2)
    correct = (argmax(q1)==1) + (argmax(q2)==2)
    reset = (argmax(r1)==1) + (argmax(r2)==2)
    # Immediate report payoff plus two-step discounted terminal bonus.
    truth = [1. -1.; -1. 1.] .+ 0.5 * 0.9^2
    error = maximum(abs,hcat(q1,q2) .- truth)
    println("sequences=16 updates=200 burn_in=2 n_steps=2 target_period=10")
    println("cue1_Q=",q1," cue2_Q=",q2)
    @printf("with_memory=%d/2 reset_before_report=%d/2 report_Q_max_error=%.8g\n",
            correct,reset,error)
    @assert r1 == r2 && correct == 2 && reset == 1 && error < 0.12
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && CueRecall.run()
