# julia -O0 --startup-file=no --project=rl examples/multiagent_policy.jl
module MultiagentPolicy
using Flux, Random, Statistics, Printf
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# Each agent observes its own binary signal. The team earns one point
# only when BOTH agents report their own signals correctly.
function contexts(repetitions)
    signals = repeat([1 1 2 2; 1 2 1 2], 1, repetitions)
    obs = Float32.(reshape(1:2,2,1,1) .== reshape(signals,1,2,:))
    ids = 2 .* (signals[1,:] .- 1) .+ signals[2,:]
    states = Float32.((1:4) .== ids')
    return (; signals, obs, states)
end

# Q table over 4 global states × 2 × 2 joint reports. The trainable
# entries start at zero. This feature map contains no reward information.
function joint_features(x)
    state = reshape(x[1:4,:],4,1,1,:)
    first = reshape(x[5:6,:],1,2,1,:)
    second = reshape(x[7:8,:],1,1,2,:)
    return reshape(state .* first .* second,16,:)
end

function train(method)
    rng = MersenneTwister(451)
    actor = Dense(zeros(Float32,2,2),false)
    critic = method == :MAPPO ? Dense(zeros(Float32,1,4),false) :
             Chain(joint_features, Dense(zeros(Float32,1,16),false))
    model = (; actor, critic)
    opt = Flux.setup(Adam(0.06f0), model)
    (; signals, obs, states) = contexts(16)
    for _ in 1:120
        logits = agent_values(actor, obs)
        p = Flux.softmax(logits; dims=1)
        actions = 1 .+ (rand(rng, size(signals)...) .>= p[1,:,:])
        rewards = Float32.(vec(all(actions .== signals; dims=1)))
        # All episodes are one step, so the return is the observed reward.
        if method == :MAPPO
            old = reshape(action_logprobs(reshape(logits,2,:),actions),size(actions))
            values = vec(critic(states))
            advantages = rewards .- values
            for _ in 1:3
                mappo_update!(model,opt,obs,states,actions,old,values,rewards,advantages;
                              entropy_coefficient=0)
            end
        else
            coma_update!(model,opt,obs,states,actions,rewards)
        end
    end
    return model
end

function evaluate(method, actor)
    (; signals, obs) = contexts(1)
    p = Flux.softmax(agent_values(actor,obs); dims=1)
    # Exact joint success probability averaged over the four signal pairs.
    success = mean(p[signals[1,b],1,b] * p[signals[2,b],2,b] for b in 1:4)
    greedy = decentralized_actions(actor,obs)
    correct = count(vec(all(greedy .== signals; dims=1)))
    @printf("%s P(both_correct)=%.8f greedy=%d/4\n", method, success, correct)
    @assert success > 0.95 && correct == 4
end

function run()
    println("initial P(both_correct)=0.25 rounds=120 teams_per_round=64")
    mappo = train(:MAPPO)
    coma = train(:COMA)
    evaluate("MAPPO", mappo.actor)
    evaluate("COMA", coma.actor)

    # Check all 16 joint Q entries, including mistakes that have become rare.
    (; signals, obs, states) = contexts(4)
    reports = repeat(signals[:,1:4]; inner=(1,4))
    q = coma_action_values(coma.critic, states, reports, 2)
    truth = vec(all(reports .== signals; dims=1))
    error = maximum(abs, gather_actions(q[:,1,:],reports[1,:]) .- truth)
    # Signals (1,1), reports (1,2). The first agent cannot fix the second
    # agent's mistake by acting alone, so only agent 2 gets negative credit.
    i = 5
    advantage = coma_advantages(agent_values(coma.actor,obs),q,reports)[:,i]
    @printf("COMA Q_max_error=%.8g advantages(1,2 | 1,1)=[%.8f, %.8f]\n",
            error, advantage[1], advantage[2])
    @assert error < 0.05 && abs(advantage[1]) < 1e-5 && advantage[2] < -0.9
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && MultiagentPolicy.run()
