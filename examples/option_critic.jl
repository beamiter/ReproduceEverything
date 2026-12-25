# julia -O0 --startup-file=no --project=rl examples/option_critic.jl
module OptionCriticStudy
using Random, Printf
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Four stages. Correct reports earn one point; actions never affect the
# next stage. An option's primitive policy receives no stage information.
const ANSWERS = [1,1,2,2]
const EPISODES = 30000

function train()
    agent = OptionCriticAgent(4,2,2; policy_groups=ones(Int,4),discount=0.9,
        epsilon=0.2,critic_lr=0.05,policy_lr=0.03,termination_lr=0.2,
        termination_margin=0.2,rng=MersenneTwister(815))
    for episode in 1:EPISODES
        # Exploring starts expose both options at the later stages.
        start = mod1(episode,4)
        option = select_option(agent,start)
        for s in start:4
            a = option_action(agent,s,option)
            reward = Int(a == ANSWERS[s])
            done = s == 4
            following = done ? nothing : s+1
            decision = next_option(agent,option,following,done)
            option_critic_update!(agent,s,option,a,reward,following,done)
            option = decision.option
        end
    end
    return agent
end

# Exact expected number of correct reports. Integrate over stochastic
# primitive choices and terminations, with greedy option reselection.
function exact_values(agent, allow_ending, discount)
    values = zeros(2,5)
    for s in 4:-1:1
        continuation = values[:,s+1]
        for o in 1:2
            p = option_policy(agent,s,o)[ANSWERS[s]]
            beta = allow_ending && s < 4 ? option_termination(agent,s+1,o) : 0.0
            best = s < 4 ? select_option(agent,s+1; explore=false) : o
            values[o,s] = p + discount*((1-beta)*continuation[o] + beta*continuation[best])
        end
    end
    return values[:,1:4]
end

function run()
    agent = train()
    options = [select_option(agent,s;explore=false) for s in 1:4]
    actions = [option_action(agent,s,options[s];deterministic=true) for s in 1:4]
    ends = [next_option(agent,options[s],s+1,false;deterministic=true).ended for s in 1:3]
    beta = [option_termination(agent,s+1,options[s]) for s in 1:3]
    learned = exact_values(agent,true,1)[options[1],1]
    forced = exact_values(agent,false,1)[options[1],1]
    q_error = maximum(abs,agent.q .- exact_values(agent,true,agent.discount))
    println("episodes=",EPISODES," greedy_options=",options," actions=",actions)
    @printf("arrival_beta=(%.6f,%.6f,%.6f)\n",beta...)
    @printf("expected_correct forced_continue=%.6f learned=%.6f optimal=4\n",forced,learned)
    @printf("discounted_Q_max_error=%.6f\n",q_error)
    @assert q_error < 0.1
    @assert actions == ANSWERS && ends == [false,true,false]
    @assert beta[1] < 0.05 && beta[2] > 0.95 && beta[3] < 0.05
    @assert forced ≈ 2 && learned > 3.95
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && OptionCriticStudy.run()
