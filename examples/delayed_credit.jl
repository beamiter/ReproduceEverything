# julia -O0 --startup-file=no --project=rl examples/delayed_credit.jl
module DelayedCredit
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

function episode(step,lambda; detour=false)
    agent = TabularAgent(Int; n_actions=2,learning_rate=1,discount=0.9)
    c = TraceControl(agent;lambda)
    # Route 1 -> 2 -> 3 -> 4 -> 5 -> terminal. At cell 3 the behavior
    # can depart from its greedy action. Initialize that second action low.
    q_values!(agent,3)[2] = -1
    actions = [1,1,detour ? 2 : 1,1,1]
    for i in 1:4
        step(c,i,actions[i],0,i+1,actions[i+1],false)
    end
    step(c,5,1,1,nothing,nothing,true)
    @assert isempty(c.traces)
    return [agent.q[i][actions[i]] for i in 1:5]
end

function run()
    for lambda in (0.0,0.5,1.0)
        values = episode(sarsa_lambda_update!,lambda)
        println("greedy lambda=",lambda," Q=",values)
        @assert isapprox(values,(0.9*lambda) .^ (4:-1:0);atol=1e-6,rtol=0)
        @assert values == episode(watkins_q_lambda_update!,lambda)
    end
    # With lambda=1 SARSA propagates the observed return. Watkins drops
    # earlier traces at the non-greedy action, before seeing the reward.
    a = episode(sarsa_lambda_update!,1;detour=true)
    b = episode(watkins_q_lambda_update!,1;detour=true)
    println("non_greedy SARSA=",a," Watkins=",b)
    @assert isapprox(a,0.9 .^ (4:-1:0);atol=1e-6,rtol=0)
    @assert isapprox(b,[0,0,0.81,0.9,1];atol=1e-6,rtol=0)
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && DelayedCredit.run()
