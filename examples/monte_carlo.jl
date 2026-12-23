# julia -O0 --startup-file=no --project=rl examples/monte_carlo.jl
module MonteCarloLogs
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

function run()
    # A self-loop with two observed episode lengths. Only termination pays 1.
    stay = Transition(1,1,0,1,false)
    finish = Transition(1,1,1,2,true)
    for method in (:first_visit,:every_visit)
        agent = MonteCarloControl(Int;n_actions=1,discount=0.5,method)
        mc_update!(agent,[stay,stay,finish])
        mc_update!(agent,[finish])
        println(method," estimated_return=",agent.q[1][1])
        @assert agent.q[1][1] ≈ (method==:first_visit ? 0.625 : 0.6875)
    end

    # At the first decision, take 0.6 or continue. In each group of
    # four continuation episodes the logged policy has a different bias.
    m = MonteCarloControl(Int;n_actions=2,discount=1,method=:weighted)
    for _ in 1:2
        weighted_mc_update!(m,[Transition(1,1,0.6,3,true)],[0.2])
    end
    accepted = Float64[]
    for k in (1,3), i in 1:4
        a = i<=k ? 1 : 2
        reward = i==1 ? 1 : 0
        path = [Transition(1,2,0,2,false),Transition(2,a,reward,3,true)]
        n = weighted_mc_update!(m,path,[0.8,a==1 ? k/4 : 1-k/4])
        n==2 && push!(accepted,reward)
    end
    # Four greedy suffixes have returns (1,1,0,0), with weights
    # (4,4/3,4/3,4/3). Equal weights would favor the immediate 0.6.
    naive = sum(accepted)/length(accepted)
    choice = select_action(m,1;explore=false)
    println("accepted=",length(accepted),"/8 unweighted=",naive,
            " weighted=",m.q[1][2]," greedy_action=",choice)
    @assert naive == 0.5 && m.q[1][2] ≈ 2/3 && choice==2
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && MonteCarloLogs.run()
