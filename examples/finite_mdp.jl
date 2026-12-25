# julia -O0 --startup-file=no --project=rl examples/finite_mdp.jl
module TwoStageInvestment
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

function run()
    # Cash out at either stage. At stage A, investing postpones payment
    # and advances to B with probability 0.8. At B, waiting pays 0.5
    # but carries a 0.25 probability of losing the remaining investment.
    transitions = zeros(2,2,2)
    transitions[:,2,1] = [0.2,0.8]
    transitions[2,2,2] = 0.75
    mdp = FiniteMDP([1 2;0 0.5],transitions;discount=0.9)
    short = backward_induction(mdp,2)
    v = value_iteration(mdp)
    p = policy_iteration(mdp)
    soft = soft_value_iteration(mdp;temperature=0.25)
    expected = [0.9*0.8*2/(1-0.9*0.2),2.]
    ordinary = policy_evaluation(mdp,soft.policy)
    println("two_step_values=",short.values[:,1]," actions_at_A=",short.policy[1,:])
    println("optimal_policy=",p.policy," analytic=",expected)
    println("value_iteration=",v.values," backups=",v.iterations," residual=",v.residual)
    println("policy_iteration=",p.values," evaluations=",p.iterations," residual=",p.residual)
    println("soft_p_invest=",soft.policy[2,1]," regularized=",soft.values,
            " ordinary=",ordinary)
    @assert short.policy[1,:] == [2,1] && short.values[:,1] ≈ [1.62,2.]
    @assert v.policy == p.policy == [2,1]
    @assert v.converged && p.converged && soft.converged
    @assert maximum(abs,v.values-expected) < 1e-9 && p.values ≈ expected
    @assert all(ordinary .< p.values) && all(soft.values .> p.values)
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && TwoStageInvestment.run()
