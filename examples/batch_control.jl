# julia -O0 --startup-file=no --project=rl examples/batch_control.jl
module RareJackpot
using Printf
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

function run()
    # The only logged draw of the risky arm was a jackpot.
    records = vcat(fill(Transition(1,1,1,0,true),20),fill(Transition(1,2,0,2,false),20),
                   fill(Transition(2,1,2,0,true),10),fill(Transition(2,2,1,0,true),9),
                   [Transition(2,3,8,0,true)])
    data = TabularDataset(2,3,records;discount=0.9)
    baseline = data.counts ./ sum(data.counts;dims=1)
    fqi = fitted_q_iteration(data)
    safe = spibb(data,baseline;min_count=2)
    low = kl_regularized_iteration(data,baseline;temperature=0.25)
    high = kl_regularized_iteration(data,baseline;temperature=4)
    @assert all(x -> x.converged,(fqi,safe,low,high))

    # Only used for scoring. In the environment arm 3 actually pays 8
    # with probability 0.1 and -2 otherwise, giving reward -1 in expectation.
    p = zeros(2,3,2)
    p[2,2,1] = 1
    truth = FiniteMDP([1 2;0 1;0 -1],p;discount=0.9,legal=data.model.legal)
    optimal = value_iteration(truth).values[1]
    @printf("records=%d rare_count=%d optimal=%.6f\n",length(records),data.counts[3,2],optimal)
    scores = Float64[]
    for (name,policy) in (("logged",baseline),("FQI",fqi.policy),("SPIBB",safe.policy),
                          ("KL_T0.25",low.policy),("KL_T4",high.policy))
        fit = fitted_q_evaluation(data,policy)
        actual = policy_evaluation(truth,policy)[1]
        push!(scores,actual)
        @assert fit.converged && fit.values ≈ policy_evaluation(data.model,policy)
        @printf("%s continue=%.6f rare=%.6f in_sample_FQE=%.6f true_return=%.6f\n",
                name,policy[2,1],policy[3,2],fit.values[1],actual)
    end
    @assert fqi.policy[3,2]==1 && scores[2] ≈ -0.9
    @assert safe.policy[3,2]==baseline[3,2] && scores[3] ≈ 1.665
    @assert scores[2] < scores[1] < scores[3] < optimal
    @assert low.policy[3,2] > high.policy[3,2] > baseline[3,2]
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && RareJackpot.run()
