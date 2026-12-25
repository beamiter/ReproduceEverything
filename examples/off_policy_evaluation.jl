# julia -O0 --startup-file=no --project=rl examples/off_policy_evaluation.jl
module LoggedRoutes
using Printf, Statistics
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Cash out for 2, or take 1 now and choose a second action paying 4 or 0.
# The behavior policy is uniform. The target continues with probability
# 3/4, then takes the first action with probability 3/4.
const DISCOUNT = 0.9
const TRUTH = 0.25*2 + 0.75*(1 + DISCOUNT*0.75*4)
const METHODS = (:is,:wis,:pdis,:wpdis,:dr,:wdr)

# A separate training record for every pair. Vary the high reward in
# these records only, to test sensitivity to a misspecified Q function.
function fit(high)
    training = [Transition(1,1,2,0,true),Transition(1,2,1,2,false),
                Transition(2,1,high,0,true),Transition(2,2,0,0,true)]
    d = TabularDataset(2,2,training;discount=DISCOUNT)
    return fitted_q_evaluation(d,[0.25 0.75;0.75 0.25])
end

# Routes 1 and 2 cash out. Routes 3 and 4 take the high and low rewards.
function evaluate(routes,model)
    n = length(routes)
    r,p,b,q,v = ntuple(_ -> fill(NaN,2,n),5)
    lengths = ones(Int,n)
    for (j,id) in enumerate(routes)
        go = id>=3
        a = go ? 2 : 1
        r[1,j] = go ? 1 : 2
        p[1,j],b[1,j] = model.policy[a,1],0.5
        q[1,j],v[1,j] = model.q[a,1],model.values[1]
        if go
            lengths[j] = 2
            a = id==3 ? 1 : 2
            r[2,j] = a==1 ? 4 : 0
            p[2,j],b[2,j] = model.policy[a,2],0.5
            q[2,j],v[2,j] = model.q[a,2],model.values[2]
        end
    end
    return map(METHODS) do method
        extra = method in (:dr,:wdr) ? (;q,values=v) : (;)
        off_policy_estimate(r,p,b;method,lengths,discount=DISCOUNT,extra...)
    end
end

function run()
    exact,approx = fit(4),fit(3)
    @assert exact.values[1] ≈ TRUTH
    @assert all(x -> x.estimate ≈ TRUTH,evaluate(1:4,exact))
    # Each route ID has probability 1/4. Exhaust every possible log of
    # three episodes to compute the true sampling mean and RMSE.
    logs = collect(Iterators.product(1:4,1:4,1:4))
    results = [evaluate(ids,approx) for ids in logs]
    perfect = [evaluate(ids,exact) for ids in logs]
    one = evaluate((1,3,3),approx)
    @printf("target=%.6f separate_fit=%.6f logs=%d episodes_per_log=3\n",
            TRUTH,approx.values[1],length(results))
    @printf("example_routes=(1,3,3) final_ESS=%.6f\n",last(first(one).ess))
    for (i,method) in enumerate(METHODS)
        scores = [row[i].estimate for row in results]
        rmse = sqrt(mean(abs2,scores .- TRUTH))
        @printf("%s example=%.6f mean=%.6f RMSE=%.6f\n",
                string(method),one[i].estimate,mean(scores),rmse)
        if method in (:is,:pdis,:dr)
            @assert mean(scores) ≈ TRUTH
        end
        if method in (:dr,:wdr)
            @assert all(row -> row[i].estimate ≈ TRUTH,perfect)
        end
    end
    println("exact_Q DR_and_WDR_correct=",length(perfect),"/",length(logs))
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && LoggedRoutes.run()
