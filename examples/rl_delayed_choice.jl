# julia --startup-file=no --project=rl examples/rl_delayed_choice.jl
using Random
isdefined(@__MODULE__, :JuliaFunRL) || include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

"""Collect one batch with R-MAX, then compare decisions using exactly those records."""
function delayed_choice(; seed=42)
    rng = Xoshiro(seed)
    n, γ, safe = 5, 0.9, 0.225f0
    data = Transition{Int}[]
    function interact(s,a)
        # Cash out at the start or continue. After committing, quitting pays zero.
        done = a == 1 || s == n
        reward = a == 1 ? (s == 1 ? safe : 0f0) : (done ? Float32(rand(rng,Bool)) : 0f0)
        push!(data,Transition(s,a,reward,s+1,done))
        return s+1,reward,done
    end
    model = OptimisticModel(n,2;known_after=128,discount=γ)
    history = train_optimistic!(model,()->1,interact;episodes=1200,max_steps=n)

    # R-MAX freezes each estimate at 128 samples. The offline methods below
    # can use every visit, even after the model stops accepting observations.
    batch = TabularDataset(n,2,data;discount=γ)
    features = zeros(2n,2,n)
    for s in 1:n, a in 1:2
        features[2(s-1)+a,a,s] = 1
    end
    fit = lspi(batch,features)
    p = batch.model.rewards[2,n]
    shuffle!(rng,data)
    choices = map((0.2,0.5,0.8)) do τ
        learner = TabularAgent(Int;discount=γ,n_actions=2,rng)
        for epoch in 1:100
            learner.learning_rate = Float32(0.2/epoch^0.8)
            for t in data
                expectile_q_update!(learner,t.state,t.action,t.reward,t.next_state,
                                    t.terminated;expectile=τ)
            end
        end
        # Only the last reward is random. Its empirical expectile is analytic.
        reference = γ^(n-1)*τ*p/(τ*p+(1-τ)*(1-p))
        (;level=τ,continue_value=learner.q[1][2],reference,
          action=select_action(learner,1;explore=false))
    end
    return (;seed,steps=sum(history.lengths),visits=sum(batch.counts),wins_fraction=p,
            rmax=select_action(model,1),safe,lspi=fit.policy[1],lspi_value=fit.q[2,1],
            termination=fit.termination,choices)
end

if abspath(PROGRAM_FILE) == @__FILE__
    result = delayed_choice()
    println("interactions=$(result.steps)  cash_out=$(result.safe)  R-MAX=$(result.rmax)",
            "  LSPI=$(result.lspi)  LSPI continuation=$(round(result.lspi_value;digits=4))")
    for row in result.choices
        println("level=$(row.level)  learned=$(round(row.continue_value;digits=4))",
                "  reference=$(round(row.reference;digits=4))  action=$(row.action)")
    end
end
