# julia --startup-file=no --project=rl examples/gridworld_offline.jl
module GridWorldOffline
using Flux, LinearAlgebra, Printf
include("gridworld_dqn.jl")
const G = GridWorldStudy
using .GridWorldStudy.JuliaFunRL

# A deliberately optimistic prediction for the one action missing from
# every state's log. Linear weights and one-hot inputs make each state
# independent, so fitting the other entries cannot fix this prediction.
function critic()
    weights = zeros(Float32, 4, prod(G.GRID))
    weights[1, :] .= 2
    return Dense(weights, false)
end

function evaluate(label, model, dist)
    policy = Dict(s => argmax(model(G.feature(s))) for s in G.CELLS)
    reached = shortest = 0
    for start in G.CELLS
        env = G.world(start)
        state = reset!(env)
        for step in 1:prod(G.GRID)
            state, _, done = step!(env, policy[state])
            done || continue
            reached += state == G.GOAL
            shortest += state == G.GOAL && step == dist[start]
            break
        end
    end
    unsupported = count(==(1), values(policy))
    @printf("%s unsupported=%d/%d reached=%d/%d shortest=%d/%d\n",
            label, unsupported, length(policy), reached, length(policy), shortest, length(policy))
    return (; unsupported, reached, shortest)
end

function train(data, updates)
    dqn, cql = critic(), critic()
    target_dqn, target_cql = deepcopy(dqn), deepcopy(cql)
    models = (q1=critic(), q2=critic(), value=Dense(zeros(Float32, 1, prod(G.GRID)), false),
              actor=Dense(zeros(Float32, 4, prod(G.GRID)), false))
    target_iql = deepcopy((; models.q1, models.q2))
    # Cancel the batch mean for this one-hot example.
    optimizer = Descent(0.15f0 * length(data))
    opt_dqn, opt_cql, opt_iql = map(m -> Flux.setup(optimizer, m), (dqn, cql, models))
    config = DQNConfig(discount=G.GAMMA)
    for _ in 1:updates
        dqn_update!(dqn, target_dqn, opt_dqn, data; config)
        polyak_update!(target_dqn, dqn, 0.2f0)
        cql_update!(cql, target_cql, opt_cql, data; config, alpha=0.1, tau=0.2)
        iql_update!(models, target_iql, opt_iql, data; discount=G.GAMMA,
                    expectile=0.9, beta=4, tau=0.2)
    end
    return dqn, cql, models.actor
end

function run()
    BLAS.set_num_threads(1)
    data = filter(t -> t.action != 1, G.dataset())
    updates = 300
    println("transitions=", length(data), " excluded=up full_batch_updates=", updates)
    dqn, cql, actor = train(data, updates)
    dist, _ = G.oracle()
    baseline = evaluate("Double DQN", dqn, dist)
    conservative = evaluate("CQL", cql, dist)
    implicit = evaluate("IQL actor", actor, dist)
    @assert baseline.unsupported == length(G.CELLS) && baseline.reached == 0
    @assert conservative.shortest == implicit.shortest == length(G.CELLS)
    @assert conservative.unsupported == implicit.unsupported == 0
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && GridWorldOffline.run()
