# julia -O0 --startup-file=no --project=rl examples/gridworld_bcq.jl
module GridWorldBCQ
using Flux, LinearAlgebra
include("gridworld_dqn.jl")
const G = GridWorldStudy
using .GridWorldStudy.JuliaFunRL

function train(data, updates, threshold)
    # One-hot columns keep each state independent. Optimistic up-action
    # values receive no direct TD gradient because "up" is never logged.
    table() = Dense(zeros(Float32, 4, prod(G.GRID)), false)
    clone = table()
    models = (q=table(), behavior=table())
    models.q.weight[1, :] .= 2
    target = deepcopy(models.q)
    optimizer = Descent(0.15f0 * length(data))
    supervised = Flux.setup(optimizer, clone)
    joint = Flux.setup(optimizer, models)
    x = stack(t.state for t in data)
    a = [t.action for t in data]
    for _ in 1:updates
        bc_update!(clone, supervised, x, a)
        bcq_update!(models, target, joint, data; discount=G.GAMMA, threshold, tau=0.2)
    end
    return clone, models
end

function evaluate(label, actions, dist)
    policy = Dict(zip(G.CELLS, actions))
    reached = shortest = 0
    for start in G.CELLS
        env = G.world(start)
        cell = reset!(env)
        for k in 1:prod(G.GRID)
            cell, _, done = step!(env, policy[cell])
            done || continue
            reached += cell == G.GOAL
            shortest += cell == G.GOAL && k == dist[start]
            break
        end
    end
    stats = (; unsupported=count(==(1), actions), reached, shortest)
    println(label, " ", stats)
    return stats
end

function run()
    BLAS.set_num_threads(1)
    # For each state the logged (up, down, left, right) counts are (0, 2, 1, 1).
    data = filter(t -> t.action != 1, G.dataset())
    append!(data, filter(t -> t.action == 2, data))
    updates, threshold = 300, 0.3
    println("transitions=", length(data), " starts=", length(G.CELLS), " updates=", updates)
    clone, models = train(data, updates, threshold)
    dist, _ = G.oracle()
    states = stack(G.feature(s) for s in G.CELLS)
    q, logits = models.q(states), models.behavior(states)
    # Hold both BCQ networks fixed and change only the evaluation threshold.
    bc = evaluate("BC", bc_actions(clone(states)), dist)
    raw = evaluate("BCQ threshold=0", bcq_actions(q, logits; threshold=0), dist)
    constrained = evaluate("BCQ threshold=$threshold", bcq_actions(q, logits; threshold), dist)
    strict = evaluate("BCQ threshold=1", bcq_actions(q, logits; threshold=1), dist)
    @assert raw.unsupported == length(G.CELLS) && raw.reached == 0
    @assert bc == strict && bc.shortest == 3
    @assert constrained.unsupported == 0 && constrained.shortest == length(G.CELLS)
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && GridWorldBCQ.run()
