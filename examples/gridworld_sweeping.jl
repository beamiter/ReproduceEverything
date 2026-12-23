# julia -O0 --startup-file=no --project=rl examples/gridworld_sweeping.jl
module GridWorldSweeping
using Random
include("gridworld_dqn.jl")
using .GridWorldStudy.JuliaFunRL
const G = GridWorldStudy

function run()
    # One pass to collect a deterministic model, in the same order as
    # the tabular baseline. Keep replayed backups separate from observations.
    data = [(cell,action,step!(G.world(cell),action)...) for cell in G.CELLS for action in 1:4]
    transition(t) = (t[1],t[2],t[4],t[3],t[5])
    dist,truth = G.oracle()
    m = SweepingModel(TabularAgent(;discount=G.GAMMA,learning_rate=1))
    base = TabularAgent(;discount=G.GAMMA,learning_rate=1)
    for t in data
        q_learning_update!(base,transition(t)...)
        prioritized_sweeping_update!(m,transition(t)...;planning_steps=0)
    end
    count = sweep!(m,1000)
    println("observed=",length(data)," swept_backups=",count)
    G.assess("one_pass",s -> q_values!(base,s),dist,truth)
    planned = G.assess("sweeping",s -> q_values!(m.agent,s),dist,truth)
    @assert length(m)==length(data) && sweep!(m,1)==0
    @assert planned.shortest==length(G.CELLS) && planned.max_error < 1e-5

    agent = DoubleQAgent(;discount=G.GAMMA,learning_rate=1,rng=MersenneTwister(1234))
    counts = zeros(Int,2)
    for _ in 1:40, t in data
        result = double_q_update!(agent,transition(t)...)
        counts[result.table] += 1
    end
    println("double_Q_updates=",counts)
    result = G.assess("double_Q",s -> double_q_values(agent,s),dist,truth)
    @assert result.shortest==length(G.CELLS) && result.max_error < 1e-5
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && GridWorldSweeping.run()
