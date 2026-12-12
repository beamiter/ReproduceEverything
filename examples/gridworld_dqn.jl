# julia --startup-file=no --project=rl examples/gridworld_dqn.jl [--smoke]
# Small, fully enumerated offline control problem with a shortest-path oracle.
module GridWorldStudy
using Random, Flux, LinearAlgebra, Statistics, Printf
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

const GRID = (4,4)
const GOAL = (4,4)
const TRAP = (2,2)
const GAMMA = 0.9f0
const STEP = -0.02f0
const CELLS = [(i,j) for j in 1:4 for i in 1:4 if (i,j) ∉ (GOAL,TRAP)]
const DIRECTIONS = ((-1,0),(1,0),(0,-1),(0,1))

world(start) = GridWorld(size=GRID,start=start,goal=GOAL,trap=TRAP,
                         step_reward=STEP,goal_reward=1,trap_reward=-1)
feature(cell) = Float32.(1:prod(GRID) .== LinearIndices(GRID)[cell...])

# Independent grid graph. Breadth-first distances determine the optimum
# because the goal is rewarding and every nonterminal step has negative cost.
function neighbor(cell,action)
    r,c = cell .+ DIRECTIONS[action]
    return (clamp(r,1,GRID[1]),clamp(c,1,GRID[2]))
end

function oracle()
    queue = [GOAL]
    dist = Dict(GOAL => 0)
    while !isempty(queue)
        here = popfirst!(queue)
        for a in 1:4
            next = neighbor(here,a)
            (next==TRAP || haskey(dist,next)) && continue
            dist[next] = dist[here]+1
            push!(queue,next)
        end
    end
    @assert length(dist)==length(CELLS)+1
    γ = Float64(GAMMA)
    value(d) = STEP*(1-γ^(d-1))/(1-γ) + γ^(d-1)
    function action_value(cell,a)
        next = neighbor(cell,a)
        next==GOAL && return 1.
        next==TRAP && return -1.
        return STEP + γ*value(dist[next])
    end
    return dist,[action_value(s,a) for a in 1:4,s in CELLS]
end

function dataset()
    samples = Transition{Vector{Float32}}[]
    for cell in CELLS, action in 1:4
        next,reward,done = step!(world(cell),action)
        @assert next==neighbor(cell,action) && done==(next in (TRAP,GOAL))
        push!(samples,Transition(feature(cell),action,reward,feature(next),done))
    end
    @assert length(samples)==56
    return samples
end

function assess(label,q,dist,reference)
    predicted = hcat(q.(CELLS)...)
    @assert size(predicted)==size(reference) && all(isfinite,predicted)
    error = abs.(predicted .- reference)
    reached = shortest = traps = 0
    steps = Int[]
    for cell in CELLS
        env = world(cell)
        state = reset!(env)
        for t in 1:prod(GRID)
            action = argmax(q(state))
            state,_,done = step!(env,action)
            done || continue
            traps += state==TRAP
            reached += state==GOAL
            shortest += state==GOAL && t==dist[cell]
            state==GOAL && push!(steps,t)
            break
        end
    end
    @printf("%s reached=%d/14 shortest=%d/14 traps=%d cutoff=%d Q_mae=%.8g Q_max_error=%.8g\n",
            label,reached,shortest,traps,14-reached-traps,mean(error),maximum(error))
    flush(stdout)
    return (;reached,shortest,traps,steps,max_error=maximum(error))
end

function train_table()
    agent = TabularAgent(learning_rate=1.,discount=GAMMA,epsilon=0.)
    for _ in 1:prod(GRID), s in CELLS, a in 1:4
        next,reward,done = step!(world(s),a)
        q_learning_update!(agent,s,a,reward,next,done)
    end
    return s -> q_values!(agent,s)
end

function fit!(model,optimizer,transitions,updates,sync_interval)
    target = deepcopy(model)
    state = Flux.setup(optimizer,model)
    config = DQNConfig(discount=GAMMA,double_q=true,huber_delta=10)
    for k in 1:updates
        loss,errors = dqn_update!(model,target,state,transitions;config)
        @assert isfinite(loss) && all(isfinite,errors)
        k%sync_interval==0 && hard_update!(target,model)
    end
    return s -> vec(model(feature(s)))
end

function run()
    isempty(ARGS) || ARGS==["--smoke"] || error("only --smoke is supported")
    BLAS.set_num_threads(1)
    dist,reference = oracle()
    transitions = dataset()
    println("Julia=",VERSION," Flux=",pkgversion(Flux)," states=14 actions=4 transitions=56",
            " discount=",GAMMA," evaluation step limit=16")
    table = assess("tabular",train_table(),dist,reference)
    @assert table.shortest==14 && table.max_error<1e-5
    # Each parameter belongs to exactly one transition. Descent at the
    # batch size cancels the mean over 56 entries, making one full Bellman
    # backup per iteration in the quadratic region of the Huber objective.
    linear = Flux.Dense(zeros(Float32,4,16),false)
    policy = fit!(linear,Flux.Descent(Float32(length(transitions))),transitions,16,1)
    exact = assess("linear Double DQN",policy,dist,reference)
    @assert exact.shortest==14 && exact.max_error<1e-5
    isempty(ARGS) || return
    for seed in (9601,9602,9603)
        Random.seed!(seed)
        model = DuelingNetwork(16,4;hidden_dim=32)
        learned = fit!(model,Flux.Adam(0.005f0),transitions,600,20)
        assess("dueling Double DQN seed=$seed",learned,dist,reference)
    end
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && GridWorldStudy.run()
