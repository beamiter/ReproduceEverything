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
function layout(size, goal, trap)
    cells = [(r,c) for c in 1:size[2] for r in 1:size[1] if (r,c) ∉ (goal,trap)]
    return (;size,goal,trap,cells)
end
const DEFAULT = layout(GRID,GOAL,TRAP)
const CELLS = DEFAULT.cells
const DIRECTIONS = ((-1,0),(1,0),(0,-1),(0,1))

world(start, m=DEFAULT) = GridWorld(size=m.size,start=start,goal=m.goal,trap=m.trap,
                         step_reward=STEP,goal_reward=1,trap_reward=-1)
feature(cell, m=DEFAULT) = Float32.(1:prod(m.size) .== LinearIndices(m.size)[cell...])

# Independent grid graph. Breadth-first distances determine the optimum
# because the goal is rewarding and every nonterminal step has negative cost.
function neighbor(cell,action,m=DEFAULT)
    r,c = cell .+ DIRECTIONS[action]
    return (clamp(r,1,m.size[1]),clamp(c,1,m.size[2]))
end

function oracle(m=DEFAULT)
    queue = [m.goal]
    dist = Dict(m.goal => 0)
    while !isempty(queue)
        here = popfirst!(queue)
        for a in 1:4
            next = neighbor(here,a,m)
            (next==m.trap || haskey(dist,next)) && continue
            dist[next] = dist[here]+1
            push!(queue,next)
        end
    end
    @assert length(dist)==length(m.cells)+1
    γ = Float64(GAMMA)
    value(d) = STEP*(1-γ^(d-1))/(1-γ) + γ^(d-1)
    function action_value(cell,a)
        next = neighbor(cell,a,m)
        next==m.goal && return 1.
        next==m.trap && return -1.
        return STEP + γ*value(dist[next])
    end
    return dist,[action_value(s,a) for a in 1:4,s in m.cells]
end

function dataset(m=DEFAULT)
    samples = Transition{Vector{Float32}}[]
    for cell in m.cells, action in 1:4
        next,reward,done = step!(world(cell,m),action)
        @assert next==neighbor(cell,action,m) && done==(next in (m.trap,m.goal))
        push!(samples,Transition(feature(cell,m),action,reward,feature(next,m),done))
    end
    @assert length(samples)==4*length(m.cells)
    return samples
end

function assess(label,q,dist,reference,m=DEFAULT)
    predicted = hcat(q.(m.cells)...)
    @assert size(predicted)==size(reference) && all(isfinite,predicted)
    error = abs.(predicted .- reference)
    reached = shortest = traps = 0
    steps = Int[]
    for cell in m.cells
        env = world(cell,m)
        state = reset!(env)
        for t in 1:prod(m.size)
            action = argmax(q(state))
            state,_,done = step!(env,action)
            done || continue
            traps += state==m.trap
            reached += state==m.goal
            shortest += state==m.goal && t==dist[cell]
            state==m.goal && push!(steps,t)
            break
        end
    end
    @printf("%s reached=%d/%d shortest=%d/%d traps=%d cutoff=%d Q_mae=%.8g Q_max_error=%.8g\n",
            label,reached,length(m.cells),shortest,length(m.cells),traps,length(m.cells)-reached-traps,mean(error),maximum(error))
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
