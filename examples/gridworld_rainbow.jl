# julia --startup-file=no --project=rl examples/gridworld_rainbow.jl [--smoke]
module GridWorldRainbow
using Flux, LinearAlgebra, Random
include("gridworld_dqn.jl")
using .GridWorldStudy.JuliaFunRL
const G = GridWorldStudy
const SUPPORT = collect(range(-1f0, 1f0; length=51))
const BATCH = 32

function records()
    # An exhaustive fixed behavior dataset. From every starting cell try
    # each direction for up to three steps, stopping immediately at a terminal.
    # Flush partial windows at the time limit and bootstrap their final state.
    data = Transition{Vector{Float32}}[]
    accumulator = NStepAccumulator{Vector{Float32}}(3, G.GAMMA)
    for start in G.CELLS, action in 1:4
        env = G.world(start)
        cell = reset!(env)
        for k in 1:3
            next, reward, done = step!(env, action)
            step = Transition(G.feature(cell), action, reward, G.feature(next), done)
            append!(data, push!(accumulator, step; truncated=!done && k==3))
            done && break
            cell = next
        end
    end
    @assert Set(t.n_steps for t in data) == Set(1:3)
    return data
end

function assess(model, label)
    enable_noise!(model, false)
    q(cell) = vec(c51_expected_values(Flux.softmax(model(G.feature(cell)); dims=1), SUPPORT))
    fixed = stack(q.(G.CELLS))
    reset_noise!(model; rng=MersenneTwister(7))
    @assert fixed == stack(q.(G.CELLS))
    result = G.assess(label, q, G.oracle()...)
    enable_noise!(model, true)
    return result
end

function train(seed, updates)
    rng = MersenneTwister(seed)
    online = RainbowNetwork(prod(G.GRID), 4, length(SUPPORT); hidden_dim=32, rng, sigma=0.1)
    target = deepcopy(online)
    opt = Flux.setup(Flux.Adam(0.003f0), online)
    data = records()
    buffer = IndexedReplayBuffer{eltype(data)}(length(data); alpha=0.6, rng=MersenneTwister(seed+1))
    prefill!(buffer, data)
    println("Rainbow seed=", seed, " transitions=", length(buffer), " batch=", BATCH,
            " atoms=", length(SUPPORT), " updates=", updates)
    before = assess(online, "before")
    seen = falses(length(buffer))
    for k in 1:updates
        stats = rainbow_replay_update!(online, target, opt, buffer, BATCH, SUPPORT;
            discount=G.GAMMA, beta=0.4 + 0.6*(k/updates), rng)
        @assert isfinite(stats.loss)
        seen[stats.slots] .= true
        k % 20 == 0 && hard_update!(target, online)
    end
    after = assess(online, "after")
    println("distinct slots sampled=", count(seen), "/", length(buffer))
    return before, after
end

function run()
    isempty(ARGS) || ARGS == ["--smoke"] || error("only --smoke is supported")
    BLAS.set_num_threads(1)
    before, after = train(9601, isempty(ARGS) ? 800 : 400)
    @assert after.shortest > before.shortest
    @assert after.shortest == length(G.CELLS)
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && GridWorldRainbow.run()
