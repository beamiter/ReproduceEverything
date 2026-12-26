mutable struct Episode
    seed::Int
    env::Table
    history::Matrix{Float32}
    rng::LegacyRNG
    poses::Vector{NTuple{5,Float64}}
    targets::Vector{NTuple{2,Float32}}
    overlaps::Vector{Float64}
end

function Episode(seed)
    rng = noise_stream(seed + 1_000_000)
    env = Table(seed)
    first = observe(env)
    Episode(seed, env, hcat(first, first), rng, [state(env)], NTuple{2,Float32}[], Float64[])
end

finished(ep) = !isempty(ep.overlaps) && ep.overlaps[end] > 0.95

function execute!(ep, target)
    sample = step!(ep.env, target)
    @views ep.history[:,1] .= ep.history[:,2]
    ep.history[:,2] .= sample.obs
    push!(ep.poses, sample.pose)
    push!(ep.targets, (target[1],target[2]))
    push!(ep.overlaps, sample.coverage)
end

function record(ep)
    best = maximum(ep.overlaps)
    (; seed=ep.seed, steps=length(ep.targets), score=min(1.,best/0.95), success=finished(ep),
       best, poses=ep.poses, targets=ep.targets, overlaps=ep.overlaps)
end

"""Roll out independent initial states. Replan from the last two observations after eight actions."""
function rollouts(p::Policy, seeds; max_steps=300, on_chunk=nothing)
    max_steps isa Integer && max_steps > 0 || throw(ArgumentError("max_steps must be positive"))
    episodes = Episode[]
    try
        for seed in seeds
            push!(episodes, Episode(seed))
        end
        for start in 1:8:max_steps
            active = filter(!finished, episodes)
            isempty(active) && break
            targets = plan_batch(p, [ep.history for ep in active], [sample_noise!(ep.rng) for ep in active])
            for (j,ep) in enumerate(active)
                for k in 2:min(9,max_steps-start+2)
                    execute!(ep, @view targets[:,10(j-1)+k])
                    finished(ep) && break
                end
            end
            isnothing(on_chunk) || on_chunk(start, length(active))
        end
        record.(episodes)
    finally
        for ep in episodes
            close(ep.env)
        end
    end
end

rollout(p::Policy, seed::Integer; kwargs...) = only(rollouts(p, (seed,); kwargs...))
