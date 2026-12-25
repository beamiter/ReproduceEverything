# Return-based reference state initialization from runners/reset_sampling.py.
# Values are stored in units of Vmax, so unvisited bins have value 1.
struct _ResetStep
    frame::Int
    reward::Float64
    terminated::Bool
    clip_end::Bool
    timed_out::Bool
end

struct ReturnSampler
    ends::Vector{Int}
    gamma::Float64
    horizon::Int
    vmax::Float64
    memory::Int
    steepness::Float64
    explore::Float64
    keep::Float64
    value::Vector{Float64}
    count::Vector{Int}
    effort::Vector{Float64}
    probabilities::Vector{Float64}
    cdf::Vector{Float64}
    window::Vector{_ResetStep}
end

"""
    ReturnSampler(lengths; gamma=0.99, horizon=20, max_step_reward=1,
                  memory=256, steepness=25, explore=0.5, keep=0.1)

Reset distribution over concatenated 50 Hz clips, using the 0.2 s bins of
mjlab's MotionCommand. Feed one control stream with `record_step!`, or
submit individual precomputed normalized samples with `record_return!`.
"""
function ReturnSampler(lengths::AbstractVector{<:Integer}; gamma=0.99, horizon::Integer=20,
                       max_step_reward=1.0, memory::Integer=256, steepness=25.0,
                       explore=0.5, keep=0.1)
    !isempty(lengths) && all(>=(2), lengths) ||
        throw(ArgumentError("each clip must contain at least two frames"))
    0 < gamma < 1 && horizon > 0 && memory > 0 ||
        throw(ArgumentError("invalid discount, horizon or memory"))
    isfinite(max_step_reward) && max_step_reward > 0 ||
        throw(ArgumentError("expected a positive maximum reward"))
    isfinite(steepness) && steepness >= 0 && explore >= 0 && keep >= 0 && explore + keep < 1 ||
        throw(ArgumentError("invalid return sampler mixture"))
    ends = cumsum(Vector{Int}(lengths))
    n = last(ends) ÷ 10 + 1
    ReturnSampler(ends, gamma, horizon, max_step_reward / (1 - gamma), memory,
                  steepness, explore, keep, ones(n), zeros(Int, n), zeros(n),
                  fill(1 / n, n), (1:n) ./ n, _ResetStep[])
end

# Zero-based global time is used only internally, as in the original sampler.
function _global_frame(s::ReturnSampler, clip_id, frame)
    start = clip_id == 1 ? 0 : s.ends[clip_id-1]
    1 <= frame <= s.ends[clip_id] - start || throw(ArgumentError("frame outside clip"))
    return start + frame - 1
end

_reset_bin(s, frame) = 1 + (frame * length(s.value)) ÷ last(s.ends)

"""Draw a one-based (clip_id, frame) with at least one following reference frame."""
function sample_start(rng, s::ReturnSampler)
    b = searchsortedlast(s.cdf, rand(rng))
    # mjlab reserves the final two frames when sampling the timeline, and
    # moves a draw on a clip's last frame back one within that same clip.
    total = last(s.ends) - 2
    bins = length(s.cdf)
    lo = b * total ÷ bins
    span = max(1, (b + 1) * total ÷ bins - lo)
    position = lo + rand(rng, 1:span)
    clip = searchsortedfirst(s.ends, position)
    start = clip == 1 ? 0 : s.ends[clip-1]
    return clip, min(position, s.ends[clip] - 1) - start
end

function _reset_distribution!(s)
    p = s.probabilities
    low = minimum(s.value)
    @. p = exp(-s.steepness * (s.value - low))
    p ./= sum(p)
    s.effort .+= abs2.(p)
    practice = s.keep / sum(s.effort)
    uniform = s.explore / length(p)
    @. p = uniform + (1 - s.explore - s.keep) * p + practice * s.effort
    p ./= sum(p)
    cumsum!(s.cdf, p)
    s.cdf[end] = 1
    return p
end

function _observe_bin!(s, b, value)
    s.count[b] += 1
    s.value[b] += (value - s.value[b]) / s.count[b]
end

"""Update one bin immediately from a measured return divided by Vmax."""
function record_return!(s::ReturnSampler, clip_id::Integer, frame::Integer, normalized_return::Real)
    isfinite(normalized_return) || throw(ArgumentError("non-finite return"))
    b = _reset_bin(s, _global_frame(s, clip_id, frame))
    s.count .= min.(s.count, s.memory)
    _observe_bin!(s, b, normalized_return)
    return _reset_distribution!(s)
end

function _update_window!(s)
    # Repeated visits to a bin in one episode count as one sample. Use the
    # previous value table for every bootstrap, including the end of a window.
    visits = Dict{Tuple{Int,Int},Tuple{Float64,Int}}()
    episode = 0
    next_return = 0.0
    clip_bootstrap = mean(s.value)
    for t in reverse(eachindex(s.window))
        step = s.window[t]
        done = step.terminated || step.clip_end || step.timed_out
        if done || t == length(s.window)
            episode += 1
            successor = min(step.frame + 1, last(s.ends) - 1)
            next_return = step.terminated ? 0.0 :
                step.clip_end ? clip_bootstrap : s.value[_reset_bin(s, successor)]
        end
        next_return = step.reward / s.vmax + s.gamma * next_return
        key = (episode, _reset_bin(s, step.frame))
        total, n = get(visits, key, (0.0, 0))
        visits[key] = (total + next_return, n + 1)
    end
    s.count .= min.(s.count, s.memory)
    for ((_, b), (total, n)) in visits
        _observe_bin!(s, b, total / n)
    end
    empty!(s.window)
    return _reset_distribution!(s)
end

"""
    record_step!(s, clip_id, frame, reward; terminated=false, clip_end=false, timed_out=false)

Record one pre-step frame and its unscaled reward. Falls bootstrap from zero,
clip completion from mean V, and timeouts from the next frame. Return the
new distribution every `horizon` steps and `nothing` between updates.
"""
function record_step!(s::ReturnSampler, clip_id::Integer, frame::Integer, reward::Real;
                      terminated=false, clip_end=false, timed_out=false)
    isfinite(reward) || throw(ArgumentError("non-finite step reward"))
    time = _global_frame(s, clip_id, frame)
    push!(s.window, _ResetStep(time, reward, terminated, clip_end, timed_out))
    return length(s.window) == s.horizon ? _update_window!(s) : nothing
end
