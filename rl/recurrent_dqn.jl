export r2d2_rescale, r2d2_unscale

function _r2d2_epsilon(epsilon)
    epsilon isa Real && !(epsilon isa Bool) && epsilon >= 0 && isfinite(Float64(epsilon)) ||
        throw(ArgumentError("rescaling epsilon must be finite and nonnegative"))
    return Float64(epsilon)
end

"""
    r2d2_rescale(x; epsilon=0.001)

Map a scalar return to the R2D2 network scale in Float64 using
`sign(x) * (sqrt(1 + abs(x)) - 1) + epsilon * x`. The transform is strictly
increasing for finite, nonnegative epsilon, so greedy actions are unchanged.
"""
function r2d2_rescale(x::Real; epsilon=0.001)
    e = _r2d2_epsilon(epsilon)
    value = Float64(x)
    # Rationalize near zero. At the other extreme use the square root
    # directly so that its reciprocal cannot round the result up to 2^512.
    s = sqrt(1 + abs(value))
    y = s < 2 ? value * (e + inv(s + 1)) : muladd(e,value,copysign(s - 1,value))
    isfinite(y) || throw(ArgumentError("rescaled value must be finite in Float64"))
    return y
end

"""
    r2d2_unscale(y; epsilon=0.001)

Convert a scalar network prediction back to a return in Float64. Use the
same epsilon as in [`r2d2_rescale`](@ref), including for epsilon zero.
"""
function r2d2_unscale(y::Real; epsilon=0.001)
    e = _r2d2_epsilon(epsilon)
    value = Float64(y)
    # For t = sqrt(1 + |x|) - 1, solve e*t² + (1 + 2e)*t = |y| for t ≥ 0.
    # Scale the coefficients to avoid overflow and use the rationalized
    # root, which avoids subtraction and remains valid when e is zero.
    scale = max(1.0,e)
    b = (0.5 + e) / scale
    c = abs(value) / scale
    t = c / (b + sqrt(b*b + (e/scale)*c))
    x = value / (e + inv(t + 2))
    isfinite(x) || throw(ArgumentError("unscaled value must be finite in Float64"))
    return x
end

"""
    RecurrentQNetwork(input_dim, hidden_dim, n_actions; rng=Random.default_rng())

A GRU and a linear action-value head. Call `q, h = model(x, h)` on a single
observation or on feature × batch columns. Omit h at an episode start.
The two-argument constructor accepts a Flux cell with one vector state
(e.g. RNNCell) and a compatible head. Use deterministic forward passes.
"""
struct RecurrentQNetwork{C,H}
    cell::C
    head::H
end
Flux.@layer RecurrentQNetwork

function RecurrentQNetwork(input_dim::Integer, hidden_dim::Integer, n_actions::Integer;
                           rng::AbstractRNG=Random.default_rng())
    d = _positive_integer("input_dim",input_dim)
    h = _positive_integer("hidden_dim",hidden_dim)
    k = _positive_integer("n_actions",n_actions)
    init = Flux.glorot_uniform(rng)
    cell = Flux.GRUCell(d=>h;init_kernel=init,init_recurrent_kernel=init)
    return RecurrentQNetwork(cell,Flux.Dense(h=>k;init))
end

function (model::RecurrentQNetwork)(x, h=Flux.initialstates(model.cell))
    output, hidden = model.cell(x,h)
    return model.head(output), hidden
end

"""
    RecurrentSequence(observations, actions, rewards, terminated; initial_state=nothing)

One contiguous replay item with T transitions, T+1 observation columns and
a vector of action IDs, rewards and terminal flags. A terminal transition
must be last. Its unused successor may contain NaN. The optional initial
state is the stored hidden vector BEFORE processing observation 1. Use
nothing for a zero start. Do not pad or cross episode boundaries.
"""
struct RecurrentSequence
    observations::Matrix{Float32}
    actions::Vector{Int}
    rewards::Vector{Float32}
    terminated::BitVector
    initial_state::Union{Nothing,Vector{Float32}}
    function RecurrentSequence(observations,actions,rewards,terminated;initial_state=nothing)
        t = length(actions)
        observations isa AbstractMatrix{<:Real} && size(observations,2)==t+1 &&
            !isempty(observations) && t>0 || throw(DimensionMismatch("expected T+1 observation columns"))
        all(v -> v isa AbstractVector && length(v)==t,(actions,rewards,terminated)) ||
            throw(DimensionMismatch("expected three vectors of length T"))
        done = BitVector(_episode_flags("terminated",terminated))
        any(done[1:end-1]) && throw(ArgumentError("a sequence cannot cross an episode boundary"))
        x = Matrix{Float32}(observations)
        all(isfinite,view(x,:,1:t)) || throw(ArgumentError("current observations must be finite"))
        ids = [_positive_integer("action",a) for a in actions]
        r = Float32[_finite_float32("reward",v) for v in rewards]
        h = if initial_state !== nothing
            initial_state isa AbstractVector{<:Real} && !isempty(initial_state) ||
                throw(DimensionMismatch("expected an initial hidden vector"))
            Float32[_finite_float32("initial state",v) for v in initial_state]
        end
        new(x,ids,r,done,h)
    end
end

function _rnn_step(model,x,h)
    q,next = model(x,h)
    q isa AbstractMatrix{<:Real} && size(q,2)==size(x,2) && !isempty(q) &&
        size(next)==size(h) || throw(DimensionMismatch("invalid recurrent network output"))
    all(isfinite,q) && all(isfinite,next) || throw(ArgumentError("non-finite recurrent output"))
    return q,next
end

# Reconstruct hidden states separately, outside the differentiated unroll.
function _rnn_start(model,sequences,x,burn)
    zero_state = Flux.initialstates(model.cell)
    starts = map(s -> something(s.initial_state,zero_state),sequences)
    all(h -> size(h)==size(zero_state),starts) || throw(DimensionMismatch("hidden width mismatch"))
    h = stack(starts)
    for t in 1:burn
        _,h = _rnn_step(model,x[:,t,:],h)
    end
    return h
end

function _rnn_bootstrap(q,frozen,double_q)
    size(q)==size(frozen) || throw(DimensionMismatch("action counts differ"))
    selected = map(argmax,eachcol(double_q ? q : frozen))
    return gather_actions(frozen,selected)
end

function _rnn_batch(online,target,sequences,burn_in,n_steps,config,rescale_epsilon)
    epsilon = isnothing(rescale_epsilon) ? nothing : _r2d2_epsilon(rescale_epsilon)
    sequences isa AbstractVector{<:RecurrentSequence} && !isempty(sequences) ||
        throw(ArgumentError("expected a nonempty vector of sequences"))
    n = _positive_integer("n_steps",n_steps)
    dims = size(first(sequences).observations)
    all(s -> size(s.observations)==dims,sequences) ||
        throw(DimensionMismatch("replayed sequences must have matching observations and lengths"))
    T = dims[2]-1
    !(burn_in isa Bool) && 0 <= burn_in < T ||
        throw(ArgumentError("burn_in must leave a nonempty learning suffix"))
    burn = Int(burn_in)
    x = stack(s.observations for s in sequences)
    actions = stack(s.actions for s in sequences)
    last = findall(s -> !s.terminated[end],sequences)
    gamma = Float64(config.discount)
    # Local time 1 is the first training transition, not the first burn-in step.
    length_train, batch = T-burn, length(sequences)
    need_values = !iszero(gamma) && (length_train > n || !isempty(last))
    initial = _rnn_start(online,sequences,x,burn)
    h = initial
    frozen_h = need_values ? _rnn_start(target,sequences,x,burn) : nothing
    predictions = zeros(length_train,batch)
    values = zeros(length_train+1,batch)
    for t in 1:length_train
        input = x[:,burn+t,:]
        q,h = _rnn_step(online,input,h)
        predictions[t,:] = gather_actions(q,actions[burn+t,:])
        if need_values
            frozen,frozen_h = _rnn_step(target,input,frozen_h)
            if t > n
                values[t,:] = _rnn_bootstrap(q,frozen,config.double_q)
            end
        end
    end
    if !iszero(gamma) && !isempty(last)
        input = x[:,end,last]
        all(isfinite,input) || throw(ArgumentError("active successors must be finite"))
        q,_ = _rnn_step(online,input,h[:,last])
        frozen,_ = _rnn_step(target,input,frozen_h[:,last])
        values[end,last] = _rnn_bootstrap(q,frozen,config.double_q)
    end
    targets = similar(predictions)
    for b in 1:batch, t in 1:length_train
        steps = min(n,length_train-t+1)
        # For terminal sequences values[end,b] is exactly zero. A replay
        # cutoff instead bootstraps at the actual remaining horizon.
        partials = Float64[]
        power = 1.0
        for offset in 0:steps-1
            _add_reward!(partials,power*sequences[b].rewards[burn+t+offset])
            power *= gamma
        end
        continuation = values[t+steps,b]
        if !isnothing(epsilon)
            continuation = r2d2_unscale(continuation;epsilon)
        end
        _add_reward!(partials,power*continuation)
        total = _reward_total(partials)
        targets[t,b] = isnothing(epsilon) ? total : r2d2_rescale(total;epsilon)
    end
    return (;x,actions,burn,initial,targets,errors=predictions .- targets)
end

"""
    recurrent_dqn_targets(online, target, sequences; burn_in=0, n_steps=1,
                          config=DQNConfig(), rescale_epsilon=nothing)

Return a (T - burn_in) × batch matrix of n-step targets. Both networks
unroll the same observation histories, including their own burn-in. Double
DQN selects actions online and evaluates those actions on the target.
At a nonterminal fragment end, shorten the horizon and bootstrap. Only
true termination (or a zero discount) removes the final continuation.

By default predictions and targets are ordinary returns. With a nonnegative
`rescale_epsilon` (typically 0.001), both networks predict rescaled values.
Unscale the selected bootstrap, add it to the discounted raw rewards, then
rescale the entire n-step target. Zero enables the pure signed square root.
"""
function recurrent_dqn_targets(online,target,sequences;burn_in::Integer=0,
                               n_steps::Integer=1,config::DQNConfig=DQNConfig(),
                               rescale_epsilon=nothing)
    return _rnn_batch(online,target,sequences,burn_in,n_steps,config,rescale_epsilon).targets
end

function _rnn_loss(model,data,delta,weights)
    h = data.initial
    total = 0.
    for t in axes(data.targets,1)
        index = data.burn+t
        q,h = model(data.x[:,index,:],h)
        errors = Float64.(gather_actions(q,data.actions[index,:])) .- data.targets[t,:]
        total += huber_loss(errors;delta,weights)
    end
    return total / size(data.targets,1)
end

"""
    recurrent_dqn_update!(online, target, opt, sequences; burn_in=0, n_steps=1,
                          config=DQNConfig(), eta=0.9, weights=nothing, rescale_epsilon=nothing)

One CPU learner step over equal-length fragments. Truncated BPTT covers
only the suffix after burn-in. Average Huber losses across learning steps
and normalize one nonnegative importance weight per sequence. Priorities
use eta times max absolute TD error plus (1-eta) times mean absolute TD
error before weighting and before the update. Synchronize target separately.
With `rescale_epsilon` enabled as in [`recurrent_dqn_targets`](@ref), the
Huber loss, TD errors and priorities all use the network's rescaled units.
"""
function recurrent_dqn_update!(online,target,opt,sequences;burn_in::Integer=0,n_steps::Integer=1,
                               config::DQNConfig=DQNConfig(),eta::Real=0.9,weights=nothing,
                               rescale_epsilon=nothing)
    _check_disjoint(online,target)
    _offline_pair(online,target)
    0 <= eta <= 1 || throw(ArgumentError("eta must be in [0,1]"))
    data = _rnn_batch(online,target,sequences,burn_in,n_steps,config,rescale_epsilon)
    normalized = _quantile_weights(weights,length(sequences))
    absolute = abs.(data.errors)
    priorities = vec(eta .* maximum(absolute;dims=1) .+ (1-eta) .* mean(absolute;dims=1))
    all(isfinite,priorities) || throw(ArgumentError("non-finite sequence priority"))
    loss,grad = _rl_gradient(online) do m
        _rnn_loss(m,data,config.huber_delta,normalized)
    end
    Flux.update!(opt,online,grad)
    return (;loss,priorities,data.targets,data.errors)
end

"""
    recurrent_dqn_replay_update!(online, target, opt, buffer, batch_size; beta=0.4, ...)

Sample whole RecurrentSequence items from prioritized replay with
replacement, train with their importance weights and refresh the sampled
physical slots. The replay buffer adds epsilon once. Other keywords follow
`recurrent_dqn_update!` (except weights, provided by replay).
"""
function recurrent_dqn_replay_update!(online,target,opt,
        buffer::Union{IndexedReplayBuffer,PrioritizedReplayBuffer},batch_size::Integer;
        beta::Real=0.4,kwargs...)
    haskey(kwargs,:weights) && throw(ArgumentError("replay supplies the importance weights"))
    items,slots,weights = sample_batch(buffer,batch_size;beta)
    result = recurrent_dqn_update!(online,target,opt,items;weights,kwargs...)
    update_priorities!(buffer,slots,result.priorities)
    return (;result...,slots,weights)
end
