struct DecisionTransformer{D,E,L,A,F}
    state::D
    rtg::D
    action::E
    time::E
    norm1::L
    attention::A
    norm2::L
    feedforward::F
    norm3::L
    head::D
end

Flux.@layer DecisionTransformer

"""
    DecisionTransformer(state_dim, n_actions; hidden_dim=32, nheads=2,
                        max_timestep=1024, rng=Random.default_rng())

A small discrete Decision Transformer with one pre-normalized causal
attention block, a residual feedforward network and learned absolute times.
Each step contributes (return-to-go, state, action), in that order. Supply
returns in the same units at training and execution. The model predicts
only action logits. Use one trajectory or contiguous window per column.
"""
function DecisionTransformer(state_dim::Integer, n_actions::Integer; hidden_dim::Integer=32,
                             nheads::Integer=2, max_timestep::Integer=1024,
                             rng::AbstractRNG=Random.default_rng())
    f = _positive_integer("state_dim",state_dim)
    a = _positive_integer("n_actions",n_actions)
    d = _positive_integer("hidden_dim",hidden_dim)
    h = _positive_integer("nheads",nheads)
    t = _positive_integer("max_timestep",max_timestep)
    d >= 2 && d % h == 0 || throw(ArgumentError("hidden_dim must be at least 2 and divisible by nheads"))
    init = Flux.glorot_uniform(rng)
    return DecisionTransformer(
        Flux.Dense(f => d; init), Flux.Dense(1 => d; init),
        Flux.Embedding(a => d; init), Flux.Embedding(t => d; init),
        Flux.LayerNorm(d), Flux.MultiHeadAttention(d; nheads=h, init),
        Flux.LayerNorm(d), Flux.Chain(Flux.Dense(d => 4d, Flux.gelu; init),
                                     Flux.Dense(4d => d; init)),
        Flux.LayerNorm(d), Flux.Dense(d => a; init))
end

function _dt_ids(ids, active, limit, label)
    all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= limit, ids[active]) ||
        throw(ArgumentError("valid $label must be integer IDs in 1:$limit"))
    return Int.(ifelse.(active,ids,1))
end

function _dt_batch(model, states, actions, returns_to_go, timesteps, valid)
    states isa AbstractArray{<:Real} && ndims(states) in (2,3) && !isempty(states) &&
        size(states,1) == size(model.state.weight,2) ||
        throw(DimensionMismatch("expected states with shape features × time [× batch]"))
    Base.require_one_based_indexing(states)
    shape = Base.tail(size(states))
    t,b = size(states,2),size(states,3)
    field(x,name) = reshape(_rollout_field(x,shape,name),t,b)
    active = isnothing(valid) ? trues(t,b) : _episode_flags("valid",field(valid,"valid"))
    keep = findall(vec(active))
    isempty(keep) && throw(ArgumentError("at least one valid decision is required"))
    ids = _dt_ids(field(actions,"actions"),active,size(model.action.weight,2),"actions")
    raw_time = isnothing(timesteps) ? cumsum(active;dims=1) : field(timesteps,"timesteps")
    times = _dt_ids(raw_time,active,size(model.time.weight,2),"timesteps")
    for j in 1:b
        all(>(0),diff(times[active[:,j],j])) ||
            throw(ArgumentError("valid timesteps must increase strictly within a trajectory"))
    end
    # Never embed padding sentinels, even where attention is masked.
    x = Float32.(ifelse.(reshape(active,1,t,b),reshape(states,:,t,b),0f0))
    rtg = Float32.(ifelse.(active,field(returns_to_go,"returns_to_go"),0f0))
    all(isfinite,x) && all(isfinite,rtg) ||
        throw(ArgumentError("valid states and returns must be finite in Float32"))
    # Flux attention scores have axes (key, query, head, batch). Padded
    # queries attend only to themselves to avoid a softmax over all -Inf.
    live = repeat(active;inner=(3,1))
    key = reshape(1:3t,3t,1)
    query = reshape(1:3t,1,3t)
    mask = ifelse.(reshape(live,1,3t,1,b),
                   (key .<= query) .& reshape(live,3t,1,1,b),key .== query)
    return (;x,rtg=reshape(rtg,1,t,b),ids,times,active,keep,mask)
end

function _dt_predict(model, batch)
    time = model.time(batch.times)
    r = model.rtg(batch.rtg) .+ time
    s = model.state(batch.x) .+ time
    a = model.action(batch.ids) .+ time
    d,t,b = size(s)
    # Column-major reshape interleaves the three modalities at every step.
    tokens = reshape(vcat(r,s,a),d,3t,b)
    h = tokens .+ first(model.attention(model.norm1(tokens);mask=batch.mask))
    h = h .+ model.feedforward(model.norm2(h))
    # State tokens precede their action labels, so the diagonal is safe.
    logits = model.head(model.norm3(h[:,2:3:end,:]))
    all(isfinite,logits) || throw(ArgumentError("non-finite Decision Transformer logits"))
    return ifelse.(reshape(batch.active,1,t,b),logits,0f0)
end

"""
    decision_transformer_logits(model, states, actions, returns_to_go;
                                timesteps=nothing, valid=nothing)

Teacher-forced logits of shape actions × time × batch. States are features
× time × batch. Other inputs are time × batch. Drop the last dimension
of all arrays for a single trajectory. Only earlier actions are visible.
Padding marked false in valid is ignored and returns zero logits. Times
are 1-based, strictly increasing on valid slots, defaulting to 1,2,... per
column. Pass original timesteps for cropped windows.
"""
function decision_transformer_logits(model::DecisionTransformer, states, actions, returns_to_go;
                                     timesteps=nothing, valid=nothing)
    batch = _dt_batch(model,states,actions,returns_to_go,timesteps,valid)
    logits = _dt_predict(model,batch)
    return ndims(states) == 2 ? dropdims(logits;dims=3) : logits
end

function _dt_loss(model,batch)
    scores = _dt_predict(model,batch)
    return bc_loss(reshape(scores,size(scores,1),:)[:,batch.keep],batch.ids[batch.keep])
end

"""Mean negative log probability of the recorded actions over valid steps."""
function decision_transformer_loss(model::DecisionTransformer, states, actions, returns_to_go;
                                   timesteps=nothing, valid=nothing)
    return _dt_loss(model,_dt_batch(model,states,actions,returns_to_go,timesteps,valid))
end

"""Apply one Flux optimizer step on a trajectory batch and return the pre-step loss."""
function decision_transformer_update!(model::DecisionTransformer, opt, states, actions, returns_to_go;
                                      timesteps=nothing, valid=nothing)
    batch = _dt_batch(model,states,actions,returns_to_go,timesteps,valid)
    loss, grad = _rl_gradient(m -> _dt_loss(m,batch), model)
    Flux.update!(opt,model,grad)
    return loss
end

"""
    decision_transformer_action(model, states, past_actions, returns_to_go;
                                timesteps=nothing, deterministic=true, rng=...)

Choose the next action from a single unpadded prefix with T state columns,
T desired returns and exactly T-1 past actions. Use Int[] at the first
step. For undiscounted returns subtract the last received reward before
appending the next desired return. Greedy ties take the first action.
"""
function decision_transformer_action(model::DecisionTransformer, states::AbstractMatrix,
                                     past_actions::AbstractVector, returns_to_go;
                                     timesteps=nothing, deterministic::Bool=true,
                                     rng::AbstractRNG=Random.default_rng())
    length(past_actions) == size(states,2)-1 ||
        throw(DimensionMismatch("expected one past action per completed step"))
    all(a -> a isa Integer && !(a isa Bool),past_actions) ||
        throw(ArgumentError("past actions must be integer IDs"))
    # The final dummy token follows the state being queried.
    scores = decision_transformer_logits(model,states,vcat(past_actions,1),returns_to_go;timesteps)
    last = scores[:,end]
    return deterministic ? argmax(last) : sample_categorical(rng,softmax(last))
end
