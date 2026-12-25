"""
    RL2Policy(observation_dim, n_actions; hidden_dim=32, rng=Random.default_rng())

Discrete RL² with a tanh recurrent cell and a categorical policy head.
The input order is observation, previous action (one-hot), previous reward,
and previous episode-end flag. The model stores no live task state.
"""
struct RL2Policy{C,H}
    cell::C
    head::H
end
Flux.@layer RL2Policy

function RL2Policy(observation_dim::Integer,n_actions::Integer;
                   hidden_dim::Integer=32,rng::AbstractRNG=Random.default_rng())
    d = _positive_integer("observation_dim",observation_dim)
    a = _positive_integer("n_actions",n_actions)
    h = _positive_integer("hidden_dim",hidden_dim)
    d <= typemax(Int)-a-2 || throw(ArgumentError("input width overflow"))
    init = Flux.glorot_uniform(rng)
    cell = Flux.RNNCell((d+a+2) => h,tanh;init_kernel=init,init_recurrent_kernel=init)
    return RL2Policy(cell,Flux.Dense(h => a;init))
end

function _rl2_shape(model)
    h,width = size(model.cell.Wi)
    count = size(model.head.weight,1)
    return width-count-2,count,h
end

"""
    rl2_step(model, observation, hidden=nothing; previous_action=0,
             previous_reward=0, previous_done=false, task_start=isnothing(hidden))

Evaluate one observation vector and return `(;logits,hidden)`. Pass the
returned hidden vector and actual feedback into the next decision even
after an episode ends. On task_start both hidden state and feedback are
zeroed. Sample from softmax(logits) when collecting on-policy histories.
"""
function rl2_step(model::RL2Policy,observation,hidden=nothing;previous_action=0,
                  previous_reward=0,previous_done::Bool=false,task_start::Bool=isnothing(hidden))
    d,a,h = _rl2_shape(model)
    T = eltype(model.cell.Wi)
    observation isa AbstractVector{<:Real} && length(observation)==d ||
        throw(DimensionMismatch("expected a single observation vector"))
    if task_start
        input = vcat(T.(observation),zeros(T,a+2))
        state = zeros(T,h)
    else
        hidden isa AbstractVector{<:Real} && length(hidden)==h ||
            throw(DimensionMismatch("expected a hidden vector from the previous step"))
        previous_action isa Integer && !(previous_action isa Bool) ||
            throw(ArgumentError("invalid previous action"))
        checkbounds(1:a,previous_action)
        previous_reward isa Real || throw(ArgumentError("invalid previous reward"))
        input = vcat(T.(observation),T.((1:a) .== previous_action),T(previous_reward),T(previous_done))
        state = T.(hidden)
    end
    all(isfinite,input) && all(isfinite,state) || throw(ArgumentError("non-finite policy input"))
    _, next = model.cell(input,state)
    logits = model.head(next)
    all(isfinite,logits) || throw(ArgumentError("non-finite RL² logits"))
    return (;logits,hidden=next)
end

# Assemble the feedback with a one-step lag before differentiating. Nothing
# about the current action or reward is available when predicting that action.
function _rl2_data(model,observations,actions,rewards,episode_ends,task_starts)
    d,a,_ = _rl2_shape(model)
    T = eltype(model.cell.Wi)
    observations isa AbstractArray{<:Real,3} && !isempty(observations) && size(observations,1)==d ||
        throw(DimensionMismatch("expected observation features × time × batch"))
    steps,batch = size(observations,2),size(observations,3)
    shape = (steps,batch)
    field(x,name) = reshape(_rollout_field(x,shape,name),shape)
    ids = field(actions,"actions")
    all(i -> i isa Integer && !(i isa Bool),ids) || throw(ArgumentError("invalid action IDs"))
    all(i -> 1 <= i <= a,ids) || throw(BoundsError(1:a,ids))
    r = field(rewards,"rewards")
    r isa AbstractMatrix{<:Real} || throw(ArgumentError("expected numeric rewards"))
    ends = _episode_flags("episode_ends",field(episode_ends,"episode_ends"))
    starts = if isnothing(task_starts)
        vcat(trues(1,batch),falses(steps-1,batch))
    else
        _episode_flags("task_starts",field(task_starts,"task_starts"))
    end
    all(starts[1,:]) && all(.!starts[2:end,:] .| ends[1:end-1,:]) ||
        throw(ArgumentError("each column and each new task must begin at an episode boundary"))
    input = zeros(T,d+a+2,steps,batch)
    input[1:d,:,:] .= observations
    for b in 1:batch,t in 2:steps
        starts[t,b] && continue
        input[d+ids[t-1,b],t,b] = 1
        input[d+a+1,t,b] = r[t-1,b]
        input[d+a+2,t,b] = ends[t-1,b]
    end
    all(isfinite,input) && all(x -> isfinite(Float64(x)),r) ||
        throw(ArgumentError("observations and rewards must be finite"))
    return (;input,actions=Int.(ids),rewards=Float64.(r),ends,starts)
end

function _rl2_unroll(model,data)
    steps,batch = size(data.actions)
    _,a,h = _rl2_shape(model)
    T = eltype(data.input)
    state = zeros(T,h,batch)
    output = Flux.Zygote.Buffer(data.input,a,steps,batch)
    for t in 1:steps
        # The mask cuts the gradient across task boundaries as well.
        previous = ifelse.(data.starts[t:t,:],zero(T),state)
        _,state = model.cell(data.input[:,t,:],previous)
        output[:,t,:] = model.head(state)
    end
    logits = copy(output)
    all(isfinite,logits) || throw(ArgumentError("non-finite RL² logits"))
    return logits
end

"""
    rl2_logits(model, observations, actions, rewards, episode_ends; task_starts=nothing)

Return action × time × batch logits before each recorded action. Supply
observations as features × time × batch, other arrays as time × batch.
Each column starts a new task. Additional true task_starts must follow
episode endings. An episode end alone keeps both memory and feedback.
"""
function rl2_logits(model::RL2Policy,observations,actions,rewards,episode_ends;task_starts=nothing)
    data = Flux.ChainRulesCore.ignore_derivatives() do
        _rl2_data(model,observations,actions,rewards,episode_ends,task_starts)
    end
    return _rl2_unroll(model,data)
end

function _rl2_training(model,obs,actions,rewards,ends,starts,discount,weights)
    data = _rl2_data(model,obs,actions,rewards,ends,starts)
    all(data.ends[end,:]) || throw(ArgumentError("training requires complete task histories"))
    !(discount isa Bool) && 0 <= discount <= 1 || throw(ArgumentError("invalid discount"))
    gamma = Float64(discount)
    steps,batch = size(data.actions)
    w = _quantile_weights(weights,batch)
    returns = similar(data.rewards)
    coefficients = similar(returns)
    for b in 1:batch
        running = 0.0
        for t in steps:-1:1
            running = data.rewards[t,b] + gamma*running
            returns[t,b] = running
            data.starts[t,b] && (running=0.0)
        end
        # Discount relative to the start of the task, not the episode.
        scale = (isnothing(w) ? 1/batch : w[b])/steps
        factor = scale
        for t in 1:steps
            data.starts[t,b] && (factor=scale)
            coefficients[t,b] = factor*returns[t,b]
            factor *= gamma
        end
    end
    all(isfinite,returns) || throw(ArgumentError("non-finite task returns"))
    return (;data...,returns,coefficients)
end

function _rl2_objective(model,data)
    z = _rl2_unroll(model,data)
    logp = action_logprobs(reshape(Float64.(z),size(z,1),:),vec(data.actions))
    return -sum(_masked_log_product(vec(data.coefficients),logp))
end

"""
    rl2_loss(model, observations, actions, rewards, episode_ends;
             task_starts=nothing, discount=1, weights=nothing)

Task-level REINFORCE surrogate with full backpropagation through time.
At task-local step k (starting at zero) weight the log probability by
discount^k times its discounted return-to-go. Sum within each column and
divide by its number of steps. Optional nonnegative column weights are
normalized to sum to one. Histories, returns and weights are detached.
"""
function rl2_loss(model::RL2Policy,observations,actions,rewards,episode_ends;
                  task_starts=nothing,discount::Real=1,weights=nothing)
    data = Flux.ChainRulesCore.ignore_derivatives() do
        _rl2_training(model,observations,actions,rewards,episode_ends,task_starts,discount,weights)
    end
    return _rl2_objective(model,data)
end

"""
    rl2_update!(model, opt, observations, actions, rewards, episode_ends; kwargs...)

One Flux step on complete, unpadded on-policy task histories, using the
layout of rl2_logits and the keywords of rl2_loss. For exact enumeration
pass the current probability of each full history as its weight. Return
the pre-update loss and task returns-to-go (time × batch).
"""
function rl2_update!(model::RL2Policy,opt,observations,actions,rewards,episode_ends;
                     task_starts=nothing,discount::Real=1,weights=nothing)
    data = _rl2_training(model,observations,actions,rewards,episode_ends,task_starts,discount,weights)
    loss, grad = _rl_gradient(m -> _rl2_objective(m,data),model)
    Flux.update!(opt,model,grad)
    return (;loss,data.returns)
end
