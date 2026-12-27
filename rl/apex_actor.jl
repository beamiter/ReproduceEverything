export collect_apex_episode

function _apex_values(model,states,actions=nothing)
    values = model(states)
    values isa AbstractMatrix{<:Real} && !isempty(values) && size(values,2)==size(states,2) &&
        (isnothing(actions) || size(values,1)==actions) ||
        throw(DimensionMismatch("expected an actions × batch matrix of consistent size"))
    all(isfinite,values) || throw(ArgumentError("non-finite actor action values"))
    return values
end

"""
    collect_apex_episode(online, target, reset, step; max_steps, n_steps=3,
                         config=DQNConfig(), epsilon=0, rng=Random.default_rng())

Run an Ape-X DQN actor with fixed, deterministic CPU network snapshots.
Each network maps feature columns to action-value columns. `reset(rng)`
returns a vector and `step(action, rng)` returns `(observation, reward,
terminated)`. A terminal successor may be `nothing`. At a time limit the
last observation is required for bootstrapping.

Return `(; items, errors, steps, return_sum, terminated)`. Each decision
produces one n-step transition, including shorter windows at the end.
The signed TD errors are aligned with the transitions, for insertion
into prioritized replay. Only replay applies the absolute value and
priority offset. Use the same discount on the actor and learner.
"""
function collect_apex_episode(online,target,reset,step;
        max_steps::Integer,n_steps::Integer=3,config::DQNConfig=DQNConfig(),
        epsilon::Real=0,rng::AbstractRNG=Random.default_rng())
    limit = _positive_integer("max_steps",max_steps)
    epsilon = _actor_epsilon(epsilon)
    queue = NStepAccumulator{Vector{Float32}}(n_steps,config.discount)
    items = Transition{Vector{Float32}}[]
    partials = Float64[]
    state = _actor_observation(reset(rng))
    n_actions = nothing
    for t in 1:limit
        values = _apex_values(online,reshape(state,:,1),n_actions)
        n_actions = size(values,1)
        action = epsilon_greedy(identity,values,n_actions;epsilon,rng)
        result = step(action,rng)
        result isa Union{Tuple,NamedTuple} && length(result)==3 ||
            throw(ArgumentError("step must return (observation, reward, terminated)"))
        successor,reward,done = result
        terminated = only(_episode_flags("terminated",(done,)))
        successor = _actor_observation(successor,length(state),terminated)
        reward isa Real || throw(ArgumentError("expected a real reward"))
        item = Transition(state,action,reward,successor,terminated)
        _add_reward!(partials,Float64(item.reward))
        append!(items,push!(queue,item;truncated=!terminated && t==limit))
        terminated && break
        state = successor
    end

    # Use the learner's target logic, including Double DQN selection and
    # masking terminal observations before either bootstrap forward pass.
    batch = _transition_batch(items)
    predict = x -> _apex_values(online,x,n_actions)
    evaluate = x -> _apex_values(target,x,n_actions)
    targets = _transition_targets(batch,predict,evaluate,config)
    residuals = td_errors(predict(batch.states),batch.actions,targets)
    errors = Float32[_finite_float32("actor TD error",e) for e in residuals]
    return (;items,errors,steps=length(items),return_sum=_reward_total(partials),
            terminated=last(items).terminated)
end
