export collect_recurrent_episode

struct _RecurrentActorStep
    observation::Vector{Float32}
    hidden::Vector{Float32}
    action::Int
    reward::Float32
end

function _actor_lengths(sequence_length::Integer,stride::Integer,max_steps::Integer)
    n = _positive_integer("sequence_length",sequence_length)
    gap = _positive_integer("stride",stride)
    gap <= n || throw(ArgumentError("stride cannot exceed sequence_length"))
    return n,gap,_positive_integer("max_steps",max_steps)
end

function _actor_epsilon(epsilon)
    epsilon isa Real && !(epsilon isa Bool) || throw(ArgumentError("expected numeric epsilon"))
    return _probability("epsilon",epsilon)
end

function _actor_observation(x,width=nothing,terminated=false)
    terminated && isnothing(x) && return fill(NaN32,width)
    x isa AbstractVector{<:Real} && !isempty(x) && (isnothing(width) || length(x)==width) ||
        throw(DimensionMismatch("expected a nonempty observation vector of consistent width"))
    # Snapshot even Float32 inputs. An environment may reuse its observation buffer.
    observation = Vector{Float32}(x)
    terminated || all(isfinite,observation) || throw(ArgumentError("non-finite observation"))
    return observation
end

function _actor_sequence(history,t,successor,terminated)
    n = length(history)
    window = history[mod1.(t-n+1:t,n)]
    observations = [item.observation for item in window]
    push!(observations,successor)
    flags = falses(n)
    flags[end] = terminated
    return RecurrentSequence(stack(observations),[item.action for item in window],
                             [item.reward for item in window],flags;
                             initial_state=first(window).hidden)
end

"""
    collect_recurrent_episode(model, reset, step; sequence_length, stride=sequence_length,
                              max_steps=sequence_length, epsilon=0, rng=Random.default_rng())

Run one CPU actor episode with a `RecurrentQNetwork`. Call `reset(rng)` for
the first observation vector and `step(action, rng)` for each subsequent
`(observation, reward, terminated)`. Only a true terminal may omit its
observation using `nothing`. A time limit keeps the successor for bootstrap.
Every decision, including uniform exploration with probability `epsilon`,
advances the recurrent state.

Return `(; sequences, steps, return_sum, terminated)`. The undiscounted
return counts each step once. Replay windows contain `sequence_length`
transitions, their final successor and the hidden state immediately before
the first observation. Window starts advance by `1 ≤ stride ≤ sequence_length`.
If necessary, one extra window ends at the last transition. To avoid gaps
between learning suffixes, choose `stride ≤ sequence_length - burn_in`.
Short episodes yield an empty `Vector{RecurrentSequence}` without padding.
"""
function collect_recurrent_episode(model::RecurrentQNetwork,reset,step;
        sequence_length::Integer,stride::Integer=sequence_length,
        max_steps::Integer=sequence_length,epsilon::Real=0,rng::AbstractRNG=Random.default_rng())
    n,gap,limit = _actor_lengths(sequence_length,stride,max_steps)
    epsilon = _actor_epsilon(epsilon)

    sequences = RecurrentSequence[]
    history = _RecurrentActorStep[]
    partials = Float64[]
    x = _actor_observation(reset(rng))
    h = reshape(Flux.initialstates(model.cell),:,1)
    for t in 1:limit
        before = Vector{Float32}(vec(h))
        values,h = _rnn_step(model,reshape(x,:,1),h)
        action = epsilon_greedy(identity,values,length(values);epsilon,rng)
        result = step(action,rng)
        result isa Union{Tuple,NamedTuple} && length(result)==3 ||
            throw(ArgumentError("step must return (observation, reward, terminated)"))
        successor,reward,done = result
        terminated = only(_episode_flags("terminated",(done,)))
        successor = _actor_observation(successor,length(x),terminated)
        reward isa Real || throw(ArgumentError("expected a real reward"))
        r = _finite_float32("reward",reward)
        _add_reward!(partials,Float64(r))

        # Retain at most one window, including possible off-stride starts.
        item = _RecurrentActorStep(x,before,action,r)
        if t <= n
            push!(history,item)
        else
            history[mod1(t,n)] = item
        end
        finished = terminated || t == limit
        if t >= n && (finished || iszero((t-n) % gap))
            push!(sequences,_actor_sequence(history,t,successor,terminated))
        end
        finished && return (;sequences,steps=t,return_sum=_reward_total(partials),terminated)
        x = successor
    end
end
