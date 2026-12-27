export start_apex_stream, next_apex_batch!, apex_replay_update!
export snapshot_apex_stream, resume_apex_stream

const _ApexTransition = Transition{Vector{Float32}}
const _ApexReplay = Union{IndexedReplayBuffer{_ApexTransition},
                          PrioritizedReplayBuffer{_ApexTransition}}
const _ApexStream = _ActorStream{F,A,Nothing} where {F,A}

# A distinct snapshot type prevents mixing Ape-X results with GRU sequences.
struct _ApexStreamSnapshot{S}
    settings::Vector{S}
    batches::Int
    episodes::Int
    seed::BigInt
    width::Nothing
    version::Int
    order::Vector{Int}
    events::Vector{NamedTuple}
end

# Actors need both networks to estimate initial replay priorities. The
# optimizer stays with the learner, whether replay is local or remote.
struct _ApexPolicy{O,T}
    online::O
    target::T
end

function _actor_rollouts(policy::_ApexPolicy,make_env,index,seed,episodes,settings)
    rng = MersenneTwister(seed)
    reset,step = make_env(index)
    items = _ApexTransition[]
    errors = Float32[]
    partials = Float64[]
    terminated = 0
    for _ in 1:episodes
        episode = collect_apex_episode(policy.online,policy.target,reset,step;rng,settings...)
        append!(items,episode.items)
        append!(errors,episode.errors)
        _add_reward!(partials,episode.return_sum)
        terminated += episode.terminated
    end
    stats = (;pid=Distributed.myid(),episodes,terminated,steps=length(items),
             return_sum=_reward_total(partials))
    return (;items,errors,stats)
end

"""
    start_apex_stream(online, target, make_env, pids; epsilons, batches_per_actor,
                      episodes_per_batch, max_steps, n_steps=3, config=DQNConfig(),
                      seed=1, policy_version=0, arrival_order=nothing)

Start one Ape-X DQN actor per remote Julia worker. Load JuliaFunRL and any
environment definitions on each worker first. Each dispatch serializes
ordinary CPU copies of the online and target networks. Use deterministic
networks and the same DQN configuration as the learner.

For each batch, `make_env(i)` receives the worker's 1-based position and
returns the reset and step callbacks of [`collect_apex_episode`](@ref).
Each logical actor has its own epsilon, batch budget and seeded random draws.
The first available batch normally wins. To reproduce a schedule, provide
`arrival_order` with each position repeated `batches_per_actor` times.

Consume with [`next_apex_batch!`](@ref). Use [`snapshot_apex_stream`](@ref)
between learner updates to preserve outstanding batches. In a finally block call
`close(stream)` to wait for outstanding batches and discard unread results.
The caller retains ownership of the workers.
"""
function start_apex_stream(online,target,make_env,pids::AbstractVector{<:Integer};
        epsilons::AbstractVector,batches_per_actor::Integer,episodes_per_batch::Integer,
        max_steps::Integer,n_steps::Integer=3,config::DQNConfig=DQNConfig(),
        seed::Integer=1,policy_version::Integer=0,arrival_order=nothing)
    actors = _actor_settings(pids,epsilons,seed;max_steps=_positive_integer("max_steps",max_steps),
                             n_steps=_positive_integer("n_steps",n_steps),config)
    policy = _ApexPolicy(online,target)
    return _start_actor_stream(policy,make_env,actors,nothing;batches_per_actor,episodes_per_batch,
                               seed,policy_version,arrival_order)
end

"""
    snapshot_apex_stream(stream)

Wait for outstanding Ape-X requests and copy their transitions, TD errors,
policy versions and delivery schedule. This neither delivers batches to
replay nor dispatches more work. On success the original stream stays usable.
A worker error invalidates the stream.

Save this serializable value at an update boundary alongside the matching
online and target networks, optimizer, replay and learner counters. Restore
the stream with [`resume_apex_stream`](@ref).
"""
snapshot_apex_stream(stream::_ApexStream) = _snapshot_actor_stream(_ApexStreamSnapshot,stream)

function _check_apex_transitions(items)
    isempty(items) && return
    width = length(first(items).state)
    for t in items
        width > 0 && length(t.state) == width == length(t.next_state) &&
            all(isfinite,t.state) && (t.terminated || all(isfinite,t.next_state)) &&
            t.action > 0 && t.n_steps > 0 && isfinite(t.reward) ||
            throw(ArgumentError("invalid replay transition"))
    end
end

function _check_pending_results(snapshot::_ApexStreamSnapshot)
    for event in snapshot.events
        result = event.result
        haskey(result,:items) && result.items isa Vector{_ApexTransition} &&
            haskey(result,:errors) && result.errors isa Vector{Float32} &&
            haskey(result,:stats) && result.stats isa NamedTuple &&
            haskey(result.stats,:steps) && haskey(result.stats,:episodes) &&
            result.stats.episodes == snapshot.episodes &&
            0 < length(result.items) == length(result.errors) == result.stats.steps &&
            all(isfinite,result.errors) ||
            throw(ArgumentError("invalid pending Ape-X transitions or TD errors"))
        _check_apex_transitions(result.items)
    end
end

"""
    resume_apex_stream(snapshot, make_env, pids)

Restore a [`snapshot_apex_stream`](@ref) value with one initialized worker
per logical actor, in the original actor order. Pass the same environment
factory. Pending batches retain the original worker's `stats.pid` and are
delivered once without rerunning the environment. New requests use `pids`.

Each restore owns independent arrays. A recorded delivery order resumes at
its next entry. Live streams retain the order of saved batches, but future
completion order may vary. Close the returned stream when finished.
"""
function resume_apex_stream(snapshot::_ApexStreamSnapshot,make_env,pids::AbstractVector{<:Integer})
    return _resume_actor_stream(snapshot,make_env,pids,Int[],nothing)
end

_check_actor_policy(buffer,stream::_ApexStream,policy) = nothing

function _check_actor_batch(buffer::_ApexReplay,result)
    length(result.items) == length(result.errors) == result.stats.steps ||
        throw(DimensionMismatch("expected one transition and TD error per actor step"))
    width = length(first(isempty(buffer) ? result.items : buffer.storage).state)
    # Reject a whole batch before dispatch or insertion, even on ring wrap.
    for (item,error) in zip(result.items,result.errors)
        length(item.state) == width || throw(DimensionMismatch("replay observation width changed"))
        _replay_priority(error,buffer.epsilon)
    end
end

function _insert_actor_batch!(buffer::_ApexReplay,result)
    for (item,error) in zip(result.items,result.errors)
        push!(buffer,item;priority=error)
    end
end

"""
    next_apex_batch!(buffer, stream, online, target; policy_version, max_lag=nothing)

Wait for one actor, send it fresh snapshots if it has another batch, and
insert each transition with its actor TD priority. Use a local IndexedReplayBuffer
or PrioritizedReplayBuffer of `Transition{Vector{Float32}}`, or a handle from
[`start_apex_replay`](@ref). Finish pending priority writes to a local buffer
before calling. Pass nondecreasing update
counts as `policy_version`. The result reports `actor`, `batch`, `stats`,
the dispatched `policy_version`, `lag_updates` and `accepted`. A batch older
than `max_lag` consumes its budget without entering replay. Return `nothing`
when all actors finish. A failed worker invalidates the stream.
"""
function next_apex_batch!(buffer::_ApexReplay,stream::_ApexStream,online,target;
                          policy_version::Integer,max_lag=nothing)
    return _next_actor_batch!(buffer,stream,_ApexPolicy(online,target),policy_version,max_lag)
end

"""
    apex_replay_update!(online, target, optimizer_state, buffer; batch_size,
                        config=DQNConfig(), beta=0.4)

Sample with replacement, use the importance weights in the DQN loss, and
refresh the sampled slots with unweighted TD errors. Recompute the current
state values after the update against the same targets used for training. Return
`(; loss, errors, indices, weights)`. The caller synchronizes the target
network and must keep a local replay ring exclusive until this call returns.
With [`start_apex_replay`](@ref) the result also reports `updated` and `stale`
counts. A priority write can fail after the optimizer has stepped. The model
and optimizer are not rolled back in that case.
"""
function apex_replay_update!(online,target,optimizer_state,buffer::_ApexReplay;
                             batch_size::Integer,config::DQNConfig=DQNConfig(),beta::Real=0.4)
    items,indices,weights = sample_batch(buffer,batch_size;beta)
    loss,errors = dqn_update!(online,target,optimizer_state,items;config,weights)
    update_priorities!(buffer,indices,errors)
    return (;loss,errors,indices,weights)
end
