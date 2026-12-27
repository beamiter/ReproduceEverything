import Distributed
export collect_recurrent_round!, start_recurrent_round, finish_recurrent_round!

const _RecurrentReplay = Union{IndexedReplayBuffer{RecurrentSequence},
                               PrioritizedReplayBuffer{RecurrentSequence}}

# Transfer the requests to exactly one consumer, even across Julia tasks.
# A consumed handle cannot keep the cached rollout arrays alive.
mutable struct _RecurrentRound
    const policy_version::Int
    const hidden_width::Int
    @atomic requests::Union{Nothing,Vector{Distributed.Future}}
end

# Run on a worker. The only network sent over the wire is the current
# behavior policy. The target, optimizer and replay never leave the learner.
function _actor_rollouts(model::RecurrentQNetwork,make_env,index,seed,episodes,settings)
    rng = MersenneTwister(seed)
    reset,step = make_env(index)
    items = RecurrentSequence[]
    steps = terminated = 0
    partials = Float64[]
    for _ in 1:episodes
        episode = collect_recurrent_episode(model,reset,step;rng,settings...)
        append!(items,episode.sequences)
        steps += episode.steps
        terminated += episode.terminated
        _add_reward!(partials,episode.return_sum)
    end
    return_sum = _reward_total(partials)
    stats = (;pid=Distributed.myid(),steps,episodes,sequences=length(items),return_sum,terminated)
    return (;items,stats)
end

function _check_recurrent_width(buffer,width)
    # An episode-start item may omit its state. Check the first explicit
    # state so that a different network width cannot poison a reusable ring.
    stored = findfirst(s -> !isnothing(s.initial_state),buffer.storage)
    if !isnothing(stored)
        length(buffer.storage[stored].initial_state) == width ||
            throw(DimensionMismatch("replay hidden width does not match the current network"))
    end
end

function _recurrent_version(value)
    value isa Integer && !(value isa Bool) && 0 <= value <= typemax(Int) ||
        throw(ArgumentError("policy_version must be a nonnegative platform integer"))
    return Int(value)
end

function _check_recurrent_workers(pids)
    Base.require_one_based_indexing(pids)
    workers = Distributed.workers()
    !isempty(pids) && allunique(pids) &&
        all(pid -> pid != Distributed.myid() && pid in workers,pids) ||
        throw(ArgumentError("expected distinct, active worker IDs"))
end

function _actor_settings(pids,epsilons,seed;kwargs...)
    _check_recurrent_workers(pids)
    Base.require_one_based_indexing(epsilons)
    length(epsilons) == length(pids) ||
        throw(DimensionMismatch("provide one epsilon per worker"))
    probabilities = map(_actor_epsilon,epsilons)
    seed isa Bool && throw(ArgumentError("expected an integer seed"))
    return [(;pid=Int(pid),settings=(;kwargs...,epsilon=probabilities[i]))
            for (i,pid) in enumerate(pids)]
end

function _recurrent_actors(pids,epsilons,sequence_length,stride,max_steps,seed)
    n,gap,limit = _actor_lengths(sequence_length,stride,max_steps)
    return _actor_settings(pids,epsilons,seed;sequence_length=n,stride=gap,max_steps=limit)
end

function _replace_recurrent_worker!(actors,spares,i,err)
    isempty(spares) && return false
    pid = actors[i].pid
    # RemoteException (including an exception raised inside make_env) is
    # never a reason to rerun user code. An in-flight send can also fail
    # while Distributed is deregistering the worker.
    exited = err isa Distributed.ProcessExitedException && err.worker_id == pid
    transport = err isa Union{Base.IOError,EOFError,InvalidStateException} ||
                (err isa ErrorException && err.msg == "no process with id $pid exists")
    exited || (transport && pid ∉ Distributed.procs()) || return false
    return _use_recurrent_spare!(actors,spares,i)
end

function _use_recurrent_spare!(actors,spares,i)
    while !isempty(spares)
        replacement = popfirst!(spares)
        replacement in Distributed.workers() || continue
        actors[i] = merge(actors[i],(;pid=replacement))
        return true
    end
    return false
end

function _dispatch_recurrent(actors,spares,online,make_env,i,seed,episodes)
    while true
        actor = actors[i]
        try
            return Distributed.remotecall(_actor_rollouts,actor.pid,online,make_env,
                                          i,seed,episodes,actor.settings)
        catch err
            _replace_recurrent_worker!(actors,spares,i,err) || rethrow()
        end
    end
end

function _dispatch_recurrent_round(actors,online,make_env,seed,episodes,spares=Int[])
    seeds = rand(MersenneTwister(seed),UInt64,length(actors))

    # remotecall serializes each remote argument before returning a Future.
    # Dispatch now so learner computation cannot delay the snapshot.
    requests = Distributed.Future[]
    try
        for i in eachindex(actors)
            request = _dispatch_recurrent(actors,spares,online,make_env,i,seeds[i],episodes)
            push!(requests,request)
        end
    catch
        # A dispatch failure leaves no handle for the caller to close.
        # Drop our references without blocking on already started callbacks.
        foreach(finalize,requests)
        rethrow()
    end
    return requests
end

"""
    start_recurrent_round(online, make_env, pids; epsilons, episodes_per_actor,
                          sequence_length, seed, stride=sequence_length,
                          max_steps=sequence_length, policy_version=0)

Dispatch a CPU policy to distinct remote Julia workers and return a handle
without waiting for their episodes. Use ordinary, process-local arrays for
the network. After this call returns, the learner may update its network and
train from replay while the workers use the dispatched parameters.

Load JuliaFunRL and the environment definitions on each worker first.
On worker i, `make_env(i)` receives the 1-based position in `pids` and
returns the `(reset, step)` callbacks for [`collect_recurrent_episode`](@ref).
The worker uses `epsilons[i]` and a private random stream derived from
`seed` and its position. Change the seed each round.

Pass the learner's update count as `policy_version` to track policy lag.
Call [`finish_recurrent_round!`](@ref) to insert the results, or `close`
to wait for the workers and discard their results. Neither operation stops
the caller's workers. Both propagate worker failures.
"""
function start_recurrent_round(online::RecurrentQNetwork,make_env,pids::AbstractVector{<:Integer};
        epsilons::AbstractVector,episodes_per_actor::Integer,sequence_length::Integer,
        seed::Integer,stride::Integer=sequence_length,max_steps::Integer=sequence_length,
        policy_version::Integer=0)
    episodes = _positive_integer("episodes_per_actor",episodes_per_actor)
    actors = _recurrent_actors(pids,epsilons,sequence_length,stride,max_steps,seed)
    version = _recurrent_version(policy_version)
    width = length(Flux.initialstates(online.cell))
    requests = _dispatch_recurrent_round(actors,online,make_env,seed,episodes)
    return _RecurrentRound(version,width,requests)
end

function _join_recurrent_round(round;discard)
    requests = @atomicswap round.requests = nothing
    if isnothing(requests)
        discard && return nothing
        throw(ArgumentError("recurrent round already consumed"))
    end
    # Wait for every worker, including when one fails. Fetch into fixed
    # positions so that scheduling never determines ring overwrite order.
    results = discard ? nothing : Vector{Any}(undef,length(requests))
    try
        @sync for (i,request) in enumerate(requests)
            @async if discard
                wait(request)
            else
                results[i] = fetch(request)
            end
        end
    finally
        # wait (unlike a successful fetch) leaves the rollout on the worker.
        # Release discarded and failed futures without waiting for local GC.
        foreach(finalize,requests)
    end
    return results
end

Base.close(round::_RecurrentRound) = _join_recurrent_round(round;discard=true)

function _check_recurrent_shapes(buffer,results)
    shape = isempty(buffer) ? nothing : size(first(buffer.storage).observations)
    for result in results, item in result.items
        shape = something(shape,size(item.observations))
        size(item.observations) == shape ||
            throw(DimensionMismatch("replay requires equal observation widths and sequence lengths"))
    end
end

"""
    finish_recurrent_round!(buffer, round)

Join a round and append sequences in actor order using the replay buffer's
default priority. Finish any pending priority updates before calling this
function. Only the learner may write to the buffer during the call.

Return `(; actors, policy_version)` with one report per worker. The handle
is consumed even on failure. Worker errors and incompatible sequence
dimensions leave the buffer unchanged.
"""
function finish_recurrent_round!(buffer::_RecurrentReplay,round::_RecurrentRound)
    results = _join_recurrent_round(round;discard=false)
    _check_recurrent_width(buffer,round.hidden_width)
    _check_recurrent_shapes(buffer,results)
    for result in results, item in result.items
        push!(buffer,item)
    end
    return (;actors=[result.stats for result in results],round.policy_version)
end

"""
    collect_recurrent_round!(buffer, online, make_env, pids; epsilons, episodes_per_actor,
                             sequence_length, seed, stride=sequence_length,
                             max_steps=sequence_length)

Synchronously collect and append a round. Leave the model and replay
untouched during the call. Returns `(; actors)` with process IDs, counts
and summed undiscounted returns in actor order. See [`start_recurrent_round`](@ref)
for environment callbacks, worker setup and random streams.
"""
function collect_recurrent_round!(buffer::_RecurrentReplay,online::RecurrentQNetwork,
                                  make_env,pids::AbstractVector{<:Integer};kwargs...)
    _check_recurrent_width(buffer,length(Flux.initialstates(online.cell)))
    round = start_recurrent_round(online,make_env,pids;kwargs...)
    result = finish_recurrent_round!(buffer,round)
    return (;result.actors)
end
