export start_apex_replay, apex_replay_stats

# The channel holds one state object on the replay worker. Neither the
# priority tree nor the sampling RNG is part of the learner's handle.
mutable struct _ApexReplayState{B}
    const buffer::B
    # Distributed reference IDs can repeat after restarting Julia. Use an
    # independent identity on every start, without advancing the replay RNG.
    const pool::UInt128
    inserted::Int
    sampled::Int
    updated::Int
    stale::Int
end

mutable struct _ApexService{C}
    const pid::Int
    const owner::Int
    const channel::C
    const lock::ReentrantLock
    closed::Bool
end

struct _ApexKey
    pool::UInt128
    slot::Int
    generation::Int
end

"""
    start_apex_replay(pid, capacity; seed=1, alpha=0.6, epsilon=1f-5)

Create an empty indexed priority ring on a Julia worker that has already
loaded JuliaFunRL. Pass the handle to [`next_apex_batch!`](@ref) and
[`apex_replay_update!`](@ref) in the creating process. Multiple tasks there
can insert, sample and refresh priorities. Each operation is serialized,
while the learner computes gradients without holding the ring.

Wait for all learners to finish, then call `close(service)` in a finally
block before removing the worker. This discards the ring and leaves the
worker running. Save a recovery point with [`save_apex_replay`](@ref)
between updates if the ring needs to survive loss of the worker.
"""
function start_apex_replay(pid::Integer,capacity::Integer;seed::Integer=1,
                           alpha::Real=0.6,epsilon::Real=1f-5)
    worker = _positive_integer("pid",pid)
    _check_recurrent_workers([worker])
    seed isa Bool && throw(ArgumentError("expected an integer seed"))
    n,a,e = _replay_settings(capacity,alpha,epsilon)
    return _start_apex_service(worker) do
        buffer = IndexedReplayBuffer{_ApexTransition}(n;alpha=a,epsilon=e,rng=MersenneTwister(seed))
        _ApexReplayState(buffer,rand(RandomDevice(),UInt128),0,0,0,0)
    end
end

function _start_apex_service(build,worker)
    channel = Distributed.RemoteChannel(worker) do
        state = build()
        queue = Channel{typeof(state)}(1)
        put!(queue,state)
        return queue
    end
    return _ApexService(worker,Distributed.myid(),channel,ReentrantLock(),false)
end

function _replay_request(channel,operation,args...)
    # Run on the owner. Even an interrupted caller cannot leave a second
    # request mutating the tree concurrently with this one.
    state = take!(channel)
    if isnothing(operation)
        close(channel)
        return nothing
    end
    try
        return operation(state,args...)
    finally
        put!(channel,state)
    end
end

function _check_service(service)
    Distributed.myid() == service.owner || throw(ArgumentError("use replay on its creating process"))
    service.closed && throw(ArgumentError("Ape-X replay is closed"))
end

function _replay_call(service,operation,args...)
    lock(service.lock) do
        _check_service(service)
        try
            return Distributed.remotecall_fetch(_replay_request,service.pid,service.channel,
                                                operation,args...)
        catch err
            if err isa Distributed.RemoteException
                cause = err.captured.ex
                cause isa Union{ArgumentError,DimensionMismatch} && throw(cause)
            end
            rethrow()
        end
    end
end

function Base.close(service::_ApexService)
    lock(service.lock) do
        service.closed && return nothing
        _check_service(service)
        try
            service.pid in Distributed.workers() && _replay_call(service,nothing)
        catch err
            err isa Distributed.ProcessExitedException || rethrow()
        finally
            service.closed = true
            finalize(service.channel)
        end
        return nothing
    end
end

function _replay_stats(state)
    return (;pid=Distributed.myid(),size=length(state.buffer),state.buffer.capacity,
            state.inserted,state.sampled,state.updated,state.stale)
end

"""
    apex_replay_stats(service)

Return the replay worker's `pid`, current `size`, `capacity`, and cumulative
counts of inserted transitions, sampled positions and updated or stale
priority writes. Repeated draws count separately.
"""
apex_replay_stats(service::_ApexService) = _replay_call(service,_replay_stats)
Base.length(service::_ApexService) = apex_replay_stats(service).size
Base.isempty(service::_ApexService) = iszero(length(service))

function _store_apex_batch!(state,result)
    _check_actor_batch(state.buffer,result)
    total = Base.checked_add(state.inserted,length(result.items))
    _insert_actor_batch!(state.buffer,result)
    state.inserted = total
    return nothing
end

function _check_actor_policy(service::_ApexService,stream::_ApexStream,policy)
    lock(service.lock) do
        _check_service(service)
    end
end
# Check the entire batch against the live ring in the same RPC that writes it.
_check_actor_batch(service::_ApexService,result) = nothing
_insert_actor_batch!(service::_ApexService,result) = _replay_call(service,_store_apex_batch!,result)

function next_apex_batch!(service::_ApexService,stream::_ApexStream,online,target;
                          policy_version::Integer,max_lag=nothing)
    return _next_actor_batch!(service,stream,_ApexPolicy(online,target),policy_version,max_lag)
end

function _sample_apex!(state,n,beta)
    items,slots,weights = sample_batch(state.buffer,n;beta)
    # In a ring, slot s holds the most recent insertion congruent to s.
    # No per-slot version array or per-sample registry is needed.
    keys = map(slots) do slot
        generation = state.inserted - mod(state.inserted-slot,state.buffer.capacity)
        _ApexKey(state.pool,slot,generation)
    end
    state.sampled += length(items)
    return items,keys,weights
end

"""
    sample_batch(service, batch_size; beta=0.4)

Return transitions, replay keys and importance weights. Each key identifies
the pool, physical slot and insertion generation. Pass the keys unchanged
to [`update_priorities!`](@ref) with one TD error per draw.
"""
function sample_batch(service::_ApexService,batch_size::Integer;beta::Real=0.4)
    return _replay_call(service,_sample_apex!,batch_size,beta)
end

function _refresh_apex!(state,keys,errors)
    length(keys) == length(errors) || throw(DimensionMismatch("expected one error per key"))
    buffer = state.buffer
    writes = Tuple{Int,Float32}[]
    for (key,error) in zip(keys,errors)
        key isa _ApexKey && key.pool == state.pool && 1 <= key.generation <= state.inserted &&
            mod1(key.generation,buffer.capacity) == key.slot ||
            throw(ArgumentError("invalid key for this replay pool"))
        priority = _replay_priority(error,buffer.epsilon)
        state.inserted - key.generation < buffer.capacity && push!(writes,(key.slot,priority))
    end
    # Validate every position, even a stale one, before changing any leaf.
    for (slot,priority) in writes
        _set_priority!(buffer,slot,priority)
    end
    updated = length(writes)
    stale = length(keys) - updated
    state.updated += updated
    state.stale += stale
    return (;updated,stale)
end

"""
    update_priorities!(service, keys, errors)

Refresh only transitions still occupying their sampled slots. Return
`(; updated, stale)` counted per draw. For repeated valid keys the last
write wins. Keys from another pool or invalid errors reject the whole call.
"""
function update_priorities!(service::_ApexService,keys::AbstractVector,errors::AbstractVector{<:Real})
    return _replay_call(service,_refresh_apex!,keys,errors)
end

function apex_replay_update!(online,target,optimizer_state,service::_ApexService;
                             batch_size::Integer,config::DQNConfig=DQNConfig(),beta::Real=0.4)
    items,keys,weights = sample_batch(service,batch_size;beta)
    loss,errors = dqn_update!(online,target,optimizer_state,items;config,weights)
    writes = update_priorities!(service,keys,errors)
    return (;loss,errors,indices=[key.slot for key in keys],weights,writes...)
end
