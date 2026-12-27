export start_recurrent_stream, next_recurrent_batch!
export RecurrentActorTimeout, recurrent_timeouts

"""A logical actor's batch did not return from worker `pid` within `timeout` seconds."""
struct RecurrentActorTimeout <: Exception
    actor::Int
    pid::Int
    batch::Int
    timeout::Float64
end

function Base.showerror(io::IO,err::RecurrentActorTimeout)
    print(io,"recurrent actor ",err.actor," on worker ",err.pid,
          " timed out after ",err.timeout," seconds collecting batch ",err.batch)
end

function _actor_timeout(value)
    isnothing(value) && return nothing
    value isa Real && !(value isa Bool) ||
        throw(ArgumentError("actor_timeout must be a positive duration in seconds"))
    seconds = Float64(value)
    # Timer uses unsigned milliseconds. Validate before dispatching any work.
    seconds > 0 && seconds * 1000 < typemax(UInt64) ||
        throw(ArgumentError("actor_timeout is outside the supported timer range"))
    return seconds
end

# Exactly one outstanding or queued result per active actor. Only the
# consumer mutates stream state. Background tasks only publish to ready.
mutable struct _ActorStream{F,A,W}
    const make_env::F
    const actors::Vector{A}
    const spares::Vector{Int}
    const actor_timeout::Union{Nothing,Float64}
    const timeouts::Vector{RecurrentActorTimeout}
    const batches::Int
    const episodes::Int
    const seed::BigInt
    const width::W
    const ready::Channel{NamedTuple}
    const order::Vector{Int}
    const held::Dict{Int,NamedTuple}
    const lock::ReentrantLock
    pending::Int
    version::Int
    failed::Bool
    closed::Bool
end

# Only a recurrent stream carries a hidden width and supports GRU snapshots.
const _RecurrentStream = _ActorStream{F,A,Int} where {F,A}

function _empty_actor_stream(make_env,actors,spare_pids,batches,episodes,seed,width,order,version,
                             actor_timeout)
    if !isempty(spare_pids)
        _check_recurrent_workers(spare_pids)
        all(actor -> actor.pid ∉ spare_pids,actors) ||
            throw(ArgumentError("spare workers must be distinct from active workers"))
    end
    return _ActorStream(make_env,actors,collect(Int,spare_pids),_actor_timeout(actor_timeout),
        RecurrentActorTimeout[],batches,episodes,BigInt(seed),width,
        Channel{NamedTuple}(length(actors)),order,Dict{Int,NamedTuple}(),ReentrantLock(),
        0,version,false,false)
end

function _stream_order(order,n,batches)
    isnothing(order) && return Int[]
    order isa AbstractVector && length(order) == widen(n)*batches ||
        throw(ArgumentError("expected one actor index per batch"))
    ids = Int[]
    counts = zeros(Int,n)
    for i in order
        i isa Integer && !(i isa Bool) && 1 <= i <= n ||
            throw(ArgumentError("unknown actor index"))
        push!(ids,Int(i))
        counts[Int(i)] += 1
    end
    all(==(batches),counts) || throw(ArgumentError("each actor must have batches_per_actor entries"))
    return reverse!(ids)
end

function _fetch_recurrent_result(request)
    try
        try
            return fetch(request)
        finally
            finalize(request)
        end
    catch err
        # Always publish an outcome, even if releasing a lost worker's
        # reference fails. Otherwise an untimed consumer could block forever.
        return err
    end
end

function _timed_recurrent_request(request,err)
    # Both publishers can finish even if the consumer has already moved on.
    # A fetch blocked on a remote callback must not retain the stream or policy.
    inbox = Channel{Any}(2)
    timer = Timer(_ -> put!(inbox,err),err.timeout)
    @async put!(inbox,_fetch_recurrent_result(request))
    return inbox,timer
end

function _watch_recurrent_batch!(stream,request,i,batch,version,snapshot)
    ready = stream.ready
    watch = if !isnothing(stream.actor_timeout)
        timeout = RecurrentActorTimeout(i,stream.actors[i].pid,batch,stream.actor_timeout)
        _timed_recurrent_request(request,timeout)
    end
    # Publish failures too. Otherwise the learner could wait forever for
    # the last actor, and close would have no way to drain the stream.
    @async begin
        result = if isnothing(watch)
            _fetch_recurrent_result(request)
        else
            inbox,timer = watch
            try
                take!(inbox)
            finally
                close(timer)
            end
        end
        retry_policy = result isa Exception ? snapshot : nothing
        put!(ready,(;actor=i,batch,policy_version=version,result,retry_policy))
    end
    stream.pending += 1
end

function _send_recurrent_batch!(stream,i,batch,version,policy)
    seeds = rand(MersenneTwister(stream.seed + (batch - 1)),UInt64,length(stream.actors))
    request = _dispatch_recurrent(stream.actors,stream.spares,policy,stream.make_env,
                                  i,seeds[i],stream.episodes)
    snapshot = isempty(stream.spares) ? nothing : policy
    _watch_recurrent_batch!(stream,request,i,batch,version,snapshot)
end

"""
    start_recurrent_stream(online, make_env, pids; epsilons, batches_per_actor,
                           episodes_per_batch, sequence_length, seed=1, policy_version=0,
                           stride=sequence_length, max_steps=sequence_length,
                           arrival_order=nothing, spare_pids=Int[], actor_timeout=nothing)

Start one independent collection request per worker. Each actor has the same
finite batch budget. Environment callbacks and network requirements follow
[`start_recurrent_round`](@ref). The environment is recreated for each batch.
Actor i in batch k uses the same random stream as actor i in a synchronous
round with seed `seed + k - 1`. Arrival order and learned policies can vary.
To reproduce a recorded run, set `arrival_order` to its vector of logical
actor indices. This forces the recorded delivery order without storing
observations or parameters. Each actor must appear `batches_per_actor` times.

Optional `spare_pids` must be distinct, initialized workers outside `pids`.
If a worker exits, its first available spare takes over the logical actor.
An interrupted batch restarts from its original policy, version and seed.
While spares remain, the learner holds a policy copy per outstanding batch.
Keep `make_env` stable and safe to rerun. External effects can occur twice.
Callback errors and failures without an available spare invalidate the stream.

Set `actor_timeout` to a positive number of seconds to limit each wait for a
worker result, including each retry. Timing begins when watching the request,
after dispatch (after all initial sends for batch 1). Allow time for compilation.
The learner's Julia event loop must be able to run. A timeout retires this worker from the
stream and retries on a spare, or throws [`RecurrentActorTimeout`](@ref) if
none remain. Late results are ignored. The caller owns the workers and must
release blocked callbacks or remove stalled workers. A local fetch may remain
pending until the callback returns or the worker exits.

Use [`snapshot_recurrent_stream`](@ref) to save pending batches between updates.
Use [`next_recurrent_batch!`](@ref) from a single learner. In a finally
block call `close(stream)` to drain any outstanding requests. Closing waits
for results or their deadlines and discards unread results, including failures.
It does not terminate workers.
"""
function start_recurrent_stream(online::RecurrentQNetwork,make_env,pids::AbstractVector{<:Integer};
        epsilons::AbstractVector,batches_per_actor::Integer,episodes_per_batch::Integer,
        sequence_length::Integer,seed::Integer=1,policy_version::Integer=0,
        stride::Integer=sequence_length,max_steps::Integer=sequence_length,arrival_order=nothing,
        spare_pids::AbstractVector{<:Integer}=Int[],actor_timeout=nothing)
    actors = _recurrent_actors(pids,epsilons,sequence_length,stride,max_steps,seed)
    width = length(Flux.initialstates(online.cell))
    return _start_actor_stream(online,make_env,actors,width;batches_per_actor,episodes_per_batch,
                               seed,policy_version,arrival_order,spare_pids,actor_timeout)
end

function _start_actor_stream(online,make_env,actors,width;batches_per_actor,episodes_per_batch,
                             seed,policy_version,arrival_order,spare_pids=Int[],actor_timeout=nothing)
    batches = _positive_integer("batches_per_actor",batches_per_actor)
    episodes = _positive_integer("episodes_per_batch",episodes_per_batch)
    version = _recurrent_version(policy_version)
    order = _stream_order(arrival_order,length(actors),batches)
    stream = _empty_actor_stream(make_env,actors,spare_pids,batches,episodes,seed,width,order,
                                 version,actor_timeout)
    spares = stream.spares
    snapshot = isempty(spares) ? nothing : deepcopy(online)
    requests = _dispatch_recurrent_round(actors,something(snapshot,online),make_env,seed,episodes,spares)
    for (i,request) in enumerate(requests)
        _watch_recurrent_batch!(stream,request,i,1,version,snapshot)
    end
    return stream
end

function _read_recurrent_event!(stream)
    event = take!(stream.ready)
    event.result isa RecurrentActorTimeout && push!(stream.timeouts,event.result)
    return event
end

function _await_ordered_event!(stream)
    # Recorded order only. Each early actor retains one result and cannot
    # be dispatched again until its result is delivered to the learner.
    wanted = last(stream.order)
    while !haskey(stream.held,wanted)
        event = _read_recurrent_event!(stream)
        stream.held[event.actor] = event
    end
    return pop!(stream.held,wanted)
end

function _take_recurrent_event!(stream; ordered=!isempty(stream.order))
    while true
        event = if ordered
            _await_ordered_event!(stream)
        elseif !isempty(stream.held)
            # A snapshot drains even results held for a later turn.
            last(pop!(stream.held))
        else
            _read_recurrent_event!(stream)
        end
        stream.pending -= 1
        if !(event.result isa Exception)
            ordered && pop!(stream.order)
            return event
        end
        replaced = if event.result isa RecurrentActorTimeout
            _use_recurrent_spare!(stream.actors,stream.spares,event.actor)
        else
            _replace_recurrent_worker!(stream.actors,stream.spares,event.actor,event.result)
        end
        replaced || throw(event.result)
        # Keep the delivery slot until success. In live mode a healthy
        # actor may still deliver while the replacement is working.
        _send_recurrent_batch!(stream,event.actor,event.batch,event.policy_version,event.retry_policy)
    end
end

function _with_stream(f,stream)
    trylock(stream.lock) || throw(ArgumentError("another caller is consuming the stream"))
    try
        return f()
    finally
        unlock(stream.lock)
    end
end

"""
    recurrent_timeouts(stream)

Return a copy of the [`RecurrentActorTimeout`](@ref) records observed while
consuming, snapshotting or closing this stream. Available even after failure.
"""
function recurrent_timeouts(stream::_RecurrentStream)
    _with_stream(stream) do
        copy(stream.timeouts)
    end
end

function Base.close(stream::_ActorStream)
    _with_stream(stream) do
        stream.closed = true
        stream.pending -= length(stream.held)
        empty!(stream.held)
        empty!(stream.order)
        while stream.pending > 0
            _read_recurrent_event!(stream)
            stream.pending -= 1
        end
    end
end

"""
    next_recurrent_batch!(buffer, stream, online; policy_version, max_lag=nothing)

Wait for one actor, schedule only its next batch using the current CPU
network, and append the completed sequences to replay. Return `nothing`
after all batches. Finish outstanding replay priority writes before calling.
Pass nondecreasing learner update counts as `policy_version`.

The report contains the logical `actor` index, per-actor `batch` number,
`stats`, dispatched `policy_version`, `lag_updates` and `accepted`. If the
lag exceeds `max_lag`, the batch still counts toward the actor's budget
but does not enter replay. After replacement, `actor` stays unchanged and
`stats.pid` identifies the new worker. Unrecovered errors invalidate the
stream. Earlier committed batches remain available.
"""
function next_recurrent_batch!(buffer::_RecurrentReplay,stream::_RecurrentStream,
                               online::RecurrentQNetwork;policy_version::Integer,max_lag=nothing)
    return _next_actor_batch!(buffer,stream,online,policy_version,max_lag)
end

function _check_actor_policy(buffer,stream::_RecurrentStream,online)
    length(Flux.initialstates(online.cell)) == stream.width ||
        throw(DimensionMismatch("stream hidden width changed"))
    _check_recurrent_width(buffer,stream.width)
end

_check_actor_batch(buffer::_RecurrentReplay,result) = _check_recurrent_shapes(buffer,(result,))

function _insert_actor_batch!(buffer::_RecurrentReplay,result)
    for item in result.items
        push!(buffer,item)
    end
end

# Both learners use the same bounded queue. Only the main process mutates replay.
function _next_actor_batch!(buffer,stream,online,policy_version,max_lag)
    _with_stream(stream) do
        (stream.closed || stream.failed) && throw(ArgumentError("stream closed or failed"))
        version = _recurrent_version(policy_version)
        version >= stream.version || throw(ArgumentError("policy_version cannot decrease"))
        isnothing(max_lag) || (max_lag isa Integer && !(max_lag isa Bool) && max_lag >= 0) ||
            throw(ArgumentError("max_lag must be a nonnegative integer or nothing"))
        stream.pending == 0 && return nothing
        _check_actor_policy(buffer,stream,online)

        try
            event = _take_recurrent_event!(stream)
            (;actor,batch,result) = event
            lag_updates = version - event.policy_version
            accepted = isnothing(max_lag) || lag_updates <= max_lag
            accepted && _check_actor_batch(buffer,result)
            # Validate and dispatch before mutating replay. A dispatch error
            # must never leave this batch inserted without a success report.
            if batch < stream.batches
                policy = isempty(stream.spares) ? online : deepcopy(online)
                _send_recurrent_batch!(stream,actor,batch+1,version,policy)
            end
            accepted && _insert_actor_batch!(buffer,result)
            stream.version = version
            return (;actor,batch,result.stats,event.policy_version,lag_updates,accepted)
        catch
            stream.failed = true
            rethrow()
        end
    end
end
