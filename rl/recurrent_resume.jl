export snapshot_recurrent_stream, resume_recurrent_stream

# Only serializable data. In particular, do not retain the environment,
# Distributed handles, policy copies used for retries or the consumer lock.
# Keep this concrete type and its field layout for existing R2D2 files.
struct _RecurrentStreamSnapshot{S}
    settings::Vector{S}
    batches::Int
    episodes::Int
    seed::BigInt
    width::Int
    version::Int
    order::Vector{Int}
    events::Vector{NamedTuple}
end

function _queue_actor_events!(stream,events)
    for event in events
        put!(stream.ready,event)
        stream.pending += 1
    end
    return stream
end

# Reject inconsistent queues before filling the bounded channel. A duplicate
# actor can block put!, and a missing actor can block an ordered take!.
function _check_actor_schedule(snapshot)
    remaining = zeros(Int,length(snapshot.settings))
    for event in snapshot.events
        all(k -> haskey(event,k),(:actor,:batch,:policy_version,:result,:retry_policy)) &&
            event.actor isa Int && checkbounds(Bool,remaining,event.actor) &&
            iszero(remaining[event.actor]) &&
            event.batch isa Int && 1 <= event.batch <= snapshot.batches &&
            event.policy_version isa Int && 0 <= event.policy_version <= snapshot.version &&
            event.result isa NamedTuple && isnothing(event.retry_policy) ||
            throw(ArgumentError("invalid pending batch in actor snapshot"))
        i = event.actor
        remaining[i] = snapshot.batches - event.batch + 1
    end
    isempty(snapshot.order) && return
    for i in snapshot.order
        checkbounds(Bool,remaining,i) && remaining[i] > 0 ||
            throw(ArgumentError("unexpected actor in remaining schedule"))
        remaining[i] -= 1
    end
    all(iszero,remaining) || throw(ArgumentError("incomplete remaining schedule"))
end

"""
    snapshot_recurrent_stream(stream)

Wait for pending batches and return an independent, serializable snapshot.
No batch is inserted into replay, dispatched for the next round or counted
as delivered. Existing worker replacement rules apply during the wait.
An unrecoverable worker error invalidates the stream. On success it remains
usable, or the learner can close it and stop its workers.

Checkpoint between learner updates. Save the network, target, optimizer,
replay (including a stateful RNG such as `MersenneTwister`) and learner
counters separately alongside this value. Restore with
[`resume_recurrent_stream`](@ref) using matching Julia and package versions.
"""
snapshot_recurrent_stream(stream::_RecurrentStream) =
    _snapshot_actor_stream(_RecurrentStreamSnapshot,stream)

function _snapshot_actor_stream(Snapshot,stream)
    _with_stream(stream) do
        (stream.closed || stream.failed) && throw(ArgumentError("stream closed or failed"))
        events = NamedTuple[]
        try
            # Drain each logical actor once, even if the recorded schedule
            # asks for several consecutive batches from the same actor.
            while stream.pending > 0
                push!(events,_take_recurrent_event!(stream;ordered=false))
            end
        catch
            stream.failed = true
            rethrow()
        end
        _queue_actor_events!(stream,events)
        return Snapshot([a.settings for a in stream.actors],
            stream.batches,stream.episodes,stream.seed,stream.width,stream.version,
            copy(stream.order),deepcopy(events))
    end
end

"""
    resume_recurrent_stream(snapshot, make_env, pids; spare_pids=Int[], actor_timeout=nothing)

Restore a collection stream on initialized workers, one per original actor
in the same logical order. Pending results keep their original `stats.pid`,
batch and policy version. Subsequent requests use the new workers.

The remaining recorded delivery schedule is preserved. Live streams retain
the order of pending results, but future completion order may vary. Each
restoration owns independent arrays and can be closed separately.
Set `actor_timeout` for new requests as in [`start_recurrent_stream`](@ref).
Timeout settings and history belong to the running stream and are not saved.
"""
function resume_recurrent_stream(snapshot::_RecurrentStreamSnapshot,make_env,
        pids::AbstractVector{<:Integer};spare_pids::AbstractVector{<:Integer}=Int[],
        actor_timeout=nothing)
    return _resume_actor_stream(snapshot,make_env,pids,spare_pids,actor_timeout)
end

_check_pending_results(snapshot::_RecurrentStreamSnapshot) = nothing

function _resume_actor_stream(snapshot,make_env,pids,spare_pids,actor_timeout)
    length(pids) == length(snapshot.settings) ||
        throw(DimensionMismatch("provide one worker per original actor"))
    _check_recurrent_workers(pids)
    _check_actor_schedule(snapshot)
    _check_pending_results(snapshot)
    actors = [(;pid=Int(pid),settings=snapshot.settings[i]) for (i,pid) in enumerate(pids)]
    stream = _empty_actor_stream(make_env,actors,spare_pids,snapshot.batches,
        snapshot.episodes,snapshot.seed,snapshot.width,copy(snapshot.order),snapshot.version,
        actor_timeout)
    return _queue_actor_events!(stream,deepcopy(snapshot.events))
end
