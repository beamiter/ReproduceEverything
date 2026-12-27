import Serialization, SHA

export save_apex_replay, load_apex_replay

const _APEX_REPLAY_HEADER = "Ape-X replay v1 Julia $(VERSION) Flux $(pkgversion(Flux)) $(Sys.MACHINE)\n"

# Only physical slots and their raw priorities are needed to rebuild the
# index. Channels, locks, worker IDs and live sample keys stay out of the file.
struct _ApexReplayCheckpoint
    capacity::Int
    alpha::Float32
    epsilon::Float32
    items::Vector{_ApexTransition}
    priorities::Vector{Float32}
    rng::MersenneTwister
    inserted::Int
    sampled::Int
    updated::Int
    stale::Int
end

function _encode_apex_replay(state)
    buffer = state.buffer
    base = _first_leaf(buffer)
    priorities = Float32[buffer.tree[base+i-1].peak for i in eachindex(buffer.storage)]
    record = _ApexReplayCheckpoint(buffer.capacity,buffer.alpha,buffer.epsilon,
        buffer.storage,priorities,buffer.rng,state.inserted,state.sampled,state.updated,state.stale)
    # Serialize inside the worker's exclusive request, before a later insert
    # or sample can change the storage or advance the RNG.
    io = IOBuffer()
    Serialization.serialize(io,record)
    return take!(io)
end

"""
    save_apex_replay(path, service)

Save a consistent copy of a remote replay ring in a new file on the
calling process's filesystem. The original service remains usable.
Finish priority writes and pause insertions at a learner update boundary.
The file covers only replay. Keep the matching networks, optimizer, actor
stream and training counters separately. Use [`load_apex_replay`](@ref)
to create an independent service from the saved state.
"""
function save_apex_replay(path::AbstractString,service::_ApexService)
    destination = abspath(path)
    (ispath(destination) || islink(destination)) &&
        throw(ArgumentError("replay checkpoint destination already exists"))
    bytes = _replay_call(service,_encode_apex_replay)
    mktemp(dirname(destination)) do temp,io
        write(io,_APEX_REPLAY_HEADER,SHA.sha256(bytes),bytes)
        close(io)
        # Atomic publication without replacing a concurrent writer's file.
        hardlink(temp,destination)
    end
    return nothing
end

function _read_apex_replay(io)
    read(io,sizeof(_APEX_REPLAY_HEADER)) == codeunits(_APEX_REPLAY_HEADER) ||
        throw(ArgumentError("incompatible Ape-X replay checkpoint"))
    digest = read(io,32)
    bytes = read(io)
    !isempty(bytes) && SHA.sha256(bytes) == digest ||
        throw(ArgumentError("damaged Ape-X replay checkpoint"))
    data = IOBuffer(bytes)
    saved = Serialization.deserialize(data)
    saved isa _ApexReplayCheckpoint && eof(data) ||
        throw(ArgumentError("unexpected Ape-X replay payload"))
    _replay_settings(saved.capacity,saved.alpha,saved.epsilon)
    n = length(saved.items)
    n == length(saved.priorities) == min(saved.capacity,saved.inserted) &&
        min(saved.sampled,saved.updated,saved.stale) >= 0 &&
        all(p -> isfinite(p) && p >= saved.epsilon,saved.priorities) ||
        throw(ArgumentError("inconsistent replay counts or priorities"))
    if n > 0
        width = length(first(saved.items).state)
        for t in saved.items
            width > 0 && length(t.state) == width == length(t.next_state) &&
                all(isfinite,t.state) && (t.terminated || all(isfinite,t.next_state)) &&
                t.action > 0 && t.n_steps > 0 && isfinite(t.reward) ||
                throw(ArgumentError("invalid replay transition"))
        end
    end
    return saved
end

function _restore_apex_state(saved)
    # Restore the physical layout, including a partially overwritten ring.
    # Priorities already contain epsilon. Rebuild internal masses bottom-up
    # in linear time without applying the offset again or drawing samples.
    base = nextpow(2,max(1,length(saved.items)))
    tree = fill(_EMPTY_PRIORITY,2base-1)
    for (i,p) in enumerate(saved.priorities)
        tree[base+i-1] = _PriorityNode(p,1,0)
    end
    for i in base-1:-1:1
        tree[i] = _parent_node(tree[2i],tree[2i+1],saved.alpha)
    end
    slot = mod(saved.inserted,saved.capacity) + 1
    buffer = IndexedReplayBuffer(saved.items,saved.capacity,slot,saved.alpha,saved.epsilon,
                                 saved.rng,tree)
    return _ApexReplayState(buffer,rand(RandomDevice(),UInt128),saved.inserted,
                            saved.sampled,saved.updated,saved.stale)
end

"""
    load_apex_replay(path, pid)

Load a **trusted** file created by [`save_apex_replay`](@ref) on the calling
process and start a replay service on an initialized Julia worker. Use the
same Julia environment, code and platform. SHA-256 checks accidental damage.
Julia deserialization requires a trusted source.

Each restore resumes the saved sampling RNG and cumulative counts, and
rejects priority keys from every previous service. Close the returned
handle before removing its worker.
"""
function load_apex_replay(path::AbstractString,pid::Integer)
    worker = _positive_integer("pid",pid)
    _check_recurrent_workers([worker])
    saved = open(_read_apex_replay,path,"r")
    return _start_apex_service(worker) do
        _restore_apex_state(saved)
    end
end
