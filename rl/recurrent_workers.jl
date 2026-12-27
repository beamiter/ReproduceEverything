import Distributed
export collect_recurrent_round!

# Run on a worker. The only network sent over the wire is the current
# behavior policy. The target, optimizer and replay never leave the learner.
function _recurrent_rollouts(model,make_env,index,seed,episodes,settings)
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

"""
    collect_recurrent_round!(buffer, online, make_env, pids; epsilons, episodes_per_actor,
                             sequence_length, seed, stride=sequence_length,
                             max_steps=sequence_length)

Send the current CPU network to each of the caller's distinct Julia workers.
Load JuliaFunRL and the environment definitions on each worker first.
On worker i, `make_env(i)` receives the 1-based position in `pids` and
returns the `(reset, step)` callbacks for [`collect_recurrent_episode`](@ref).
The worker uses `epsilons[i]` and a private random stream derived from
`seed` and its position. Change the seed each round.

This is a synchronous collection barrier. Leave the model and replay
untouched during the call. After all actors succeed, append sequences in
actor order at the buffer's default priority, overwriting old entries at
capacity. Worker failures leave replay unchanged. Returns `actors` in the
same order, with process IDs, counts and summed undiscounted returns.
The caller owns the worker lifetimes and runs learning between rounds.
"""
function collect_recurrent_round!(
        buffer::Union{IndexedReplayBuffer{RecurrentSequence},PrioritizedReplayBuffer{RecurrentSequence}},
        online::RecurrentQNetwork,make_env,pids::AbstractVector{<:Integer};
        epsilons::AbstractVector,episodes_per_actor::Integer,sequence_length::Integer,
        seed::Integer,stride::Integer=sequence_length,max_steps::Integer=sequence_length)
    Base.require_one_based_indexing(pids,epsilons)
    workers = Distributed.workers()
    !isempty(pids) && allunique(pids) &&
        all(pid -> pid != Distributed.myid() && pid in workers,pids) ||
        throw(ArgumentError("expected distinct, active worker IDs"))
    length(epsilons) == length(pids) ||
        throw(DimensionMismatch("provide one epsilon per worker"))
    episodes = _positive_integer("episodes_per_actor",episodes_per_actor)
    n,gap,limit = _actor_lengths(sequence_length,stride,max_steps)
    probabilities = map(_actor_epsilon,epsilons)
    seed isa Bool && throw(ArgumentError("expected an integer seed"))
    # An episode-start item may omit its state. Check the first explicit
    # state so that a different network width cannot poison a reusable ring.
    stored = findfirst(s -> !isnothing(s.initial_state),buffer.storage)
    if !isnothing(stored)
        length(buffer.storage[stored].initial_state) == length(Flux.initialstates(online.cell)) ||
            throw(DimensionMismatch("replay hidden width does not match the current network"))
    end
    seeds = rand(MersenneTwister(seed),UInt64,length(pids))

    # Wait for every outstanding request even if one fails. Only the learner
    # commits results, in the same order regardless of worker completion time.
    requests = Task[]
    @sync for (i,pid) in enumerate(pids)
        settings = (;sequence_length=n,stride=gap,max_steps=limit,epsilon=probabilities[i])
        request = @async Distributed.remotecall_fetch(_recurrent_rollouts,Int(pid),
            online,make_env,i,seeds[i],episodes,settings)
        push!(requests,request)
    end
    results = fetch.(requests)
    shape = isempty(buffer) ? nothing : size(first(buffer.storage).observations)
    for result in results, item in result.items
        shape = something(shape,size(item.observations))
        size(item.observations) == shape ||
            throw(DimensionMismatch("replay requires equal observation widths and sequence lengths"))
    end
    for result in results, item in result.items
        push!(buffer,item)
    end
    return (;actors=[result.stats for result in results])
end
