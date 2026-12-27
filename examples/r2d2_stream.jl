# julia -O0 --startup-file=no --project=rl examples/r2d2_stream.jl [--replay]
include("r2d2.jl")

function train_streaming_cue_recall(pids, seed, arrival_order; stop_after=nothing, after_batch=nothing)
    @printf("network_seed=%d replay_seed=%d\n", seed, seed + 1)
    model = RecurrentQNetwork(4, 12, 2; rng=MersenneTwister(seed))
    target = deepcopy(model)
    opt = Flux.setup(Adam(0.02f0), model)
    buffer = IndexedReplayBuffer{RecurrentSequence}(320; rng=MersenneTwister(seed + 1))
    config = DQNConfig(discount=0.9)
    counts = zeros(Int, length(pids))
    versions = zeros(Int, length(pids))
    steps = sequences = updates = 0

    state = (; seed, model, target, opt, buffer, config, counts, versions, steps,
             sequences, updates, arrival_order, owners=copy(pids))
    stream = start_recurrent_stream(model, cue_environment, pids;
        epsilons=[0.2, 0.8], episodes_per_batch=16, batches_per_actor=10,
        sequence_length=5, seed=1, policy_version=updates, arrival_order)
    train_streaming_batches(pids, stream, state; stop_after, after_batch)
end

function train_streaming_batches(pids, stream, state; stop_after=nothing, after_batch=nothing)
    (; model, target, opt, buffer, config, counts, versions, steps,
       sequences, updates, arrival_order, owners) = state
    try
        while true
            result = next_recurrent_batch!(buffer, stream, model; policy_version=updates)
            isnothing(result) && break
            i, stats = result.actor, result.stats
            counts[i] += 1
            arrival = sum(counts)
            @assert isnothing(arrival_order) || arrival_order[arrival] == i
            # A saved batch belongs to the old worker. Its successor is
            # dispatched to the new worker when we consume the saved one.
            @assert stats.pid == owners[i] && result.batch == counts[i]
            owners[i] = pids[i]
            @assert stats.terminated == stats.episodes == stats.sequences == 16
            @assert result.policy_version == versions[i]
            @assert result.accepted && result.lag_updates == updates - versions[i]
            versions[i] = updates
            steps += stats.steps
            sequences += stats.sequences
            @assert length(buffer) == sequences
            @printf("arrival=%d actor=%d batch=%d policy_version=%d lag_updates=%d mean_return=%.4f\n",
                    arrival, i, result.batch, result.policy_version, result.lag_updates,
                    stats.return_sum / stats.episodes)

            # One incoming batch has half as many episodes as the original
            # two-actor rounds, so give it half as many learner updates.
            for _ in 1:10
                batch = recurrent_dqn_replay_update!(model, target, opt, buffer, 16;
                    burn_in=2, n_steps=2, config, rescale_epsilon=0.001)
                @assert isfinite(batch.loss)
                updates += 1
            end
            hard_update!(target, model)
            if !isnothing(after_batch) || arrival == stop_after
                # The learner owns mutable objects. A callback that needs a
                # persistent copy must save it before the next batch runs.
                learner = merge(state, (; steps, sequences, updates))
                isnothing(after_batch) || after_batch(arrival, learner, stream)
                if arrival == stop_after
                    return (; learner, snapshot=snapshot_recurrent_stream(stream))
                end
            end
        end
    finally
        close(stream)
    end
    @assert counts == [10, 10] && sequences == 320 && steps == 1600 && updates == 200
    evaluate_cue_recall(model, pids, steps, sequences, updates)
end

# Only replay scheduling decisions. Observations, actions, rewards and
# training targets are generated again by the same workers and learner.
function archived_arrivals()
    path = joinpath(@__DIR__, "..", "evidence", "rl-r2d2", "stream.txt")
    orders = Dict{Int,Vector{Int}}()
    seed = nothing
    for line in eachline(path)
        if (m = match(r"^network_seed=(\d+) ", line)) !== nothing
            seed = parse(Int, m[1])
            haskey(orders, seed) && error("duplicate network seed $seed")
            orders[seed] = Int[]
        elseif (m = match(r"^arrival=(\d+) actor=(\d+) ", line)) !== nothing
            isnothing(seed) && error("missing network seed")
            order = orders[seed]
            parse(Int, m[1]) == length(order) + 1 || error("invalid arrival index for $seed")
            push!(order, parse(Int, m[2]))
        end
    end
    isempty(orders) && error("no recorded seeds in $path")
    return orders
end

function with_cue_workers(f)
    project = dirname(Base.active_project())
    entry = joinpath(@__DIR__, "r2d2.jl")
    pids = addprocs(2; exeflags=`--project=$project --startup-file=no -O0`)
    try
        @everywhere pids include($entry)
        f(pids)
    finally
        rmprocs(pids)
    end
end

function run_r2d2_stream(seeds=(933,); arrival_orders=nothing)
    with_cue_workers() do pids
        for seed in seeds
            order = isnothing(arrival_orders) ? nothing : arrival_orders[seed]
            train_streaming_cue_recall(pids, seed, order)
        end
    end
end

if myid() == 1 && abspath(PROGRAM_FILE) == (@__FILE__)
    if ARGS == ["--replay"]
        orders = archived_arrivals()
        run_r2d2_stream(sort!(collect(keys(orders))); arrival_orders=orders)
    elseif isempty(ARGS)
        run_r2d2_stream()
    else
        error("only --replay is supported")
    end
end
