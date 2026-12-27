# julia -O0 --startup-file=no --project=rl examples/apex_dqn.jl [--live | --remote | --restore]
using Distributed, Flux, Printf, Random
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# The first action picks one of two paths. Both last exactly three steps.
# Path 1 pays 0.5 now. Path 2 pays 1 two steps later. Subsequent actions
# cannot affect payment, even when the actor keeps exploring.
function payout_observation(state)
    x = zeros(Float32, 5)
    x[state] = 1
    return x
end

function payout_environment(_actor)
    state = 1
    function reset(rng)
        state = 1
        return payout_observation(state)
    end
    function step(action, rng)
        if state == 1
            state = 1 + action
            return payout_observation(state), action == 1 ? 0.5 : 0.0, false
        elseif state <= 3
            state += 2
            return payout_observation(state), 0.0, false
        else
            return nothing, state == 5 ? 1.0 : 0.0, true
        end
    end
    return reset, step
end

const PAYOUT_BATCHES = 16
const PAYOUT_EPISODES = 16
const PAYOUT_CAPACITY = 3 * PAYOUT_EPISODES * PAYOUT_BATCHES

# Keep the stream, replay handle and worker connections out of learner state.
Base.@kwdef mutable struct PayoutLearner{M,O}
    seed::Int
    discount::Float64
    order::Union{Nothing,Vector{Int}}
    model::M
    target::M
    optimizer::O
    config::DQNConfig
    updates::Int = 0
    steps::Int = 0
    max_lag::Int = 0
    counts::Vector{Int} = zeros(Int, 2)
    versions::Vector{Int} = zeros(Int, 2)
    delayed::Vector{Int} = zeros(Int, 2)
    owners::Vector{Int} = zeros(Int, 2)
    reports::Vector{NamedTuple} = NamedTuple[]
end

function new_apex_payout(seed, discount, order; rule=Descent(0.8f0))
    # One-hot features with a linear head give each state-action pair
    # its own parameter. Neither the network nor replay knows the payouts.
    model = Dense(5 => 2; bias=false, init=Flux.glorot_uniform(MersenneTwister(seed)))
    return PayoutLearner(; seed, discount, order=deepcopy(order), model, target=deepcopy(model),
                         optimizer=Flux.setup(rule, model), config=DQNConfig(; discount))
end

function start_payout_stream(learner, pids)
    (; model, target, config, seed, order) = learner
    stream = start_apex_stream(model, target, payout_environment, pids;
        epsilons=[0.1, 0.8], batches_per_actor=PAYOUT_BATCHES ÷ 2,
        episodes_per_batch=PAYOUT_EPISODES, max_steps=3, n_steps=2,
        config, seed=seed + 2, arrival_order=order)
    learner.owners .= pids
    return stream
end

# The caller owns both services. Pause only after a complete batch, when
# all priority writes and any target synchronization have finished.
function train_payout_batches!(learner, pids, stream, replay; stop_after=PAYOUT_BATCHES,
                               on_update=nothing, after_batch=nothing)
    (; model, target, optimizer, config, order, counts, versions, delayed, owners, reports) = learner
    length(reports) <= stop_after <= PAYOUT_BATCHES || error("invalid payout batch limit")
    for arrival in length(reports)+1:stop_after
        result = next_apex_batch!(replay, stream, model, target; policy_version=learner.updates)
        push!(reports, result)
        (; actor, stats) = result
        @assert isnothing(order) || actor == order[arrival]
        counts[actor] += 1
        # A pending result keeps its original worker ID across a restart.
        @assert stats.pid == owners[actor]
        owners[actor] = pids[actor]
        @assert result.batch == counts[actor] && result.policy_version == versions[actor]
        @assert result.accepted && result.lag_updates == learner.updates - versions[actor]
        @assert stats.terminated == stats.episodes == PAYOUT_EPISODES && stats.steps == 3 * PAYOUT_EPISODES
        learner.steps += stats.steps
        @assert length(replay) == learner.steps
        # An undiscounted episode pays either 0.5 or 1.
        delayed[actor] += Int(2 * stats.return_sum - PAYOUT_EPISODES)
        versions[actor] = learner.updates
        learner.max_lag = max(learner.max_lag, result.lag_updates)

        # Any further request from this actor is already in flight.
        # Only the learner mutates replay during the updates.
        for _ in 1:16
            batch = apex_replay_update!(model, target, optimizer, replay; batch_size=32, config)
            @assert isfinite(batch.loss)
            learner.updates += 1
            isnothing(on_update) || on_update(learner.updates, batch)
            learner.updates % 32 == 0 && hard_update!(target, model)
        end
        isnothing(after_batch) || (replay = after_batch(learner.updates))
    end
    stop_after == PAYOUT_BATCHES || return nothing
    (; seed, discount, max_lag, updates, steps) = learner
    @assert isnothing(next_apex_batch!(replay, stream, model, target; policy_version=updates))
    @assert counts == [8, 8] && steps == PAYOUT_CAPACITY && updates == 256
    values = model(stack(payout_observation(i) for i in 1:5))
    truth = [0.5 0 discount 0 1; discount^2 0 discount 0 1]
    max_error = maximum(abs, values .- truth)
    choice = argmax(values[:, 1])
    @printf("seed=%d discount=%.1f delayed_eps_0.1=%d/128 delayed_eps_0.8=%d/128 max_lag=%d ",
            seed, discount, delayed[1], delayed[2], max_lag)
    @printf("Q_now=%.7f Q_later=%.7f greedy=%d max_error=%.8g\n",
            values[1, 1], values[2, 1], choice, max_error)
    @assert choice == argmax(truth[:, 1]) && max_error < 0.02
    return (; reports, delayed, values)
end

function train_apex_payout(pids, seed, discount; order=repeat([2, 2, 1, 1], 4),
                           replay=nothing, on_update=nothing, after_batch=nothing)
    learner = new_apex_payout(seed, discount, order)
    if isnothing(replay)
        replay = IndexedReplayBuffer{Transition{Vector{Float32}}}(PAYOUT_CAPACITY; rng=MersenneTwister(seed + 1))
    end
    stream = start_payout_stream(learner, pids)
    try
        return train_payout_batches!(learner, pids, stream, replay; on_update, after_batch)
    finally
        close(stream)
    end
end

function replace_apex_replay!(active, owner, spare, updates)
    before = apex_replay_stats(active[])
    @assert before.pid == owner && before.size == before.inserted == 384
    @assert before.sampled == before.updated == updates * 32 && before.stale == 0
    mktempdir() do dir
        path = joinpath(dir, "replay.jls")
        save_apex_replay(path, active[])
        rmprocs(owner; waitfor=30)
        @assert owner ∉ workers()
        close(active[])
        active[] = load_apex_replay(path, spare)
    end
    after = apex_replay_stats(active[])
    @assert after == merge(before, (; pid=spare))
    @printf("checkpoint_update=%d removed=%d restored=%d size=%d sampled=%d updated=%d resume_at=%d\n",
            updates, owner, spare, after.size, after.sampled, after.updated, updates + 1)
end

function compare_apex_replay(pids, owner; spare=nothing)
    seed, discount = 941, 0.9
    # Store the local trace only in this comparison. Check each remote
    # update immediately so a divergence identifies its first step.
    trace = NamedTuple[]
    println("replay=local")
    baseline = train_apex_payout(pids, seed, discount;
        on_update=(_, batch) -> push!(trace, batch))
    @assert length(trace) == 256
    checkpoint = 128
    checked = Ref(0)
    function check_update(n, batch)
        @assert n == checked[] + 1
        for field in (:indices, :weights, :loss, :errors)
            @assert isequal(getproperty(batch, field), getproperty(trace[n], field)) "update $n differs in $field"
        end
        @assert batch.updated == length(batch.indices) == 32 && batch.stale == 0
        checked[] = n
    end

    active = Ref(start_apex_replay(owner, 768; seed=seed + 1))
    function after_batch(updates)
        if updates == checkpoint && !isnothing(spare)
            replace_apex_replay!(active, owner, spare, updates)
        end
        return active[]
    end
    try
        println("replay=remote")
        result = train_apex_payout(pids, seed, discount; replay=active[], on_update=check_update,
                                   after_batch)
        @assert checked[] == length(trace) && isequal(baseline, result)
        stats = apex_replay_stats(active[])
        @assert stats.pid == something(spare, owner) && stats.pid ∉ pids
        @assert stats.size == stats.capacity == stats.inserted == 768
        @assert stats.sampled == stats.updated == 256 * 32 && stats.stale == 0
        @printf("owner=%d size=%d inserted=%d sampled=%d updated=%d stale=%d\n",
                stats.pid, stats.size, stats.inserted, stats.sampled, stats.updated, stats.stale)
        println("identical_updates=256/256 identical_batch_reports=16/16 identical_Q=10/10")
        if !isnothing(spare)
            @printf("identical_resumed_updates=%d/%d\n", checked[] - checkpoint, length(trace) - checkpoint)
        end
    finally
        close(active[])
    end
end

function run_apex(; live=false, remote=false, restore=false)
    count((live, remote, restore)) <= 1 || error("choose one Ape-X mode")
    project = dirname(Base.active_project())
    nworkers = restore ? 4 : remote ? 3 : 2
    pids = addprocs(nworkers; exeflags=`--project=$project --startup-file=no -O0`)
    try
        @everywhere pids include($(@__FILE__))
        if remote || restore
            compare_apex_replay(pids[1:2], pids[3]; spare=restore ? pids[4] : nothing)
        elseif live
            # Rebuild both networks and replay from scratch. Only the order
            # of the original deliveries is passed into the second run.
            first_run = train_apex_payout(pids, 941, 0.9; order=nothing)
            order = [r.actor for r in first_run.reports]
            println("arrival_order=", order)
            replayed = train_apex_payout(pids, 941, 0.9; order)
            @assert isequal(first_run, replayed)
            println("identical_batch_reports=16/16 identical_Q=10/10")
        else
            for seed in 941:945, discount in (0.5, 0.9)
                train_apex_payout(pids, seed, discount)
            end
        end
    finally
        rmprocs(intersect(pids, workers()))
    end
end

if myid() == 1 && abspath(PROGRAM_FILE) == (@__FILE__)
    isempty(ARGS) || ARGS in (["--live"], ["--remote"], ["--restore"]) ||
        error("usage: apex_dqn.jl [--live | --remote | --restore]")
    run_apex(; live=ARGS == ["--live"], remote=ARGS == ["--remote"], restore=ARGS == ["--restore"])
end
