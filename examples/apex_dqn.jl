# julia -O0 --startup-file=no --project=rl examples/apex_dqn.jl [--live]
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

function train_apex_payout(pids, seed, discount; order=repeat([2, 2, 1, 1], 4))
    # One-hot features with a linear head give each state-action pair
    # its own parameter. Neither the network nor replay knows the payouts.
    model = Dense(5 => 2; bias=false, init=Flux.glorot_uniform(MersenneTwister(seed)))
    target = deepcopy(model)
    optimizer = Flux.setup(Descent(0.8f0), model)
    config = DQNConfig(; discount)
    episodes, updates_per_batch = 16, 16
    batches = 8 * length(pids)
    capacity = 3 * episodes * batches
    replay = IndexedReplayBuffer{Transition{Vector{Float32}}}(capacity; rng=MersenneTwister(seed + 1))
    stream = start_apex_stream(model, target, payout_environment, pids;
        epsilons=[0.1, 0.8], batches_per_actor=8, episodes_per_batch=episodes,
        max_steps=3, n_steps=2, config, seed=seed + 2, arrival_order=order)
    updates = steps = max_lag = 0
    versions, counts, delayed = zeros(Int, 2), zeros(Int, 2), zeros(Int, 2)
    reports = NamedTuple[]
    try
        for arrival in 1:batches
            result = next_apex_batch!(replay, stream, model, target; policy_version=updates)
            push!(reports, result)
            (; actor, stats) = result
            @assert isnothing(order) || actor == order[arrival]
            counts[actor] += 1
            @assert stats.pid == pids[actor]
            @assert result.batch == counts[actor] && result.policy_version == versions[actor]
            @assert result.accepted && result.lag_updates == updates - versions[actor]
            @assert stats.terminated == stats.episodes == episodes && stats.steps == 3 * episodes
            steps += stats.steps
            @assert length(replay) == steps
            # An undiscounted episode pays either 0.5 or 1.
            delayed[actor] += Int(2 * stats.return_sum - episodes)
            versions[actor] = updates
            max_lag = max(max_lag, result.lag_updates)

            # Any further request from this actor is already in flight.
            # Only the learner mutates replay during the updates.
            for _ in 1:updates_per_batch
                batch = apex_replay_update!(model, target, optimizer, replay; batch_size=32, config)
                @assert isfinite(batch.loss)
                updates += 1
                updates % 32 == 0 && hard_update!(target, model)
            end
        end
        @assert isnothing(next_apex_batch!(replay, stream, model, target; policy_version=updates))
    finally
        close(stream)
    end
    @assert counts == [8, 8] && steps == capacity && updates == 256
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

function run_apex(; live=false)
    project = dirname(Base.active_project())
    pids = addprocs(2; exeflags=`--project=$project --startup-file=no -O0`)
    try
        @everywhere pids include($(@__FILE__))
        if live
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
        rmprocs(pids)
    end
end

if myid() == 1 && abspath(PROGRAM_FILE) == (@__FILE__)
    isempty(ARGS) || ARGS == ["--live"] || error("only --live is supported")
    run_apex(; live=!isempty(ARGS))
end
