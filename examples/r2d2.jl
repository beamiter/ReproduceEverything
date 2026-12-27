# julia -O0 --startup-file=no --project=rl examples/r2d2.jl [--pipeline]
using Distributed, Random, Flux, Printf
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# Same five-step task as recurrent_dqn.jl. Only the first observation
# distinguishes the two cues. The report at step 3 has no effect on step 5.
function cue_observation(t, cue)
    x = zeros(Float32, 4)
    t == 1 && (x[1] = cue == 1 ? -1 : 1)
    t >= 3 && (x[t-1] = 1)
    return x
end

function cue_environment(_actor_index)
    cue, t = 0, 0
    function reset(rng)
        cue, t = rand(rng, 1:2), 1
        return cue_observation(t, cue)
    end
    function step(action, rng)
        reward = t == 3 ? (action == cue ? 1 : -1) : 0
        t == 5 && return (nothing, 0.5, true)
        t += 1
        return (cue_observation(t, cue), reward, false)
    end
    return reset, step
end

# Compare greedy decisions with the same network and clock. In the control
# condition the input is blank on step 1, but the GRU still takes all steps.
function report_values(model, cue; mask_cue=false)
    x = cue_observation(1, cue)
    mask_cue && fill!(x, 0)
    _, h = model(x)
    _, h = model(cue_observation(2, cue), h)
    q, _ = model(cue_observation(3, cue), h)
    return r2d2_unscale.(q)
end

function train_cue_recall(pids, seed; pipeline=false)
    @printf("network_seed=%d replay_seed=%d\n", seed, seed + 1)
    model = RecurrentQNetwork(4, 12, 2; rng=MersenneTwister(seed))
    target = deepcopy(model)
    opt = Flux.setup(Adam(0.02f0), model)
    buffer = IndexedReplayBuffer{RecurrentSequence}(320; rng=MersenneTwister(seed + 1))
    config = DQNConfig(discount=0.9)
    settings = (; epsilons=[0.2, 0.8], episodes_per_actor=16, sequence_length=5)
    rounds, updates_per_round = 10, 20
    steps = sequences = updates = 0
    start_round(id, version) = start_recurrent_round(model, cue_environment, pids;
        settings..., seed=id, policy_version=version)
    # The first batch must reach replay before the learner can draw samples.
    pending = pipeline ? start_round(1, 0) : nothing
    for round_id in 1:rounds
        result = if pipeline
            finish_recurrent_round!(buffer, pending)
        else
            collect_recurrent_round!(buffer, model, cue_environment, pids;
                settings..., seed=round_id)
        end
        @assert [a.pid for a in result.actors] == pids
        @assert all(a -> a.terminated == a.episodes == a.sequences == 16, result.actors)
        steps += sum(a.steps for a in result.actors)
        sequences += sum(a.sequences for a in result.actors)
        # Return per episode is either -0.5 or 1.5, depending on the report.
        scores = [a.return_sum / a.episodes for a in result.actors]
        @printf("round=%d", round_id)
        if pipeline
            lag = updates - result.policy_version
            @assert lag == (round_id == 1 ? 0 : updates_per_round)
            @printf(" policy_version=%d lag_updates=%d", result.policy_version, lag)
        end
        @printf(" mean_return_eps_0.2=%.4f mean_return_eps_0.8=%.4f\n", scores[1], scores[2])

        # Launch only one future batch. It cannot enter replay until all
        # updates on the current data, including priority writes, finish.
        if pipeline && round_id < rounds
            pending = start_round(round_id + 1, updates)
        end
        for _ in 1:updates_per_round
            batch = recurrent_dqn_replay_update!(model, target, opt, buffer, 16;
                burn_in=2, n_steps=2, config, rescale_epsilon=0.001)
            @assert isfinite(batch.loss)
            updates += 1
            updates % 10 == 0 && hard_update!(target, model)
        end
        @assert length(buffer) == sequences
    end
    @assert sequences == 320 && steps == 1600 && updates == 200
    evaluate_cue_recall(model, pids, steps, sequences, updates)
end

function evaluate_cue_recall(model, pids, steps, sequences, updates)
    visible = stack(report_values(model, cue) for cue in 1:2)
    masked = stack(report_values(model, cue; mask_cue=true) for cue in 1:2)
    correct(q) = count(cue -> argmax(q[:, cue]) == cue, 1:2)
    truth = [1. -1.; -1. 1.] .+ 0.5 * 0.9^2
    max_error = maximum(abs, visible .- truth)
    println("workers=", pids, " steps=", steps, " sequences=", sequences, " updates=", updates)
    println("report_Q_by_cue=", visible)
    @printf("visible=%d/2 masked=%d/2 report_Q_max_error=%.8g\n",
            correct(visible), correct(masked), max_error)
    @assert masked[:,1] == masked[:,2] && correct(masked) == 1
    @assert correct(visible) == 2 && max_error < 0.12
end

function run_r2d2(seeds=(933,); pipeline=false)
    project = dirname(Base.active_project())
    pids = addprocs(2; exeflags=`--project=$project --startup-file=no -O0`)
    try
        @everywhere pids include($(@__FILE__))
        for seed in seeds
            train_cue_recall(pids, seed; pipeline)
        end
    finally
        rmprocs(pids)
    end
end

if myid() == 1 && abspath(PROGRAM_FILE) == (@__FILE__)
    isempty(ARGS) || ARGS == ["--pipeline"] || error("only --pipeline is supported")
    run_r2d2(; pipeline=!isempty(ARGS))
end
