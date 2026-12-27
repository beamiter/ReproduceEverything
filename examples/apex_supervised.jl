# Learner subprocess for scripts/apex_supervisor.py. Use a private directory
# containing only trusted checkpoints produced by this experiment.
using SHA: sha256
include("apex_resume.jl")

function check_supervised_payout(state, start)
    (; learner, stream, replay) = state
    @assert learner isa PayoutLearner && learner.seed == 941 && learner.discount == 0.9
    @assert learner.order == payout_order() && length(learner.reports) == start
    @assert learner.updates == 16 * start
    model, target = learner.model.weight, learner.target.weight
    @assert model !== target && size(model) == size(target) == (2, 5)
    @assert all(isfinite, model) && all(isfinite, target)
    @assert isodd(start) || model == target  # Target sync every 32 updates.

    counts, versions = zeros(Int, 2), zeros(Int, 2)
    for (i, report) in enumerate(learner.reports)
        actor = learner.order[i]
        counts[actor] += 1
        @assert report.actor == actor && report.batch == counts[actor] && report.accepted
        @assert report.policy_version == versions[actor]
        versions[actor] = 16 * (i - 1)
        @assert report.lag_updates == versions[actor] - report.policy_version
    end
    @assert learner.counts == counts && learner.versions == versions
    stats = apex_replay_stats(replay)
    @assert stats.capacity == PAYOUT_CAPACITY && stats.stale == 0
    @assert learner.steps == stats.size == stats.inserted == 3 * PAYOUT_EPISODES * start
    @assert stats.sampled == stats.updated == 32 * learner.updates
    snapshot = snapshot_apex_stream(stream)
    @assert snapshot.version == 16 * (start - 1)
    @assert reverse(snapshot.order) == learner.order[start+1:end]
    pending = sort([(e.actor, e.batch, e.policy_version) for e in snapshot.events])
    @assert pending == [(i, counts[i] + 1, versions[i]) for i in 1:2 if counts[i] < 8]
end

function payout_digest(result, learner)
    io = IOBuffer()
    # finish_payout! replaces producer PIDs with logical actor numbers.
    for r in result.reports
        s = r.stats
        write(io, r.actor, r.batch, r.policy_version, r.lag_updates, r.accepted,
              s.pid, s.episodes, s.terminated, s.steps, s.return_sum)
    end
    s = result.stats
    write(io, result.values, result.delayed, learner.updates, learner.steps, learner.max_lag,
          learner.counts, learner.versions, s.size, s.capacity, s.inserted, s.sampled, s.updated, s.stale)
    return bytes2hex(sha256(take!(io)))
end

function run_supervised_payout(args)
    length(args) in (4, 5) || error("expected DIR INTERVAL START_BATCH CRASH_UPDATE [STALL_UPDATE]")
    dir = first(args)
    isdir(dir) || error("missing run directory")
    interval, start, crash = parse.(Int, args[2:4])
    stall = length(args) == 5 ? parse(Int, args[5]) : 0
    1 <= interval < PAYOUT_BATCHES || error("invalid checkpoint interval")
    0 <= start < PAYOUT_BATCHES && start % interval == 0 || error("invalid start batch")
    crash == 0 || 16 * start < crash < 16 * PAYOUT_BATCHES || error("invalid crash update")
    stall == 0 || (crash == 0 && 16 * start < stall < 16 * PAYOUT_BATCHES) ||
        error("invalid stall update")
    path(batch) = joinpath(dir, "checkpoint-$batch.jls")

    project = dirname(Base.active_project())
    workers = addprocs(3; exeflags=`--project=$project --startup-file=no -O0`)
    try
        @everywhere workers include($(joinpath(@__DIR__, "apex_dqn.jl")))
        pids, owner = workers[1:2], workers[3]
        state = start == 0 ? fresh_payout(pids, owner) :
                load_apex_training(path(start), payout_environment, pids, owner)
        with_payout(state) do current
            (; learner, stream, replay) = current
            start > 0 && check_supervised_payout(current, start)
            function on_update(n, batch)
                # This hook runs after priority writes and before any target
                # synchronization. Hash raw numbers before rounding for display.
                io = IOBuffer()
                write(io, n, batch.indices, batch.weights, batch.loss, batch.errors,
                      batch.updated, batch.stale, learner.model.weight, learner.target.weight)
                println("update=$n sha256=", bytes2hex(sha256(take!(io))))
                flush(stdout)
                n == crash && exit(86)
                # Exercise timeout cleanup with all three workers still alive.
                n == stall && sleep(3600)
            end
            for stop in start+interval:interval:PAYOUT_BATCHES-1
                train_payout_batches!(learner, pids, stream, replay; stop_after=stop, on_update)
                save_apex_training(path(stop), learner, stream, replay)
            end
            result = finish_payout!(current, pids, on_update)
            s = result.stats
            println("complete updates=$(learner.updates) inserted=$(s.inserted) sampled=$(s.sampled) ",
                    "updated=$(s.updated) stale=$(s.stale) sha256=", payout_digest(result, learner))
        end
    finally
        rmprocs(workers)
    end
end

myid() == 1 && abspath(PROGRAM_FILE) == (@__FILE__) && run_supervised_payout(ARGS)
