# julia -O0 --startup-file=no --project=rl examples/apex_resume.jl --save payout.jls
# julia -O0 --startup-file=no --project=rl examples/apex_resume.jl --resume payout.jls
# Only load your own trusted checkpoint in the same environment.
include("apex_dqn.jl")

const PAYOUT_STOP = 7
payout_order() = repeat([2, 2, 1, 1], 4)

function fresh_payout(pids, owner)
    # Momentum makes losing the optimizer state visible on the first new update.
    learner = new_apex_payout(941, 0.9, payout_order(); rule=Momentum(0.3f0, 0.5f0))
    replay = start_apex_replay(owner, PAYOUT_CAPACITY; seed=learner.seed + 1)
    stream = try
        start_payout_stream(learner, pids)
    catch
        close(replay)
        rethrow()
    end
    return (; learner, stream, replay)
end

function check_payout_boundary(state)
    (; learner, stream, replay) = state
    stats = apex_replay_stats(replay)
    @assert learner isa PayoutLearner && learner.seed == 941 && learner.discount == 0.9
    @assert learner.order == payout_order() && length(learner.reports) == PAYOUT_STOP
    @assert learner.counts == [3, 4] && learner.versions == [96, 80]
    @assert learner.updates == 112 && learner.model.weight != learner.target.weight
    @assert learner.steps == stats.size == stats.inserted == 336
    @assert stats.capacity == PAYOUT_CAPACITY && stats.stale == 0
    @assert stats.sampled == stats.updated == 32 * learner.updates
    snapshot = snapshot_apex_stream(stream)
    @assert snapshot.version == 96 && reverse(snapshot.order) == learner.order[PAYOUT_STOP+1:end]
    pending = sort([(e.actor, e.batch, e.policy_version) for e in snapshot.events])
    @assert pending == [(1, 4, 96), (2, 5, 80)]
    println("batch=7 updates=112 target_sync=96 pending=2 inserted=336 sampled=3584")
end

function with_payout(f, state)
    try
        return f(state)
    finally
        try
            close(state.stream)
        finally
            close(state.replay)
        end
    end
end

function finish_payout!(state, pids, on_update)
    (; learner, stream, replay) = state
    result = train_payout_batches!(learner, pids, stream, replay; on_update)
    stats = apex_replay_stats(replay)
    @assert stats.inserted == 768 && stats.updated == stats.sampled == 8192 && stats.stale == 0
    # train_payout_batches! checks each producing worker separately. Hardware
    # assignments can differ between sessions, so compare logical actors here.
    reports = [merge(r, (; stats=merge(r.stats, (; pid=r.actor)))) for r in result.reports]
    return (; reports, result.delayed, result.values, stats)
end

function resume_payout(path, pids, owner; verify=false)
    trace = NamedTuple[]
    reference = if verify
        println("uninterrupted")
        with_payout(fresh_payout(pids, owner)) do state
            finish_payout!(state, pids, (_, batch) -> push!(trace, batch))
        end
    end
    println("restored")
    # Queued batches still belong to their original producers. Subsequent
    # requests must run on the newly assigned worker for each logical actor.
    verify && (pids = reverse(pids))
    with_payout(load_apex_training(path, payout_environment, pids, owner)) do state
        check_payout_boundary(state)
        checked = Ref(state.learner.updates)
        function compare(n, batch)
            @assert n == checked[] + 1
            @assert isequal(batch, trace[n]) "Ape-X update $n diverged"
            checked[] = n
        end
        result = finish_payout!(state, pids, verify ? compare : nothing)
        if verify
            @assert checked[] == length(trace) == 256 && isequal(result, reference)
            println("identical_resumed_updates=144/144 matching_logical_reports=16/16 identical_Q=10/10")
        end
    end
end

function run_payout_checkpoint(args)
    length(args) == 2 && args[1] in ("--save", "--resume", "--verify") ||
        error("usage: apex_resume.jl [--save | --resume | --verify] PATH")
    mode, path = args
    mode == "--save" && (ispath(path) || islink(path)) && error("destination already exists")
    project = dirname(Base.active_project())
    workers = addprocs(3; exeflags=`--project=$project --startup-file=no -O0`)
    try
        @everywhere workers include($(joinpath(@__DIR__, "apex_dqn.jl")))
        pids, owner = workers[1:2], workers[3]
        if mode == "--save"
            with_payout(fresh_payout(pids, owner)) do state
                (; learner, stream, replay) = state
                train_payout_batches!(learner, pids, stream, replay; stop_after=PAYOUT_STOP)
                check_payout_boundary(state)
                save_apex_training(path, learner, stream, replay)
            end
        else
            resume_payout(path, pids, owner; verify=mode == "--verify")
        end
    finally
        rmprocs(workers)
    end
end

myid() == 1 && abspath(PROGRAM_FILE) == (@__FILE__) && run_payout_checkpoint(ARGS)
