# julia -O0 --startup-file=no --project=rl examples/r2d2_failover.jl [--timeout]
include("r2d2_stream.jl")

function _cue_failover_trial(pids; interrupt=false, actor_timeout=nothing)
    actors, spare = pids[1:2], pids[3]
    victim = interrupt ? actors[2] : 0
    events, release = RemoteChannel(() -> Channel{Int}(2)), RemoteChannel()
    make_env = i -> begin
        initial, step = cue_environment(i)
        pause = myid() == victim
        episodes = Ref(0)
        # One complete episode is already in this worker's private batch.
        # Pause before the next episode. Its replacement must restart at 1.
        reset = rng -> begin
            episodes[] += 1
            if pause && episodes[] == 2
                put!(events, myid())
                timedwait(() -> isready(release), 120) == :ok || error("worker timed out")
            end
            initial(rng)
        end
        function observed_step(action, rng)
            result = step(action, rng)
            pause && episodes[] == 4 && last(result) && put!(events, myid())
            return result
        end
        reset, observed_step
    end

    # Flip the greedy action after each commit to expose accidental use
    # of current learner weights when retrying an older policy snapshot.
    model = RecurrentQNetwork(4, 4, 2; rng=MersenneTwister(933))
    model.head.weight .= 0
    model.head.bias .= Float32[1, -1]
    order = [1, 2, 1, 2, 1, 2]
    buffer = IndexedReplayBuffer{RecurrentSequence}(24)
    stream = start_recurrent_stream(model, make_env, actors; epsilons=[0.8, 0.0],
        batches_per_actor=3, episodes_per_batch=4, sequence_length=5, seed=1,
        arrival_order=order, spare_pids=interrupt ? [spare] : Int[], actor_timeout)
    owners, versions = Int[], Int[]
    try
        for (k, i) in enumerate(order)
            report = next_recurrent_batch!(buffer, stream, model; policy_version=k - 1)
            @assert report.accepted && report.actor == i && report.batch == cld(k, 2)
            @assert report.policy_version == max(0, k - 3)
            @assert report.lag_updates == k - 1 - report.policy_version
            @assert report.stats.steps == 20 && report.stats.terminated == 4
            @assert length(buffer) == 4k
            push!(owners, report.stats.pid)
            push!(versions, report.policy_version)
            if i == 2
                action = iseven(report.policy_version) ? 1 : 2
                @assert all(s -> all(==(action), s.actions), buffer.storage[end-3:end])
            end
            model.head.bias .*= -1
            if interrupt && k == 1
                timedwait(() -> isready(events), 120) == :ok || error("actor never paused")
                @assert take!(events) == victim
                isnothing(actor_timeout) && rmprocs(victim; waitfor=30)
            elseif !isnothing(actor_timeout) && k == 2
                @assert report.stats.pid == spare && victim in workers()
                # Let the original callback finish while four batches are
                # still due. Its late result must never enter the replay.
                put!(release, nothing)
                timedwait(() -> isready(events), 30) == :ok || error("actor never finished")
                @assert take!(events) == victim
            end
        end
        @assert isnothing(next_recurrent_batch!(buffer, stream, model; policy_version=6))
    finally
        isready(release) || put!(release, nothing)
        close(stream)
        foreach(finalize, (events, release))
    end
    @assert owners[1:2:end] == fill(actors[1], 3)
    @assert owners[2:2:end] == fill(interrupt ? spare : actors[2], 3)
    return (; owners, versions, buffer.storage, timeouts=recurrent_timeouts(stream))
end

function run_r2d2_failover(; actor_timeout=nothing)
    project = dirname(Base.active_project())
    entry = joinpath(@__DIR__, "r2d2.jl")
    pids = addprocs(3; exeflags=`--project=$project --startup-file=no -O0`)
    try
        @everywhere pids include($entry)
        control = _cue_failover_trial(pids)
        # Compile the same collection callbacks on the spare before timing.
        isnothing(actor_timeout) || _cue_failover_trial(pids[[1, 3, 2]])
        recovered = _cue_failover_trial(pids; interrupt=true, actor_timeout)
        @assert control.versions == recovered.versions
        @assert all(isequal(getfield(a, f), getfield(b, f))
                    for (a, b) in zip(control.storage, recovered.storage)
                    for f in fieldnames(RecurrentSequence))
        println("control_pids=", control.owners, " recovered_pids=", recovered.owners)
        if isnothing(actor_timeout)
            @assert isempty(recovered.timeouts)
            println("removed=", pids[2], " spare=", pids[3], " policy_versions=", recovered.versions)
        else
            event = only(recovered.timeouts)
            @assert (event.actor, event.pid, event.batch, event.timeout) == (2, pids[2], 1, actor_timeout)
            println("timeout_actor=", event.actor, " pid=", event.pid, " batch=", event.batch,
                    " seconds=", event.timeout)
            println("late_actor_finished=", pids[2], " spare=", pids[3], " policy_versions=", recovered.versions)
        end
        println("matched_sequences=", length(recovered.storage), "/24")
    finally
        live = intersect(pids, workers())
        isempty(live) || rmprocs(live)
    end
end

if myid() == 1 && abspath(PROGRAM_FILE) == (@__FILE__)
    if ARGS == ["--timeout"]
        run_r2d2_failover(; actor_timeout=10)
    elseif isempty(ARGS)
        run_r2d2_failover()
    else
        error("only --timeout is supported")
    end
end
