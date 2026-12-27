# Learner subprocess. Use only a private directory with trusted checkpoints.
include("r2d2_resume.jl")

function run_supervised_cue(args)
    length(args) in (4, 6) ||
        error("expected DIR INTERVAL START_BATCH CRASH_BATCH [ATTEMPT STALL_AFTER]")
    dir = first(args)
    isdir(dir) || error("missing run directory")
    interval, start, crash = parse.(Int, args[2:4])
    1 <= interval <= 19 || error("interval must be in 1:19")
    0 <= start <= 19 || error("start batch must be in 0:19")
    crash == 0 || start < crash <= 19 || error("invalid crash batch")
    progress, stall = if length(args) == 6
        attempt, stop = parse.(Int, args[5:6])
        attempt >= 1 || error("invalid attempt number")
        stop == 0 || (crash == 0 && start < stop <= 19) || error("invalid stall batch")
        file = joinpath(dir, "attempt-$attempt.progress")
        isfile(file) && filesize(file) == 0 || error("expected an empty progress file")
        file, stop
    else
        nothing, 0
    end

    path(batch) = joinpath(dir, "checkpoint-$batch.jls")
    function after_batch(batch, learner, stream)
        # A checkpoint may only refer to progress already in the attempt log.
        flush(stdout)
        # The arrival row is printed before learning. Only report progress
        # after all updates and target synchronization have completed.
        if !isnothing(progress)
            open(progress, "a") do io
                println(io, batch)
            end
        end
        if batch < 20 && batch % interval == 0
            save_cue_checkpoint(path(batch), (; learner, snapshot=snapshot_recurrent_stream(stream)))
        end
        batch == crash && exit(86)
        if batch == stall
            # Let the supervisor detect a live learner making no progress.
            sleep(3600)
            error("supervisor did not stop the stalled learner within one hour")
        end
    end

    if start == 0
        order = archived_arrivals()[933]
        with_cue_workers() do pids
            train_streaming_cue_recall(pids, 933, order; after_batch)
        end
    else
        checkpoint = load_cue_checkpoint(path(start); expected_batch=start)
        resume_cue_training(checkpoint; after_batch)
    end
end

myid() == 1 && abspath(PROGRAM_FILE) == (@__FILE__) && run_supervised_cue(ARGS)
