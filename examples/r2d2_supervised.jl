# Learner subprocess. Use only a private directory with trusted checkpoints.
include("r2d2_resume.jl")

function run_supervised_cue(args)
    length(args) == 4 || error("expected DIR INTERVAL START_BATCH CRASH_BATCH")
    dir = first(args)
    isdir(dir) || error("missing run directory")
    interval, start, crash = parse.(Int, args[2:4])
    1 <= interval <= 19 || error("interval must be in 1:19")
    0 <= start <= 19 || error("start batch must be in 0:19")
    crash == 0 || start < crash <= 19 || error("invalid crash batch")

    path(batch) = joinpath(dir, "checkpoint-$batch.jls")
    function after_batch(batch, learner, stream)
        # A checkpoint may only refer to progress already in the attempt log.
        flush(stdout)
        if batch < 20 && batch % interval == 0
            save_cue_checkpoint(path(batch), (; learner, snapshot=snapshot_recurrent_stream(stream)))
        end
        batch == crash && exit(86)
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
