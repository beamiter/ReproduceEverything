# julia -O0 --startup-file=no --project=rl examples/r2d2_resume.jl --save cue.jls
# julia -O0 --startup-file=no --project=rl examples/r2d2_resume.jl --resume cue.jls
# Use only your own trusted files with the same Julia environment and code.
using Serialization, SHA
include("r2d2_stream.jl")

const CUE_HEADER = "R2D2 cue v1 Julia $(VERSION) Flux $(pkgversion(Flux))\n"

function save_cue_checkpoint(path, checkpoint)
    data = IOBuffer()
    serialize(data, checkpoint)
    bytes = take!(data)
    # Publish the complete file without overwriting a concurrent writer.
    mktemp(dirname(abspath(path))) do tmp, io
        write(io, CUE_HEADER, sha256(bytes), bytes)
        close(io)
        hardlink(tmp, path)
    end
end

function load_cue_checkpoint(path; expected_batch=7)
    open(path, "r") do io
        String(read(io, sizeof(CUE_HEADER))) == CUE_HEADER || error("incompatible cue checkpoint")
        digest = read(io, 32)
        data = read(io)
        # Detect accidental corruption before deserializing trusted data.
        sha256(data) == digest || error("damaged cue checkpoint")
        checkpoint = deserialize(IOBuffer(data))
        state = checkpoint.learner
        state.seed == 933 && state.updates == 10 * expected_batch &&
            state.steps == 80 * expected_batch && sum(state.counts) == expected_batch &&
            length(state.buffer) == state.sequences == 16 * expected_batch &&
            checkpoint.snapshot.version == state.updates - 10 &&
            reverse(checkpoint.snapshot.order) == state.arrival_order[expected_batch+1:end] ||
            error("unexpected training state for batch $expected_batch")
        return checkpoint
    end
end

function resume_cue_training(checkpoint; after_batch=nothing)
    with_cue_workers() do pids
        stream = resume_recurrent_stream(checkpoint.snapshot, cue_environment, pids)
        train_streaming_batches(pids, stream, checkpoint.learner; after_batch)
    end
end

function run_r2d2_resume(args)
    length(args) == 2 && first(args) in ("--save", "--resume") ||
        error("expected --save PATH or --resume PATH")
    mode, path = args
    if mode == "--save"
        (ispath(path) || islink(path)) && error("checkpoint destination already exists")
        order = archived_arrivals()[933]
        checkpoint = with_cue_workers() do pids
            train_streaming_cue_recall(pids, 933, order; stop_after=7)
        end
        save_cue_checkpoint(path, checkpoint)
    else
        resume_cue_training(load_cue_checkpoint(path))
    end
end

myid() == 1 && abspath(PROGRAM_FILE) == (@__FILE__) && run_r2d2_resume(ARGS)
