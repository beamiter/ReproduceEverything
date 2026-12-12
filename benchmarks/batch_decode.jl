# Compare the same cached decoder on independent calls and one matrix of sources.
# OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 julia --project=dl benchmarks/batch_decode.jl
using Random, Statistics
using LinearAlgebra: BLAS
include(joinpath(@__DIR__, "..", "dl", "transformer_final.jl"))
using .JuliaFunTransformers

function compare_batch(smoke,rotary)
    seed = 204
    Random.seed!(seed)
    vocab, width, layers, source_len, tokens, batch = smoke ?
        (64, 16, 2, 6, 6, 4) : (16_000, 256, 4, 32, 24, 8)
    config = TransformerConfig(d_model=width, n_heads=smoke ? 2 : 8, n_layers=layers,
                               max_len=max(tokens, source_len), dropout=0.,
                               rotary=rotary, position_gain=rotary ? 0 : 1)
    model = Seq2SeqTransformer(src_vocab_size=vocab, tgt_vocab_size=vocab, config=config)
    # Keep work equal by suppressing early EOS. Ragged EOS is tested separately.
    model.output_projection.bias[model.eos_id] = -1f6
    src = rand(MersenneTwister(seed), 4:vocab, source_len, batch)
    for column in axes(src, 2)
        src[end-mod(column, 4)+1:end, column] .= model.src_pad_id
    end
    serial() = [greedy_decode(model, column; max_new_tokens=tokens) for column in eachcol(src)]
    batched() = greedy_decode_batch(model, src; max_new_tokens=tokens)
    reference = serial()
    @assert all(length(s) == tokens + 1 for s in reference)
    @assert reference == batched()
    # Validate each logit against the independent single-source caches on
    # the shared output path, including padding and changing positions.
    caches = [init_decode_cache(model, column; max_len=tokens) for column in eachcol(src)]
    cache = init_decode_cache(model, src; max_len=tokens)
    worst = 0.
    for i in 1:tokens
        row = reshape([s[i] for s in reference], 1, :)
        expected = hcat((decode_step!(c, token) for (c, token) in zip(caches, row))...)
        scores = decode_step!(cache, row)
        @assert all(isapprox.(scores, expected; atol=1e-5, rtol=1e-5))
        worst = max(worst, maximum(abs.(scores .- expected)))
    end
    warmups, repeats = smoke ? (0, 0) : (2, 10)
    println("Julia=", VERSION, " threads=", Threads.nthreads(), " blas_threads=", BLAS.get_num_threads(),
            " seed=", seed, " batch=", batch, " vocab=", vocab, " width=", width,
            " layers=", layers, " heads=", config.n_heads, " source_length=", source_len,
            " generated=", tokens, " rotary=",rotary, " warmups=", warmups, " repeats=", repeats)
    println("all_sequences_equal=true max_abs_logit_difference=", worst)
    smoke && return  # A tiny single trial is dominated by compilation and scheduling.
    for _ in 1:warmups
        serial()
        batched()
    end
    separate, together = Float64[], Float64[]
    for i in 1:repeats
        if isodd(i)
            push!(separate, @elapsed serial())
            push!(together, @elapsed batched())
        else
            push!(together, @elapsed batched())
            push!(separate, @elapsed serial())
        end
    end
    serial_bytes = @allocated serial()
    batch_bytes = @allocated batched()
    println("serial_ms=", 1000median(separate), " batch_ms=", 1000median(together),
            " speedup=", median(separate)/median(together), " serial_bytes=", serial_bytes,
            " batch_bytes=", batch_bytes)
end

all(x -> x in ("--smoke","--rotary"), ARGS) || error("use --smoke or --rotary")
compare_batch("--smoke" in ARGS,"--rotary" in ARGS)
