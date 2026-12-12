# Compare independent cached single-source beams with the genuine batch API.
# JULIA_NUM_THREADS=1 julia --startup-file=no --project=dl benchmarks/beam_decode.jl
# Append --smoke for tiny-model correctness checks only, without timing.
using Flux
using Random
using Statistics
using LinearAlgebra: BLAS

include(joinpath(@__DIR__, "..", "dl", "transformer_final.jl"))
using .JuliaFunTransformers

function serial_beams(model, source, tokens)
    [beam_search_decode(model, source[:,column]; beam_size=4,
                        max_new_tokens=tokens, length_penalty=0.6, use_cache=true)
     for column in axes(source,2)]
end

batch_beams(model, source, tokens) =
    beam_search_decode_batch(model, source; beam_size=4, max_new_tokens=tokens,
                             length_penalty=0.6, use_cache=true)

function verify_results(serial, batched, model, count, tokens)
    @assert length(serial) == length(batched) == count
    maximum_difference = 0.0
    for (a,b) in zip(serial,batched)
        @assert a[1] == b[1] "serial and batched beam tokens differ"
        @assert length(a[1]) == tokens+1 "EOS suppression did not produce the fixed workload"
        @assert first(a[1]) == model.bos_id
        @assert all(t -> t != model.eos_id && t != model.bos_id && t != model.tgt_pad_id, a[1][2:end])
        @assert isfinite(a[2]) && isfinite(b[2])
        @assert isapprox(a[2],b[2]; atol=5e-5, rtol=1e-6) "beam score discrepancy"
        maximum_difference = max(maximum_difference,abs(a[2]-b[2]))
    end
    return maximum_difference
end

function measure_beams(serial::F, batched::G) where {F,G}
    # Both arms include source encoding and creation of fresh private caches.
    # Interleave warmups and samples, alternating the arm that runs first.
    for i in 1:2
        if isodd(i)
            serial(); batched()
        else
            batched(); serial()
        end
    end
    serial_seconds, batch_seconds = Float64[], Float64[]
    serial_bytes, batch_bytes = Int[], Int[]
    for i in 1:10
        if isodd(i)
            a = @timed serial()
            b = @timed batched()
        else
            b = @timed batched()
            a = @timed serial()
        end
        push!(serial_seconds,a.time); push!(batch_seconds,b.time)
        push!(serial_bytes,a.bytes); push!(batch_bytes,b.bytes)
    end
    println("cached_serial_sources median_ms=",1000median(serial_seconds),
            " median_allocated_bytes=",round(Int,median(serial_bytes)))
    println("cached_batch_sources median_ms=",1000median(batch_seconds),
            " median_allocated_bytes=",round(Int,median(batch_bytes)))
    println("serial_over_batch_speedup=",median(serial_seconds)/median(batch_seconds),
            " serial_over_batch_allocations=",median(serial_bytes)/median(batch_bytes))
end

function main()
    all(x -> x in ("--smoke","--rotary"), ARGS) || throw(ArgumentError("use --smoke or --rotary"))
    smoke = "--smoke" in ARGS
    rotary = "--rotary" in ARGS
    Threads.nthreads() == 1 || throw(ArgumentError("run with JULIA_NUM_THREADS=1"))
    BLAS.set_num_threads(1)
    vocab = smoke ? 64 : 16_000
    d_model, heads, layers = smoke ? (16,2,2) : (256,8,4)
    sources, source_length, tokens = smoke ? (4,6,4) : (8,32,16)
    seed = 20261212
    Random.seed!(seed)
    config = TransformerConfig(d_model=d_model,n_heads=heads,n_layers=layers,
                               d_ff=4d_model,max_len=max(source_length,tokens),
                               dropout=0.0,attention_dropout=0.0,rotary=rotary,
                               position_gain=rotary ? 0 : 1)
    model = Seq2SeqTransformer(src_vocab_size=vocab,tgt_vocab_size=vocab,config=config)
    model.output_projection.bias[model.eos_id] = -1f6
    source = rand(MersenneTwister(seed+1),4:vocab,source_length,sources)
    println("Julia=",VERSION," threads=",Threads.nthreads()," blas_threads=",BLAS.get_num_threads(),
            " vocab=",vocab," d_model=",d_model," heads=",heads," layers=",layers," d_ff=",4d_model,
            " sources=",sources," source_length=",source_length," generated_tokens=",tokens,
            " beam_size=4 length_penalty=0.6 seed=",seed," rotary=",rotary," use_cache=true")
    serial = () -> serial_beams(model,source,tokens)
    batched = () -> batch_beams(model,source,tokens)
    # Correctness must pass on exactly the measured model and inputs first.
    difference = verify_results(serial(),batched(),model,sources,tokens)
    println("tokens_equal=true fixed_length=true score_atol=5e-5 score_rtol=1e-6 max_abs_score_difference=",difference)
    if smoke
        println("smoke=true timing_skipped=true")
        return
    end
    println("warmups_per_arm=2 measurements_per_arm=10 order=alternating statistic=median includes_source_encoding=true")
    measure_beams(serial,batched)
end

main()
