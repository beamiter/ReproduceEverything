# Compare the public generation paths and every step of a manually supplied
# prefix. The reference uses the ordinary training forward pass in test mode.
function cache_fixture(seed; dropout=0.0)
    Random.seed!(seed)
    config = TransformerConfig(d_model=16, n_heads=4, n_layers=2, d_ff=32,
                               max_len=8, dropout=dropout, attention_dropout=dropout)
    return Seq2SeqTransformer(src_vocab_size=15, tgt_vocab_size=13, config=config)
end

@testset "Incremental logits, capacity and source reuse" begin
    model = cache_fixture(19; dropout=0.2)
    src = [4, 6, 6, 1]
    count_before = parameter_count(model)
    for source in (src, fill(1, 3)), prefix in ([2, 6, 1, 5, 11, 5, 10, 4], fill(1, 8))
        cache = init_decode_cache(model, source)
        reference = model(source, prefix)
        for (i, token) in enumerate(prefix)
            logits = decode_step!(cache, token)
            @test all(isfinite, logits)
            @test logits ≈ reference[:, i, 1] atol=1e-5 rtol=1e-5
        end
        @test_throws ArgumentError decode_step!(cache, 2)
        @test reset_decode_cache!(cache) === cache
        @test decode_step!(cache, 2) ≈ model(source, [2])[:, 1, 1] atol=1e-5
    end
    @test parameter_count(model) == count_before
    @test_throws DimensionMismatch init_decode_cache(model, Int[])
    @test_throws DimensionMismatch teacher_forcing_inputs(Int[], 2)
    @test_throws DimensionMismatch decode_step!(init_decode_cache(model, hcat(src, src)), 2)
    @test_throws ArgumentError init_decode_cache(model, src; max_len=0)
    @test_throws ArgumentError init_decode_cache(model, src; max_len=9)
    cache = init_decode_cache(model, src; max_len=1)
    @test_throws ArgumentError decode_step!(cache, 0)
    @test_throws ArgumentError decode_step!(cache, 14)
    @test decode_step!(cache, 2) ≈ model(src, [2])[:, 1, 1] atol=1e-5
    @test_throws ArgumentError decode_step!(cache, 4)
end

@testset "Independent branches share only source projections" begin
    model = cache_fixture(21)
    src = [4, 1, 10]
    parent = init_decode_cache(model, src)
    decode_step!(parent, 2)
    decode_step!(parent, 1)
    branch = copy(parent)
    for (a, b) in zip(parent.layers, branch.layers)
        @test a.key === b.key && a.value === b.value
        @test a.self_key !== b.self_key && a.self_value !== b.self_value
    end
    for (cache, token) in ((parent, 4), (branch, 12))
        @test decode_step!(cache, token) ≈ model(src, [2, 1, token])[:, end, 1] atol=1e-5
    end
    @test decode_step!(parent, 5) ≈ model(src, [2, 1, 4, 5])[:, end, 1] atol=1e-5
    reset_decode_cache!(parent)
    @test decode_step!(branch, 7) ≈ model(src, [2, 1, 12, 7])[:, end, 1] atol=1e-5
    @test decode_step!(parent, 9) ≈ model(src, [9])[:, end, 1] atol=1e-5
end

# Track input widths rather than just checking numerical agreement with a
# decoder that could be recomputing the entire sequence.
struct RecordingProjection{P}
    projection::P
    widths::Vector{Int}
end
function (layer::RecordingProjection)(x)
    push!(layer.widths, size(x, 2))
    return layer.projection(x)
end

function record_attention(attn, widths)
    wrap(layer) = RecordingProjection(layer, widths)
    return MultiHeadAttentionBlock(attn.query_projection, wrap(attn.key_projection),
        wrap(attn.value_projection), attn.output_projection, attn.attention_dropout,
        attn.n_heads, attn.head_dim)
end

@testset "Cache projects only one target position per step" begin
    model = cache_fixture(83)
    target_widths, source_widths = Int[], Int[]
    layers = map(model.decoder.layers) do layer
        JuliaFunTransformers.DecoderLayer(record_attention(layer.self_attention, target_widths),
            record_attention(layer.cross_attention, source_widths), layer.feed_forward,
            layer.self_attention_norm, layer.cross_attention_norm, layer.feed_forward_norm,
            layer.residual_dropout)
    end
    decoder = TransformerDecoder(model.decoder.embedding, layers, model.decoder.final_norm)
    counted = Seq2SeqTransformer(model.encoder, decoder, model.output_projection, 1, 1, 2, 3, 15, 13)
    counted.output_projection.bias[3] = -100
    greedy_decode(counted, [4, 8, 1]; max_new_tokens=6)
    @test target_widths == fill(1, 6 * 2 * length(layers))
    @test source_widths == fill(3, 2 * length(layers))
    empty!(target_widths)
    empty!(source_widths)
    beam_search_decode(counted, [4, 8, 1]; max_new_tokens=6, beam_size=3)
    @test target_widths == fill(1, (1 + 5*3) * 2 * length(layers))
    @test source_widths == fill(3, 2 * length(layers))
end

function check_greedy(model, src; seed=88, kwargs...)
    reference = greedy_decode(model, src; rng=MersenneTwister(seed), use_cache=false, kwargs...)
    cached = greedy_decode(model, src; rng=MersenneTwister(seed), use_cache=true, kwargs...)
    @test cached == reference
    @test first(cached) == model.bos_id
    @test all(t -> t != model.bos_id && t != model.tgt_pad_id, cached[2:end])
    eos = findfirst(==(model.eos_id), cached)
    @test eos === nothing || eos == length(cached)
    cached
end
function check_beam(model, src; kwargs...)
    reference, score = beam_search_decode(model, src; use_cache=false, kwargs...)
    cached, cached_score = beam_search_decode(model, src; use_cache=true, kwargs...)
    @test cached == reference
    @test cached_score ≈ score atol=2e-5 rtol=2e-5
    @test isfinite(cached_score)
    @test all(t -> t != model.bos_id && t != model.tgt_pad_id, cached[2:end])
    eos = findfirst(==(model.eos_id), cached)
    @test eos === nothing || eos == length(cached)
    cached
end
@testset "KV cache public decoding contracts" begin
    source = [4, 4, 7, 4]
    padded = [4, 4, 7, 4, 1, 1]
    alternate_paths = 0
    for seed in (11, 29, 102)
        # Real two-layer/four-head models keep the attention and feedforward
        # networks active. Only suppress EOS to exercise every cache position.
        model = cache_fixture(seed; dropout=0.2)
        model.output_projection.bias[3] = -40
        a = check_greedy(model, source; max_new_tokens=8)
        @test length(a) == 9
        @test check_greedy(model, padded; max_new_tokens=8) == a
        for kwargs in ((temperature=0.9, top_k=5, top_p=0.85, min_p=0.05),
                       (repetition_penalty=1.3, frequency_penalty=0.35, presence_penalty=0.2),
                       (temperature=0.7, top_k=4, repetition_penalty=0.8,
                        frequency_penalty=-0.3, presence_penalty=-0.1))
            check_greedy(model, padded; max_new_tokens=8, kwargs...)
        end
        # Siblings share a prefix and then diverge. Re-ranking at each step
        # exercises ownership and ordering of each beam's separate self KV.
        for (width, alpha) in ((1,0.0), (3,0.6), (6,1.5))
            b = check_beam(model, padded; beam_size=width, length_penalty=alpha,
                           max_new_tokens=8)
            @test length(b) == 9
            alternate_paths += b != a
        end
        # Fresh sources on the same model must not reuse previous cross KV.
        check_greedy(model, [9,6,9,1]; max_new_tokens=5)
        @test check_greedy(model, source; max_new_tokens=8) == a
        check_beam(model, [9,6,9,1]; max_new_tokens=5, beam_size=3)
        for cache in (false,true)
            @test_throws ArgumentError greedy_decode(model, source; use_cache=cache, max_new_tokens=9)
            @test_throws ArgumentError beam_search_decode(model, source; use_cache=cache, max_new_tokens=9)
        end
    end
    @test alternate_paths > 0 # The fixtures must exercise a non-greedy beam branch.
    # Force immediate EOS to check finished-cache handling, including beams
    # retaining EOS while active siblings expand.
    model = cache_fixture(7)
    model.output_projection.weight .= 0
    model.output_projection.bias .= -5
    model.output_projection.bias[model.eos_id] = 5
    @test check_greedy(model, padded; max_new_tokens=8) == [2,3]
    @test check_beam(model, padded; beam_size=4, max_new_tokens=8) == [2,3]
    # PAD and BOS remain forbidden even when their raw scores dominate.
    model.output_projection.bias[1] = 100
    model.output_projection.bias[2] = 90
    @test check_greedy(model, source; max_new_tokens=8) == [2,3]
    check_beam(model, source; beam_size=4, max_new_tokens=8)
    # Fully padded source covers zero-attention rows in cross KV.
    check_greedy(cache_fixture(23), [1,1,1]; max_new_tokens=4)
    check_beam(cache_fixture(23), [1,1,1]; max_new_tokens=4, beam_size=3)
end

@testset "Chunked prefill matches causal teacher forcing" begin
    src = Int32[4, 8, 4, 1]
    tokens = Int32[2, 5, 1, 1, 7, 6, 4, 9]
    for T in (Float32, Float64)
        base = cache_fixture(98)
        model = T === Float64 ? Flux.f64(base) : base
        cache = init_decode_cache(model, src)
        reference = model(src, tokens)
        tol = T === Float32 ? 1e-5 : 1e-12
        @test decode_step!(cache, tokens) ≈ reference[:, end, 1] atol=tol rtol=tol
        reset_decode_cache!(cache)
        @test decode_step!(cache, tokens[1:2]) ≈ reference[:, 2, 1] atol=tol rtol=tol
        @test_throws ArgumentError decode_step!(cache, Int[])
        @test_throws ArgumentError decode_step!(cache, [5, 0, 6])
        @test_throws ArgumentError decode_step!(cache, tokens)
        @test decode_step!(cache, tokens[3]) ≈ reference[:, 3, 1] atol=tol rtol=tol
        @test decode_step!(cache, @view tokens[4:7]) ≈ reference[:, 7, 1] atol=tol rtol=tol
        @test decode_step!(cache, tokens[8]) ≈ reference[:, 8, 1] atol=tol rtol=tol
    end
end

@testset "Decoding never falls back to a forbidden token" begin
    model = cache_fixture(11)
    model.output_projection.weight .= 0
    model.output_projection.bias .= -Inf32
    model.output_projection.bias[1:2] .= 10
    for cached in (true, false)
        @test_throws ArgumentError greedy_decode(model, [4,5]; max_new_tokens=2, use_cache=cached)
        @test_throws ArgumentError beam_search_decode(model, [4,5]; max_new_tokens=2, use_cache=cached)
    end
    model.output_projection.bias[3] = 0
    @test first(beam_search_decode(model, [4,5]; beam_size=8, max_new_tokens=2)) == [2,3]
end
