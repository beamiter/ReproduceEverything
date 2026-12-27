using Test
using Random
using Flux

include("transformer_final.jl")
using .JuliaFunTransformers

Random.seed!(42)

@testset "stable temperature sampling" begin
    Random.seed!(7)
    # Both positive logits overflow Float32 when divided before centering.
    scores = Float32[3e38, 2e38, 0]
    @test all(==(1), [JuliaFunTransformers._sample_logits(
        scores; temperature = 0.5f0, top_k = 0,
    ) for _ in 1:30])
    @test all(==(1), [JuliaFunTransformers._sample_logits(
        scores; temperature = 0.5f0, top_k = 2, top_p = 0.9f0, min_p = 0.1f0,
    ) for _ in 1:10])
    @test JuliaFunTransformers._sample_logits(
        [3.0, 2.0, 0.0]; temperature = 1e-50, top_k = 0,
    ) == 1
    # Shift invariance must hold even for offsets near the Float32 limit.
    Random.seed!(13)
    shifted = [JuliaFunTransformers._sample_logits(
        fill(3e38, 3); temperature = 0.5f0, top_k = 0,
    ) for _ in 1:20]
    Random.seed!(13)
    centered = [JuliaFunTransformers._sample_logits(
        zeros(3); temperature = 0.5f0, top_k = 0,
    ) for _ in 1:20]
    @test shifted == centered
    @test JuliaFunTransformers._sample_logits(
        [-Inf, Inf, 0.0]; temperature = 0.5f0, top_k = 0,
    ) == 2
    @test_throws ArgumentError JuliaFunTransformers._sample_logits(
        [-Inf, -Inf]; temperature = 0.5f0, top_k = 0,
    )
    Random.seed!(42) # Keep the existing model regression fixtures unchanged.
end

@testset "configuration and masks" begin
    @test_throws ArgumentError TransformerConfig(d_model = 30, n_heads = 8)
    @test_throws ArgumentError TransformerConfig(dropout = 1.0)

    mask = causal_mask(4)
    @test size(mask) == (4, 4, 1)
    @test !mask[1, 1, 1]
    @test mask[4, 1, 1]
    @test !mask[1, 4, 1]

    tokens = [2 2; 4 1; 1 1]
    padding = key_padding_mask(tokens, 1)
    @test size(padding) == (3, 1, 2)
    @test padding[:, 1, 1] == Bool[false, false, true]
    @test padding[:, 1, 2] == Bool[false, true, true]
    @test size(combine_masks(causal_mask(3), padding)) == (3, 3, 2)
end

@testset "causal multi-head attention" begin
    attention = MultiHeadAttentionBlock(8, 2; attention_dropout = 0.0)
    Flux.testmode!(attention)
    x = randn(Float32, 8, 4, 2)
    changed = copy(x)
    changed[:, 3:4, :] .= 100 .* randn(Float32, 8, 2, 2)
    mask = causal_mask(4; like = x)

    original_output = attention(x, x, x; mask = mask)
    changed_output = attention(changed, changed, changed; mask = mask)
    @test size(original_output) == size(x)
    @test original_output[:, 1:2, :] ≈ changed_output[:, 1:2, :] atol = 1.0f-5
end

@testset "seq2seq forward, loss, update, and generation" begin
    config = TransformerConfig(
        d_model = 16,
        n_heads = 4,
        n_layers = 2,
        d_ff = 32,
        max_len = 16,
        dropout = 0.0,
        attention_dropout = 0.0,
    )
    model = Seq2SeqTransformer(
        src_vocab_size = 24,
        tgt_vocab_size = 20,
        config = config,
        src_pad_id = 1,
        tgt_pad_id = 1,
        bos_id = 2,
        eos_id = 3,
    )

    src = [4 8; 5 9; 6 1; 1 1]
    targets = [7 11; 8 12; 3 3; 1 1]
    target_input = teacher_forcing_inputs(targets, model.bos_id)
    @test target_input == [2 2; 7 11; 8 12; 3 3]

    Flux.testmode!(model)
    logits = model(src, target_input)
    @test size(logits) == (20, 4, 2)
    @test all(isfinite, logits)

    # Adding masked source padding must not change the decoder result.
    short_source = reshape([4, 5, 6], :, 1)
    padded_source = reshape([4, 5, 6, 1, 1], :, 1)
    short_target_input = target_input[:, 1:1]
    @test model(short_source, short_target_input) ≈ model(padded_source, short_target_input) atol =
        1.0f-5

    loss = sequence_crossentropy(logits, targets; pad_id = 1, label_smoothing = 0.1)
    @test isfinite(loss)
    @test loss > 0

    changed_padding_logits = copy(logits)
    changed_padding_logits[:, 4, :] .= 1.0f6 .* randn(Float32, 20, 2)
    @test sequence_crossentropy(logits, targets; pad_id = 1) ≈
          sequence_crossentropy(changed_padding_logits, targets; pad_id = 1)
    @test 0 <= token_accuracy(logits, targets; pad_id = 1) <= 1
    ppl = sequence_perplexity(logits, targets; pad_id = 1)
    @test ppl ≈ exp(sequence_crossentropy(logits, targets; pad_id = 1))
    @test ppl >= 1
    # Exact match is ≤ token accuracy; perfect logits → both 1.
    perfect = zeros(Float32, size(logits)...)
    for t = 1:size(targets, 1), b = 1:size(targets, 2)
        tid = targets[t, b]
        tid == 1 && continue
        perfect[tid, t, b] = 10.0f0
    end
    @test sequence_exact_match(perfect, targets; pad_id = 1) == 1
    @test 0 <= sequence_exact_match(logits, targets; pad_id = 1) <= 1
    @test sequence_exact_match(logits, targets; pad_id = 1) <=
          token_accuracy(logits, targets; pad_id = 1) + 1e-12
    f1_perfect = token_f1(perfect, targets; pad_id = 1)
    @test f1_perfect.precision == 1 && f1_perfect.recall == 1 && f1_perfect.f1 == 1
    f1_rand = token_f1(logits, targets; pad_id = 1)
    @test 0 <= f1_rand.f1 <= 1
    @test 0 <= f1_rand.precision <= 1 && 0 <= f1_rand.recall <= 1
    @test parameter_count(model) > 0
    @test parameter_count(model) == sum(length, Flux.trainables(model); init = 0)

    before = copy(model.output_projection.weight)
    optimizer_state = Flux.setup(Flux.Adam(1.0f-3), model)
    training_loss = train_step!(model, optimizer_state, src, targets; label_smoothing = 0.05)
    @test isfinite(training_loss)
    @test model.output_projection.weight != before

    greedy = greedy_decode(model, src[:, 1]; max_new_tokens = 5)
    @test first(greedy) == model.bos_id
    @test 2 <= length(greedy) <= 6
    @test all(token -> 1 <= token <= model.tgt_vocab_size, greedy)
    @test model.tgt_pad_id ∉ greedy[2:end]
    @test model.bos_id ∉ greedy[2:end]
    sampled = greedy_decode(model, src[:, 1]; max_new_tokens = 3, temperature = 1.0, top_k = 3)
    @test first(sampled) == model.bos_id
    nucleus = greedy_decode(
        model,
        src[:, 1];
        max_new_tokens = 3,
        temperature = 1.0,
        top_k = 5,
        top_p = 0.9,
    )
    @test first(nucleus) == model.bos_id
    @test_throws ArgumentError greedy_decode(model, src[:, 1]; temperature = -1)
    @test_throws ArgumentError greedy_decode(model, src[:, 1]; temperature = 1.0, top_p = 0)
    @test_throws ArgumentError greedy_decode(model, src[:, 1]; temperature = 1.0, top_p = 1.5)
    @test_throws ArgumentError greedy_decode(model, src[:, 1]; repetition_penalty = 0)
    @test_throws ArgumentError greedy_decode(model, src[:, 1]; temperature = 1.0, min_p = -0.1)
    @test_throws ArgumentError greedy_decode(model, src[:, 1]; temperature = 1.0, min_p = 1.5)
    minp_out = greedy_decode(
        model,
        src[:, 1];
        max_new_tokens = 3,
        temperature = 1.0,
        top_k = 5,
        min_p = 0.1,
    )
    @test first(minp_out) == model.bos_id
    penalized = greedy_decode(
        model,
        src[:, 1];
        max_new_tokens = 3,
        temperature = 0.0,
        repetition_penalty = 1.2,
    )
    @test first(penalized) == model.bos_id
    @test_throws ArgumentError greedy_decode(model, src[:, 1]; frequency_penalty = Inf)
    freq_out = greedy_decode(
        model,
        src[:, 1];
        max_new_tokens = 3,
        temperature = 0.0,
        frequency_penalty = 0.5,
    )
    @test first(freq_out) == model.bos_id
    # Unit check: count=2 of token 2 subtracts 2*penalty from that logit.
    scores = Float32[0, 10, 0]
    JuliaFunTransformers._apply_frequency_penalty!(scores, [2, 2], 1.0f0)
    @test scores ≈ Float32[0, 8, 0]
    @test_throws ArgumentError greedy_decode(model, src[:, 1]; presence_penalty = Inf)
    pres_out = greedy_decode(
        model,
        src[:, 1];
        max_new_tokens = 3,
        temperature = 0.0,
        presence_penalty = 0.5,
    )
    @test first(pres_out) == model.bos_id
    # Presence: token 2 appears twice but only subtracts once.
    scores_p = Float32[0, 10, 0]
    JuliaFunTransformers._apply_presence_penalty!(scores_p, [2, 2], 1.0f0)
    @test scores_p ≈ Float32[0, 9, 0]

    # Nucleus must keep the smallest prefix whose cumulative mass ≥ top_p.
    # Softmax([3,2,1,…]) ≈ [0.67, 0.24, 0.09, …]; top_p=0.8 keeps indices 1–2.
    logits = Float32[3, 2, 1, -10, -10]
    Random.seed!(0)
    picks = [
        JuliaFunTransformers._sample_logits(
            logits;
            temperature = 1.0f0,
            top_k = 0,
            top_p = 0.8f0,
        ) for _ = 1:40
    ]
    @test all(i -> i in (1, 2), picks)
    @test 1 in picks  # highest-prob token remains reachable
    @test !(3 in picks)

    # min_p relative to max: Softmax([5,0,0]) ≈ [0.986, 0.007, 0.007].
    # min_p=0.05 → thresh ≈ 0.049 → only index 1 survives.
    sharp = Float32[5, 0, 0]
    Random.seed!(1)
    min_picks = [
        JuliaFunTransformers._sample_logits(
            sharp;
            temperature = 1.0f0,
            top_k = 0,
            min_p = 0.05f0,
        ) for _ = 1:30
    ]
    @test all(==(1), min_picks)

    beam, score = beam_search_decode(model, src[:, 1]; beam_size = 3, max_new_tokens = 5)
    @test first(beam) == model.bos_id
    @test 2 <= length(beam) <= 6
    @test isfinite(score)
end

@testset "padding-aware classifier" begin
    config = TransformerConfig(
        d_model = 8,
        n_heads = 2,
        n_layers = 1,
        d_ff = 16,
        max_len = 8,
        dropout = 0.0,
    )
    classifier = TransformerClassifier(vocab_size = 12, n_classes = 3, config = config, pad_id = 1)
    Flux.testmode!(classifier)
    @test size(classifier([2 3; 4 1; 1 1])) == (3, 2)
    @test_throws ArgumentError classifier(fill(1, 3, 1))
end

# Scripted next-token distributions keyed by the generated prefix (BOS dropped),
# so decoding can be checked against hand-computed hypothesis scores.
struct ScriptedDecoder
    embedding::NamedTuple
    table::Dict{Vector{Int},Vector{Float64}}
end

function (decoder::ScriptedDecoder)(tokens, memory; self_mask = nothing, memory_mask = nothing)
    probabilities = decoder.table[Int.(vec(tokens))[2:end]]
    logits = zeros(Float32, length(probabilities), size(tokens, 1), 1)
    logits[:, end, 1] .= Float32.(log.(max.(probabilities, 1e-30)))
    return logits
end

function scripted_seq2seq(table; max_len = 16)
    decoder = ScriptedDecoder((position = (table = zeros(Float32, 1, max_len),),), table)
    encoder = (src; mask = nothing) -> zeros(Float32, 1, size(src, 1), size(src, 2))
    vocab = length(first(values(table)))
    # pad = 1, BOS = 2, EOS = 3, A = 4, B = 5, C = 6
    return Seq2SeqTransformer(encoder, decoder, identity, 1, 1, 2, 3, 8, vocab)
end

@testset "beam search keeps an evicted better finished hypothesis" begin
    # Step 1 keeps A (0.7) and [EOS] (0.25). Step 2: AB (0.35) and AC (0.315)
    # evict [EOS]; step 3 decays every live beam to <= 0.175 < 0.25.
    dist(; eos = 0.0, a = 0.0, b = 0.0, c = 0.0) = [0.0, 0.0, eos, a, b, c]
    table = Dict(
        Int[] => dist(a = 0.7, eos = 0.25, b = 0.05),
        [4] => dist(b = 0.5, c = 0.45, eos = 0.05),
        [4, 5] => dist(b = 0.5, c = 0.5),
        [4, 6] => dist(b = 0.5, c = 0.5),
    )
    model = scripted_seq2seq(table)
    tokens, score = beam_search_decode(
        model, [4, 5]; beam_size = 2, max_new_tokens = 3, length_penalty = 0,
    )
    @test tokens == [2, 3]
    @test score ≈ log(0.25f0)
    # With room for the live beams to stay ahead, the longer hypothesis still wins.
    tokens, score = beam_search_decode(
        model, [4, 5]; beam_size = 2, max_new_tokens = 2, length_penalty = 0,
    )
    @test tokens == [2, 4, 5]
    @test score ≈ log(0.35f0)
end

@testset "decoding may generate max_len tokens" begin
    config = TransformerConfig(
        d_model = 8, n_heads = 2, n_layers = 1, d_ff = 16, max_len = 4,
        dropout = 0.0, attention_dropout = 0.0,
    )
    model = Seq2SeqTransformer(src_vocab_size = 10, tgt_vocab_size = 10, config = config)
    src = [4, 5, 6]
    # Teacher forcing feeds a max_len-token target as a max_len-token input, so
    # generation needs only max_len decoder positions for max_len new tokens.
    @test length(teacher_forcing_inputs(reshape(4:7, :, 1), model.bos_id)) == 4
    @test 2 <= length(greedy_decode(model, src; max_new_tokens = 4)) <= 5
    @test 2 <= length(first(beam_search_decode(model, src; beam_size = 2, max_new_tokens = 4))) <= 5
    @test_throws ArgumentError greedy_decode(model, src; max_new_tokens = 5)
    @test_throws ArgumentError beam_search_decode(model, src; max_new_tokens = 5)
    # Projecting only the last decoder position matches the full projection.
    Flux.testmode!(model)
    srcm = reshape(src, :, 1)
    mask = JuliaFunTransformers._source_mask(model, srcm)
    memory = model.encoder(srcm; mask = mask)
    generated = reshape([model.bos_id, 5, 6], :, 1)
    full = model.output_projection(model.decoder(
        generated, memory;
        self_mask = JuliaFunTransformers._target_mask(model, generated),
        memory_mask = mask,
    ))[:, end, 1]
    @test JuliaFunTransformers._next_token_logits(model, generated, memory, mask) ≈ full
end

@testset "token F1 ignores predictions under target padding" begin
    # Two real tokens predicted correctly; padded positions argmax to token 5.
    logits = zeros(Float32, 6, 4, 1)
    logits[4, 1, 1] = 1
    logits[3, 2, 1] = 1
    logits[5, 3:4, 1] .= 1
    short = token_f1(logits[:, 1:2, :], reshape([4, 3], :, 1); pad_id = 1)
    padded = token_f1(logits, reshape([4, 3, 1, 1], :, 1); pad_id = 1)
    @test short == padded
    @test padded.precision == 1 && padded.recall == 1 && padded.f1 == 1
    # Predicting padding at a real position is a miss, not a predicted token.
    logits[:, 2, 1] .= 0
    logits[1, 2, 1] = 1
    missed = token_f1(logits, reshape([4, 3, 1, 1], :, 1); pad_id = 1)
    @test missed.precision == 1 && missed.recall == 0.5
end

@testset "fully masked attention blocks value and gradient leakage" begin
    Random.seed!(19)
    attention = MultiHeadAttentionBlock(4, 2; attention_dropout=0.0)
    q = randn(Float32,4,2,1)
    k = randn(Float32,4,3,1)
    v = randn(Float32,4,3,1)
    for mask in (trues(3,2), trues(3,1,1), trues(3,1,2,1))
        result = attention(q,k,v;mask)
        expected = repeat(reshape(attention.output_projection.bias,4,1,1),1,2,1)
        @test result ≈ expected atol=1e-7
        @test attention(q,k,100 .* v;mask) ≈ result atol=1e-7
        grad = Flux.gradient(x -> sum(abs2,attention(q,k,x;mask)),v)[1]
        @test all(iszero,grad)
    end
    # A fully masked query must not alter other queries in the same batch.
    mask = falses(3,2);mask[:,1] .= true
    result = attention(q,k,v;mask)
    @test result[:,2,:] ≈ attention(q,k,v)[:,2,:]
    @test result[:,1,1] ≈ attention.output_projection.bias atol=1e-7
    Random.seed!(42)
end

include("test_decode_cache.jl")
include("test_batch_decode.jl")
include("test_beam_batch.jl")
include("test_sequence_loss.jl")
include("test_sequence_batch.jl")
include("test_rotary.jl")
include("test_relative.jl")
include("test_additive.jl")
include("test_sampling.jl")
