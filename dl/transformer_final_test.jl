using Test
using Random
using Flux

include("transformer_final.jl")
using .JuliaFunTransformers

Random.seed!(42)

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
    @test_throws ArgumentError greedy_decode(model, src[:, 1]; temperature = -1)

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
