# Run from the repository root after instantiating the dl environment.
# julia --startup-file=no --project=dl examples/transformer_copy.jl
# CPU-only, synthetic data, no downloads, checkpoints, or external datasets.
using Flux
using Random
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "dl", "transformer_final.jl"))
using .JuliaFunTransformers

function copy_data()
    # Exhaustively enumerate 64 strings, then split by complete input sequence.
    # Every example has three content tokens followed by EOS in its target.
    sequences = [[a, b, c] for a in 4:7 for b in 4:7 for c in 4:7]
    rng = MersenneTwister(20261212)
    shuffle!(rng, sequences)
    training, heldout = sequences[1:48], sequences[49:end]
    @assert isdisjoint(Set(Tuple.(training)), Set(Tuple.(heldout)))
    batch(examples) = (hcat(examples...), hcat([vcat(s, 3) for s in examples]...))
    return batch(training), batch(heldout), rng
end

function evaluate_copy(model, source, targets)
    Flux.testmode!(model)
    loss = supervised_loss(model, source, targets)
    logits = model(source, teacher_forcing_inputs(targets, model.bos_id))
    return (; loss, token=token_accuracy(logits, targets; pad_id=model.tgt_pad_id),
             exact=sequence_exact_match(logits, targets; pad_id=model.tgt_pad_id))
end

function generated_copy(model, source, targets)
    matched_tokens = matched_sequences = same_cache = 0
    outputs = Vector{Vector{Int}}()
    batched = greedy_decode_batch(model, source; max_new_tokens=size(targets, 1))
    for column in axes(source, 2)
        input = source[:, column]
        cached = greedy_decode(model, input; max_new_tokens=size(targets, 1), use_cache=true)
        full = greedy_decode(model, input; max_new_tokens=size(targets, 1), use_cache=false)
        same_cache += batched[column] == cached == full
        prediction = cached[2:end] # BOS is not a target token. Keep EOS in metrics.
        expected = targets[:, column]
        matched_tokens += count(i -> i <= length(prediction) && prediction[i] == expected[i],
                                eachindex(expected))
        matched_sequences += prediction == expected
        push!(outputs, prediction)
    end
    @assert same_cache == size(source, 2) "batch, cached and full-prefix decoding differ"
    return (; token=matched_tokens/length(targets), exact=matched_sequences/size(source, 2),
             same_cache, outputs)
end

function main()
    isempty(ARGS) || error("this example takes no arguments")
    BLAS.set_num_threads(1)
    Random.seed!(20261212)
    (train_src, train_tgt), (test_src, test_tgt), rng = copy_data()
    config = TransformerConfig(d_model=32, n_heads=4, n_layers=1, d_ff=64,
                               max_len=4, dropout=0.0, attention_dropout=0.0)
    model = Seq2SeqTransformer(src_vocab_size=7, tgt_vocab_size=7, config=config)
    before_train = evaluate_copy(model, train_src, train_tgt)
    before_test = evaluate_copy(model, test_src, test_tgt)
    before_decode = generated_copy(model, test_src, test_tgt)
    println("CPU copy task, seed=20261212, train=48, heldout=16, content length=3, vocab=A-D")
    println("Heldout inputs are disjoint from training. EOS counts as a target token.")
    @printf("before  train_loss=%.4f heldout_loss=%.4f heldout_generated_token=%.1f%% exact=%.1f%%\n",
            before_train.loss, before_test.loss, 100before_decode.token, 100before_decode.exact)
    optimizer = Flux.setup(Flux.Adam(0.005f0), model)
    started = time()
    epochs, batch_size = 100, 16
    for _ in 1:epochs
        order = randperm(rng, size(train_src, 2))
        for first in 1:batch_size:length(order)
            columns = order[first:min(first+batch_size-1, end)]
            train_step!(model, optimizer, train_src[:, columns], train_tgt[:, columns])
        end
    end
    after_train = evaluate_copy(model, train_src, train_tgt)
    after_test = evaluate_copy(model, test_src, test_tgt)
    after_decode = generated_copy(model, test_src, test_tgt)
    @assert isfinite(after_train.loss) && after_train.loss < before_train.loss
    @printf("after   train_loss=%.4f heldout_loss=%.4f heldout_generated_token=%.1f%% exact=%.1f%%\n",
            after_train.loss, after_test.loss, 100after_decode.token, 100after_decode.exact)
    @printf("heldout teacher_forced_token=%.1f%% exact=%.1f%%\n", 100after_test.token, 100after_test.exact)
    @printf("updates=%d batch/cached/full_prefix_equal=%d/%d training_seconds=%.2f\n",
            epochs*cld(size(train_src, 2), batch_size), after_decode.same_cache,
            size(test_src, 2), time()-started)
    labels = Dict(1=>"PAD", 2=>"BOS", 3=>"EOS", 4=>"A", 5=>"B", 6=>"C", 7=>"D")
    text(tokens) = join((labels[token] for token in tokens), " ")
    for i in 1:4
        println("heldout input=[", text(test_src[:,i]), "] expected=[", text(test_tgt[:,i]),
                "] generated=[", text(after_decode.outputs[i]), "]")
    end
    println("This checks heldout combinations at one fixed length and vocabulary, not length or vocabulary transfer.")
end

main()
