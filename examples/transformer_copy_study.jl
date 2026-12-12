# CPU study, no downloads or checkpoints.
# julia --startup-file=no --project=dl examples/transformer_copy_study.jl
# Protocol fixed before the first run. Final-test results do not select settings.
using Flux
using Random
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "dl", "transformer_final.jl"))
using .JuliaFunTransformers

const STUDY_GAINS = (1.0f0, 2.0f0)
const STUDY_SEEDS = (20261214, 20261216)
const STUDY_UPDATES = 320
const STUDY_BATCH = 32

function study_data()
    sequences = [[a,b,c,d] for a in 4:8 for b in 4:8 for c in 4:8 for d in 4:8]
    shuffle!(MersenneTwister(20261213), sequences)
    train, validation, final_test = sequences[1:400], sequences[401:500], sequences[501:625]
    sets = map(part -> Set(Tuple.(part)), (train, validation, final_test))
    @assert length.(sets) == (400,100,125)
    @assert isdisjoint(sets[1],sets[2]) && isdisjoint(sets[1],sets[3]) && isdisjoint(sets[2],sets[3])
    return train, validation, final_test
end

study_batch(sequences) = (hcat(sequences...), hcat([vcat(s,3) for s in sequences]...))

function study_batches()
    rng = MersenneTwister(20261215)
    batches = Vector{Int}[]
    while length(batches) < STUDY_UPDATES
        order = randperm(rng,400)
        for first in 1:STUDY_BATCH:400
            length(batches) == STUDY_UPDATES && break
            push!(batches,order[first:min(first+STUDY_BATCH-1,end)])
        end
    end
    return batches
end

function study_model(seed,gain)
    Random.seed!(seed)
    config = TransformerConfig(d_model=32,n_heads=4,n_layers=1,d_ff=64,
                               max_len=5,dropout=0.0,attention_dropout=0.0,position_gain=gain)
    model = Seq2SeqTransformer(src_vocab_size=8,tgt_vocab_size=8,config=config)
    return model
end

function study_teacher(model,source,targets)
    Flux.testmode!(model)
    logits = model(source,teacher_forcing_inputs(targets,model.bos_id))
    return (; loss=Float64(sequence_crossentropy(logits,targets;pad_id=model.tgt_pad_id)),
             token=token_accuracy(logits,targets;pad_id=model.tgt_pad_id),
             exact=sequence_exact_match(logits,targets;pad_id=model.tgt_pad_id))
end

function study_generate(model,source,targets;check_full=false)
    token_hits = exact_hits = cache_matches = 0
    outputs = Vector{Int}[]
    # Batch equality is an implementation check only. Selection and metrics
    # still use the original per-column predictions.
    batched = check_full ? greedy_decode_batch(model, source; max_new_tokens=5) : nothing
    for column in axes(source,2)
        cached = greedy_decode(model,source[:,column];max_new_tokens=5,use_cache=true)
        if check_full
            full = greedy_decode(model,source[:,column];max_new_tokens=5,use_cache=false)
            @assert cached == full == batched[column] "incremental, full-prefix and batch results differ"
            cache_matches += 1
        end
        prediction = cached[2:end]
        expected = targets[:,column]
        token_hits += count(i -> i <= length(prediction) && prediction[i] == expected[i],eachindex(expected))
        exact_hits += prediction == expected
        push!(outputs,prediction)
    end
    return (; token=token_hits/length(targets),exact=exact_hits/size(source,2),cache_matches,outputs)
end

function study_print(split,seed,gain,teacher,generated)
    @printf("split=%s seed=%d gain=%.0f tf_loss=%.6f tf_token=%.4f tf_exact=%.4f ar_token=%.4f ar_exact=%.4f\n",
            split,seed,gain,teacher.loss,teacher.token,teacher.exact,generated.token,generated.exact)
    flush(stdout)
end

function main()
    isempty(ARGS) || error("this frozen study takes no arguments")
    BLAS.set_num_threads(1)
    train_sequences,validation_sequences,sealed_test = study_data()
    train_source,train_targets = study_batch(train_sequences)
    validation_source,validation_targets = study_batch(validation_sequences)
    batches = study_batches()
    println("protocol data_seed=20261213 batch_seed=20261215 model_seeds=20261214,20261216")
    println("protocol alphabet=A-E content_length=4 train=400 validation=100 final_test=125")
    println("protocol gains=1,2 d_model=32 heads=4 layers=1 d_ff=64 max_len=5 dropout=0 adam_lr=0.005")
    println("protocol updates_per_arm=320 batch_max=32 examples_per_arm=",sum(length,batches),
            " final_short_batch=16 blas_threads=1 julia_threads=",Threads.nthreads())
    println("selection mean_validation_ar_exact descending, mean_validation_tf_loss ascending, gain ascending")
    println("All token metrics include EOS. Missing generated positions count as errors.")
    flush(stdout)
    records = NamedTuple[]
    for seed in STUDY_SEEDS
        initial_parameters = nothing
        for gain in STUDY_GAINS
            model = study_model(seed,gain)
            if initial_parameters === nothing
                initial_parameters = copy.(Flux.trainables(model))
            else
                @assert all(a == b for (a,b) in zip(initial_parameters,Flux.trainables(model)))
            end
            initial = study_teacher(model,train_source,train_targets)
            @printf("initial seed=%d gain=%.0f train_tf_loss=%.6f parameters=%d\n",
                    seed,gain,initial.loss,parameter_count(model))
            flush(stdout)
            optimizer = Flux.setup(Flux.Adam(0.005f0),model)
            started = time()
            for columns in batches
                train_step!(model,optimizer,train_source[:,columns],train_targets[:,columns])
            end
            elapsed = time()-started
            train_teacher = study_teacher(model,train_source,train_targets)
            train_generated = study_generate(model,train_source,train_targets)
            validation_teacher = study_teacher(model,validation_source,validation_targets)
            validation_generated = study_generate(model,validation_source,validation_targets)
            study_print("train",seed,gain,train_teacher,train_generated)
            study_print("validation",seed,gain,validation_teacher,validation_generated)
            @printf("budget seed=%d gain=%.0f updates=%d examples=%d train_and_compile_seconds=%.3f\n",
                    seed,gain,length(batches),sum(length,batches),elapsed)
            flush(stdout)
            push!(records,(;seed,gain,model,validation_teacher,validation_generated))
        end
    end
    # Freeze the selected gain using validation only. The final-test tensors
    # and their metrics are first constructed below this completed selection.
    mean_value(gain,metric) = sum(metric(r) for r in records if r.gain == gain)/length(STUDY_SEEDS)
    ranking = sort(collect(STUDY_GAINS);by=gain ->
                   (-mean_value(gain,r -> r.validation_generated.exact),
                     mean_value(gain,r -> r.validation_teacher.loss),gain))
    selected_gain = first(ranking)
    for gain in ranking
        @printf("selection gain=%.0f mean_validation_ar_exact=%.4f mean_validation_tf_loss=%.6f\n",
                gain,mean_value(gain,r -> r.validation_generated.exact),
                mean_value(gain,r -> r.validation_teacher.loss))
    end
    println("SELECTION_FROZEN selected_gain=",selected_gain,"; opening final test once for all arms")
    flush(stdout)
    test_source,test_targets = study_batch(sealed_test)
    labels = Dict(1=>"PAD",2=>"BOS",3=>"EOS",4=>"A",5=>"B",6=>"C",7=>"D",8=>"E")
    text(tokens) = join((labels[t] for t in tokens)," ")
    for record in records
        teacher = study_teacher(record.model,test_source,test_targets)
        generated = study_generate(record.model,test_source,test_targets;check_full=true)
        study_print("final_test",record.seed,record.gain,teacher,generated)
        @printf("integrity seed=%d gain=%.0f cached_full_batch_equal=%d/%d selected=%s\n",
                record.seed,record.gain,generated.cache_matches,size(test_source,2),
                string(record.gain == selected_gain))
        for i in 1:3
            println("sample seed=",record.seed," gain=",record.gain," source=[",text(test_source[:,i]),
                    "] target=[",text(test_targets[:,i]),"] generated=[",text(generated.outputs[i]),"]")
        end
        flush(stdout)
    end
    println("Scope is one fixed data split and two paired initialization seeds, at one length and vocabulary.")
    println("The final test is evaluated after selection. These runs do not assess longer inputs or new characters.")
end

println("Starting frozen CPU copy study. The first arm includes Julia and gradient compilation.")
flush(stdout)
main()
