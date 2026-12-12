# Fixed protocol and interpretation in VARIABLE_COPY_STUDY.md.
# julia --startup-file=no --project=dl examples/variable_copy.jl
using Random, LinearAlgebra, Printf, Statistics, Flux
include(joinpath(@__DIR__, "..", "dl", "transformer_final.jl"))
using .JuliaFunTransformers

const INITIALIZATIONS = (20261220,20261221,20261222)
const UPDATES = 600
const ROWS = 7
const BATCH = 32

function study_splits()
    rng = MersenneTwister(20261218)
    groups = [Vector{Int}[] for _ in 1:4]
    counts = ((24,6,6,0),(144,36,36,0),(600,128,128,0),(1200,200,200,0),(0,0,0,512))
    for (i, sizes) in enumerate(counts)
        words = Vector{Int}[]
        for tokens in Iterators.product(ntuple(_ -> 4:9, i+1)...)
            push!(words, collect(tokens))
        end
        shuffle!(rng,words)
        offset = 0
        for (group,n) in zip(groups,sizes)
            append!(group, @view words[offset+1:offset+n])
            offset += n
        end
    end
    @assert length.(groups)==[1968,370,370,512]
    @assert length(Set(Tuple(x) for group in groups for x in group)) == sum(length,groups)
    return groups
end

function training_order(n)
    rng = MersenneTwister(20261219)
    order = Vector{Int}[]
    while length(order)<UPDATES
        shuffled = randperm(rng,n)
        for first in 1:BATCH:n
            push!(order,shuffled[first:min(first+BATCH-1,n)])
            length(order)==UPDATES && break
        end
    end
    return order
end

function make_model(seed)
    Random.seed!(seed)
    config = TransformerConfig(d_model=32,n_heads=4,n_layers=1,d_ff=64,max_len=ROWS,
                               position_gain=2,dropout=0.)
    return Seq2SeqTransformer(src_vocab_size=9,tgt_vocab_size=9,config=config)
end

function paired_batch(model,words,marked)
    return seq2seq_batch(model,words,words;source_eos_id=marked ? 3 : nothing,
                         pad_to=(ROWS,ROWS))
end

function evaluate(model,words,marked; compare=false)
    batch = paired_batch(model,words,marked)
    Flux.testmode!(model)
    teacher = supervised_loss(model,batch.source,batch.targets)
    exact = content = correct_end = different = 0
    for start in 1:64:length(words)
        cols = start:min(start+63,length(words))
        source = batch.source[:,cols]
        cached = greedy_decode_batch(model,source;max_new_tokens=ROWS)
        if compare
            full = greedy_decode_batch(model,source;max_new_tokens=ROWS,use_cache=false)
            different += count(i->cached[i]!=full[i],eachindex(cached))
        end
        for (index,tokens) in zip(cols,cached)
            @assert first(tokens)==model.bos_id
            word = words[index]
            n = length(word)
            same = length(tokens)>=n+1 && tokens[2:n+1]==word
            ends = length(tokens)==n+2 && last(tokens)==model.eos_id
            content += same
            correct_end += ends
            exact += same && ends
        end
    end
    return (;n=length(words),exact,content,correct_end,different,teacher)
end

function report(split,seed,marked,r)
    @printf("split=%s seed=%d marker=%d n=%d exact=%d content=%d eos=%d tf_loss=%.7f cache_mismatches=%d\n",
            split,seed,marked,r.n,r.exact,r.content,r.correct_end,r.teacher,r.different)
    flush(stdout)
end

function main()
    isempty(ARGS) || error("this study takes no arguments")
    BLAS.set_num_threads(1)
    training,validation,matched,novel = study_splits()
    order = training_order(length(training))
    println("Julia=",VERSION," Flux=",pkgversion(Flux)," threads=",Threads.nthreads(),
            " BLAS=",BLAS.get_num_threads()," updates=",length(order),
            " training examples per arm=",sum(length,order))
    records = NamedTuple[]
    for seed in INITIALIZATIONS
        reference = make_model(seed)
        baseline = paired_batch(reference,training,false)
        for marked in (false,true)
            model = make_model(seed)
            @assert all(a==b for (a,b) in zip(Flux.trainables(model),Flux.trainables(reference)))
            batch = paired_batch(model,training,marked)
            @assert batch.targets==baseline.targets
            @assert batch.source_lengths==baseline.source_lengths .+ Int(marked)
            optimizer = Flux.setup(Flux.Adam(0.005f0),model)
            println("training seed=",seed," marker=",Int(marked)," parameters=",parameter_count(model))
            flush(stdout)
            for cols in order
                train_step!(model,optimizer,batch.source[:,cols],batch.targets[:,cols])
            end
            report("validation",seed,marked,evaluate(model,validation,marked))
            push!(records,(;seed,marked,model))
        end
    end
    @assert length(records)==2length(INITIALIZATIONS)
    println("All training complete. Evaluating frozen final weights.")
    for (split,words) in (("matched",matched),("length6",novel)), marked in (false,true)
        metrics = NamedTuple[]
        for r in records
            r.marked==marked || continue
            result = evaluate(r.model,words,marked;compare=true)
            report(split,r.seed,marked,result)
            push!(metrics,result)
        end
        @printf("mean split=%s marker=%d exact=%.6f content=%.6f eos=%.6f mismatches=%d\n",
            split,marked,mean(x.exact/x.n for x in metrics),mean(x.content/x.n for x in metrics),
            mean(x.correct_end/x.n for x in metrics),sum(x.different for x in metrics))
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
