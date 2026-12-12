# Paired sequence experiments. See ROTARY_COPY_STUDY.md for the fixed protocol.
# julia --startup-file=no --project=dl examples/rotary_copy.jl
module RotaryCopyStudy

using Flux, Random, LinearAlgebra, Printf, Statistics
include(joinpath(@__DIR__,"..","dl","transformer_final.jl"))
using .JuliaFunTransformers

const SEEDS = (20261226,20261227,20261228)
const METHODS = (:sinusoidal,:rotary,:both)
const WIDTH = 9
const UPDATES = 640
const BATCH_SIZE = 48

function splits()
    rng = MersenneTwister(20261223)
    groups = [Vector{Int}[] for _ in 1:5]
    for (n, sizes) in ((2,(35,7,7,0,0)), (3,(210,60,60,0,0)), (4,(630,128,128,0,0)),
                       (5,(1092,240,240,0,0)), (6,(1344,240,240,0,0)),
                       (7,(0,0,0,768,0)), (8,(0,0,0,0,768)))
        seen = Set{Int}()
        for (group,count) in zip(groups,sizes)
            for _ in 1:count
                x = rand(rng,0:7^n-1)
                while x in seen
                    x = rand(rng,0:7^n-1)
                end
                push!(seen,x)
                push!(group,4 .+ digits(x;base=7,pad=n))
            end
        end
    end
    @assert length.(groups)==[3311,675,675,768,768]
    @assert length(Set(Tuple(x) for group in groups for x in group))==sum(length,groups)
    return groups
end

function schedule(n)
    rng = MersenneTwister(20261224)
    batches = Vector{Int}[]
    while length(batches) < UPDATES
        permutation = randperm(rng,n)
        for i in 1:BATCH_SIZE:n
            push!(batches,permutation[i:min(i+BATCH_SIZE-1,n)])
            length(batches)==UPDATES && break
        end
    end
    return batches
end

function make_model(seed,method)
    @assert method in METHODS
    Random.seed!(seed)
    config = TransformerConfig(d_model=48,n_heads=4,n_layers=1,d_ff=96,max_len=WIDTH,
                               dropout=0.,rotary=(method!=:sinusoidal),
                               position_gain=(method==:rotary ? 0 : 2))
    return Seq2SeqTransformer(src_vocab_size=10,tgt_vocab_size=10,config=config)
end

batch(model,words) = seq2seq_batch(model,words,words;source_eos_id=3,pad_to=(WIDTH,WIDTH))

function evaluate(model,words; compare=false)
    data = batch(model,words)
    Flux.testmode!(model)
    exact = contents = stops = different = 0
    for first in 1:64:length(words)
        cols = first:min(first+63,length(words))
        source = data.source[:,cols]
        cached = greedy_decode_batch(model,source;max_new_tokens=WIDTH)
        if compare
            full = greedy_decode_batch(model,source;max_new_tokens=WIDTH,use_cache=false)
            different += count(i -> cached[i]!=full[i], eachindex(cached))
        end
        for (i,tokens) in zip(cols,cached)
            @assert tokens[1]==model.bos_id
            n = length(words[i])
            copied = length(tokens)>=n+1 && tokens[2:n+1]==words[i]
            stopped = length(tokens)==n+2 && last(tokens)==model.eos_id
            exact += copied && stopped
            contents += copied
            stops += stopped
        end
    end
    return (;n=length(words),exact,contents,stops,different)
end

function log_result(split,seed,method,result)
    @printf("split=%s seed=%d method=%s n=%d exact=%d content=%d eos=%d cache_mismatches=%d\n",
        split,seed,method,result.n,result.exact,result.contents,result.stops,result.different)
    flush(stdout)
end

function run()
    isempty(ARGS) || error("the fixed study takes no arguments")
    BLAS.set_num_threads(1)
    training,validation,matched,len7,len8 = splits()
    batches = schedule(length(training))
    train = batch(make_model(first(SEEDS),first(METHODS)),training)
    println("Julia=",VERSION," Flux=",pkgversion(Flux)," threads=",Threads.nthreads(),
            " BLAS=",BLAS.get_num_threads()," updates=",length(batches),
            " examples per arm=",sum(length,batches))
    frozen = NamedTuple[]
    for seed in SEEDS
        reference = copy.(Flux.trainables(make_model(seed,first(METHODS))))
        for method in METHODS
            model = make_model(seed,method)
            @assert Flux.trainables(model)==reference
            optimizer = Flux.setup(Flux.Adam(0.005f0),model)
            println("training seed=",seed," method=",method," parameters=",parameter_count(model))
            flush(stdout)
            for ids in batches
                train_step!(model,optimizer,train.source[:,ids],train.targets[:,ids])
            end
            log_result("validation",seed,method,evaluate(model,validation))
            push!(frozen,(;seed,method,model))
        end
    end
    @assert length(frozen)==length(SEEDS)*length(METHODS)
    println("All nine models frozen. Starting test generation.")
    for (split,words) in (("matched",matched),("length7",len7),("length8",len8)), method in METHODS
        results = NamedTuple[]
        for record in frozen
            record.method==method || continue
            result = evaluate(record.model,words;compare=true)
            log_result(split,record.seed,method,result)
            push!(results,result)
        end
        @printf("mean split=%s method=%s exact=%.6f content=%.6f eos=%.6f mismatches=%d\n",
            split,method,mean(x.exact/x.n for x in results),mean(x.contents/x.n for x in results),
            mean(x.stops/x.n for x in results),sum(x.different for x in results))
    end
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && RotaryCopyStudy.run()
