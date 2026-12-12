# See RELATIVE_SHIFT_STUDY.md for the protocol and reported limits.
module RelativeShiftStudy
using Flux, Random, LinearAlgebra, Statistics, Printf
include(joinpath(@__DIR__,"..","dl","transformer_final.jl"))
using .JuliaFunTransformers

const SEEDS = (120303,120304,120305)
const METHODS = (:none,:sinusoidal,:rotary,:relative,:combined)
const WIDTH = 14
const UPDATES = 768
const TABLE = (9,4,10,7,5,11,6,8)

function data()
    rng = MersenneTwister(120301)
    seen_lengths = (3,4,5,6,7,8)
    training = (320,640,1024,1024,1280,1280)
    groups = [Vector{Int}[] for _ in 1:6]
    for n in (seen_lengths...,9,10,12)
        if n in seen_lengths
            k = n==3 ? 96 : 128
            allocation = (training[n-2],k,k,0,0,0)
        else
            allocation = (0,0,0,n==9 ? 768 : 0,n==10 ? 768 : 0,n==12 ? 768 : 0)
        end
        seen = Set{Int}()
        for (part,count) in zip(groups,allocation), _ in 1:count
            x = rand(rng,0:8^n-1)
            while x in seen
                x = rand(rng,0:8^n-1)
            end
            push!(seen,x)
            push!(part,4 .+ digits(x;base=8,pad=n))
        end
    end
    @assert length.(groups)==[5568,736,736,768,768,768]
    @assert length(Set(Tuple(x) for g in groups for x in g))==sum(length,groups)
    return groups
end

function batches(n)
    rng = MersenneTwister(120302)
    @assert n%64==0
    order = Vector{Int}[]
    while length(order)<UPDATES
        for batch in eachcol(reshape(randperm(rng,n),64,:))
            push!(order,copy(batch))
            length(order)==UPDATES && break
        end
    end
    return order
end

function make_model(method,seed)
    @assert method in METHODS
    Random.seed!(seed)
    config = TransformerConfig(d_model=48,n_heads=4,n_layers=1,d_ff=96,max_len=WIDTH,
        dropout=0.,position_gain=method==:sinusoidal ? 2 : 0,
        rotary=method in (:rotary,:combined),
        relative_bias_radius=method in (:relative,:combined) ? 4 : 0)
    Seq2SeqTransformer(src_vocab_size=11,tgt_vocab_size=12,config=config)
end

function biases(model)
    return (model.encoder.layers[1].self_attention.relative_bias,
            model.decoder.layers[1].self_attention.relative_bias,
            model.decoder.layers[1].cross_attention.relative_bias)
end

function verify_initial(model,reference,method)
    tables = biases(model)
    if method in (:relative,:combined)
        @assert all(x->size(x)==(9,4) && all(iszero,x),tables)
        @assert all(tables[i]!==tables[j] for i in 1:3 for j in i+1:3)
    else
        @assert all(isnothing,tables)
    end
    shared = filter(p->all(b->b!==p,tables),Flux.trainables(model))
    @assert shared==Flux.trainables(reference)
end

function pack(model,words)
    outputs = [vcat(12,[TABLE[id-3] for id in w]) for w in words]
    return seq2seq_batch(model,words,outputs;source_eos_id=3,pad_to=(WIDTH,WIDTH))
end

function evaluate(model,words;verify=true)
    d = pack(model,words)
    Flux.testmode!(model)
    exact = stopped = content = mismatches = 0
    for start in 1:64:length(words)
        columns = start:min(start+63,length(words))
        src = d.source[:,columns]
        generated = greedy_decode_batch(model,src;max_new_tokens=WIDTH)
        if verify
            full = greedy_decode_batch(model,src;max_new_tokens=WIDTH,use_cache=false)
            mismatches += count(i -> generated[i]!=full[i],eachindex(full))
        end
        for (i,sequence) in zip(columns,generated)
            @assert first(sequence)==model.bos_id
            output = sequence[2:end]
            n = d.target_lengths[i]
            exact += output==d.targets[1:n,i]
            stopped += length(output)==n && last(output)==model.eos_id
            content += count(j -> j<=length(output) && output[j]==d.targets[j,i],2:n-1)
        end
    end
    return (;n=length(words),tokens=sum(length,words),exact,content,stopped,mismatches)
end

function report(split,method,seed,result)
    @printf("split=%s method=%s seed=%d n=%d exact=%d tokens=%d correct=%d eos=%d mismatches=%d\n",
            split,method,seed,result.n,result.exact,result.tokens,result.content,result.stopped,result.mismatches)
    flush(stdout)
end

function run()
    isempty(ARGS) || error("the frozen study takes no arguments")
    BLAS.set_num_threads(1)
    train,val,matched,nine,ten,twelve = data()
    order = batches(length(train))
    batch = pack(make_model(:none,first(SEEDS)),train)
    println("Julia=",VERSION," Flux=",pkgversion(Flux)," threads=",Threads.nthreads(),
            " BLAS=",BLAS.get_num_threads()," updates=",length(order)," exposures=",sum(length,order))
    models = NamedTuple[]
    for seed in SEEDS
        baseline = make_model(:none,seed)
        for method in METHODS
            model = make_model(method,seed)
            verify_initial(model,baseline,method)
            println("training method=",method," seed=",seed," parameters=",parameter_count(model))
            flush(stdout)
            optimizer = Flux.setup(Flux.Adam(0.005f0),model)
            for ids in order
                train_step!(model,optimizer,batch.source[:,ids],batch.targets[:,ids])
            end
            report("validation",method,seed,evaluate(model,val;verify=false))
            if method in (:relative,:combined)
                cross = last(biases(model))
                println("cross_attention_bias method=",method," seed=",seed,
                        " maximizing_offsets=",vec(getindex.(argmax(cross;dims=1),1)).-5)
            end
            push!(models,(;model,method,seed))
        end
    end
    @assert length(models)==15
    println("All training complete. Starting final evaluation.")
    for (split,words) in (("matched",matched),("length9",nine),("length10",ten),("length12",twelve))
        for record in models
            report(split,record.method,record.seed,evaluate(record.model,words))
        end
    end
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && RelativeShiftStudy.run()
