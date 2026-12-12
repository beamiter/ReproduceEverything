# julia --startup-file=no --project=dl benchmarks/sequence_loss.jl [--smoke]
# Measure teacher-forced forward and backward passes, excluding the optimizer.
using Random, Statistics, Flux, LinearAlgebra
using NNlib: logsoftmax
include(joinpath(@__DIR__, "..", "dl", "transformer_final.jl"))
using .JuliaFunTransformers

# Before compaction all positions entered the vocabulary projection and
# logsoftmax, with finite per-token losses masked immediately before reduction.
function full_loss(model,source,targets)
    logits = model(source,teacher_forcing_inputs(targets,model.bos_id))
    logp = logsoftmax(reshape(logits,size(logits,1),:);dims=1)
    labels = vec(targets)
    indices = CartesianIndex.(labels,Base.OneTo(length(labels)))
    valid = labels .!= model.tgt_pad_id
    uniform = vec(-sum(logp;dims=1) ./ size(logp,1))
    losses = 0.9f0 .* (.-logp[indices]) .+ 0.1f0 .* uniform
    sum(losses .* valid)/count(valid)
end

function compare(model,batch,smoke)
    src,tgt = batch.source,batch.targets
    reference() = Flux.withgradient(m -> full_loss(m,src,tgt),model)
    compact() = Flux.withgradient(m -> supervised_loss(m,src,tgt;label_smoothing=0.1),model)
    old,(g1,) = reference()
    new,(g2,) = compact()
    @assert isapprox(old,new;atol=2f-5,rtol=2f-6)
    a,b = Flux.trainables(g1),Flux.trainables(g2)
    @assert length(a)==length(b)>0
    difference = maximum(maximum(abs,x-y) for (x,y) in zip(a,b))
    @assert difference < 3e-6
    println("tokens=",sum(batch.target_lengths),"/",length(tgt),
            " loss=",new," max_gradient_difference=",difference)
    smoke && return
    for _ in 1:2
        reference()
        compact()
    end
    results = zeros(10,4)
    GC.gc()
    for i in axes(results,1)
        if isodd(i)
            before = @timed reference()
            after = @timed compact()
        else
            after = @timed compact()
            before = @timed reference()
        end
        results[i,:] .= (before.time,after.time,before.bytes,after.bytes)
    end
    t0,t1,b0,b1 = median(results; dims=1)
    println("dense_ms=",t0*1e3," compact_ms=",t1*1e3," speedup=",t0/t1,
            " dense_bytes=",Int(b0)," compact_bytes=",Int(b1))
    flush(stdout)
end

function main()
    isempty(ARGS) || ARGS==["--smoke"] || error("only --smoke is supported")
    smoke = !isempty(ARGS)
    Random.seed!(81)
    rng = MersenneTwister(82)
    BLAS.set_num_threads(1)
    vocab = smoke ? 128 : 8192
    config = TransformerConfig(d_model=48,n_heads=4,n_layers=1,d_ff=96,max_len=48,dropout=0.)
    model = Seq2SeqTransformer(src_vocab_size=128,tgt_vocab_size=vocab,config=config)
    Flux.testmode!(model)
    sources = [rand(rng,4:128,24) for _ in 1:12]
    labels = [rand(rng,4:vocab,47) for _ in 1:12]
    println("Julia=",VERSION," threads=",Threads.nthreads()," BLAS=",BLAS.get_num_threads(),
            " vocabulary=",vocab," model width=48 batch=12 source=24 target=48")
    for lengths in (fill(48,12),collect(4:4:48),vcat(fill(6,11),48))
        targets = [x[1:n-1] for (x,n) in zip(labels,lengths)]
        batch = seq2seq_batch(model,sources,targets)
        @assert batch.target_lengths==lengths
        compare(model,batch,smoke)
    end
end
main()
