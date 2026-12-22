# julia --startup-file=no --project=rl examples/gridworld_replay.jl [--smoke] [--out results.csv]
module GridWorldReplay
include("gridworld_dqn.jl")
using .GridWorldStudy
using .GridWorldStudy.JuliaFunRL
using Random, Flux, LinearAlgebra, Statistics, SHA
const G = GridWorldStudy

# Finalize a copy so observing a checkpoint cannot alter the next prefix.
function checkpoint_digest(trace, model)
    snapshot = deepcopy(trace)
    for parameter in Flux.trainables(model)
        SHA.update!(snapshot,reinterpret(UInt8,vec(parameter)))
    end
    return bytes2hex(SHA.digest!(snapshot))
end

function experiment(seed, alpha, updates, dist, reference;
                    rate_change=nothing, on_update=nothing, layout=G.DEFAULT, refresh=nothing)
    Random.seed!(seed)
    model = DuelingNetwork(prod(layout.size),4;hidden_dim=32)
    duplicate = deepcopy(model)
    target, other_target = deepcopy(model), deepcopy(model)
    state = Flux.setup(Flux.Adam(0.005f0),model)
    other_state = Flux.setup(Flux.Adam(0.005f0),duplicate)
    data = G.dataset(layout)
    buffer = IndexedReplayBuffer{eltype(data)}(length(data);alpha,rng=MersenneTwister(seed+100))
    prefill!(buffer,data)
    other_buffer = deepcopy(buffer)
    samples = Vector{eltype(data)}(undef,16)
    slots, weights = zeros(Int,16), zeros(Float32,16)
    config = DQNConfig(discount=G.GAMMA,double_q=true,huber_delta=10)
    trace = SHA.SHA2_256_CTX()
    for parameter in Flux.trainables(model)
        SHA.update!(trace,reinterpret(UInt8,vec(parameter)))
    end
    final_loss = 0.
    for k in 1:updates
        if rate_change !== nothing && k == rate_change.update
            Flux.adjust!(state, rate_change.eta)
            Flux.adjust!(other_state, rate_change.eta)
        end
        sample_batch!(samples,slots,weights,buffer;beta=.4)
        other_samples,other_slots,other_weights = sample_batch(other_buffer,16;beta=.4)
        # Check slot identities and transition contents against the immutable dataset.
        @assert slots == other_slots && weights == other_weights
        # Consume the usual replay draws on every update in both replicas.
        # A coverage batch replaces the whole proposed batch, not the loss
        # weights alone. Its TD errors update the slots actually trained on.
        replacement = isnothing(refresh) ? nothing : refresh(k)
        if !isnothing(replacement)
            @assert length(replacement) == length(slots)
            for (j,slot) in enumerate(replacement)
                slots[j] = other_slots[j] = slot
                samples[j] = data[slot]
                other_samples[j] = other_buffer.storage[slot]
            end
            fill!(weights,1f0)
            fill!(other_weights,1f0)
        end
        for j in eachindex(slots)
            expected = data[slots[j]]
            for actual in (samples[j],other_samples[j])
                @assert all(getfield(actual,f)==getfield(expected,f) for f in fieldnames(typeof(expected)))
            end
        end
        loss,errors = dqn_update!(model,target,state,samples;config,weights)
        other_loss,other_errors = dqn_update!(duplicate,other_target,other_state,other_samples;
                                               config,weights=other_weights)
        @assert isfinite(loss) && all(isfinite,errors)
        @assert loss == other_loss && errors == other_errors
        # Include the sampled slots, importance weights and post-update TD
        # errors, not just the six final scores, in cross-host comparisons.
        for v in (slots,weights,errors)
            SHA.update!(trace,reinterpret(UInt8,vec(v)))
        end
        final_loss = loss
        update_priorities!(buffer,slots,errors)
        update_priorities!(other_buffer,other_slots,other_errors)
        if k%20==0
            hard_update!(target,model)
            hard_update!(other_target,duplicate)
        end
        on_update === nothing || on_update(k,model,slots,trace)
    end
    @assert all(a==b for (a,b) in zip(Flux.trainables(model),Flux.trainables(duplicate)))
    @assert rand(buffer.rng)==rand(other_buffer.rng)
    # Evaluate one state at a time as in the greedy rollouts. A batched
    # matrix product can round differently from separate matrix-vector calls.
    values(m) = hcat([m(G.feature(s,layout)) for s in layout.cells]...)
    q = values(model)
    @assert q == values(duplicate)
    result = G.assess("replay alpha=$alpha seed=$seed",s->vec(model(G.feature(s,layout))),dist,reference,layout)
    other_result = G.assess("allocating alpha=$alpha seed=$seed",s->vec(duplicate(G.feature(s,layout))),dist,reference,layout)
    @assert result == other_result
    return (;seed,alpha,updates,batch=16,beta=.4,target_interval=20,
            q_mae=mean(abs.(q.-reference)),q_max_error=result.max_error,
            successes=result.reached,shortest=result.shortest,traps=result.traps,
            cutoff=length(layout.cells)-result.reached-result.traps,final_loss,
            equivalent_updates=updates,trace_sha256=checkpoint_digest(trace,model))
end

function run(args=ARGS)
    smoke = false
    out = nothing
    i=1
    while i<=length(args)
        if args[i]=="--smoke"
            smoke = true
        elseif args[i]=="--out" && i<length(args)
            i+=1
            out=args[i]
        else
            error("usage: gridworld_replay.jl [--smoke] [--out results.csv]")
        end
        i+=1
    end
    out !== nothing && ispath(out) && error("choose a new output file")
    BLAS.set_num_threads(1)
    dist,reference = G.oracle()
    table = G.assess("tabular oracle",G.train_table(),dist,reference)
    @assert table.shortest==14 && table.max_error<1e-5
    updates = smoke ? 40 : 1200
    seeds = smoke ? (9601,) : (9601,9602,9603)
    println("Julia=",VERSION," Flux=",pkgversion(Flux)," transitions=56 batch=16 updates=",updates,
            " seeds=",seeds," Adam=0.005 beta=0.4 target_interval=20")
    rows = [experiment(seed,alpha,updates,dist,reference) for seed in seeds for alpha in (0.,.6)]
    io = IOBuffer()
    println(io,join(keys(first(rows)),","))
    for row in rows
        println(io,join(values(row),","))
    end
    csv=String(take!(io))
    print(csv)
    if out !== nothing
        mkpath(dirname(abspath(out)))
        mktemp(dirname(abspath(out))) do tmp, file
            write(file,csv)
            close(file)
            mv(tmp,out)
        end
    end
    return rows
end
end
abspath(PROGRAM_FILE)==(@__FILE__) && GridWorldReplay.run()
