# julia --startup-file=no --project=rl examples/gridworld_refresh.jl --out DIR [--seeds A:B]
module GridWorldRefresh
include("gridworld_scale.jl")
using Random, Statistics
using LinearAlgebra: BLAS
const R = GridWorldScale.S.GridWorldReplay
const G = R.GridWorldStudy
const LAYOUT = Dict(GridWorldScale.LAYOUTS)["8x9-gate"]
const EXIT_CELL = findfirst(==((8,8)), LAYOUT.cells)
const EXIT_SLOT = 4*EXIT_CELL  # fourth action moves right into the goal
const N = 4*length(LAYOUT.cells)
const BATCH = 16
const FORK = 5220
const ENDPOINT = 9000
const HEADER = "seed,arm,updates,shortest,successes,traps,cutoff,q_mae,exit_action,q_right,q_other_max,exit_draws,exit_age,max_age,forced_batches,forced_exit,trace_sha256,actions"

# A single permutation is reused, including batches crossing its boundary.
# The diagnostic "omit" arm removes the exit only from these extra draws.
function refresh_plan(seed,arm)
    rng = MersenneTwister(seed+200)
    order = randperm(rng,N)
    batch = Vector{Int}(undef,BATCH)
    batches = Ref(0)
    exits = Ref(0)
    function refresh(k)
        if arm == "per" || k <= FORK || (k-FORK-1)%10 != 0
            return nothing
        end
        if arm == "random"
            rand!(rng,batch,1:N)
        else
            for j in eachindex(batch)
                slot = order[mod1(BATCH*batches[]+j,N)]
                batch[j] = (arm == "omit" && slot == EXIT_SLOT) ? EXIT_SLOT-1 : slot
            end
        end
        batches[] += 1
        exits[] += count(==(EXIT_SLOT),batch)
        return batch
    end
    return (;refresh, batches, exits)
end

function trial!(csv, draws, qs, seed, arm, dist, reference)
    plan = refresh_plan(seed,arm)
    times = zeros(Int,N)
    seen = zeros(Int,N)
    indices = Dict(s=>i for (i,s) in enumerate(LAYOUT.cells))
    batches = Matrix{UInt16}(undef,BATCH,ENDPOINT)
    function record(k,model,slots,trace)
        for (i,slot) in enumerate(slots)
            batches[i,k] = slot
            times[slot] = k
            seen[slot] += 1
        end
        k >= 4500 && k%20 == 0 || return
        # Preserve the single-state inference used in the historical run.
        q = hcat([model(G.feature(s,LAYOUT)) for s in LAYOUT.cells]...)
        @assert eltype(q) == Float32 && all(isfinite,q) && sum(seen)==BATCH*k
        write(qs,q)
        result = G.assess("seed=$seed arm=$arm update=$k", s->view(q,:,indices[s]), dist, reference, LAYOUT)
        actions = argmax.(eachcol(q))
        cutoff = length(LAYOUT.cells)-result.reached-result.traps
        max_age = k-minimum(times)
        if arm=="cycle" && k>=FORK+180
            @assert max_age < 180
        end
        @assert (actions[EXIT_CELL]==4) == (result.reached>0)
        row = (seed,arm,k,result.shortest,result.reached,result.traps,cutoff,
               mean(abs,q.-reference),actions[EXIT_CELL],Float64(q[4,EXIT_CELL]),
               Float64(maximum(view(q,1:3,EXIT_CELL))),seen[EXIT_SLOT],k-times[EXIT_SLOT],
               max_age,plan.batches[],plan.exits[],R.checkpoint_digest(trace,model),join(actions))
        println(csv,join(row,','))
    end
    R.experiment(seed,.6,ENDPOINT,dist,reference; layout=LAYOUT, rate_change=(update=601,eta=.0005f0),
                 on_update=record, refresh=plan.refresh)
    write(draws,batches)
    foreach(flush,(csv,draws,qs))
end

function run(args=ARGS)
    usage = "usage: gridworld_refresh.jl --out DIR [--seeds FIRST:LAST | --diagnostic | --selection FIRST:LAST | --guard FIRST:LAST]"
    length(args) in (2,3,4) && args[1]=="--out" || error(usage)
    if length(args)==2
        seeds = [9622; collect(9628:9651)]
    elseif length(args)==3 && args[3]=="--diagnostic"
        seeds = [9622]
    elseif length(args)==4 && args[3] in ("--seeds","--selection","--guard")
        b = parse.(Int,split(args[4],':'))
        legal = args[3]=="--seeds" ? (9628:9651) : args[3]=="--selection" ? (9652:9675) : (9676:9699)
        length(b)==2 && first(legal)<=b[1]<=b[2]<=last(legal) || error(usage)
        seeds = collect(b[1]:b[2])
    else
        error(usage)
    end
    out = abspath(args[2])
    ispath(out) && error("choose a new output directory")
    ENDIAN_BOM == 0x04030201 || error("binary exports require a little-endian host")
    BLAS.set_num_threads(1)
    dist,reference = G.oracle(LAYOUT)
    println("Julia=",VERSION," Flux=",pkgversion(R.Flux)," seeds=",seeds," fork=",FORK)
    mkpath(dirname(out))
    mktempdir(dirname(out)) do tmp
        open(joinpath(tmp,"results.csv"),"w") do csv
            println(csv, HEADER)
            open(joinpath(tmp,"draws.u16"),"w") do draws
                open(joinpath(tmp,"q.f32"),"w") do qs
                    for seed in seeds
                        arms = seed==9622 ? ("per","random","cycle","omit") :
                               seed>=9652 ? ("per",) : ("per","random","cycle")
                        for arm in arms
                            trial!(csv,draws,qs,seed,arm,dist,reference)
                        end
                    end
                end
            end
        end
        mv(tmp,out)
    end
end
end
abspath(PROGRAM_FILE)==(@__FILE__) && GridWorldRefresh.run()
