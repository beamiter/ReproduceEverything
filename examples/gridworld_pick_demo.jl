# Train and restore three worked examples. Each payload contains only CPU model state.
module PickerDemo
include("gridworld_scale.jl")
include("gridworld_picker.jl")
using LinearAlgebra: BLAS
using Serialization: serialize, deserialize
using Flux
const R = GridWorldScale.S.R
const G = R.GridWorldStudy
const P = GridWorldPicker
const CASES = (("8x9-center",9701,7500), ("8x9-center",9708,6000), ("8x9-gate",9706,7500))

function demo!(out, csv, layout, seed, stop; budget=nothing)
    m = Dict(GridWorldScale.LAYOUTS)[layout]
    dist, reference = G.oracle(m)
    picker = isnothing(budget) ? P.Picker(m.size,m.trap,m.goal) :
        P.Picker(m.size,m.trap,m.goal; rule=:bounded, max_extra_steps=budget)
    @assert picker.cells == m.cells
    pick = Ref{Any}(nothing)
    values(model) = hcat([model(G.feature(s,m)) for s in m.cells]...)
    function observe(k, model, slots, trace)
        k >= 3000 && k%500 == 0 || return
        pick[] = P.update!(picker,k,values(model);payload=Flux.state(model))
    end
    latest = R.experiment(seed,.6,stop,dist,reference;layout=m,on_update=observe)
    decision = pick[]
    selected = decision.picked
    routes = selected.routes
    @assert latest.successes == decision.routes.reached && latest.shortest == decision.routes.shortest
    @assert decision.fallback || routes.reached == length(m.cells)
    row = (layout,seed,stop,latest.trace_sha256,latest.shortest,selected.update,
           decision.fallback,routes.shortest,routes.reached,join(selected.actions))
    filename = "seed-$seed.jls"
    if !isnothing(budget)
        # Keep the fallback in the audit, but never export it as a qualified model.
        @assert decision.fallback || routes.max_extra_steps <= budget
        row = (row...,budget,something(routes.max_extra_steps,""),routes.worst_start...,
               decision.fallback ? "" : filename)
        if decision.fallback
            println(csv, join(row,','))
            println("Rejected seed=$seed: no checkpoint qualified for budget $budget")
            return
        end
    end
    # Reconstruct a separate network. Only deserialize the file just written here.
    file = joinpath(out,filename)
    serialize(file,selected.payload)
    restored = R.JuliaFunRL.DuelingNetwork(prod(m.size),4;hidden_dim=32)
    Flux.loadmodel!(restored,deserialize(file))
    q = values(restored)
    @assert q == selected.q && argmax.(eachcol(q)) == selected.actions
    replay = G.assess("restored seed=$seed",s->vec(restored(G.feature(s,m))),dist,reference,m)
    @assert replay.reached == routes.reached && replay.shortest == routes.shortest
    if replay.reached == length(m.cells)
        # assess() records successful route lengths in m.cells order.
        extra, worst = findmax(replay.steps .- [dist[s] for s in m.cells])
        @assert extra == routes.max_extra_steps && m.cells[worst] == routes.worst_start
    end
    println(csv, join(row,','))
end

function run(args=ARGS)
    usage = "usage: gridworld_pick_demo.jl OUT [--max-extra-steps N]"
    budget = nothing
    if length(args)==3 && args[2]=="--max-extra-steps"
        budget = tryparse(Int,args[3])
        !isnothing(budget) && budget>=0 || error(usage)
    elseif length(args)!=1
        error(usage)
    end
    out = abspath(first(args))
    ispath(out) && error("choose a new output directory")
    BLAS.set_num_threads(1)
    mkpath(dirname(out))
    mktempdir(dirname(out)) do temp
        report = isnothing(budget) ? "restored.csv" : "decisions.csv"
        open(joinpath(temp,report),"w") do file
            header = "layout,seed,updates,trace_sha256,latest_shortest,picked,fallback,shortest,successes,actions"
            println(file,header,isnothing(budget) ? "" : ",budget,max_extra_steps,worst_row,worst_col,model_file")
            for (layout,seed,stop) in CASES
                demo!(temp,file,layout,seed,stop; budget)
            end
        end
        mv(temp,out)
    end
end
end
abspath(PROGRAM_FILE)==(@__FILE__) && PickerDemo.run()
