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

function demo!(out, csv, layout, seed, stop)
    m = Dict(GridWorldScale.LAYOUTS)[layout]
    dist, reference = G.oracle(m)
    picker = P.Picker(m.size,m.trap,m.goal)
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
    # Reconstruct a separate network. Only deserialize the file just written here.
    file = joinpath(out,"seed-$seed.jls")
    serialize(file,selected.payload)
    restored = R.JuliaFunRL.DuelingNetwork(prod(m.size),4;hidden_dim=32)
    Flux.loadmodel!(restored,deserialize(file))
    q = values(restored)
    @assert q == selected.q && argmax.(eachcol(q)) == selected.actions
    replay = G.assess("restored seed=$seed",s->vec(restored(G.feature(s,m))),dist,reference,m)
    @assert decision.fallback || replay.reached == length(m.cells)
    println(csv, join((layout,seed,stop,latest.trace_sha256,latest.shortest,selected.update,
                       decision.fallback,replay.shortest,replay.reached,join(selected.actions)),','))
end

function run(args=ARGS)
    length(args)==1 || error("usage: gridworld_pick_demo.jl OUT")
    out = abspath(only(args))
    ispath(out) && error("choose a new output directory")
    BLAS.set_num_threads(1)
    mkpath(dirname(out))
    mktempdir(dirname(out)) do temp
        open(joinpath(temp,"restored.csv"),"w") do file
            println(file,"layout,seed,updates,trace_sha256,latest_shortest,picked,fallback,shortest,successes,actions")
            for (layout,seed,stop) in CASES
                demo!(temp,file,layout,seed,stop)
            end
        end
        mv(temp,out)
    end
end
end
abspath(PROGRAM_FILE)==(@__FILE__) && PickerDemo.run()
