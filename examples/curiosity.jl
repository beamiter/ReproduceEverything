# julia -O0 --startup-file=no --project=rl examples/curiosity.jl
module Curiosity
using Flux, Statistics
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

function run()
    # The usual dynamics are x -> x ± 1. The inverse model can infer
    # direction from a pair of positions without seeing the action.
    x = Float32[-1 0 1 -1 0 1]
    actions = [1,1,1,2,2,2]
    y = x .+ Float32[-1 -1 -1 1 1 1]
    model = (encoder=Dense(ones(Float32,1,1),false),
             inverse=Dense(zeros(Float32,2,2),false),
             forward=Dense(zeros(Float32,1,3),false))
    opt = Flux.setup(Adam(0.03f0),model)
    before = mean(icm_bonus(model,x,actions,y))
    for _ in 1:200
        result = icm_update!(model,opt,x,actions,y;beta=0.5)
        @assert isfinite(result.loss)
    end
    familiar = mean(icm_bonus(model,x,actions,y))
    reversed = mean(icm_bonus(model,x,actions,2x .- y))
    logits = model.inverse(vcat(model.encoder(x),model.encoder(y)))
    correct = count(map(argmax,eachcol(logits)) .== actions)
    println("before=",before," familiar=",familiar," reversed=",reversed,
            " inverse_correct=",correct,"/",length(actions))
    @assert correct == length(actions)
    @assert familiar < 0.01*before && reversed > before
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && Curiosity.run()
