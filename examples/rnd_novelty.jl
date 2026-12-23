# julia -O0 --startup-file=no --project=rl examples/rnd_novelty.jl
module RNDNovelty
using Random, Flux
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

function run()
    # Four independent observations. The random signs give all four exactly
    # the same initial error. A one-hot encoding rules out generalization.
    rng = MersenneTwister(1503)
    visits = [0,1,5,20]
    width, n = 8, length(visits)
    x = Float32[i == j for i in 1:n, j in 1:n]
    predictor = Dense(zeros(Float32,width,n),false)
    target = Dense(rand(rng,(-1f0,1f0),width,n),false)
    initial = copy(target.weight)
    rate = 0.4f0
    opt = Flux.setup(Descent(rate),predictor)
    for i in eachindex(visits), t in 1:visits[i]
        stats = rnd_update!(predictor,target,opt,x[:,i:i])
        t == 1 && @assert only(stats.bonus) == 1
    end
    # For single-sample mean squared error, each SGD step multiplies the
    # residual by (1 - 2*rate/width). The bonus is the squared residual.
    expected = (1 - 2*Float64(rate)/width) .^ (2 .* visits)
    novelty = rnd_bonus(predictor,target,x)
    println("visits=",visits," bonus=",round.(novelty;digits=6))
    println("max_error=",maximum(abs,novelty-expected))
    @assert target.weight == initial
    @assert maximum(abs,novelty-expected) < 1e-6
    @assert all(diff(novelty) .< 0)
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && RNDNovelty.run()
