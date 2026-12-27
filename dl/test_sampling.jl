# Also runnable as julia --startup-file=no dl/test_sampling.jl, without Flux.
module SamplingTests
using Test, Random
include("sampling.jl")

# Full vocabulary, stable ranking and explicit filtering in token order.
function reference(scores, temperature, k, p, m, draw)
    x = Float64.(scores)
    x = maximum(x) == Inf ? ifelse.(x .== Inf, 0., -Inf) : (x .- maximum(x)) ./ temperature
    rank = sortperm(x; rev=true)
    kept = k == 0 ? rank : rank[1:min(k, length(rank))]
    mass = exp.(x[kept])
    mass ./= sum(mass)
    if p < 1
        cutoff = something(findfirst(>=(p), cumsum(mass)), length(mass))
        mass[cutoff+1:end] .= 0
    end
    mass[mass .< m * maximum(mass)] .= 0
    weights = zeros(length(x))
    weights[kept] = mass ./ sum(mass)
    return something(findfirst(>(draw), cumsum(weights)), findlast(>(0), weights))
end

@testset "Bounded sampling matches stable full-vocabulary filtering" begin
    data = MersenneTwister(1262)
    actual, expected = MersenneTwister(51), MersenneTwister(51)
    for T in (Float16, Float32, Float64), k in (1, 7, 32, 256, 257, 0)
        scores = T.(rand(data, -5:5, 1024))
        scores[1:5:end] .= -Inf
        input = copy(scores)
        for (t,p,m) in ((.01,1f0,0f0), (.83,.92f0,.15f0), (2.,.81f0,1f0))
            u = rand(expected, Float32)
            @test _sample_logits(view(scores, :); temperature=t, top_k=k, top_p=p, min_p=m,
                                 rng=actual) == reference(scores, t, k, p, m, u)
        end
        @test scores == input
    end
    @test rand(actual, Float32) == rand(expected, Float32)
    # Repeated replacements at the root, including ties across the cutoff.
    for n in (4096, 65536), k in (1, 11, 64, 256)
        x = randn(data, Float32, n)
        x[1:41:end] .= 2.75f0
        x[1:29:end] .= -Inf
        logits, indices = _sample_candidates(x, .7, k)
        chosen = sort!(sortperm(x; rev=true)[1:k])
        @test indices == chosen
        @test logits == (Float64.(x[chosen]) .- maximum(x)) ./ .7
    end
    scores = fill(-Inf, 512)
    scores[[110,17,9]] .= Inf
    @test _sample_candidates(scores, .01, 2) == ([0., 0.], [9, 17])
    @test _sample_candidates(scores, .01, 9)[2] == [9, 17, 110]
    @test _sample_candidates(collect(1:1024), 1., 64)[2] == collect(961:1024)
    @test _sample_candidates(collect(1024:-1:1), 1., 64)[2] == collect(1:64)
    scores .= -Inf
    @test_throws ArgumentError _sample_logits(scores; temperature=.8, top_k=32)
    scores[12] = 8
    scores[99] = NaN
    @test_throws ArgumentError _sample_logits(scores; temperature=.8, top_k=32)
    scores[99] = -1e308
    @test _sample_logits(scores; temperature=1e-100, top_k=32) == 12
end
end
