using Test
include(joinpath(@__DIR__,"..","scripts/calibrate_full.jl"))
include(joinpath(@__DIR__,"..","scripts/evaluate_full.jl"))
include(joinpath(@__DIR__,"..","scripts/query_ablation.jl"))
BLAS.set_num_threads(1)
@testset "Recorded protocol and normalization" begin
    reference = read(joinpath(@__DIR__,"..","results","handoff","full.json"),String) |> JSON3.read
    @test demonstration_sha(1) == reference.data_sha
    @test demonstration_sha(2) != reference.data_sha
    samples = [(q=fill(x,14),chunk=fill(y,14,100)) for (x,y) in ((1.,0f0),(3.,14f0))]
    s = fit_statistics(samples)
    @test s.action_mean==s.action_std==fill(7f0,14)
    @test s.state_mean==fill(2f0,14)
    @test s.state_std==ones(Float32,14)
    @test fit_statistics(samples[1:1]).action_std==fill(0.02f0,14)
    mktempdir() do dir
        @test_throws ArgumentError train_full(dir;demos=0,normalized=true)
        @test_throws ErrorException train_full(dir;demos=1001,normalized=true)
        @test_throws ErrorException train_full(dir;validation=0,normalized=true)
        @test_throws ArgumentError evaluate_full(dir;n=0)
        Serialization.serialize(joinpath(dir,"full.jls"),(;config=(;seed=17),policy=nothing))
        @test_throws ErrorException calibrate_full(dir)
        Serialization.serialize(joinpath(dir,"full.jls"),(;config=(;normalized=true,mujoco="3.3.7",demos=2,data_sha="bad"),policy=nothing))
        @test_throws ErrorException calibrate_full(dir)
    end
end

@testset "Time-specific readout alignment" begin
    # Each query has a different intercept and sign. The four examples carry
    # distinct inputs within a slot and are interleaved in chunk-major order.
    x = zeros(Float32,512,400)
    y = zeros(Float32,14,400)
    for i in 1:400
        t = mod1(i,100)
        x[1,i] = cld(i,100)
        y[:,i] .= t/100 + (-1)^t * x[1,i]
    end
    heads = fit_query_heads((;h=x,a=y),1e-6)
    @test length(heads)==100
    @test maximum(abs,decode_queries(heads,x)-y) < 1e-5
    @test decode_queries(heads,x[:,101:200]) ≈ y[:,101:200] atol=1e-5
    @test_throws DimensionMismatch decode_queries(heads,x[:,1:99])
    @test_throws DimensionMismatch fit_query_heads((;h=x,a=y[:,1:399]),1e-6)
end
