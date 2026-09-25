include(joinpath(@__DIR__, "embedding_final.jl"))
using .JuliaFunEmbedding
using Test

@testset "frequency schedule" begin
    f32 = time_frequencies(32)
    @test length(f32) == 16
    @test f32[1] ≈ 1.0f0
    @test f32[end] ≈ 1.0f0 / 10_000
    @test issorted(f32; rev=true)
    f2 = time_frequencies(2)
    @test f2 == Float32[1]
    @test_throws ArgumentError time_frequencies(1)
    @test_throws ArgumentError time_frequencies(3)
    @test_throws ArgumentError time_frequencies(32; base=0.5)
end

@testset "sinusoidal embedding shape and values" begin
    t = Float32.(collect(range(0, 1; length=40)))
    emb = sinusoidal_time_embedding(t, 32)
    @test size(emb) == (32, 40)
    # t=0 → all sin=0, all cos=1
    @test all(isapprox.(emb[1:16, 1], 0; atol=1e-6))
    @test all(isapprox.(emb[17:32, 1], 1; atol=1e-6))
    # Matrix API
    emb2 = sinusoidal_time_embedding(reshape(t, 1, :), 32)
    @test emb == emb2
    @test_throws ArgumentError sinusoidal_time_embedding(ones(2, 3), 32)
    @test_throws ArgumentError sinusoidal_time_embedding(reshape([Inf32], 1, 1), 4)
end

@testset "activations" begin
    @test swish(0.0) == 0.0
    @test swish(2.0) ≈ 2.0 / (1 + exp(-2.0))
    @test relu(-1.0) == 0.0
    @test relu(1.5) == 1.5
end

# Notebook numeric regression: dim-32 embedding at t=1 uses lowest freq sin/cos.
@testset "notebook regression at t=1" begin
    emb = sinusoidal_time_embedding(Float32[1.0], 32)
    @test emb[16, 1] ≈ sin(1.0f0 / 10_000) atol=1e-7
    @test emb[32, 1] ≈ cos(1.0f0 / 10_000) atol=1e-7
    @test emb[1, 1] ≈ sin(1.0f0) atol=1e-6
    @test emb[17, 1] ≈ cos(1.0f0) atol=1e-6
end

@testset "positional embedding" begin
    pe = positional_embedding(8, 16)
    @test size(pe) == (16, 8)
    @test pe[:, 1] ≈ sinusoidal_time_embedding(Float32[0.0], 16)[:, 1]
    @test_throws ArgumentError positional_embedding(0, 16)
end

println("embedding_final_test: all passed")
