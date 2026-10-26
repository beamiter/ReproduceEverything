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
    @test_throws ArgumentError time_frequencies(4; base=Inf)
    @test_throws ArgumentError time_frequencies(2; base=NaN)
    @test_throws ArgumentError time_frequencies(4; base=1e100, T=Float32)
    @test_throws ArgumentError time_frequencies(4; base=1 + eps(Float64), T=Float32)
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
    @test silu(2.0) == swish(2.0)
    @test silu === swish
    @test relu(-1.0) == 0.0
    @test relu(1.5) == 1.5
    @test gelu(0.0) == 0.0
    @test gelu(1.0) ≈ 0.5 * (1 + tanh(sqrt(2 / π) * (1 + 0.044715))) atol = 1e-6
    @test gelu(-1.0) < 0  # soft negative lobe
    @test abs(gelu(-10.0)) < 1e-3
    @test mish(0.0) == 0.0
    @test mish(1.0) ≈ 1.0 * tanh(log1p(exp(1.0))) atol = 1e-6
    @test mish(-1.0) < 0
    @test mish(30.0) ≈ 30.0 atol = 1e-6  # softplus ≈ x for large x
    @test softplus(0.0) ≈ log(2) atol = 1e-6
    @test softplus(30.0) == 30.0
    @test softplus(-30.0) ≈ exp(-30.0) atol = 1e-20
    @test leaky_relu(2.0) == 2.0
    @test leaky_relu(-2.0) ≈ -0.02
    @test leaky_relu(-2.0; α = 0.1) ≈ -0.2
    @test elu(2.0) == 2.0
    @test elu(0.0) == 0.0
    @test elu(-1.0) ≈ exp(-1.0) - 1
    @test elu(-1.0; α = 0.5) ≈ 0.5 * (exp(-1.0) - 1)
    @test softsign(0.0) == 0.0
    @test softsign(1.0) ≈ 0.5
    @test softsign(-2.0) ≈ -2.0 / 3.0
    @test softsign(1.0e6) ≈ 1.0 atol = 1e-6
    @test hardtanh(0.5) == 0.5
    @test hardtanh(2.0) == 1.0
    @test hardtanh(-2.0) == -1.0
    @test hardtanh(3.0; lo = -0.5, hi = 0.5) == 0.5
end

# Public Real inputs must not be rounded back to integers, and Float16 must
# remain finite even when exp(x) would overflow at a moderate positive input.
@testset "activation numeric types and stability" begin
    for activation in (gelu, mish, softplus, leaky_relu, elu, softsign, hardtanh)
        @test activation(-2) ≈ activation(-2.0)
        @test activation(1) ≈ activation(1.0)
        for T in (Float16, Float32, Float64)
            @test activation(T(-2)) isa T
        end
    end
    @test softplus(Float16(12)) ≈ Float16(12)
    @test isfinite(softplus(floatmax(Float32)))
    @test softplus(-Inf) == 0.0
    @test softplus(Inf) == Inf
    @test softsign(-Inf) == -1.0
    @test softsign(Inf) == 1.0
    @test elu(-1e-12) ≈ expm1(-1e-12) rtol=1e-14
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

@testset "relative positional embedding" begin
    rel = relative_positional_embedding(4, 8)
    @test size(rel) == (8, 7)  # offsets -3…+3
    # Zero offset is the middle column and matches absolute t=0.
    @test rel[:, 4] ≈ sinusoidal_time_embedding(Float32[0.0], 8)[:, 1]
    @test rel[:, 5] ≈ sinusoidal_time_embedding(Float32[1.0], 8)[:, 1]
    @test rel[:, 3] ≈ sinusoidal_time_embedding(Float32[-1.0], 8)[:, 1]
    # Odd symmetry of sin channels, even symmetry of cos channels about zero.
    half = 4
    @test rel[1:half, 5] ≈ -rel[1:half, 3] atol=1e-6
    @test rel[(half + 1):end, 5] ≈ rel[(half + 1):end, 3] atol=1e-6
    @test_throws ArgumentError relative_positional_embedding(0, 8)
end

println("embedding_final_test: all passed")
