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

# Float16 holds integers exactly only up to 2048 and overflows above 65504;
# positions must not be converted to the output type before the phase is formed.
@testset "low-precision positional embeddings round once" begin
    reference(positions, emb_dim) = begin
        freqs = 10_000.0 .^ (-(0:(emb_dim ÷ 2 - 1)) ./ (emb_dim ÷ 2 - 1))
        vcat(sin.(freqs .* positions'), cos.(freqs .* positions'))
    end
    pe16 = positional_embedding(3000, 8; T=Float16)
    @test eltype(pe16) == Float16
    @test maximum(abs.(pe16 .- reference(0:2999, 8))) <= eps(Float16(1)) / 2
    @test pe16[:, 2049] != pe16[:, 2050]  # positions 2048 and 2049
    rel16 = relative_positional_embedding(3000, 4; T=Float16)
    @test maximum(abs.(rel16 .- reference(-2999:2999, 4))) <= eps(Float16(1)) / 2
    pe32 = positional_embedding(4096, 64; T=Float32)
    @test maximum(abs.(pe32 .- reference(0:4095, 64))) <= eps(Float32(1))
    @test all(isfinite, positional_embedding(70_000, 4; T=Float16))
    @test eltype(positional_embedding(4, 4; T=BigFloat)) == BigFloat
    # The base is still validated in the requested output type.
    @test_throws ArgumentError positional_embedding(4, 4; base=1e5, T=Float16)
end

@testset "activation tails and non-finite inputs" begin
    # Exact rewrite of the tanh-approximation GELU, evaluated in 256-bit BigFloat.
    gelu_reference(x) = x / (1 + exp(-sqrt(8 / big(π)) * x * (1 + big"0.044715" * x^2)))
    for x in (-6.0, -5.0, -3.0, -1.0, 2.0)
        @test gelu(Float32(x)) ≈ Float32(gelu_reference(big(Float32(x)))) rtol=1e-4
        @test gelu(x) ≈ Float64(gelu_reference(big(x))) rtol=1e-12
    end
    # exp(12) overflows Float16; the true value -7.37e-5 is representable.
    @test swish(Float16(-12)) ≈ Float16(-12 / (1 + exp(big(12)))) rtol=1e-2
    for activation in (swish, silu, gelu, mish), T in (Float16, Float32, Float64, BigFloat)
        @test activation(T(-Inf)) == 0
        @test activation(T(-Inf)) isa T
        @test activation(T(Inf)) == Inf
        @test isnan(activation(T(NaN)))
    end
    @test isnan(relu(NaN)) && isnan(relu(NaN32))
    @test relu(-0.0) == 0 && relu(3) === 3
end

println("embedding_final_test: all passed")
