include(joinpath(@__DIR__, "diffusion_final.jl"))
using .JuliaFunDiffusion
using Test
using Random
using Statistics: mean

@testset "normalize / unflatten" begin
    Random.seed!(0)
    x = Float32[1 2 3; 4 5 6]
    xn, μ, σ = normalize_features(x)
    @test size(xn) == size(x)
    @test denormalize_features(xn, μ, σ) ≈ x rtol=1e-5
    flat = Float32.(1:10)
    μf = zeros(Float32, 10); σf = ones(Float32, 10)
    traj = traj_unflatten(flat, μf, σf; D=2, T=5)
    @test size(traj) == (2, 5)
    @test_throws ArgumentError traj_unflatten(flat, μf, σf; D=3, T=5)
end

@testset "RF interpolate & objective" begin
    z0 = Float32[0 0; 0 0; 0 0]
    x1 = Float32[2 4; 2 4; 2 4]
    t = Float32[0.5 0.25]
    xt = rf_interpolate(z0, x1, t)
    @test xt ≈ Float32[1 1; 1 1; 1 1]
    @test rf_target_velocity(x1, z0) == x1
    v_hat = copy(x1)  # perfect
    @test flow_matching_objective(v_hat, x1, z0, t) ≈ 0 atol=1e-7
    # Smoothness short-circuit regression: λ>0 must change the loss.
    D, Tlen, B = 2, 5, 1
    # Zig-zag XY path → nonzero second differences.
    zig = Float32[0, 1, 0, 1, 0,  0, 0, 1, 0, 1]  # x then y interleaved? column-major [D,T]
    # Build [D*T, B] with x=[0,1,0,1,0], y=[0,0,1,0,1]
    path = Matrix{Float32}(undef, D * Tlen, B)
    path[:, 1] = vec(Float32[0 1 0 1 0; 0 0 1 0 1])
    z = zero(path)
    t1 = Float32[0.5;;]  # shape (1, B)
    loss0 = flow_matching_objective(path, path, z, t1)  # v*=path, perfect MSE=0
    loss1 = flow_matching_objective(path, path, z, t1; D=D, T=Tlen, λ_smooth=1f0)
    @test loss0 ≈ 0 atol=1e-7
    @test loss1 > loss0
    @test path_smoothness(path, D, Tlen; λ=1f0) ≈ loss1
end

@testset "Euler integrate identity field" begin
    field = (x, tmat) -> zero(x)
    x0 = Float32[1 2; 3 4]
    @test euler_integrate_field(field, x0; K=5) == x0
    # Constant velocity field → linear displacement.
    field2 = (x, tmat) -> ones(Float32, size(x))
    out = euler_integrate_field(field2, zeros(Float32, 2, 1); K=4)
    @test out ≈ ones(Float32, 2, 1) atol=1e-5
end

@testset "batch sample shapes" begin
    Random.seed!(1)
    x1 = randn(Float32, 6, 4)
    z0, t, xt = rf_batch_sample(x1; sigma=1.0)
    @test size(z0) == size(x1)
    @test size(t) == (1, 4)
    @test size(xt) == size(x1)
end

@testset "time embedding available" begin
    emb = sinusoidal_time_embedding(Float32[0.0 0.5 1.0], 8)
    @test size(emb) == (8, 3)
end

@testset "Flux-free FlowVectorField" begin
    Random.seed!(2)
    D, Tlen, B = 5, 4, 3
    traj_dim = D * Tlen
    m = FlowVectorField(traj_dim, D; hidden_dim=32, time_emb_dim=8, n_hidden=2)
    xt = randn(Float32, traj_dim, B)
    t = rand(Float32, 1, B)
    x0 = randn(Float32, D, B)
    xf = randn(Float32, D, B)
    v = m(xt, t, x0, xf)
    @test size(v) == (traj_dim, B)
    @test all(isfinite, v)
    z0, t2, xt2 = rf_batch_sample(xt; sigma=1.0, rng=MersenneTwister(3))
    loss = flow_matching_objective(m(xt2, t2, x0, xf), xt, z0, t2; D=D, T=Tlen, λ_smooth=1f-3)
    @test isfinite(loss) && loss >= 0
    # Euler with conditioned field wrapper
    field = (x, tmat) -> m(x, tmat, x0[:, 1:1], xf[:, 1:1])
    out = euler_integrate_field(field, randn(Float32, traj_dim, 1); K=3)
    @test size(out) == (traj_dim, 1)
    @test_throws ArgumentError FlowVectorField(10, 5; time_emb_dim=3)
end

@testset "rf_train_step! decreases loss on average" begin
    Random.seed!(7)
    D, Tlen, B = 2, 4, 8
    traj_dim = D * Tlen
    m = FlowVectorField(traj_dim, D; hidden_dim=16, time_emb_dim=4, n_hidden=1,
                        rng=MersenneTwister(11))
    # Synthetic straight-line targets: v* = x1 (z0~0-ish when sigma small)
    x1 = randn(Float32, traj_dim, B)
    x0 = randn(Float32, D, B)
    xf = randn(Float32, D, B)
    losses = Float32[]
    for i in 1:40
        push!(losses, rf_train_step!(m, x1, x0, xf; lr=5f-3, sigma=0.5f0,
                                     rng=MersenneTwister(100 + i)))
    end
    @test all(isfinite, losses)
    @test mean(losses[end-4:end]) < mean(losses[1:5])
end

@testset "rf_train! early stop" begin
    D, Tlen, B = 2, 3, 4
    traj_dim = D * Tlen
    m = FlowVectorField(traj_dim, D; hidden_dim=8, time_emb_dim=4, n_hidden=1,
                        rng=MersenneTwister(3))
    x1 = randn(Float32, traj_dim, B)
    x0 = randn(Float32, D, B)
    xf = randn(Float32, D, B)
    losses = rf_train!(m, x1, x0, xf; epochs=100, lr=1f-2, sigma=0.5f0,
                       patience=5, rng=MersenneTwister(9))
    @test 1 <= length(losses) <= 100
    @test all(isfinite, losses)
    @test_throws ArgumentError rf_train!(m, x1, x0, xf; epochs=0)
end

println("diffusion_final_test: all passed")
