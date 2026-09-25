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

@testset "Euler / Heun / Midpoint / RK4 integrate" begin
    field = (x, tmat) -> zero(x)
    x0 = Float32[1 2; 3 4]
    @test euler_integrate_field(field, x0; K=5) == x0
    @test heun_integrate_field(field, x0; K=5) == x0
    @test midpoint_integrate_field(field, x0; K=5) == x0
    @test rk4_integrate_field(field, x0; K=5) == x0
    # Constant velocity field → linear displacement (exact for all methods).
    field2 = (x, tmat) -> ones(Float32, size(x))
    out_e = euler_integrate_field(field2, zeros(Float32, 2, 1); K=4)
    out_h = heun_integrate_field(field2, zeros(Float32, 2, 1); K=4)
    out_m = midpoint_integrate_field(field2, zeros(Float32, 2, 1); K=4)
    out_r = rk4_integrate_field(field2, zeros(Float32, 2, 1); K=4)
    @test out_e ≈ ones(Float32, 2, 1) atol=1e-5
    @test out_h ≈ ones(Float32, 2, 1) atol=1e-5
    @test out_m ≈ ones(Float32, 2, 1) atol=1e-5
    @test out_r ≈ ones(Float32, 2, 1) atol=1e-5
    # Time-linear field v=t: ∫_0^1 t dt = 1/2.  Heun/midpoint/RK4 are exact on
    # linear slopes; Euler underestimates with a first-order residual.
    field_t = (x, tmat) -> fill(tmat[1, 1], size(x))
    z = zeros(Float32, 1, 1)
    euler_err = abs(only(euler_integrate_field(field_t, z; K=8)) - 0.5f0)
    heun_err = abs(only(heun_integrate_field(field_t, z; K=8)) - 0.5f0)
    mid_err = abs(only(midpoint_integrate_field(field_t, z; K=8)) - 0.5f0)
    rk4_err = abs(only(rk4_integrate_field(field_t, z; K=8)) - 0.5f0)
    @test heun_err < euler_err
    @test mid_err < euler_err
    @test rk4_err < euler_err
    @test heun_err < 1f-5
    @test mid_err < 1f-5
    @test rk4_err < 1f-5
    @test integrate_field(field2, zeros(Float32, 2, 1); K=4, method=:heun) ≈ out_h
    @test integrate_field(field2, zeros(Float32, 2, 1); K=4, method=:midpoint) ≈ out_m
    @test integrate_field(field2, zeros(Float32, 2, 1); K=4, method=:rk4) ≈ out_r
    @test_throws ArgumentError integrate_field(field, x0; method=:dopri5)
end

@testset "batch sample shapes" begin
    Random.seed!(1)
    x1 = randn(Float32, 6, 4)
    z0, t, xt = rf_batch_sample(x1; sigma=1.0)
    @test size(z0) == size(x1)
    @test size(t) == (1, 4)
    @test size(xt) == size(x1)
    @test all(0 .<= t .<= 1)
    t_uni = rf_sample_times(5; T = Float32, dist = :uniform, rng = MersenneTwister(0))
    @test size(t_uni) == (1, 5)
    t_ln = rf_sample_times(8; T = Float32, dist = :logit_normal, rng = MersenneTwister(1))
    @test size(t_ln) == (1, 8)
    @test all(0 .< t_ln .< 1)  # sigmoid of finite noise stays interior
    z0b, tb, xtb = rf_batch_sample(x1; t_dist = :logit_normal, rng = MersenneTwister(2))
    @test size(tb) == (1, 4) && size(xtb) == size(x1)
    @test_throws ArgumentError rf_sample_times(2; dist = :beta)
    @test_throws ArgumentError rf_sample_times(2; dist = :logit_normal, logit_std = 0)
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
    # EMA target tracks online weights during training
    m2 = FlowVectorField(traj_dim, D; hidden_dim=8, time_emb_dim=4, n_hidden=1,
                         rng=MersenneTwister(12))
    ema = copy_flow_field(m2)
    W_before = copy(ema.layers[1].W)
    rf_train!(m2, x1, x0, xf; epochs=5, lr=1f-2, sigma=0.5f0,
              ema=ema, ema_τ=0.5f0, rng=MersenneTwister(13))
    @test ema.layers[1].W != W_before
    @test_throws ArgumentError rf_train!(m2, x1, x0, xf; epochs=1, ema=ema, ema_τ=0)
end

@testset "Adam rf_train_step!" begin
    Random.seed!(21)
    D, Tlen, B = 2, 4, 8
    traj_dim = D * Tlen
    m = FlowVectorField(traj_dim, D; hidden_dim=16, time_emb_dim=4, n_hidden=1,
                        rng=MersenneTwister(5))
    opt = init_adam(m)
    @test opt.step == 0
    @test length(opt.layers) == length(m.layers)
    x1 = randn(Float32, traj_dim, B)
    x0 = randn(Float32, D, B)
    xf = randn(Float32, D, B)
    losses = Float32[]
    for i in 1:40
        push!(losses, rf_train_step!(m, x1, x0, xf; lr=1f-2, sigma=0.5f0,
                                     opt=opt, rng=MersenneTwister(200 + i)))
    end
    @test opt.step == 40
    @test all(isfinite, losses)
    @test mean(losses[end-4:end]) < mean(losses[1:5])
    init_adam!(m, opt)
    @test opt.step == 0
    @test all(iszero, opt.layers[1].mW)
    @test_throws ArgumentError init_adam(m; β1 = 1.5f0)
end

@testset "polyak_update! EMA" begin
    Random.seed!(3)
    m = FlowVectorField(8, 2; hidden_dim=8, time_emb_dim=4, n_hidden=1,
                        rng=MersenneTwister(1))
    ema = copy_flow_field(m)
    @test ema.layers[1].W == m.layers[1].W
    m.layers[1].W .+= 1
    polyak_update!(ema, m, 0.5f0)
    @test ema.layers[1].W ≈ (m.layers[1].W .+ (m.layers[1].W .- 1)) ./ 2
    hard = copy_flow_field(ema)
    polyak_update!(hard, m, 1.0f0)
    @test hard.layers[1].W == m.layers[1].W
    hard_update!(ema, m)
    @test ema.layers[1].W == m.layers[1].W
    @test_throws ArgumentError polyak_update!(ema, m, 0.0f0)
end

@testset "rf_eval_loss no weight change" begin
    D, Tlen, B = 2, 3, 4
    traj_dim = D * Tlen
    m = FlowVectorField(traj_dim, D; hidden_dim=8, time_emb_dim=4, n_hidden=1,
                        rng=MersenneTwister(4))
    x1 = randn(Float32, traj_dim, B)
    x0 = randn(Float32, D, B)
    xf = randn(Float32, D, B)
    W0 = copy(m.layers[1].W)
    ℓ = rf_eval_loss(m, x1, x0, xf; sigma=0.5f0, rng=MersenneTwister(8))
    @test isfinite(ℓ) && ℓ >= 0
    @test m.layers[1].W == W0
    ℓ2 = rf_eval_loss(m, x1, x0, xf; sigma=0.5f0, λ_smooth=1f-3, D=D, T=Tlen,
                      rng=MersenneTwister(8))
    @test ℓ2 >= ℓ  # smoothness adds nonnegative term
end

println("diffusion_final_test: all passed")
