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

@testset "normalization degenerate batches and types" begin
    for x in (Float32[3; 4;;], [3; 4;;])
        xn, μ, σ = normalize_features(x)
        @test xn == zeros(size(x))
        @test all(isfinite, σ)
        @test all(>(0), σ)
        @test denormalize_features(xn, μ, σ) == x
    end
    x = [1 2 3; 4 5 6]
    xn, μ, σ = normalize_features(x)
    @test eltype(xn) == Float64
    @test denormalize_features(xn, μ, σ) ≈ x
    constant = fill(2.0f0, 2, 3)
    @test first(normalize_features(constant)) == zeros(Float32, 2, 3)
    @test_throws ArgumentError normalize_features(zeros(Float32, 2, 0))
    @test_throws ArgumentError normalize_features(Float32[NaN;;])
    for epsilon in (0, -1, Inf, NaN)
        @test_throws ArgumentError normalize_features(constant; eps=epsilon)
    end
    @test_throws ArgumentError normalize_features(constant; eps=1e-100)
    @test_throws ArgumentError normalize_features(constant; eps=1e100)
end

@testset "normalization complex inputs and ownership" begin
    for x in (ComplexF64[1+im 2+2im], ComplexF32[3+im; 4-2im;;])
        original = copy(x)
        xn, μ, σ = normalize_features(x)
        @test eltype(xn) == eltype(x)
        @test eltype(σ) == typeof(real(zero(eltype(x))))
        @test all(isfinite, xn)
        @test all(>(0), σ)
        @test denormalize_features(xn, μ, σ) ≈ original
        size(x, 2) == 1 && @test iszero(xn)
        xn[1] = 99
        μ[1] = 99
        σ[1] = 99
        @test x == original
    end
    x = Float32[1 2; 3 4]
    original = copy(x)
    xn, μ, σ = normalize_features(x)
    xn[1] = 99
    μ[1] = 99
    σ[1] = 99
    @test x == original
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

@testset "training differentiates the complete smoothness objective" begin
    D, Tlen, B = 3, 4, 2
    model = FlowVectorField(D*Tlen, D; hidden_dim=5, time_emb_dim=2, n_hidden=1,
                            T=Float64, rng=MersenneTwister(41))
    data_rng = MersenneTwister(42)
    x1 = randn(data_rng, D*Tlen, B)
    x0, xf = randn(data_rng, D, B), randn(data_rng, D, B)
    sample_seed = 43
    z0, t, xt = rf_batch_sample(x1; sigma=0.7, rng=MersenneTwister(sample_seed))
    lr, h = 1e-4, 1e-6
    for λ in (0.0, 0.7)
        objective() = flow_matching_objective(model(xt, t, x0, xf), x1, z0, t;
                                              D=D, T=Tlen, λ_smooth=λ)
        expected_loss = objective()
        gradients = map(model.layers) do layer
            map((layer.W, layer.b)) do parameter
                gradient = similar(parameter)
                for index in eachindex(parameter)
                    old = parameter[index]
                    parameter[index] = old + h
                    upper = objective()
                    parameter[index] = old - h
                    lower = objective()
                    parameter[index] = old
                    gradient[index] = (upper - lower) / (2h)
                end
                gradient
            end
        end
        updated = copy_flow_field(model)
        loss = rf_train_step!(updated, x1, x0, xf; lr=lr, sigma=0.7,
                              D=D, T=Tlen, λ_smooth=λ, rng=MersenneTwister(sample_seed))
        @test loss ≈ expected_loss rtol=1e-12
        for (before, after, expected) in zip(model.layers, updated.layers, gradients)
            @test (before.W .- after.W) ./ lr ≈ expected[1] rtol=1e-5 atol=1e-8
            @test (before.b .- after.b) ./ lr ≈ expected[2] rtol=1e-5 atol=1e-8
        end
        adam_model = copy_flow_field(model)
        opt = init_adam(adam_model)
        rf_train_step!(adam_model, x1, x0, xf; lr=lr, sigma=0.7,
                       D=D, T=Tlen, λ_smooth=λ, opt=opt, rng=MersenneTwister(sample_seed))
        for (state, expected) in zip(opt.layers, gradients)
            @test state.mW ./ (1 - Float64(opt.β1)) ≈ expected[1] rtol=1e-5 atol=1e-8
            @test state.mb ./ (1 - Float64(opt.β1)) ≈ expected[2] rtol=1e-5 atol=1e-8
        end
    end
end

@testset "invalid training parameters do not change weights" begin
    model = FlowVectorField(8, 2; hidden_dim=4, time_emb_dim=2, n_hidden=1,
                            rng=MersenneTwister(44))
    original = copy_flow_field(model)
    x, condition = zeros(Float32, 8, 2), zeros(Float32, 2, 2)
    for kwargs in ((;lr=Inf), (;lr=NaN), (;lr=1e100), (;lr=1e-100), (;sigma=Inf), (;sigma=1e100),
                   (;sigma=1e-100), (;λ_smooth=-1), (;λ_smooth=NaN), (;λ_smooth=Inf))
        opt = init_adam(model)
        @test_throws ArgumentError rf_train_step!(model, x, condition, condition; opt=opt, kwargs...)
        @test opt.step == 0
        @test all(model.layers[i].W == original.layers[i].W &&
                  model.layers[i].b == original.layers[i].b for i in eachindex(model.layers))
    end
    for kwargs in ((;ε=Inf), (;ε=NaN), (;ε=1e-100), (;ε=1e100),
                   (;β1=1-1e-9), (;β2=1-1e-9))
        @test_throws ArgumentError init_adam(model; kwargs...)
    end
    for λ in (-1.0, NaN, Inf)
        @test_throws ArgumentError path_smoothness(x, 2, 4; λ=λ)
        @test_throws ArgumentError flow_matching_objective(x, x, x, zeros(1, 2); λ_smooth=λ)
    end
    @test_throws ArgumentError path_smoothness(zeros(Float32, 8, 0), 2, 4)
    @test_throws ArgumentError rf_train_step!(model, x[:, 1:0], condition[:, 1:0], condition[:, 1:0])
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

@testset "optimizer and EMA structure validation precedes mutation" begin
    D = JuliaFunDiffusion
    model = FlowVectorField(8, 2; hidden_dim=4, time_emb_dim=2, n_hidden=2,
                            rng=MersenneTwister(91))
    x, condition = zeros(Float32, 8, 2), zeros(Float32, 2, 2)
    model_unchanged(m, before) = all(m.layers[i].W == before.layers[i].W &&
        m.layers[i].b == before.layers[i].b for i in eachindex(m.layers))
    moments(opt) = map(opt.layers) do state
        map(copy, (state.mW, state.vW, state.mb, state.vb))
    end
    function unchanged(opt, arrays, metadata)
        all((state.mW, state.vW, state.mb, state.vb) == prior
            for (state, prior) in zip(opt.layers, arrays)) &&
            (opt.β1, opt.β2, opt.ε, opt.step) == metadata
    end
    function malformed(opt, layer_index, field_index)
        states = map(enumerate(opt.layers)) do (index, state)
            fields = (copy(state.mW), copy(state.vW), copy(state.mb), copy(state.vb))
            if index == layer_index
                fields = ntuple(4) do field
                    field != field_index && return fields[field]
                    field <= 2 ? fill(7f0, 1, 1) : fill(7f0, 1)
                end
            end
            D.AdamLayerState(fields...)
        end
        D.RFAdam(Tuple(states), opt.β1, opt.β2, opt.ε, opt.step)
    end
    for layer_index in (1, length(model.layers)), field_index in 1:4
        valid = init_adam(model; β1=0.8, β2=0.7, ε=1e-6)
        valid.step = 11
        for state in valid.layers, array in (state.mW, state.vW, state.mb, state.vb)
            fill!(array, 2f0)
        end
        opt = malformed(valid, layer_index, field_index)
        before, saved = copy_flow_field(model), moments(opt)
        metadata = (opt.β1, opt.β2, opt.ε, opt.step)
        @test_throws ArgumentError init_adam!(model, opt; β1=0.5)
        @test unchanged(opt, saved, metadata)
        @test model_unchanged(model, before)
        rng = MersenneTwister(92)
        rng_before = copy(rng)
        @test_throws ArgumentError rf_train_step!(model, x, condition, condition; opt=opt, rng=rng)
        @test unchanged(opt, saved, metadata)
        @test model_unchanged(model, before)
        @test rand(rng, 4) == rand(rng_before, 4)
    end
    for layer_index in (1, length(model.layers)), field_index in 1:4
        valid = init_adam(model)
        states = map(enumerate(valid.layers)) do (index, state)
            fields = (copy(state.mW), copy(state.vW), copy(state.mb), copy(state.vb))
            if index == layer_index
                fields = ntuple(field -> field == field_index ?
                    fill(2, size(fields[field])) : fields[field], 4)
            end
            # The abstract storage parameters permit a malformed single field,
            # not just a homogeneous all-integer moment state.
            D.AdamLayerState{AbstractMatrix,AbstractVector}(fields...)
        end
        opt = D.RFAdam(Tuple(states), valid.β1, valid.β2, valid.ε, 11)
        saved, before = moments(opt), copy_flow_field(model)
        metadata = (opt.β1, opt.β2, opt.ε, opt.step)
        @test_throws ArgumentError init_adam!(model, opt)
        @test unchanged(opt, saved, metadata)
        @test model_unchanged(model, before)
        rng = MersenneTwister(93)
        rng_before = copy(rng)
        @test_throws ArgumentError rf_train_step!(model, x, condition, condition; opt=opt, rng=rng)
        @test unchanged(opt, saved, metadata)
        @test model_unchanged(model, before)
        @test rand(rng, 4) == rand(rng_before, 4)
    end
    for parameter_type in (Float32, Float64, BigFloat), moment_type in (Float32, Float64, BigFloat)
        mixed_model = FlowVectorField(8, 2; hidden_dim=4, time_emb_dim=2, n_hidden=1,
                                      T=parameter_type, rng=MersenneTwister(94))
        states = map(mixed_model.layers) do layer
            D.AdamLayerState(zeros(moment_type, size(layer.W)), zeros(moment_type, size(layer.W)),
                             zeros(moment_type, size(layer.b)), zeros(moment_type, size(layer.b)))
        end
        opt = D.RFAdam(states, 0.9f0, 0.999f0, 1f-8, 0)
        loss = rf_train_step!(mixed_model, parameter_type.(x), parameter_type.(condition),
                              parameter_type.(condition); opt=opt, rng=MersenneTwister(95))
        @test isfinite(loss) && opt.step == 1
        @test all(all(isfinite, array) for layer in mixed_model.layers for array in (layer.W, layer.b))
        @test init_adam!(mixed_model, opt) === opt
        @test opt.step == 0 && all(all(iszero, array) for state in opt.layers
                                  for array in (state.mW, state.vW, state.mb, state.vb))
    end
    for (field, value) in ((:β1, 1f0), (:β2, NaN32), (:ε, 0f0), (:step, -1), (:step, typemax(Int)))
        opt = init_adam(model)
        setproperty!(opt, field, value)
        saved, before = moments(opt), copy_flow_field(model)
        metadata = (opt.β1, opt.β2, opt.ε, opt.step)
        @test_throws ArgumentError rf_train_step!(model, x, condition, condition; opt=opt)
        # isequal preserves the deliberately invalid NaN scalar in this check.
        @test isequal((opt.β1, opt.β2, opt.ε, opt.step), metadata)
        @test all((s.mW, s.vW, s.mb, s.vb) == prior for (s, prior) in zip(opt.layers, saved))
        @test model_unchanged(model, before)
    end
    for invalid_field in (:W, :b)
        source = copy_flow_field(model)
        last = source.layers[end]
        malformed_layer = invalid_field === :W ?
            DenseLayer(zeros(Float32, 1, 1), last.b, last.σ) :
            DenseLayer(last.W, zeros(Float32, 1), last.σ)
        source = FlowVectorField(source.time_emb_dim,
                                 (source.layers[1:end-1]..., malformed_layer))
        target = copy_flow_field(model)
        target.layers[1].W .+= 1f0
        before = copy_flow_field(target)
        @test_throws ArgumentError polyak_update!(target, source, 0.5)
        @test model_unchanged(target, before)
        @test_throws ArgumentError hard_update!(target, source)
        @test model_unchanged(target, before)
        opt = init_adam(model)
        saved, online = moments(opt), copy_flow_field(model)
        @test_throws ArgumentError rf_train!(model, x, condition, condition; epochs=1, opt=opt, ema=source)
        @test model_unchanged(model, online)
        @test opt.step == 0 && all((s.mW, s.vW, s.mb, s.vb) == prior
                                  for (s, prior) in zip(opt.layers, saved))
    end
    opt = init_adam(model)
    first_buffer = opt.layers[1].mW
    opt.layers[1].mW .= 3
    @test init_adam!(model, opt; β1=0.8, β2=0.7, ε=1e-6) === opt
    @test opt.layers[1].mW === first_buffer
    @test all(all(iszero, array) for state in opt.layers
              for array in (state.mW, state.vW, state.mb, state.vb))
    @test (opt.β1, opt.β2, opt.ε, opt.step) == (0.8f0, 0.7f0, 1f-6, 0)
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

@testset "hard copies replace nonfinite target contents" begin
    source = FlowVectorField(8, 2; hidden_dim=4, time_emb_dim=2, n_hidden=1,
                             rng=MersenneTwister(96))
    saved = copy_flow_field(source)
    for update in (hard_update!, (target, source) -> polyak_update!(target, source, 1.0))
        target = copy_flow_field(source)
        buffers = map(layer -> (layer.W, layer.b), target.layers)
        for layer in target.layers, array in (layer.W, layer.b)
            fill!(array, NaN32)
            array[1] = Inf32
            array[end] = -Inf32
        end
        @test update(target, source) === target
        @test all((target.layers[i].W, target.layers[i].b) ==
                  (source.layers[i].W, source.layers[i].b) for i in eachindex(source.layers))
        @test all((source.layers[i].W, source.layers[i].b) ==
                  (saved.layers[i].W, saved.layers[i].b) for i in eachindex(source.layers))
        @test all(target.layers[i].W === buffers[i][1] && target.layers[i].b === buffers[i][2]
                  for i in eachindex(target.layers))
    end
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

# Adam runs in the weight type: Float16(1f-8) == 0 and Float16(0.9999f0) == 1.
# An all-zero condition block gives exactly zero gradients, so m̂/(√v̂ + ε) = 0/0.
@testset "Adam settings must remain valid in Float16 weights" begin
    model = FlowVectorField(4, 2; hidden_dim=8, time_emb_dim=4, n_hidden=1,
                            rng=MersenneTwister(1), T=Float16)
    x1 = Float16.(randn(MersenneTwister(2), 4, 3))
    zero_condition = zeros(Float16, 2, 3)
    goal = x1[1:2, :]
    weights() = [copy(array) for layer in model.layers for array in (layer.W, layer.b)]
    @test_throws ArgumentError init_adam(model)
    @test_throws ArgumentError init_adam(model; ε=1f-3, β2=0.9999)
    opt = init_adam(model; ε=1f-3)
    @test_throws ArgumentError init_adam!(model, opt; ε=1f-8)
    opt.ε = 1f-8  # Valid in the Float32 optimizer fields, zero in the weights.
    before = weights()
    @test_throws ArgumentError rf_train_step!(model, x1, zero_condition, goal; opt=opt,
                                              rng=MersenneTwister(3))
    @test weights() == before && opt.step == 0
    opt.ε = 1f-3
    loss = rf_train_step!(model, x1, zero_condition, goal; lr=1f-3, opt=opt,
                          rng=MersenneTwister(3))
    @test isfinite(loss) && opt.step == 1
    @test all(all(isfinite, array) for array in weights())
    @test weights() != before
    # Float32 and wider weights keep the default settings.
    @test init_adam(FlowVectorField(4, 2; hidden_dim=8, time_emb_dim=4, n_hidden=1)).ε == 1f-8
end


@testset "Training differentiates tanh activations" begin
    rng=MersenneTwister(312)
    original=FlowVectorField(2,1; hidden_dim=2,time_emb_dim=2,n_hidden=1,T=Float64,rng=rng)
    # Public DenseLayer constructor permits caller-selected activation functions.
    model=FlowVectorField(2, (DenseLayer(copy(original.layers[1].W),
                                       copy(original.layers[1].b), tanh),
                              original.layers[2]))
    x1=randn(rng,2,3); x0=randn(rng,1,3); xf=randn(rng,1,3)
    before=copy_flow_field(model)
    lr=0.01
    loss=rf_train_step!(model,x1,x0,xf;lr,rng=MersenneTwister(41))
    @test loss ≈ rf_eval_loss(before,x1,x0,xf;rng=MersenneTwister(41))
    for i in eachindex(model.layers), key in (:W,:b)
        parameter=getproperty(before.layers[i],key)
        actual=(parameter-getproperty(model.layers[i],key))/lr
        numeric=similar(parameter)
        for j in eachindex(parameter)
            value=parameter[j]; h=1e-6
            parameter[j]=value+h
            plus=rf_eval_loss(before,x1,x0,xf;rng=MersenneTwister(41))
            parameter[j]=value-h
            minus=rf_eval_loss(before,x1,x0,xf;rng=MersenneTwister(41))
            parameter[j]=value
            numeric[j]=(plus-minus)/(2h)
        end
        @test actual ≈ numeric atol=1e-8 rtol=1e-6
    end
end

@testset "Unsupported training activation fails before Adam writes" begin
    original=FlowVectorField(2,1;hidden_dim=2,time_emb_dim=2,n_hidden=1,
                             T=Float64,rng=MersenneTwister(96))
    model=FlowVectorField(2, (DenseLayer(copy(original.layers[1].W),
                                       copy(original.layers[1].b), sin),
                              original.layers[2]))
    saved=copy_flow_field(model); opt=init_adam(model)
    x1=ones(2,3); condition=ones(1,3)
    @test all(isfinite,model(x1,zeros(1,3),condition,condition))
    @test_throws ArgumentError rf_train_step!(model,x1,condition,condition;opt,
                                              rng=MersenneTwister(1))
    @test opt.step == 0
    @test all(all(iszero,array) for st in opt.layers for array in (st.mW,st.vW,st.mb,st.vb))
    @test all(model.layers[i].W == saved.layers[i].W &&
              model.layers[i].b == saved.layers[i].b for i in eachindex(model.layers))
end

include("test_adaptive.jl")

include("test_training_update.jl")

include("test_flow_batch.jl")

println("diffusion_final_test: all passed")
