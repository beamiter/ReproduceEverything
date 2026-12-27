# A nonlinear terminal cost on the independent rear-circle construction
# from test_bicycle_rollout.jl. Each column is one pose or control triple.
function reference_cost(inputs, ref, L, lr)
    pose = Tuple(inputs[:, 1])
    for j in 2:size(inputs, 2)
        pose = circle_reference(pose, inputs[:, j]..., ref, L, lr)
    end
    x, y, θ = pose
    return ((x - 1)^2 + (y + 2)^2) / 2 + sin(θ)
end

@testset "Rollout pullback against independent high-precision differences" begin
    start = (0.4, -0.8, 0.05)
    controls = [(0., 3., 0.2), (0.3, -2., 0.6), (-0.1, 4., 0.),
                (0.4, 0., 0.7), (1e-12, 5., 1.1), (-0.5, 2., 0.1)]
    L, lr = 3.1, 1.3
    inputs = BigFloat.(hcat(collect.([start; controls])...))
    h = BigFloat(2)^(-56)
    for ref in (:rear, :cg, :front)
        x, y, θ = last(bicycle_rollout(start, controls; ref, L, lr))
        seed = (x - 1, y + 2, cos(θ))
        result = bicycle_rollout_pullback(start, controls, seed; ref, L, lr)
        @test result.final == (x, y, θ)
        @test result == bicycle_rollout_pullback!(similar(controls), start, controls, seed; ref, L, lr)
        for j in axes(inputs, 2), i in 1:3
            # Zero duration only admits a right derivative.
            step = i == 3 && iszero(inputs[i, j]) ? zero(h) : h
            plus, minus = copy(inputs), copy(inputs)
            plus[i, j] += h
            minus[i, j] -= step
            expected = (reference_cost(plus, ref, L, lr) - reference_cost(minus, ref, L, lr)) /
                       (h + step)
            actual = j == 1 ? result.initial[i] : result.controls[j-1][i]
            @test actual ≈ Float64(expected) rtol=5e-13 atol=5e-14
        end
    end
end

@testset "Rollout pullback contracts and buffer reuse" begin
    start = (0, 0, 0)
    seed = [0, 1, 0]
    empty_result = bicycle_rollout_pullback(start, (), seed)
    @test empty_result.final == start && empty_result.initial == Tuple(seed)
    @test isempty(empty_result.controls)
    # Local motion is nonzero even if every position rounds back to the start.
    far = (1e20, -1e20, 0.)
    straight = [(0., 2., 1.), (0., 2., 1.)]
    original = copy(straight)
    out = similar(straight)
    first_pass = bicycle_rollout_pullback!(out, far, straight, seed; L=2)
    @test first_pass.final == far && first_pass.initial == (0, 1, 4)
    @test first_pass.controls === out
    @test out == [(3, 0, 0), (1, 0, 0)]
    second_pass = bicycle_rollout_pullback!(out, far, straight, (1, 0, 0); L=2)
    @test second_pass.controls === out
    @test out == [(0, 1, 2), (0, 1, 2)]
    @test straight == original && seed == [0, 1, 0]

    for T in (Float16, Float32, Float64, BigFloat)
        controls = [(T(0), T(2), T(1))]
        result = bicycle_rollout_pullback(start, controls, seed; L=T(2), lr=T(1))
        @test result.final isa NTuple{3,T} && result.initial isa NTuple{3,T}
        @test result.controls isa Vector{NTuple{3,T}}
        @test result.controls == [(1, 0, 0)]
    end
    mixed = ([0f0, 2f0, 1f0], (0.1, big"2.0", 1))
    wide = bicycle_rollout_pullback(start, mixed, seed)
    @test wide.final == last(bicycle_rollout(start, mixed))
    @test eltype(wide.controls) == NTuple{3,BigFloat}

    @test_throws DimensionMismatch bicycle_rollout_pullback(start, straight, (1, 2))
    @test_throws DimensionMismatch bicycle_rollout_pullback!(similar(out, 1), start, straight, seed)
    @test_throws ArgumentError bicycle_rollout_pullback!(zeros(2), start, straight, seed)
    @test_throws ArgumentError bicycle_rollout_pullback!(straight, start, straight, seed)
    @test_throws ArgumentError bicycle_rollout_pullback!(straight, start, view(straight, :), seed)
    shared = view(reinterpret(Float64, straight), 1:3)
    @test_throws ArgumentError bicycle_rollout_pullback!(straight, start, (shared, shared), seed)
    @test_throws ArgumentError bicycle_rollout_pullback!(straight, shared, original, seed)
    @test_throws ArgumentError bicycle_rollout_pullback!(straight, start, original, shared)
    @test straight == original
    @test_throws ArgumentError bicycle_rollout_pullback(start, [(0, 1, -1)], seed)
    @test_throws ArgumentError bicycle_rollout_pullback(start, (), seed; ref=:unknown)
    for invalid in (Inf, NaN, false, missing, 1im, big"1e1000")
        @test_throws ArgumentError bicycle_rollout_pullback(start, straight, (0, invalid, 0))
    end
    @test_throws ArgumentError bicycle_rollout_pullback(start, straight, (0, 1e308, 0))
    @test_throws ArgumentError bicycle_rollout_pullback(start, straight, (1e308, 0, 0))
end
