# Independent construction: convert the reference speed to rear-axle speed,
# integrate the rear circle about its fixed centre, then transport the
# reference point rigidly. Extra precision resolves cancellation at small δ.
function circle_reference(state, δ, v, dt, ref, L, lr)
    x, y, θ = BigFloat.(state)
    δ, v, dt, L, lr = BigFloat.((δ, v, dt, L, lr))
    offset = ref === :rear ? zero(L) : ref === :cg ? lr : L
    β = ref === :front ? δ : atan(offset * tan(δ), L)
    d = v * cos(β) * dt
    iszero(δ) && return (x + d * cos(θ), y + d * sin(θ), θ)
    R = L / tan(δ)
    ϕ = θ + d / R
    return (x + R * (sin(ϕ) - sin(θ)) + offset * (cos(ϕ) - cos(θ)),
            y - R * (cos(ϕ) - cos(θ)) + offset * (sin(ϕ) - sin(θ)), ϕ)
end

@testset "Analytic constant-input bicycle arcs" begin
    start = (0, 0, 0)
    @test bicycle_step(start, 0, -2, 3) == (-6, 0, 0)
    @test bicycle_step(start, 0.2, 0, 2) == start
    @test bicycle_step(start, -0.3, 4, 0) == start
    quarter = bicycle_step(start, π / 4, π, 1; L=2)
    @test collect(quarter) ≈ [2, 2, π / 2]
    circle = bicycle_step(start, π / 4, 4π, 1; L=2)
    @test collect(circle) ≈ [0, 0, 2π] atol=1e-14
    # Subtracting two cosines in Float64 would give exactly zero.
    @test bicycle_step(start, 1e-14, 2, 1; L=2)[2] ≈ 1e-14 rtol=1e-14

    rng = MersenneTwister(771)
    for ref in (:rear, :cg, :front), δ in (-1.1, -1e-13, 0.0, 0.4, 0.9), _ in 1:12
        state = Tuple(3randn(rng, 3))
        v, dt = 10randn(rng), 3rand(rng)
        L = 1 + 4rand(rng)
        lr = L * rand(rng)
        result = bicycle_step(state, δ, v, dt; ref, L, lr)
        expected = circle_reference(state, δ, v, dt, ref, L, lr)
        @test collect(result) ≈ Float64.(collect(expected)) rtol=5e-14 atol=1e-13
        undo = bicycle_step(result, δ, -v, dt; ref, L, lr)
        @test collect(undo) ≈ collect(state) rtol=1e-13 atol=2e-13
    end

    # The yaw remains representable even when distance * tan(δ) does not.
    for (d, δ) in ((1e308, 1.2), (1e-300, 1e-30))
        turn = bicycle_step(start, δ, d, 1; L=d, lr=0)[3]
        @test turn ≈ tan(δ) rtol=1e-14
        @test bicycle_velocity(0, δ, d; L=d, lr=0)[3] ≈ turn
    end
    # An offset of 0.5 radians would be lost by adding it to 1e20.
    @test bicycle_step((0, 0, 1e20), 0.5, 1, 1; ref=:front)[1] ≈
        Float64(circle_reference((0, 0, 1e20), 0.5, 1, 1, :front, 2.7, 1.5)[1])
end

@testset "Bicycle rollout and numeric contracts" begin
    initial = [1, 2, 0]
    commands = [[0.0, 3, 1], [0.3, 4, 0], [0.4, -2, 0.5]]
    original = deepcopy(commands)
    path = bicycle_rollout(initial, commands; ref=:cg)
    @test path[1:3] == [(1, 2, 0), (4, 2, 0), (4, 2, 0)]
    @test path[4] == bicycle_step(path[3], commands[end]...; ref=:cg)
    @test commands == original && initial == [1, 2, 0]
    @test bicycle_rollout(initial, ()) == [(1, 2, 0)]
    rear, front = get_line_segments_points([0, 8], [0, 0], path)
    @test length(rear) == length(front) == length(path)

    for T in (Float32, Float64, BigFloat)
        control = (T(0.1), T(5), T(0.5))
        @test bicycle_step(initial, control...; L=T(3), lr=T(1)) isa NTuple{3,T}
        @test bicycle_rollout(initial, [control]; L=T(3), lr=T(1)) isa Vector{NTuple{3,T}}
    end
    mixed = bicycle_rollout(initial, ((0f0, 1f0, 1f0), (0.5, big"1.0", 1)))
    @test eltype(mixed) == NTuple{3,BigFloat}

    @test_throws DimensionMismatch bicycle_step([1, 2], 0, 1, 2)
    @test_throws DimensionMismatch bicycle_rollout(initial, [(0, 1)])
    @test_throws ArgumentError bicycle_rollout(initial, []; ref=:invalid)
    @test_throws ArgumentError bicycle_rollout(initial, []; lr=2, L=2)
    @test_throws ArgumentError bicycle_rollout(initial, [(0, 1, -1)])
    @test_throws ArgumentError bicycle_step(initial, 0, 1e308, 2)
    @test_throws ArgumentError bicycle_step(initial, 0, 1e-200, 1e-200)
    @test_throws ArgumentError bicycle_step(initial, 0, 1, 1; L=65536, lr=Float16(1))
    @test_throws ArgumentError bicycle_step(initial, 0, 1, 1; L=2049, lr=Float16(2048))
    @test_throws ArgumentError bicycle_step(initial, 1.2, 1e308, 1; L=0.5, lr=0)
    @test_throws ArgumentError bicycle_step([1e308, 0, 0], 0, 1e308, 1)
    for invalid in (NaN, Inf, -Inf, false, missing, 1im)
        @test_throws ArgumentError bicycle_step((0, invalid, 0), 0, 1, 1)
        @test_throws ArgumentError bicycle_step(initial, invalid, 1, 1)
        @test_throws ArgumentError bicycle_step(initial, 0, invalid, 1)
        @test_throws ArgumentError bicycle_step(initial, 0, 1, invalid)
    end
end
