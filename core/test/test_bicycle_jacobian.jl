# Differentiate the independent circle construction, using high precision to
# resolve the small differences across δ=0 and the nearly straight arc.
function reference_derivative(inputs, i, ref, L, lr)
    h = BigFloat(2)^(-64)
    function displaced(offset)
        p = BigFloat.(collect(inputs))
        p[i] += offset
        return collect(circle_reference(p[1:3], p[4], p[5], p[6], ref, L, lr))
    end
    return (displaced(h) .- displaced(-h)) ./ (2h)
end

@testset "Analytic bicycle Jacobians against independent circle differences" begin
    rng = MersenneTwister(801)
    for ref in (:rear, :cg, :front), δ in (-1.2, -1e-12, 0.0, 0.7), v in (-5.0, 0.0, 3.0)
        state = Tuple(randn(rng, 3))
        dt, L, lr = 0.2 + rand(rng), 2 + rand(rng), rand(rng)
        (; next, A, B) = bicycle_step_jacobian(state, δ, v, dt; ref, L, lr)
        @test next == bicycle_step(state, δ, v, dt; ref, L, lr)
        J = [A B]
        for i in 1:6
            expected = reference_derivative((state..., δ, v, dt), i, ref, L, lr)
            @test J[:, i] ≈ Float64.(expected) rtol=2e-13 atol=1e-14
        end
    end
end

@testset "Straight, stationary and composed bicycle Jacobians" begin
    pose = (0, 0, 0)
    # At θ=0 the x derivative includes two terms of order δ. Dropping the
    # derivative of sin(h)/h would lose a quarter of the leading coefficient.
    for T in (Float32, Float64, BigFloat)
        δ = eps(T)
        (; A, B) = bicycle_step_jacobian(pose, δ, T(4), T(1); L=T(2), lr=T(1))
        @test A isa Matrix{T} && B isa Matrix{T}
        @test B[1, 1] ≈ -16δ / 3 rtol=8eps(T)
        @test B[2, 1] ≈ T(4) rtol=8eps(T)
    end
    for speed in Float16[0, 1e-3]
        δ = Float16(π / 2)
        (; B) = bicycle_step_jacobian(pose, δ, speed, 1; L=2, lr=1)
        @test B isa Matrix{Float16} && all(isfinite, B)
        @test B[3, 1] ≈ speed / (2 * cos(Float32(δ))^2) rtol=2eps(Float16)
    end
    # Displacements must be computed directly, even when adding them to
    # the absolute position would round them away.
    far = bicycle_step_jacobian((1e20, -1e20, 0), 0, 3, 1)
    @test far.A == [1 0 0; 0 1 3; 0 0 1]
    for ref in (:rear, :cg, :front)
        initial = (0.1, -0.3, 0.5)
        δ, v = 0.4, -3.0
        zero_step = bicycle_step_jacobian(initial, δ, v, 0; ref)
        @test zero_step.A == [1 0 0; 0 1 0; 0 0 1]
        @test iszero(zero_step.B[:, 1:2])
        @test zero_step.B[:, 3] ≈ collect(bicycle_velocity(initial[3], δ, v; ref))

        # Split a constant control and propagate sensitivities by the chain rule.
        first = bicycle_step_jacobian(initial, δ, v, 0.3; ref)
        last = bicycle_step_jacobian(first.next, δ, v, 0.7; ref)
        whole = bicycle_step_jacobian(initial, δ, v, 1.0; ref)
        @test whole.A ≈ last.A * first.A
        @test whole.B[:, 1:2] ≈ last.A * first.B[:, 1:2] + last.B[:, 1:2]
        @test whole.B[:, 3] ≈ 0.3 * last.A * first.B[:, 3] + 0.7 * last.B[:, 3]
    end
    @test_throws ArgumentError bicycle_step_jacobian(pose, 0, 1, -1)
    @test_throws ArgumentError bicycle_step_jacobian(pose, 0, 1, 0; ref=:unknown)
    @test_throws ArgumentError bicycle_step_jacobian(pose, NaN, 1, 0)
    @test_throws ArgumentError bicycle_step_jacobian(pose, 0, 1e200, 1)
end
