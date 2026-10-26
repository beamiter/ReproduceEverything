# These tests cover the standalone numerical kernels. The active bicycle/
# integration tests remain in bicycle/bicycle_final_test.jl.
@testset "Bicycle kinematics" begin
    for θ in (-0.7, 0.0, 1.2), δ in (-0.5, 0.0, 0.5), v in (-3.0, 0.0, 8.0)
        L, lr = 2.7, 1.5
        β = atan(lr / L * tan(δ))
        expected = (v * cos(θ + β), v * sin(θ + β), v * cos(β) * tan(δ) / L)
        @test collect(bicycle_velocity(θ, δ, v; ref=:cg, L, lr)) ≈ collect(expected)
        rear = bicycle_velocity(θ, δ, v; ref=:rear, L, lr)
        @test collect(rear) ≈ [v * cos(θ), v * sin(θ), v * tan(δ) / L]
        front = bicycle_velocity(θ, δ, v; ref=:front, L, lr)
        @test collect(front) ≈ [v * cos(θ + δ), v * sin(θ + δ), v * sin(δ) / L]
    end
    @test_throws ArgumentError bicycle_velocity(0, 0, 1; ref=:invalid)
    @test_throws ArgumentError bicycle_velocity(0, 0, 1; L=0)
    @test_throws ArgumentError bicycle_velocity(0, 0, 1; lr=-1)
    @test_throws ArgumentError bicycle_velocity(0, 0, 1; lr=2.7)
    @test_throws ArgumentError bicycle_velocity(Inf, 0, 1)
end

@testset "Ellipse residual and analytic gradient" begin
    @test ellipse_value(0., 0., 0., 0., 2., 1., 0.) == 1
    @test ellipse_value(2., 0., 0., 0., 2., 1., 0.) == 0
    @test ellipse_value(3., 0., 0., 0., 2., 1., 0.) < 0
    @test ellipse_value(0f0, 0f0, 0f0, 0f0, 2f0, 1f0, 0f0) isa Float32
    @test_throws ArgumentError ellipse_value(0., 0., 0., 0., 0., 1., 0.)
    @test_throws ArgumentError ellipse_gradient(0., 0., 0., 0., 1., -1., 0.)
    for invalid in (Inf, -Inf, NaN)
        @test_throws ArgumentError ellipse_value(invalid, 0., 0., 0., 1., 1., 0.)
        @test_throws ArgumentError ellipse_gradient(0., 0., 0., 0., 1., 1., invalid)
    end
    @test ellipse_value(typemax(Int), 0, -typemax(Int), 0, 1e19, 1, 0) ≈
        1 - (2 * Float64(typemax(Int)) / 1e19)^2
    @test ellipse_value(Int64(2)^54 + 1, 0, Int64(2)^54, 0, 1, 1, 0) == 0
    @test ellipse_value((Int64(2)^54 + 1)//3, 0, Int64(2)^54//3, 0, 1, 1, 0) ≈ 8/9
    @test ellipse_value(UInt64(2)^54 + 1, 0, Int64(2)^54, 0, 1, 1, 0) == 0
    @test ellipse_value(-1, 0, UInt64(1), 0, 1, 1, 0) == -3
    @test ellipse_value(typemax(UInt64), 0, -1, 0, Float64(big(2)^64), 1, 0) == 0
    @test collect(ellipse_gradient(1e200, 0., 0., 0., 1e200, 1., 0.)) ≈ [-2e-200, 0.] rtol=1e-14
    @test collect(ellipse_gradient(1e-200, 0., 0., 0., 1e-200, 1., 0.)) ≈ [-2e200, 0.] rtol=1e-14
    @test collect(ellipse_gradient(1e308, 0., 0., 0., 1.1, 1., 0.)) ≈ [-1.652892561983471e308, 0.] rtol=1e-14
    @test first(ellipse_gradient(2nextfloat(0.0), 0., 0., 0., 2., 1., 0.)) == -nextfloat(0.0)
    for ψ in (-0.9, 0., 0.7), a in (0.5, 2., 3.), b in (0.3, 1., 4.)
        x, y, xc, yc, h = 0.8, -0.4, -0.2, 0.3, 1e-6
        gx, gy = ellipse_gradient(x, y, xc, yc, a, b, ψ)
        fx = (ellipse_value(x+h, y, xc, yc, a, b, ψ) - ellipse_value(x-h, y, xc, yc, a, b, ψ)) / (2h)
        fy = (ellipse_value(x, y+h, xc, yc, a, b, ψ) - ellipse_value(x, y-h, xc, yc, a, b, ψ)) / (2h)
        @test gx ≈ fx atol=1e-7 rtol=1e-7
        @test gy ≈ fy atol=1e-7 rtol=1e-7
    end
end
