using Test, LinearAlgebra
include("../src/ParallelAnkle.jl")
using .ParallelAnkle
@testset "G1 parallel ankle" begin
    g=g1_geometry()
    @test g.lengths == [0.15714,0.221671]
    for p in range(-0.65,0.35;length=11), r in range(-0.2,0.2;length=9)
        q=[p,r]; m=inverse_kinematics(g,q)
        @test maximum(abs,residual(g,q,m)) < 1e-12
        @test forward_kinematics(g,m;seed=q+[0.005,-0.004]) ≈ q atol=1e-7
        j=transmission(g,q,m); h=1e-6
        fd=hcat(((inverse_kinematics(g,q+h*[k==1,k==2];seed=m)-inverse_kinematics(g,q-h*[k==1,k==2];seed=m))/(2h) for k in 1:2)...)
        @test j ≈ fd atol=1e-6
        v=[0.3,-0.2]; tau=[2.,-3.]
        @test dot(ankle_torque(g,q,tau),v) ≈ dot(tau,motor_velocity(g,q,v))
        @test minimum(eigvals(Symmetric(reflected_inertia(g,q)))) >= -1e-12
    end
    @test maximum(abs,residual(g,[0.,0.],inverse_kinematics(g,[0.,0.];seed=[100.,100.]))) < 1e-12
    @test mechanical_limits([0.,0.])
    @test !mechanical_limits([0.52,0.26])
    @test_throws ArgumentError inverse_kinematics(g,[NaN,0.])
    @test_throws ArgumentError transmission(g,[0.3,0.2],[0.,0.])
    @test occursin("<svg",svg_view(g,[0.,0.]))
end

@testset "Forward solve iteration budget and tolerances" begin
    g=g1_geometry(); q=[0.2,-0.1]; m=inverse_kinematics(g,q)
    # This problem converges on its second update.
    solved=forward_kinematics(g,m; seed=q+[0.005,-0.004],iterations=2)
    @test maximum(abs,residual(g,solved,m)) < 1e-10
    @test solved ≈ q atol=1e-7
    @test forward_kinematics(g,m;seed=q,iterations=0) == q
    @test_throws ErrorException forward_kinematics(g,m;seed=[0.,0.],iterations=0)
    @test_throws ErrorException forward_kinematics(g,m;seed=q+[0.005,-0.004],iterations=1)
    for tolerance in (Inf,NaN,0.,-1.)
        @test_throws ArgumentError forward_kinematics(g,m;tolerance)
        @test_throws ArgumentError transmission(g,q,m;tolerance)
    end
    for iterations in (-1,1.5,true)
        @test_throws ArgumentError forward_kinematics(g,m;iterations)
    end
end

include("trajectory.jl")
include("acceleration.jl")
