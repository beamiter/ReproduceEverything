@testset "Projected contact impulses and physical hinge stops" begin
    tree = SM.DifferentiableSkeleton(parents=[0,1], body_positions=zeros(3,2),
        body_quaternions=[1 1; 0 0; 0 0; 0 0], joint_bodies=[2],
        joint_positions=zeros(3,1), joint_axes=reshape([0,1,0], 3, 1))
    task = SM.GenCoordTask(1; skeleton=tree)
    origin = NE.ContactPoint(1, zeros(3))
    unit = Matrix{Float64}(I, 7, 7)
    function robot(; points=[origin], friction=0.5, cfm=0.0, kwargs...)
        NE.Model(task; mass=ones(2), inertia=repeat(Matrix{Float64}(I,3,3),1,1,2),
            contacts=points, contact=NE.ContactConfig(; friction, cfm, kwargs...),
            lower=[-0.5], upper=[0.5])
    end
    ground = robot()
    state(z=0.0, q=0.0) = [0, 0, z, 1, 0, 0, 0, q, zeros(7)...]
    function solve(v; model=ground, x=state(), inverse=unit, h=0.1)
        frames = NE.dynamics(model, x).frames
        NE.contact_velocity(model, x, frames, v, inverse, h)
    end

    @testset "Contact configuration" begin
        @test_throws ArgumentError NE.ContactPoint(0, zeros(3))
        @test_throws DimensionMismatch NE.ContactPoint(1, zeros(2))
        @test_throws ArgumentError NE.ContactPoint(1, [NaN, 0, 0])
        @test_throws ArgumentError NE.ContactPoint(1, zeros(3); radius=-1)
        for bad in ((; ground=NaN), (; friction=-1), (; erp=1.1), (; cfm=-1),
                    (; iterations=0), (; iterations=true))
            @test_throws ArgumentError NE.ContactConfig(; bad...)
        end
        @test_throws ArgumentError solve(zeros(7); h=0)
        @test_throws DimensionMismatch solve(zeros(6))
    end

    sliding = [3.,4.,-2.,0,0,0,0]
    down = [0.,0,-2,0,0,0,0]
    @testset "Friction disk, separation, impact prediction and softness" begin
        # Unit inverse mass, normal impulse 2. The tangential impulse must
        # have length 1, not a separate unit allowance on each axis.
        post = solve(sliding)
        @test post ≈ [2.4,3.2,0,0,0,0,0]
        @test sliding == [3.,4.,-2.,0,0,0,0]
        @test norm(post) < norm(sliding)
        @test solve([0.3,0.4,-2,0,0,0,0]) ≈ zeros(7) atol=1e-14
        @test solve(sliding; model=robot(friction=0)) == [3,4,0,0,0,0,0]
        @test solve(-sliding) == -sliding
        @test solve(sliding; x=state(0.21)) == sliding
        @test solve(sliding; x=state(0.1)) ≈ [2.7,3.6,-1,0,0,0,0]

        elevated = robot(points=[NE.ContactPoint(1,(0,0,0); radius=0.125)], ground=0.5)
        @test solve(zeros(7); model=elevated, x=state(0.5))[3] ≈ 0.25
        @test solve(-sliding; model=elevated, x=state(0.5)) == -sliding
        # Wnn = cfm = 1/2, so a 2 N s impulse leaves 1 m/s downward.
        @test solve(down; model=robot(cfm=0.5), inverse=unit/2)[3] ≈ -1
    end

    @testset "Point torques and coupled impulses" begin
        points = [NE.ContactPoint(1, (a,0,0)) for a in (0.5,-0.5)]
        pair = robot(; points, friction=0, iterations=32)
        drop = down/2
        # W = [1.25 .75; .75 1.25]. One sweep gives impulses .8 and .32.
        once = robot(; points, friction=0, iterations=1)
        @test solve(drop; model=once)[[3,5]] ≈ [0.12,-0.24]
        @test solve(drop; model=pair) ≈ zeros(7) atol=1e-12
        # Root translation alone would miss this impending impact.
        rotating = [0.,0,0,0,3,0,0]
        @test solve(rotating; model=pair, x=state(0.1))[[3,5]] ≈ [0.4,2.8]
    end

    @testset "Hinge limits couple to the rest of the tree" begin
        coupled = copy(unit)
        coupled[1,7] = coupled[7,1] = 0.5
        for side in (-1,1)
            outbound = [0.,0,0,0,0,0,3side]
            x = state(1.0,0.4side)
            @test solve(outbound; x, inverse=coupled)[[1,7]] ≈ [-side,side]
            @test solve(-outbound; x) == -outbound
            @test solve(zeros(7); x=state(1.0,0.6side))[7] ≈ -0.2side
        end
        # A lower stop impulse pushes the root down, requiring a second
        # ground sweep even though the free root velocity is zero.
        coupled = copy(unit)
        coupled[3,7] = coupled[7,3] = -0.5
        v = [0.,0,0,0,0,0,-2]
        @test solve(v; x=state(0.0,-0.5), inverse=coupled, model=robot(iterations=32)) ≈
            zeros(7) atol=1e-12
    end

    @testset "Analytic derivatives inside individual contact regimes" begin
        # Sliding law vt' = vt + mu * vn * vt / norm(vt).
        jac = ForwardDiff.jacobian(solve, sliding)
        @test jac[1:3,1:3] ≈ [0.872 0.096 0.3; 0.096 0.928 0.4; 0 0 0]
        sticking = ForwardDiff.jacobian(solve, down)
        @test all(isfinite, sticking)
        @test iszero(sticking[1:3,:])
        @test ForwardDiff.jacobian(solve, -sliding) == unit
        height(z) = solve(down; x=state(z))[3]
        @test ForwardDiff.derivative(height, -0.1) ≈ -2
        @test ForwardDiff.derivative(height, 0.1) ≈ -10
        @test ForwardDiff.derivative(height, 0.3) == 0
        soft = robot(cfm=0.5)
        response(w) = solve(down; model=soft, inverse=unit*w)[3]
        @test ForwardDiff.derivative(response, 0.5) ≈ 1
        hinge(q) = solve([0.,0,0,0,0,0,2]; x=state(1.0,q))[7]
        @test ForwardDiff.derivative(hinge, 0.4) ≈ -10
        @test ForwardDiff.derivative(hinge, 0.6) ≈ -2

        # At equality the selected one-sided derivative must be independent
        # of the signs of seed partials and of ForwardDiff chunk size.
        edge = [1.,0,-2,0,0,0,5]  # friction disk and upper hinge boundary
        single = ForwardDiff.JacobianConfig(solve, edge, ForwardDiff.Chunk{1}())
        tied = ForwardDiff.jacobian(solve, edge, single)
        @test tied == ForwardDiff.jacobian(solve, edge)
        @test iszero(tied[1:3,:]) && tied[7,7] == 1
        @test ForwardDiff.jacobian(v -> solve(-v), zeros(7)) == -unit
    end
end
