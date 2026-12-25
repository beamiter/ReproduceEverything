@testset "Whole-body center of mass and centroidal momentum" begin
    # The fixed third link, both offset hinges and the off-diagonal inertias
    # matter even though only the root and fourth body are tracked for reward.
    tree = SM.DifferentiableSkeleton(parents=[0,1,2,1], joint_bodies=[4,2],
        body_positions=[0 0.4 0 -0.2; 0 0.1 0.5 0; 0 0 0.1 -0.3],
        body_quaternions=[1 1 0.5 1; 0 0 -0.5 0; 0 0 0.5 0; 0 0 0.5 0],
        joint_positions=[0.2 0; 0 -0.1; -0.1 0.05], joint_axes=[0 0; 0 1; 1 0],
        tracked_bodies=[1,4])
    task = SM.GenCoordTask(2; skeleton=tree)
    m = NE.Model(task; mass=[3.,2.,0.5,1.5], armature=[0.1,0.2],
        com=[0.1 0 0.3 0; -0.1 0.2 0 0.1; 0 -0.1 0 0.2],
        inertia=repeat([0.3 0.02 0; 0.02 0.4 0.03; 0 0.03 0.5],1,1,4))
    v = [0.6,-0.9,0.4, 0.3,0.7,-0.2, 1.5,-2.2]
    x = [[1.,-2.,0.7]; normalize([1.,0.2,-0.5,0.4]); [0.4,-0.7]; v]
    d = NE.dynamics(m,x)
    c = NE.centroidal(m,x)
    @test c == NE.centroidal(d,v)
    @test c.mass == sum(m.mass)
    @test size(c.jacobian) == (3,8)
    @test size(c.momentum_matrix) == (6,8)

    # Independent sum of body translations, orbital angular momenta and spins.
    # Uses point kinematics and individual inertias, never the mass matrix.
    points = [NE.point_kinematics(d.frames,b,m.com[:,b]) for b in eachindex(m.mass)]
    momenta = [m.mass[b] * (points[b].jacobian * v) for b in eachindex(m.mass)]
    center = sum(m.mass[b] * points[b].position for b in eachindex(m.mass)) / sum(m.mass)
    angular = sum(eachindex(m.mass)) do b
        f = d.frames.bodies[b]
        spin = f.rotation * m.inertia[:,:,b] * f.rotation' * f.omega
        spin + cross(points[b].position - center, momenta[b])
    end
    @test c.position ≈ center atol=1e-13
    @test c.linear_momentum ≈ sum(momenta) atol=1e-13
    @test c.velocity ≈ sum(momenta) / sum(m.mass) atol=1e-13
    @test c.angular_momentum ≈ angular atol=1e-13
    @test c.jacobian ≈ sum(m.mass[b]*points[b].jacobian for b in eachindex(m.mass)) / c.mass
    @test c.momentum_matrix * v ≈ [sum(momenta); angular]
    @test ForwardDiff.jacobian(u -> NE.centroidal(d,u).velocity,v) ≈ c.jacobian
    function momentum(u)
        result = NE.centroidal(d,u)
        return [result.linear_momentum; result.angular_momentum]
    end
    @test ForwardDiff.jacobian(momentum,v) ≈ c.momentum_matrix

    # A point impulse changes momentum by the impulse and its moment about
    # the COM. Internal joint impulses alone preserve both momenta.
    impulse = [-0.4,0.1,0.3]
    p = points[3]
    changed = NE.centroidal(d,v + d.mass \ (p.jacobian' * impulse))
    @test changed.linear_momentum ≈ c.linear_momentum + impulse
    @test changed.angular_momentum ≈ c.angular_momentum + cross(p.position-center,impulse)
    @test momentum(v + d.mass \ [zeros(6); 0.3; 0.1]) ≈ momentum(v)

    # Even with nonzero rates and internal torques, the only external
    # load is uniform gravity, whose net moment about the COM is zero.
    acceleration = d.mass \ ([zeros(6); 3.; -1.] - d.bias)
    omega, q = v[4:6], x[5:7]
    dq = [-dot(omega,q); x[4]*omega + cross(omega,q)] / 2
    dx = [v[1:3]; dq; v[7:8]; acceleration]
    derivative = ForwardDiff.derivative(0.) do t
        out = NE.centroidal(m,x + t * dx)
        [out.position; out.linear_momentum; out.angular_momentum]
    end
    @test derivative[1:3] ≈ c.velocity atol=1e-12
    @test derivative[4:6] ≈ c.mass * m.gravity atol=1e-12
    @test norm(derivative[7:9]) < 1e-12

    shift = [1e9,2e9,-3e9]
    translated = NE.centroidal(m,[x[1:3]+shift; x[4:end]])
    @test translated.position ≈ c.position + shift atol=1e-6
    @test translated.momentum_matrix == c.momentum_matrix
    @test translated.angular_momentum == c.angular_momentum
    @test NE.centroidal(d,v + [shift; zeros(5)]).angular_momentum == c.angular_momentum

    # Cyclically permute world axes by left-multiplying q by (1,1,1,1)/2.
    R = [0 0 1; 1 0 0; 0 1 0]
    Q = [1 -1 -1 -1; 1 1 -1 1; 1 1 1 -1; 1 -1 1 1] / 2
    rotated = NE.centroidal(m,[R*x[1:3]; Q*x[4:7]; x[8:9]; R*v[1:3]; R*v[4:6]; v[7:8]])
    for field in (:position,:velocity,:linear_momentum,:angular_momentum)
        @test getproperty(rotated,field) ≈ R * getproperty(c,field) atol=1e-12
    end
    @test NE.centroidal(m,Float32.(x)).position ≈ center atol=1e-6
    @test_throws DimensionMismatch NE.centroidal(m,x[2:end])
    @test_throws DimensionMismatch NE.centroidal(d,v[2:end])
    @test_throws ArgumentError NE.centroidal(d,fill(NaN,8))
    @test_throws ArgumentError NE.centroidal(m,2*x)
end
