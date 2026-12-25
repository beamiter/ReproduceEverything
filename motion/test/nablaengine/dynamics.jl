@testset "Floating root and offset hinge" begin
    tree = SM.DifferentiableSkeleton(parents=[0,1], body_positions=zeros(3,2),
        body_quaternions=[1 1; 0 0; 0 0; 0 0], joint_bodies=[2],
        joint_positions=reshape([0.5,0,0],3,1), joint_axes=reshape([0,0,1],3,1))
    task = SM.GenCoordTask(1; skeleton=tree)
    # Hinge at x=0.5, child COM at x=1. Root inertia is asymmetric.
    inertia = cat(Diagonal([2.,3.,4.]), Diagonal([2.,2.,2.]); dims=3)
    model = NE.Model(task; mass=[2.,3.], com=[0 1; 0 0; 0 0], inertia, armature=[0.1])
    x = zeros(15)
    x[4] = 1
    d = NE.dynamics(model, x)
    @test issymmetric(d.mass) && isposdef(d.mass)
    @test d.mass[[2,6,7],[2,6,7]] ≈ [5 3 1.5; 3 9 3.5; 1.5 3.5 2.85]
    @test d.bias ≈ [0,0,5*9.81,0,-3*9.81,0,0]
    @test d.mass \ (-d.bias) ≈ [model.gravity; zeros(4)]
    @test_throws DimensionMismatch NE.dynamics(model, x[1:end-1])

    x[8] = pi/2
    d = NE.dynamics(model, x)
    point = NE.point_kinematics(d.frames, 2, [1,0,0])
    @test point.position ≈ [0.5,0.5,0]
    @test point.jacobian[:,7] ≈ [-0.5,0,0]
    @test norm(NE.point_kinematics(d.frames,2,[0.5,0,0]).jacobian[:,7]) < 1e-14
    @test d.mass \ (-d.bias) ≈ [model.gravity; zeros(4)]

    # Root spins at 2 rad/s; child spins at 5. The two half-metre arms
    # are orthogonal, so centripetal accelerations have separate components.
    x[14:15] .= [2,3]
    spin = NE.dynamics(model, x)
    @test spin.bias[1:3] ≈ [-3*2^2/2, -3*5^2/2, 5*9.81]
    x[12:15] .= [1,2,3,0]
    # Put the child COM on the root, leaving only ω × Iω at the base.
    x[8] = pi
    @test NE.dynamics(model, x).bias[4:6] ≈ [6,-6,2]
end

@testset "Branched tree, fixed links and arbitrary joint order" begin
    tree = SM.DifferentiableSkeleton(parents=[0,1,2,3,1], joint_bodies=[4,2,5],
        body_positions=[0 1 0 0 0; 0 0 1 1 0; 0 0 0 0 1],
        body_quaternions=[1 1 0.5 1 1; 0 0 0.5 0 0; 0 0 0.5 0 0; 0 0 0.5 0 0],
        joint_positions=[0.5 0 0; 0 0.25 0; 0 0 0.25],
        joint_axes=[1 0 0; 0 0 1; 0 1 0], tracked_bodies=[1,4])
    task = SM.GenCoordTask(3; skeleton=tree)
    model = NE.Model(task; mass=collect(1.:5.), com=fill(0.25,3,5),
        inertia=repeat(Diagonal([2.,3.,4.]),1,1,5), armature=[0.1,0.2,0.3],
        gravity=[-0.1,0.2,-9.8])
    v = [0.2,0.1,-0.2,0.4,-0.5,0.3,0.5,-1.2,1.1]
    x = [1.0,2,3,0.5,-0.5,0.5,0.5,0.3,-0.9,0.7,v...]
    d = NE.dynamics(model, x)
    @test isposdef(d.mass)
    @test !iszero(d.mass[7,8])
    @test iszero(d.mass[7,9]) && iszero(d.mass[8,9])
    @test d.mass[1,1] == 15
    shifted = copy(x)
    shifted[1:3] .+= 1e9
    @test NE.dynamics(model, shifted).mass == d.mass
    @test NE.dynamics(model, shifted).bias == d.bias

    p = [0.1,-0.5,0.3]
    pt = NE.point_kinematics(d.frames, 4, p)
    @test iszero(pt.jacobian[:,9])
    motion = NE.point_motion(d.frames, 4, p, v)
    @test motion.position == pt.position
    @test motion.velocity ≈ pt.jacobian * v
    @test ForwardDiff.jacobian(u -> NE.point_motion(d.frames,4,p,u).velocity, v) ≈ pt.jacobian

    # Advance with constant world and joint velocities. The quaternion
    # tangent is a left multiplication by [0, ω/2].
    w, q = v[4:6], x[5:7]
    dq = [-dot(w,q); x[4]*w + cross(w,q)] / 2
    function along(t)
        y = [x[1:3] + t*v[1:3]; normalize(x[4:7] + t*dq); x[8:10] + t*v[7:9]; v]
        state = NE.dynamics(model, y)
        pos = NE.point_kinematics(state.frames, 4, p).position
        potential = -sum(model.mass[b] * dot(model.gravity,
            NE.point_kinematics(state.frames,b,model.com[:,b]).position) for b in 1:5)
        energy = potential + dot(v, state.mass * v)/2
        return [pos; energy; vec(state.mass); state.bias]
    end
    h = 1e-5
    numerical = (along(h) - along(-h)) / (2h)
    @test numerical[1:3] ≈ motion.velocity atol=1e-8
    @test numerical[4] ≈ dot(v, d.bias) atol=1e-7
    @test ForwardDiff.derivative(along, 0.0) ≈ numerical rtol=1e-8
end
