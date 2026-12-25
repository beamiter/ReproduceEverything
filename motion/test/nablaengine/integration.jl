function hinge_model(; decimation=3, contacts=NE.ContactPoint[], kwargs...)
    tree = SM.DifferentiableSkeleton(parents=[0,1], body_positions=zeros(3,2),
        body_quaternions=[1 1; 0 0; 0 0; 0 0], joint_bodies=[2],
        joint_positions=zeros(3,1), joint_axes=reshape([0,1,0],3,1))
    task = SM.GenCoordTask(1; dt=0.015f0, decimation, skeleton=tree)
    inertia = repeat(Matrix{Float64}(I,3,3),1,1,2)
    return NE.Model(task; mass=[2.,1.], inertia, contacts, stiffness=[10.], damping=[0.5],
                    effort_limit=[2.], kwargs...)
end

@testset "Semi-implicit free flight, angular momentum and isolated streams" begin
    m = hinge_model()
    @test_throws ArgumentError hinge_model(mass=[1.,0.])
    @test_throws ArgumentError hinge_model(inertia=zeros(3,3,2))
    @test_throws ArgumentError hinge_model(contacts=[NE.ContactPoint(3,zeros(3))])
    @test_throws DimensionMismatch hinge_model(armature=zeros(2))
    @test_throws ArgumentError hinge_model(lower=[0.1],upper=[0.1])
    x = zeros(15)
    x[3:4] .= (2,1)
    dt, count = Float64(m.task.dt), m.task.decimation
    y = NE.transition(m,x,[0.1])
    @test y[11] ≈ -9.81dt
    @test y[3] ≈ 2 - 9.81dt^2 * (count+1)/(2count)
    @test y[15] > 0 && y[13] < 0
    @test 2y[13] + y[15] ≈ 0 atol=1e-12
    @test norm(y[4:7]) ≈ 1
    @test NE.transition(m,x,[0.5]) == NE.transition(m,x,[100.0])
    x[4:7] .= [0,1,0,0]
    x[13] = 2
    @test NE.transition(m,x,[0.])[4:7] ≈ [0,cos(dt),0,-sin(dt)] atol=1e-10
    a, b = NE.Env(m), NE.Env(m)
    SM.reset!(a,x)
    s = SM.step!(a,[0f0])
    @test SM.simulation_time(a) == dt && SM.simulation_time(b) == 0
    @test s == SM.state(a) == Float32.(NE.transition(m,x,[0.]))
    fill!(s,0)
    @test !iszero(SM.state(a))
    @test_throws ArgumentError SM.reset!(a,zeros(15))
    @test_throws DimensionMismatch SM.step!(a,zeros(2))
    @test_throws ArgumentError SM.step!(a,[Inf])
    @test SM.simulation_time(a) == dt
    @test SM.reset!(a,2x)[4:7] == Float32.(x[4:7])
    @test iszero(SM.simulation_time(a))
end

@testset "Discrete adjoint through coupled dynamics, projection and actuator saturation" begin
    rng = MersenneTwister(403)
    m = hinge_model(contacts=[NE.ContactPoint(2,[0.08,0,-0.25])],
        com=[0 0.08; 0 0; 0 -0.1], lower=[-0.5], upper=[0.5])
    x = zeros(15)
    x[3:4] .= (0.245,1)
    x[9:11] .= [0.9,0.4,-0.6]
    for (z,angle,rate,u) in ((0.245,0.,0.,[0.08]), (1.,0.495,0.8,[0.5]),
                              (1.,0.,0.,[1.]), (1.,0.,0.,[0.]))
        x[3], x[8], x[15] = z,angle,rate
        w = randn(rng,15)
        dx,du = NE.step_vjp(m,x,u,w)
        @test isfinite(norm(dx)) && isfinite(norm(du))
        @test dot(x[4:7],dx[4:7]) ≈ 0 atol=1e-10
        f(a,b) = dot(w,NE.transition(m,a,b))
        gx,gu = Zygote.gradient(f,x,u)
        @test gx ≈ dx && gu ≈ du
        # Differentiate the full composition independently using symmetric
        # perturbations, away from branch switches. All 16 coordinates.
        numerical = map(eachindex([x;u])) do i
            v = zeros(16)
            v[i] = 1e-6
            (f(x+v[1:15],u+v[16:16])-f(x-v[1:15],u-v[16:16]))/2e-6
        end
        @test [dx;du] ≈ numerical rtol=5e-7 atol=1e-8
        u[1] == 1 && @test iszero(du)
    end
    @test_throws DimensionMismatch NE.step_vjp(m,x,[0.],zeros(1))
    @test_throws ArgumentError NE.step_vjp(m,x,[0.],fill(NaN,15))
end

module NativeCLI
include("../../scripts/mimic.jl")
end

@testset "NablaMimic native path, batch independence and training" begin
    args = ["nablamimic","robot.xml","60","3","out","example.npz"]
    @test NativeCLI.tracking_options(args).engine == "mujoco"
    @test !NativeCLI.tracking_options(args).balance
    @test NativeCLI.tracking_options(["--g1-balance",args...]).balance
    @test_throws "requires nablamimic" NativeCLI.main(["--g1-balance","xmimic",args[2:end]...])
    @test NativeCLI.tracking_options(["--engine","native",args...]).engine == "native"
    @test_throws ErrorException NativeCLI.tracking_options(["--engine","unsupported"])
    @test_throws ErrorException NativeCLI.tracking_options(["--engine","native","--engine","native"])
    @test_throws "requires nablamimic" NativeCLI.main(["--engine","native","xmimic",args[2:end]...])
    m = hinge_model(;decimation=2)
    envs = [NE.Env(m) for _ in 1:2]
    clip = zeros(Float32,15,33)
    clip[3:4,:] .= 1
    clip[8,:] .= range(0,0.15f0; length=33)
    x, u = clip[:,1:2], Float32[0.05 -0.02]
    original = copy(x)
    seed = reshape(Float32.(1:30),15,2)
    loss(x,u,eps) = sum(seed .* Mimic.physics_step(envs,x,u,eps))
    dx,du = Zygote.gradient((x,u) -> loss(x,u,0.1f0),x,u)
    @test (dx,du) == Zygote.gradient((x,u) -> loss(x,u,1f-8),x,u)
    for i in 1:2
        gx,gu = NE.step_vjp(m,x[:,i],u[:,i],seed[:,i])
        @test dx[:,i] == Float32.(gx)
        @test du[:,i] == Float32.(gu)
    end
    @test all(iszero,SM.simulation_time.(envs)) && x == original
    @test_throws DimensionMismatch Mimic.physics_step(envs,x[:,1:1],u,0.1)
    cfg = SM.TrainingConfig(wm_hidden=(8,),actor_hidden=(8,),critic_hidden=(8,),
        goal_frames=2,goal_stride=1,latent_dim=4,horizon=2,wm_steps=2,actor_batch=2,
        critic_epochs=1,critic_minibatches=1,replay_capacity=64)
    t = Mimic.Tracker(Mimic.NablaMimic(),[NE.Env(m)],SM.MotionLibrary([clip]);config=cfg)
    Mimic.collect!(t,8)
    @test_throws ArgumentError Mimic.nabla_iteration!(t,[envs[1],envs[1]])
    before = deepcopy(t.core.policy.parameters)
    result = Mimic.nabla_iteration!(t,envs;collect_steps=4)
    @test isfinite(result.gradient_rms) && result.gradient_rms > 0
    @test result.target_rms ≈ 0.02f0 atol=1e-6
    @test all(isfinite,result.losses) && length(result.losses) == 4
    @test isfinite(result.critic_loss) && before != t.core.policy.parameters
    @test t.iteration == 1 && t.world_opt.step == 0
    @test all(iszero,SM.simulation_time.(envs))
end
