@testset "XSoma command limits and synchronized imagination" begin
    c = XSoma.CommandCurriculum(initial_scale=0.25,ramp_steps=6,hold_steps=3,stand_probability=0)
    @test isnothing(XSoma.Config().curriculum)
    @test [XSoma.command_scale(c,t) for t in (0,2,4,6,100)] == [0.25,0.5,0.75,1,1]
    @test_throws ArgumentError XSoma.command_scale(c,-1)
    for bad in ((;initial_scale=-1), (;initial_scale=Inf), (;ramp_steps=0),
                (;hold_steps=0), (;hold_steps=2.5), (;stand_probability=1.1),
                (;stand_probability=NaN), (;stand_probability=true))
        @test_throws ArgumentError XSoma.CommandCurriculum(;bad...)
    end
    # An identical RNG stream lets us compare the sampled limits directly.
    early = XSoma.command(MersenneTwister(42),32,c,0)
    final = XSoma.command(MersenneTwister(42),32,c,6)
    @test early[1:3,:] == 0.25f0 .* final[1:3,:]
    @test early[4:5,:] == final[4:5,:]
    @test all(!iszero, eachcol(early[1:3,:]))
    stand = XSoma.CommandCurriculum(stand_probability=1)
    @test iszero(XSoma.command(MersenneTwister(42),32,stand,100)[1:3,:])

    # Stagger two replay starts. Frame 3 switches after one transition,
    # frame 1 after three. Only the first column gets a new initial velocity.
    dt = 0.02f0
    context = Float32[0 0.5; 0 0; 0 0; 1 0.8; 0.1 1.5; 1 1; 1 1]
    saved = copy(context)
    starts = (;context,frame=[3,1])
    plan,n = XSoma._command_plan(MersenneTwister(9),starts,dt,5,c,2)
    @test context == saved
    @test n == 3 && size(plan) == (5,2,5)
    @test maximum(abs,plan[1:3,:,:]) <= 0.5
    @test plan[1:3,1,1] != context[1:3,1]
    @test plan[1:3,1,1] != plan[1:3,1,2] == plan[1:3,1,4] != plan[1:3,1,5]
    @test plan[1:3,2,1] == context[1:3,2] == plan[1:3,2,3] != plan[1:3,2,4]
    for i in 2:5
        @test plan[4:5,:,i] == XSoma.advance(plan[:,:,i-1],dt)[4:5,:]
    end
    @test (plan,n) == XSoma._command_plan(MersenneTwister(9),starts,dt,5,c,2)

    # Legacy mode keeps one velocity per imagined window and resamples
    # the complete first half of each batch, including its gait clock.
    legacy,count = XSoma._command_plan(MersenneTwister(52),starts,dt,5,nothing,3)
    @test count == 0
    @test legacy[:,1,1] == vec(XSoma.command(MersenneTwister(52),1))
    @test legacy[:,2,1] == context[1:5,2]
    @test all(legacy[:,:,i] == XSoma.advance(legacy[:,:,i-1],dt) for i in 2:5)
end

mutable struct CommandEnv
    task::S.GenCoordTask
    x::Vector{Float32}
    stiffness::Vector{Float64}
    damping::Vector{Float64}
    resets::Int
end

S.state(e::CommandEnv) = copy(e.x)
function S.reset!(e::CommandEnv, x::AbstractVector)
    e.x .= x
    e.resets += 1
    return S.state(e)
end
function S.step!(e::CommandEnv, target::AbstractVector)
    e.x[8:36] .= target
    return S.state(e)
end

@testset "XSoma collection switches commands without breaking replay" begin
    tree = S.DifferentiableSkeleton(; parents=vcat(0,ones(Int,29)),
        body_positions=zeros(Float32,3,30), body_quaternions=repeat(Float32[1,0,0,0],1,30),
        joint_bodies=collect(2:30), joint_positions=zeros(Float32,3,29),
        joint_axes=repeat(Float32[0,1,0],1,29), tracked_bodies=collect(1:15))
    task = S.GenCoordTask(29;skeleton=tree)
    envs = [CommandEnv(task,zeros(Float32,71),ones(29),ones(29),0) for _ in 1:2]
    c = XSoma.CommandCurriculum(initial_scale=0,hold_steps=2,ramp_steps=4,stand_probability=0)
    cfg = XSoma.Config(hidden=(8,8),window=2,batch=2,capacity=16,curriculum=c)
    t = XSoma.Trainer(envs,XSoma.Terrain(zeros(Float32,2,2));config=cfg,rng=MersenneTwister(357))
    init = copy(t.commands)
    @test iszero(init[1:3,:])
    info = XSoma.collect!(t,2)
    @test info.elapsed == 2 && info.command_scale == 0.5
    @test info.switches == 2 && info.standing == info.transitions == 4
    @test all(e -> e.resets == 1,envs)
    @test 0 < maximum(abs,t.commands[1:3,:]) <= 0.5
    @test t.commands[4:5,:] == XSoma.advance(XSoma.advance(init,task.dt),task.dt)[4:5,:]
    @test t.previous == t.replay.action[:,3:4] && !iszero(t.previous)
    next = copy(t.commands)
    @test XSoma.collect!(t,1).switches == 0
    @test t.replay.context[1:5,5:6] == next
    @test t.replay.previous_action[:,5:6] == t.replay.action[:,3:4]
    @test S.sequence_pool(t.replay,3) == [1,2]
    envs[1].x[3] = 0.2f0
    tail = XSoma.collect!(t,1)
    @test tail.switches == 1 && tail.falls == 1
    @test tail.elapsed == 4 && tail.command_scale == 1
    @test t.age == [0,4] && [e.resets for e in envs] == [2,1]
    @test iszero(t.previous[:,1]) && !iszero(t.commands[1:3,1])
    @test t.replay.done[7] && !t.replay.done[8]
end
