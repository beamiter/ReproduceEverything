@testset "Standing G1 feedback in arbitrary joint order" begin
    names = sort!(collect(NablaEngine._G1_JOINT_NAMES))
    task = S.GenCoordTask(29; dt=1f0/60, neutral_position=S._g1_neutral.(names))
    head = M.G1Balance(task,names)
    @test_throws ArgumentError M.G1Balance(task,nothing)
    @test_throws ArgumentError M.G1Balance(task,fill(first(names),29))
    @test_throws ArgumentError M.G1Balance(S.GenCoordTask(2),names)
    id(j) = only(findall(==(j * "_joint"),names))
    ankle, shoulder = id("left_ankle_pitch"), id("right_shoulder_pitch")
    x = zeros(Float32,71,2)
    x[3:4,:] .= 1
    x[8:36,:] .= task.neutral_position
    f = S.state_features(task,x)
    refs = repeat(x,1,1,2)
    g = S.actor_goal(task,x,refs)
    base = M.balance_target(head,f,g)
    @test base[:,1] ≈ task.neutral_position + head.bias
    f[2,1] = 0.01f0
    g[shoulder,2] -= 0.1f0
    y = M.balance_target(head,f,g)
    @test y[ankle,1] > base[ankle,1]
    @test y[ankle,2] > base[ankle,2]
    @test y[:,1:1] ≈ M.balance_target(head,f[:,1:1],g[:,1:1])
    @test y[shoulder,1] == base[shoulder,1]
    @test maximum(abs,M.balance_target(head,1000f0 .* f,g) - g[1:29,:]) <= 0.400001f0
    # Shuffle both angle and velocity blocks, leaving root observations in place.
    p = randperm(MersenneTwister(330),29)
    shuffled = S.GenCoordTask(29; dt=task.dt, neutral_position=task.neutral_position[p])
    shuffled_head = M.G1Balance(shuffled,names[p])
    @test M.balance_target(shuffled_head,f[[1:10;10 .+ p;39 .+ p],:],
                           g[[p;29 .+ p],:]) ≈ y[p,:]

    # A later ankle correction must see a perturbation in the preceding hip
    # angle as well as in the current reference's shoulder angle.
    df,dg = Zygote.gradient((a,b) -> sum(M.balance_target(head,a,b)[ankle,:]),f,g)
    hip = id("left_hip_pitch")
    @test all(df[10+hip,:] .> 0) && all(dg[shoulder,:] .< 0)
    @test all(df[2,:] .≈ head.feedback[ankle,2])
    @test all(iszero,dg[59:end,:])

    # Tracker construction needs only the reset interface of the test stream.
    lib = S.MotionLibrary([repeat(x,1,8)])
    cfg = S.TrainingConfig(actor_hidden=(8,),wm_hidden=(8,),critic_hidden=(8,),
        latent_dim=4,goal_frames=2,goal_stride=1,replay_capacity=64)
    stream() = Spring(task,copy(x[:,1]))
    tracker = M.Tracker(M.NablaMimic(),[stream()],lib;config=cfg,joint_names=names)
    original = M.deploy(tracker)
    raw = M.policy_action(original,task,x,refs)
    balanced = M.with_balance(original,task,names)
    @test balanced.head isa M.G1Balance && original.head isa M.Residual
    @test balanced.base !== original.base
    @test_throws ArgumentError M.Tracker(M.XMimic(),[stream()],lib;config=cfg,
                                         joint_names=names,balance=true)
    direct = M.Tracker(M.NablaMimic(),[stream()],lib;config=cfg,joint_names=names,balance=true)
    a = M.policy_action(balanced,task,x,refs)
    @test a != raw
    @test M.policy_action(M.deploy(direct),task,x,refs) == a
    @test M.policy_action(original,task,x,refs) == raw
    mktempdir() do dir
        loaded = M.load_policy(M.save_policy(joinpath(dir,"balanced.jls"),balanced))
        @test loaded.head isa M.G1Balance
        @test M.policy_action(loaded,task,x,refs) == a
        off = M.with_balance(loaded,task,names; enabled=false)
        @test off.head isa M.Residual
        @test M.policy_action(off,task,x,refs) == raw
        @test M.policy_action(M.with_balance(off,task,names),task,x,refs) == a
    end
end
