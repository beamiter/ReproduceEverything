function maddpg_fixture()
    actor() = Dense(zeros(Float32,1,1),false)
    critics = (Dense(Float32[1 2 4],false),Dense(Float32[-2 1 -2],false))
    return (actors=(actor(),actor()),critics=critics)
end

@testset "MADDPG decentralized action and centralized bootstrap" begin
    target = maddpg_fixture()
    target.actors[1].weight .= atanh(0.5f0)
    target.actors[2].weight .= atanh(-0.25f0)
    x = (Float32[1 -1 NaN],Float32[1 1 NaN])
    s = Float32[2 -1 NaN]
    r = Float32[1 2 3; 4 5 6]
    flags = [false,false,true]
    # The target actors produce (0.5,-0.25) and (-0.5,-0.25).
    # Q1 = s+2u+4v, Q2 = -2s+u-2v, one reward per agent.
    y = maddpg_targets(target,r,x,s,flags;discount=0.5)
    @test y ≈ Float32[2 0.5 3; 2.5 6 6]
    @test maddpg_targets(target,r,x,s,trues(3)) == r
    @test maddpg_targets(target,r,x,s,falses(3);discount=0) == r
    @test_throws ArgumentError maddpg_targets(target,r,x,s,falses(3))
    @test_throws ArgumentError maddpg_targets(target,r,x,s,[false,2,true])
    @test_throws ArgumentError maddpg_targets(target,r,x,s,flags;discount=-1)
    @test_throws DimensionMismatch maddpg_targets(target,r[1:1,:],x,s,flags)
    @test_throws DimensionMismatch maddpg_targets(target,r,x,s,[false,true])
    # Different observation and action widths are allowed.
    actors = (target.actors[1],Dense(Float32[1 0; 0 -1],false))
    obs = (Float32[1 -1],Float32[1 2; 2 3])
    u,v = maddpg_actions(actors,obs)
    @test u ≈ Float32[0.5 -0.5]
    @test v ≈ tanh.(Float32[1 2; -2 -3])
    noisy() = maddpg_actions(actors,obs;noise_std=2,rng=MersenneTwister(77))
    @test noisy() == noisy()
    @test all(z -> all(abs.(z) .<= 1), noisy())
    @test_throws ArgumentError maddpg_actions(actors,obs;noise_std=-0.1)
    @test_throws ArgumentError maddpg_actions(actors,(x[1],obs[2]))
end

@testset "MADDPG actor isolation, simultaneous SGD and target synchronization" begin
    model = maddpg_fixture()
    target = deepcopy(model)
    opt = Flux.setup(Descent(0.1f0),model)
    obs = (ones(Float32,1,1),fill(2f0,1,1))
    s = ones(Float32,1,1)
    actions = (fill(0.25f0,1,1),fill(-0.5f0,1,1))
    r = reshape(Float32[1,0],2,1)
    unused = fill(NaN32,1,1)
    # d[-(1+2tanh(w)+4v)]/dw = -2 at w=0. Holding v fixed
    # prevents the coefficient 4 from entering the teammate gradient.
    da,dv = Flux.gradient(model.actors[1],actions[2]) do actor, v
        maddpg_actor_loss(actor,model.critics[1],1,obs[1],s,(actions[1],v))
    end
    @test only(da.weight) ≈ -2
    @test isnothing(dv) || all(iszero,dv)
    before = deepcopy(model)
    result = maddpg_update!(model,target,opt,obs,s,actions,r,(unused,unused),unused,[true];tau=0.25)
    @test result.targets == r
    @test result.actor_losses == (1.,1.75)
    @test result.critic_losses == (1.125,0.28125)
    @test only(model.actors[1].weight) ≈ 0.2f0
    @test only(model.actors[2].weight) ≈ -0.4f0
    @test model.critics[1].weight ≈ Float32[1.15 2.0375 3.925]
    @test model.critics[2].weight ≈ Float32[-1.925 1.01875 -2.0375]
    for (p,q,z) in zip(Flux.trainables(before),Flux.trainables(model),Flux.trainables(target))
        @test z ≈ 0.75f0 .* p .+ 0.25f0 .* q
        @test !Base.mightalias(z,q)
    end
    maddpg_update!(model,target,opt,obs,s,actions,r,obs,s,[false];tau=1)
    @test Flux.trainables(model) == Flux.trainables(target)
end

@testset "MADDPG rejects invalid batches before mutation" begin
    online = maddpg_fixture()
    frozen = deepcopy(online)
    opt = Flux.setup(Descent(0.1f0),online)
    s = ones(Float32,1,2)
    obs = (s,s)
    r = ones(Float32,2,2)
    snapshot = copy.(Flux.trainables((online,frozen)))
    step(;model=online,target=frozen,actions=obs,rewards=r,next=obs,tau=0.1) =
        maddpg_update!(model,target,opt,obs,s,actions,rewards,next,s,[false,true];tau)
    @test_throws ArgumentError step(tau=0)
    @test_throws ArgumentError step(tau=1.01)
    @test_throws ArgumentError step(target=online)
    @test_throws ArgumentError step(model=(actors=(online.actors[1],online.actors[1]),critics=online.critics))
    @test_throws ArgumentError step(actions=(s,s .* 1.1))
    @test_throws ArgumentError step(rewards=fill(Inf32,2,2))
    @test_throws ArgumentError step(next=(s,Float32[NaN 1]))
    @test_throws DimensionMismatch step(actions=(s,))
    @test_throws DimensionMismatch step(next=(s,ones(Float32,2,2)))
    @test_throws DimensionMismatch step(rewards=vec(r))
    @test_throws BoundsError maddpg_actor_loss(online.actors[1],online.critics[1],3,s,s,obs)
    @test_throws DimensionMismatch maddpg_actor_loss(online.actors[1],online.critics[1],1,s,s,(r,s))
    @test snapshot == Flux.trainables((online,frozen))
end
