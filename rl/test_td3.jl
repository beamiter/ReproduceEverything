@testset "TD3 clipped double targets" begin
    @test td3_targets([2 4 7], [0,0,1], [6; 2; NaN], [1 3 Inf]; discount=0.5) == Float32[2.5,5,7]
    @test td3_targets([1], [0], [NaN], [Inf]; discount=0) == Float32[1]
    @test_throws ArgumentError td3_targets([1], [0], [NaN], [2])
    @test_throws ArgumentError td3_targets([1], [0], [1], [Inf])
    @test_throws ArgumentError td3_targets([1], [2], [1], [2])
    @test_throws ArgumentError td3_targets([1], [1], [1], [2]; discount=-1)
    @test_throws DimensionMismatch td3_targets([1,2], [0,1], [1], [1,2])
end

@testset "TD3 delayed updates and smoothing" begin
    function make_td3(; options...)
        policy = Flux.Dense(zeros(Float32, 1, 2), false)
        # The critics have opposite action gradients. Only Q1 should drive the actor.
        q1 = Flux.Dense(Float32[0 0 1], false)
        q2 = Flux.Dense(Float32[0 0 -1], false)
        return TD3Agent(policy, q1, q2; discount=0.5, tau=0.25, options...)
    end
    agent = make_td3(policy_noise=20, noise_clip=0.3)
    x = Float32[1 1 1; 1 2 3]
    u = Float32[0.5 -0.5 0.25]
    y = Float32[1 NaN 2; 1 Inf 3]
    r, terminal = Float32[1,3,2], Bool[0,1,0]
    rng = MersenneTwister(8301)
    old = deepcopy(agent)
    @test td3_action(agent, x; rng) == zeros(Float32,1,3)
    ref = copy(rng)
    z = clamp.(20 .* randn(ref,Float32,1,2), -0.3f0, 0.3f0)
    expected = copy(r)
    expected[[1,3]] .-= 0.5f0 .* abs.(vec(z))
    a = td3_update!(agent,x,u,r,y,terminal; rng)
    @test rand(rng) == rand(ref)
    @test a.targets ≈ expected
    @test a.actor_loss === nothing && agent.updates == 1
    @test a.critic1_loss ≈ sum(abs2,vec(u).-expected)/3
    @test a.critic2_loss ≈ sum(abs2,-vec(u).-expected)/3
    @test all(agent.critics[i].weight != old.critics[i].weight for i in 1:2)
    @test agent.actor.weight == old.actor.weight
    @test agent.target_actor.weight == old.target_actor.weight
    @test Flux.trainables(agent.target_critics) == Flux.trainables(old.target_critics)

    b = td3_update!(agent,x,u,r,y,terminal; rng)
    @test b.updates == 2 && isfinite(b.actor_loss)
    @test all(>(0), agent.actor.weight)
    @test agent.target_actor.weight ≈ 0.25f0 .* agent.actor.weight
    for i in 1:2
        @test agent.target_critics[i].weight ≈
            0.75f0 .* old.target_critics[i].weight .+ 0.25f0 .* agent.critics[i].weight
    end

    # The smoothed action is clipped a second time after adding the noise.
    bounded = make_td3(policy_noise=1, noise_clip=10)
    bounded.target_actor.weight .= 10
    copyrng = copy(rng)
    clipped = clamp.(1f0 .+ randn(copyrng,Float32,1,2),-1f0,1f0)
    targets = td3_update!(bounded,x,u,r,y,terminal; rng).targets
    @test targets[[1,3]] ≈ r[[1,3]] .- 0.5f0 .* abs.(vec(clipped))

    # No target actor forward pass or random draw for an all-terminal batch.
    only_done = make_td3()
    only_done.target_actor.weight .= NaN
    ref = copy(rng)
    @test td3_update!(only_done,x,u,r,fill(NaN32,2,3),trues(3); rng).targets == r
    @test rand(rng) == rand(ref)
    noise = td3_action(agent,x; noise_std=2, rng=MersenneTwister(123))
    @test noise == td3_action(agent,x; noise_std=2, rng=MersenneTwister(123))
    @test all(abs.(noise) .<= 1)
end

@testset "TD3 rejects invalid batches before optimizer steps" begin
    actor = Flux.Dense(2=>2)
    q1, q2 = Flux.Dense(4=>1), Flux.Dense(4=>1)
    @test_throws ArgumentError TD3Agent(actor,q1,q1)
    for invalid in ((;tau=0), (;tau=1.1), (;policy_delay=true), (;policy_delay=0),
                    (;policy_noise=-1), (;noise_clip=Inf), (;actor_lr=0), (;critic_lr=NaN))
        @test_throws ArgumentError TD3Agent(actor,q1,q2; invalid...)
    end
    agent = TD3Agent(actor,q1,q2)
    x = ones(Float32,2,3)
    r, flags = ones(3), falses(3)
    before = deepcopy(Flux.trainables((actor,q1,q2)))
    @test_throws ArgumentError td3_update!(agent,x,2x,r,x,flags)
    @test_throws ArgumentError td3_update!(agent,x,x,r,NaN .* x,flags)
    @test_throws DimensionMismatch td3_update!(agent,x,x,r,x[:,1:2],flags)
    @test_throws DimensionMismatch td3_update!(agent,x,x,r,x,[1])
    @test_throws DimensionMismatch td3_update!(agent,x,x[1:1,:],r,x,flags)
    @test agent.updates == 0 && Flux.trainables((actor,q1,q2)) == before
end
