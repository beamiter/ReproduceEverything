@testset "Height-map actors and terrain routing" begin
    rng = MersenneTwister(51)
    experts = ntuple(_ -> R.random_expert(rng; hidden=(12,10)),4)
    state,scan = randn(rng,Float32,575,6),randn(rng,Float32,160,6)
    routes = [3,0,2,1,3,1]
    actions = R.expert_action(experts,state,scan,routes)
    @test size(actions) == (29,6)
    for (i,k) in enumerate(routes)
        @test actions[:,i] ≈ R.expert_action(experts[k+1],state[:,i],scan[:,i]) atol=1f-6
    end
    @test_throws ArgumentError R.expert_action(experts,state,scan,fill(4,6))
    @test_throws DimensionMismatch R.expert_action(experts,state,scan,routes[1:5])
    @test_throws DimensionMismatch R.expert_action(first(experts),state,scan[1:159,:])
    e = first(experts)
    linear,force = randn(rng,Float32,15,6),randn(rng,Float32,30,6)
    privileged = R.expert_critic_state(state,linear,force)
    @test size(privileged) == (620,6)
    @test privileged[33:35,:] == 2f0 .* linear[1:3,:]
    @test privileged[102:107,:] == 0.1f0 .* force[1:6,:]
    @test privileged[end-16:end,:] == state[end-16:end,:]
    a,b = R.expert_action(e,state,scan),R.expert_action(e,state,-scan)
    v,w = R.expert_value(e,privileged,scan),R.expert_value(e,privileged,-scan)
    @test a[1:15,:] != b[1:15,:] && a[16:end,:] == b[16:end,:]
    @test v[1,:] != w[1,:] && v[2,:] == w[2,:]

    reflect = R._expert_reflect
    mirrored = reflect(state,R._ACTOR_MIRROR)
    @test reflect(mirrored,R._ACTOR_MIRROR) == state
    @test mirrored[2,:] == -state[8,:]
    @test mirrored[33,:] == -state[33,:]
    @test mirrored[102,:] == state[109,:]
    @test reflect(scan,R._SCAN_MIRROR)[1:10,:] == scan[10:-1:1,:]
    @test reflect(privileged,R._CRITIC_MIRROR) == R.expert_critic_state(mirrored,
        reflect(linear,[1,-2,3]),reflect(force,[4,-5,6,1,-2,3]))
end

@testset "PPO-MA credit assignment and episode boundaries" begin
    # At gamma=lambda=1 a terminal step excludes later rewards and bootstrap.
    rewards = reshape(Float32[1,3,2,6,4,12],2,1,3)
    values = fill(1f0,size(rewards))
    done = reshape(Bool[false,true,false],1,3)
    last = reshape(Float32[8,24],2,1)
    result = R.expert_gae(rewards,values,done,last; gamma=1,lambda=1)
    @test result.returns == reshape(Float32[3,9,2,6,12,36],2,1,3)
    @test result.advantages[1,:,:] ≈ result.advantages[2,:,:]
    @test maximum(abs,sum(result.advantages;dims=(2,3))) < 1f-6
    @test sum(abs2,result.advantages) ≈ 4f0
    @test R.expert_gae(rewards,values,done,last; gamma=0).returns == rewards
    @test_throws ArgumentError R.expert_gae(rewards,values,done,last; lambda=1.1)
    @test_throws DimensionMismatch R.expert_gae(rewards,values,done,zeros(Float32,2,3))
end

@testset "Independent lower and upper PPO updates" begin
    rng = MersenneTwister(2)
    e = R.random_expert(rng; hidden=(12,10))
    original = deepcopy(e)
    n = 8
    state,scan = randn(rng,Float32,575,n),randn(rng,Float32,160,n)
    critic_state = randn(rng,Float32,620,n)
    critic_scan = randn(rng,Float32,160,n)
    draw = R.sample_expert(rng,e,state,scan)
    @test draw.means == R.expert_action(e,state,scan)
    @test all(==(0.8f0),draw.std[1:15,:]) && all(==(0.6f0),draw.std[16:end,:])
    @test size(draw.logprob) == (2,n)
    for (i,ids) in enumerate((1:15,16:29))
        z = (draw.actions[ids,:] .- draw.means[ids,:]) ./ draw.std[ids,:]
        @test draw.logprob[i:i,:] ≈ -sum(log.(sqrt(2pi).*draw.std[ids,:]) .+ z.^2 ./ 2; dims=1)
    end
    values = R.expert_value(e,critic_state,critic_scan)
    gae = R.expert_gae(randn(rng,Float32,2,2,4),reshape(values,2,2,4),falses(2,4),zeros(Float32,2,2))
    batch = (; state,scan,critic_state,critic_scan,draw...,values,
             returns=reshape(gae.returns,2,n),advantages=reshape(gae.advantages,2,n))
    trainer = R.ExpertPPO(e)
    @test_throws ArgumentError R.expert_update!(trainer,batch; minibatches=n+1)
    @test_throws ArgumentError R.expert_update!(trainer,(;batch...,std=zero(draw.std)))
    @test_throws ArgumentError R.ExpertPPO(e; clip=2)
    stats = R.expert_update!(trainer,batch; epochs=2,minibatches=2,rng)
    @test stats.updates == 4
    for (p,q,s) in ((e.lower,original.lower,stats.lower),(e.upper,original.upper,stats.upper))
        @test all(isfinite,s) && s.actor_grad_norm > 0 && s.critic_grad_norm > 0 && s.symmetry_loss > 0
        @test p.actor.std != q.actor.std && all(>(0),p.actor.std)
        @test first(p.actor.net.mlp).w != first(q.actor.net.mlp).w
        @test first(p.critic.mlp).w != first(q.critic.mlp).w
    end
    @test e.lower.actor.net.cnn[1].w != original.lower.actor.net.cnn[1].w
    @test e.lower.critic.cnn[2].w != original.lower.critic.cnn[2].w
    # No lower-body advantage must leave the upper policy gradient intact.
    plain = R.ExpertPPO(original; symmetry=false,entropy_coef=0)
    adv = copy(batch.advantages)
    adv[1,:] .= 0
    step = R.expert_update!(plain,(;batch...,advantages=adv); epochs=1,minibatches=1,rng)
    @test step.lower.actor_grad_norm == step.upper.symmetry_loss == 0
    @test step.upper.actor_grad_norm > 0
end
