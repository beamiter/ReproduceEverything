@testset "MAPPO clips per agent, with one value per team" begin
    actions = reshape([1,2], 2, 1)
    logits = reshape(log.([3. 3.; 1. 1.]), 2, 2, 1)
    old = fill(log(0.5), 2, 1)
    objective(l, v, a) = mappo_loss(l,v,actions,old,[0.],[1.],[a]; entropy_coefficient=0)
    result = objective(logits,[0.5],2.)
    # Ratios are 1.5 and 0.5. For positive advantage clip only the former.
    @test result.policy_loss ≈ -1.7
    @test objective(logits,[0.5],-2.).policy_loss ≈ 2.3
    @test result.value_loss ≈ 0.5 * 0.8^2
    @test result.loss ≈ -1.7 + 0.5 * result.value_loss
    @test result.clip_fraction == 1
    dl, dv = Flux.gradient((l,v) -> objective(l,v,2.).loss, logits, [0.1])
    @test dl[:,:,1] ≈ [0. 0.375; 0. -0.375]
    @test dv ≈ [-0.45]
    # A second team has ratio 1 for both agents and a different advantage.
    pair = mappo_loss(cat(logits,zero(logits); dims=3),[0.,1.],repeat(actions,1,2),
                      repeat(old,1,2),[0.,1.],[1.,3.],[2.,-1.])
    @test pair.policy_loss ≈ (-1.7+1)/2
    @test pair.value_loss ≈ 1.25
    @test pair.clip_fraction == 0.5
    huge = reshape(Float32[3e38,-3e38],2,1,1)
    rare = fill(2,1,1)
    @test isfinite(mappo_loss(huge,[0.],rare,fill(-1.,1,1),[0.],[1.],[1.]).loss)
    q = reshape([0.,1.],2,1,1)
    @test coma_loss(huge,q,rare,[1.]).policy_loss ≈ 2*Float64(3f38)
end

@testset "COMA holds teammates fixed and detaches counterfactual credit" begin
    critic = Dense(Float32[1 2 3 4 5],false)
    actions = [1 2; 2 1]
    q = coma_action_values(critic, Float32[1 10], actions, 2)
    @test size(q) == (2,2,2)
    @test q[:,:,1] == [8 7; 9 8]
    @test q[:,:,2] == [16 17; 17 18]
    # The first team actually received Q=8. Baselines are 8.25 and 7.25.
    q = Float64.(q[:,:,1:1])
    a = actions[:,1:1]
    logits = reshape(log.([3. 3.; 1. 1.]), 2, 2, 1)
    advantage = coma_advantages(logits,q,a)
    @test vec(advantage) ≈ [-0.25,0.75]
    @test coma_advantages(logits,q .+ 15,a) ≈ advantage
    stats = coma_loss(logits,q,a,[7.])
    @test stats.policy_loss ≈ -(log(0.75)*(-0.25) + log(0.25)*0.75)/2
    @test stats.value_loss ≈ 0.5
    dl, dq = Flux.gradient((l,c) -> coma_loss(l,c,a,[7.]).loss, logits, q)
    @test dl[:,:,1] ≈ [0.03125 0.28125; -0.03125 -0.28125]
    @test dq[:,:,1] ≈ [0.5 0; 0 0.5]
    # If the partner fails, changing our action has no effect.
    payoffs = reshape([0. 0.; 0. 1.],2,2,1)
    @test vec(coma_advantages(zero(logits),payoffs,ones(Int,2,1))) == [0,-0.5]
end

@testset "Shared actor and central critic SGD steps" begin
    x = reshape(Float32[1 0; 0 1], 2, 2, 1)
    s = ones(Float32,1,1)
    a = reshape([1,2],2,1)
    old = fill(log(0.5),2,1)
    m = (actor=Dense(zeros(Float32,2,2),false), critic=Dense(zeros(Float32,1,1),false))
    opt = Flux.setup(Descent(0.2f0), m)
    stats = mappo_update!(m,opt,x,s,a,old,[0.],[1.],[1.]; entropy_coefficient=0)
    @test stats.loss ≈ -0.75 atol=1e-6
    @test m.actor.weight ≈ Float32[0.05 -0.05; -0.05 0.05]
    @test only(m.critic.weight) ≈ 0.1f0
    c = (actor=Dense(zeros(Float32,2,2),false), critic=Dense(Float32[1 2 3 4 5],false))
    optc = Flux.setup(Descent(0.2f0), c)
    @test coma_update!(c,optc,x,s,a,[7.]).loss ≈ 0.5
    @test c.actor.weight ≈ Float32[-0.025 -0.025; 0.025 0.025]
    @test c.critic.weight ≈ Float32[0.8 1.8 3 4 4.8]
    saved = copy.(Flux.trainables((m,c)))
    @test_throws DimensionMismatch mappo_update!(m,opt,x,s,a,vec(old),[0.],[1.],[1.])
    @test_throws DimensionMismatch mappo_update!(m,opt,x,s,a,old,[0.],[1.,1.],[1.])
    @test_throws ArgumentError mappo_update!(m,opt,x,s,a,-old,[0.],[1.],[1.])
    @test_throws ArgumentError mappo_update!(m,opt,x,s,a,old,[0.],[1.],[1.];clip_ratio=0)
    @test_throws ArgumentError mappo_update!(m,opt,x,s,a,old,[0.],[1.],[NaN])
    @test_throws ArgumentError coma_update!(c,optc,x,s,a,[NaN])
    @test_throws ArgumentError coma_update!(c,optc,x,s,a,[1.];value_coefficient=-1)
    @test_throws ArgumentError coma_update!(c,optc,x,s,trues(2,1),[1.])
    @test_throws ArgumentError coma_update!(c,optc,x,s .* NaN,a,[1.])
    @test_throws BoundsError coma_update!(c,optc,x,s,a .+ 1,[1.])
    @test_throws DimensionMismatch coma_update!(c,optc,x,s,a',[1.])
    @test_throws DimensionMismatch coma_advantages(x,zeros(2,1,1),a)
    @test_throws ArgumentError coma_action_values(c.critic,s,a,0)
    @test_throws ArgumentError coma_update!((actor=c.actor,critic=c.actor),optc,x,s,a,[1.])
    @test saved == Flux.trainables((m,c))
end
