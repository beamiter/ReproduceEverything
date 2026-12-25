@testset "AlphaZero self-play signs and search targets" begin
    game = (legal=n -> [true,false],play=(n,a)->n-1,
            outcome=n -> n==0 ? -1 : nothing,encode=n -> Float32[n])
    uniform(x) = (logits=zeros(2,1),values=[0.])
    batch = alphazero_selfplay(uniform,game,4;simulations=3,rng=MersenneTwister(42))
    @test batch.actions == ones(Int,4)
    @test batch.outcomes == [-1,1,-1,1]
    @test batch.states == Float32[4 3 2 1]
    @test batch.policies == batch.legal == Bool[1 1 1 1;0 0 0 0]
    @test_throws ArgumentError alphazero_selfplay(uniform,game,4;max_moves=3)
    @test_throws ArgumentError alphazero_selfplay(uniform,game,4;temperature=-1)
    @test_throws ArgumentError alphazero_selfplay(uniform,game,0)
    @test_throws ArgumentError alphazero_selfplay(uniform,(;game...,encode=n->[Inf]),2)
    draw = (;game...,legal=n->trues(2),outcome=n->n==0 ? 0 : nothing)
    sample(t) = alphazero_selfplay(uniform,draw,1;root_noise=0,temperature=t,
                                  simulations=3,rng=MersenneTwister(3))
    @test vec(sample(1).policies) ≈ [2/3,1/3]
    @test vec(sample(0.5).policies) ≈ [4/5,1/5]
    @test vec(sample(0).policies) == [1,0]
    @test sample(1e-90).actions == [1]
    @test sample(0).outcomes == [0.]
end

@testset "AlphaZero masked policy and value gradients" begin
    legal = Bool[1 0;1 1;0 1]
    logits = [0. 1e9; 0. 0.; 1e9 0.]
    p = [0.25 0.;0.75 1.;0. 0.]
    v,z = [0.,0.5],[1.,-1.]
    stats = alphazero_loss(logits,v,p,z,legal)
    @test stats.policy_loss ≈ log(2)
    @test stats.value_loss ≈ 1.625
    wide = alphazero_loss([0. 0.; -1e308 -1e308],zeros(2),[0. 0.;1. 1.],zeros(2),trues(2,2))
    @test wide.policy_loss ≈ 1e308
    @test_throws DimensionMismatch alphazero_loss(zeros(1,4),zeros(2,2),ones(1,4),zeros(4),trues(1,4))
    @test_throws DimensionMismatch alphazero_loss(zeros(1,4),zeros(4),ones(1,4),zeros(2,2),trues(1,4))
    dl,dv,dp,dz = Flux.gradient((l,x,y,r)->alphazero_loss(l,x,y,r,legal).loss,logits,v,p,z)
    @test dl ≈ [0.125 0; -0.125 -0.25; 0. 0.25]
    @test dv ≈ [-1.,1.5]
    @test isnothing(dp) && isnothing(dz)
    model = ActorCriticNetwork(identity,Dense(zeros(Float32,3,2),false),
                              Dense(zeros(Float32,1,2),false,tanh))
    x = Float32[1 0;0 1]
    opt = Flux.setup(Descent(0.1f0),model)
    step() = alphazero_update!(model,opt,x,p,z,legal)
    @test step().loss ≈ 1+log(2)
    @test model.actor.weight ≈ -0.1f0 .* Float32.(dl)
    @test model.critic.weight ≈ Float32[0.1 -0.1]
    @test step().loss < 1+log(2)
    @test_throws DimensionMismatch alphazero_loss(logits,v,p,z,vec(legal))
    @test_throws ArgumentError alphazero_loss(logits,v,p,z,.!legal)
    @test_throws ArgumentError alphazero_loss(logits,v,p*0.5,z,legal)
    @test_throws ArgumentError alphazero_loss(logits,v,p,[0,2],legal)
    @test_throws ArgumentError alphazero_loss(logits,v,p,z,legal;value_coefficient=-1)
    @test_throws ArgumentError alphazero_update!(model,opt,x .* NaN,p,z,legal)
end
