using Test, Flux

@testset "Discrete twin critics and detached policy improvements" begin
    q1, q2 = reshape([3.,1.],2,1), reshape([2.,4.],2,1)
    logits = reshape([log(3),0.],2,1)
    target = [2.]
    # min Q is [2,1]. Under p=[3/4,1/4] the value is 7/4 and the
    # recorded second action has advantage -3/4.
    entropy = log(4) - 0.75log(3)
    for (objective,actor_loss,gradient) in (
        ((x,y,l,t) -> discrete_sac_loss(x,y,l,[2],t;alpha=0.5),
         -1.75 - 0.5entropy,0.75 * 0.25 * (0.5log(3)-1)),
        ((x,y,l,t) -> awac_loss(x,y,l,[2],t;lambda=0.75),
         exp(-1)*log(4),0.75exp(-1)))
        terms = objective(q1,q2,logits,target)
        @test terms.entropy ≈ entropy
        @test terms.q_loss ≈ 2.5
        @test terms.actor_loss ≈ actor_loss
        @test terms.loss ≈ 2.5 + actor_loss
        grads = Flux.gradient(q1,q2,logits,target) do x,y,l,t
            objective(x,y,l,t).loss
        end
        # The critics only receive their own logged-action TD gradients.
        # A live AWAC baseline or live Q in the actor would change these.
        @test vec(grads[1]) ≈ [0.,-1.]
        @test vec(grads[2]) ≈ [0.,2.]
        @test vec(grads[3]) ≈ [gradient,-gradient]
        @test isnothing(grads[4])
    end
    capped = awac_loss(q1,q2,logits,[1],target;lambda=1e-6,max_weight=3)
    @test capped.actor_loss ≈ 3log(4/3)
    large = reshape([1e4,-1e4],2,1)
    @test discrete_sac_loss(q1,q2,large,[1],target).actor_loss ≈ -2
    # An underflowed advantage weight must mask an extreme log probability.
    extreme = reshape([floatmax(Float64),-floatmax(Float64)],2,1)
    tiny = reshape([1.,-1.],2,1)
    @test awac_loss(tiny,tiny,extreme,[2],[-1.];lambda=0.001).loss == 0
    @test awac_loss(q1,q2,zero(logits),[2],target).actor_loss ≈ exp(-0.5)*log(2)
    @test_throws DimensionMismatch awac_loss(q1,q2,zeros(2,2),[2],target)
    @test_throws BoundsError discrete_sac_loss(q1,q2,logits,[3],target)
    @test_throws ArgumentError discrete_sac_loss(q1,q2,logits,[true],target)
    @test_throws ArgumentError awac_loss(q1,q2,logits,[1],[NaN])
end

function discrete_ac_fixture()
    x, y = Float32[1,0], Float32[0,1]
    data = [Transition(x,2,1,copy(y),false;n_steps=3),Transition(y,1,-0.5,fill(NaN32,2),true)]
    models = (q1=Dense(Float32[3 0;1 2],false), q2=Dense(Float32[2 0.5;4 1],false),
              actor=Dense(Float32[log(3) 0;0 0],false))
    target = (q1=Dense(Float32[1 4;2 2],false), q2=Dense(Float32[2 1;3 5],false))
    return models,target,data,Flux.setup(Descent(0.2f0),models)
end

@testset "Exact categorical backups, SGD and simultaneous target updates" begin
    for (step,options,bonus,actor_grad) in (
        (discrete_sac_update!,(;alpha=0.5),0.5log(2),0.75 * 0.25 * (0.5log(3)-1)),
        (awac_update!,(;lambda=0.75),0.,0.75exp(-1)))
        models,target,data,opt = discrete_ac_fixture()
        before = deepcopy(target)
        initial = copy(models.actor.weight)
        stats = step(models,target,opt,data; discount=0.5,tau=0.25,options...)
        # Only the first transition bootstraps. Elementwise min of the
        # target critics is [1,2], with a uniform policy at the successor.
        y = 1 + 0.5^3 * (1.5 + bonus)
        @test stats.targets ≈ Float32[y,-0.5]
        @test models.q1.weight ≈ Float32[3 -0.05; 1-0.1*(1-y) 2]
        @test models.q2.weight ≈ Float32[2 0.4; 4-0.1*(4-y) 1]
        @test models.actor.weight[:,1] ≈ initial[:,1] .- 0.1 .* [actor_grad,-actor_grad] atol=1e-7
        for (old,q,new) in zip(before,(models.q1,models.q2),target)
            @test new.weight ≈ 0.75f0 .* old.weight .+ 0.25f0 .* q.weight
        end
        data[1].next_state .= NaN32
        @test step(models,target,opt,data;discount=0,tau=1).targets == Float32[1,-0.5]
        @test target.q1.weight == models.q1.weight && target.q2.weight == models.q2.weight
        @test target.q1.weight !== models.q1.weight && target.q2.weight !== models.q2.weight
    end
end

@testset "Discrete actor-critic validation before updates" begin
    models,target,data,opt = discrete_ac_fixture()
    saved = copy.(Flux.trainables((models,target)))
    for v in (0.,-0.1,NaN,Inf,true)
        @test_throws ArgumentError discrete_sac_update!(models,target,opt,data;alpha=v)
        @test_throws ArgumentError awac_update!(models,target,opt,data;lambda=v)
        @test_throws ArgumentError awac_update!(models,target,opt,data;max_weight=v)
    end
    for step in (discrete_sac_update!,awac_update!)
        @test_throws ArgumentError step(models,target,opt,data;tau=0)
        @test_throws ArgumentError step(models,target,opt,data;discount=1.1)
        @test_throws ArgumentError step(models,(;models.q1,models.q2),opt,data)
        @test_throws ArgumentError step(models,target,opt,data[1:0])
    end
    data[1].next_state .= NaN32
    @test_throws ArgumentError discrete_sac_update!(models,target,opt,data)
    @test_throws ArgumentError awac_update!(models,target,opt,data)
    @test Flux.trainables((models,target)) == saved
end
