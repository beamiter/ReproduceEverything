using Random

@testset "Native TD-MPC2 learning" begin
    t = ControlTask("cartpole-swingup")
    rng = Xoshiro(17)
    b,h = 12,3
    obs = randn(rng,Float32,t.obs,b,h+1)
    acts = tanh.(obs[1:1,:,1:h])
    rews = abs.(dropdims(acts;dims=1))
    terminal = falses(b,h)
    terminal[1,end] = true
    newlearner() = Learner(t;seed=31,hidden=24,latent=16,lr=0.003f0,bc=1f0,tau=0.05f0)
    l = newlearner()
    @test_throws ArgumentError Learner(t;latent=18)
    @test_throws ArgumentError Learner(t;bc=-1)
    @test_throws ArgumentError Learner(t;discount=1.01)
    @test_throws DimensionMismatch update!(l,obs,acts[:,:,1],rews)
    @test_throws DimensionMismatch update!(l,obs,acts,rews[1,:])
    @test_throws ArgumentError update!(l,obs,acts,rews;terminal=trues(b,h))
    @test_throws ArgumentError update!(l,obs,acts,fill(NaN,b,h))
    @test_throws ArgumentError update!(l,obs,fill(2f0,size(acts)),rews)
    @test l.steps==0
    @test length(l.model.critics)==2
    @test all(iszero,l.model.reward[end].weight)
    @test l.target[1][1].weight !== l.model.critics[1][1].weight

    @testset "Forward, layer norm, Mish and SimNorm gradients" begin
        x = obs[:,:,1]
        enc = l.model.encoder
        traces = TDMPC2._trace(enc,x)
        @test traces[end].y[:,1]≈vec(encode(l.model,t,x[:,1])) atol=1e-6
        direction = randn(rng,Float32,size(x))
        tangent = randn(rng,Float32,size(traces[end].y))
        dx = TDMPC2._reverse!(l.grad.encoder,enc,traces,copy(tangent))
        objective(v) = dot(tangent,TDMPC2._trace(enc,v)[end].y)
        eps = 0.001f0
        fd = (objective(x+eps*direction)-objective(x-eps*direction))/(2eps)
        @test dot(direction,dx)≈fd rtol=0.005 atol=5e-4
    end

    @testset "Two-hot regression and action-value gradients" begin
        logits = 0.3f0 .* randn(rng,Float32,101,4)
        targets = Float32[-1f6,-0.4,0,1f6]
        weights = fill(0.25f0,4)
        direction = randn(rng,Float32,size(logits))
        eps = 0.01f0
        ce(x) = first(TDMPC2._twohot_ce(x,targets,weights))
        loss,grad = TDMPC2._twohot_ce(logits,targets,weights)
        @test isfinite(loss) && all(isfinite,grad)
        @test maximum(abs,sum(grad;dims=1))<1f-6
        @test grad[1,1]<0 && grad[101,4]<0
        @test dot(direction,grad)≈(ce(logits+eps*direction)-ce(logits-eps*direction))/(2eps) atol=2e-4
        q(x) = sum(TDMPC2.decode_logits(x))
        vals,dq = TDMPC2._decode_derivative(logits)
        @test vals≈TDMPC2.decode_logits(logits)
        @test dot(direction,dq)≈(q(logits+eps*direction)-q(logits-eps*direction))/(2eps) rtol=0.005 atol=0.002
        check = newlearner()
        for (j,head) in enumerate(check.target)
            head[end].bias[51+j] = 50f0
        end
        boot = TDMPC2._bootstrap(check,zeros(Float32,16,b*h),vec(rews),terminal,false)
        @test boot[end-b+1]==rews[1,end]
        @test boot[1]≈rews[1,1]+check.discount*expm1(0.2f0)
    end

    @testset "Sequence updates and EMA" begin
        before = evaluate_loss(l,obs,acts,rews;terminal)
        @test l.steps==0
        @test all(isfinite,before)
        copy_l = newlearner()
        firststep = update!(l,obs,acts,rews;terminal)
        @test all(isfinite,firststep)
        @test firststep==update!(copy_l,obs,acts,rews;terminal)
        @test l.model.actor[1].weight==copy_l.model.actor[1].weight
        @test l.target[1][end].weight≈l.tau*l.model.critics[1][end].weight
        @test any(!iszero,l.model.critics[1][end].weight)
        @test any(!iszero,l.model.reward[end].weight)
        @test firststep.gradnorm>0
        for _ in 1:79
            update!(l,obs,acts,rews;terminal)
        end
        after = evaluate_loss(l,obs,acts,rews;terminal)
        @test l.steps==80
        @test after.loss < before.loss
        @test after.reward < before.reward
        @test after.bc < before.bc
        @test after.consistency < before.consistency
        @test all(isfinite,after)
        cfg = PlanConfig(samples=12,policy=2,elites=3,iterations=2)
        planned = plan!(Planner(t,cfg),l.model,obs[:,1,1])
        @test length(planned)==t.act && all(v->-1<=v<=1,planned)

        # Disable both auxiliary losses to isolate the path through frozen Qs.
        rl = Learner(t;seed=42,hidden=16,latent=8,entropy=0)
        actor = copy(rl.model.actor[end].weight)
        encoder = copy(rl.model.encoder[end].weight)
        dynamics = copy(rl.model.dynamics[end].weight)
        for _ in 1:6
            stats = update!(rl,obs,acts,rews)
            @test stats.bc==0f0
        end
        @test actor!=rl.model.actor[end].weight
        @test encoder!=rl.model.encoder[end].weight
        @test dynamics!=rl.model.dynamics[end].weight
    end
end
