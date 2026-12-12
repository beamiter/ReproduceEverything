using Test, Flux, Statistics, Random

@testset "Policy batches compare aligned samples" begin
    x = Float32[3 -1;-2 3]
    v,a,ret,adv = Float32[0,2],[1,1],Float32[1,5],Float32[1,-1]
    p = action_logprobs(x,a)
    behavior = fill(0.5f0,2,2)
    q = Float32[1 2;3 4]
    ac = actor_critic_loss(x,v,a,ret,adv)
    ppo = ppo_loss(x,v,a,p,v,ret,adv)
    acer = acer_loss(x,q,a,behavior,ret)
    @test ac.value_loss == ppo.value_loss == 2.5
    @test ppo.policy_loss == 0
    for shape in (identity,permutedims,y -> reshape(y,:,1))
        @test importance_sampling_ratio(p,shape(p)) == ones(2)
        @test clipped_importance_ratio(shape(p),p) == ones(2)
        @test approximate_kl(p,shape(p)) == 0
        @test policy_clip_fraction(shape(p),p) == 0
        @test reinforce_loss(x,shape(a),shape(ret)) ≈ -sum(p.*ret)/2
        @test actor_critic_loss(x,v,shape(a),shape(ret),shape(adv))==ac
        @test ppo_loss(x,shape(v),a,shape(p),v,shape(ret),shape(adv))==ppo
        @test grpo_loss(p,shape(p),p,adv)==0
        @test dpo_loss(p,shape(p),p,p) ≈ log(2.)
        @test acer_loss(x,q,shape(a),behavior,shape(ret))==acer
        @test explained_variance(ret,shape(ret))==1
    end
    @test explained_variance([1e12,1e12+1],[1e12,1e12+1])==1
    @test explained_variance([typemax(Int)-1,typemax(Int)],reshape([5,6],1,2))==1
    @test explained_variance([-1e308,1e308],[1e308,-1e308]) ≈ -3
    @test explained_variance([1.,1.],[1.,3.])==0
    @test_throws ArgumentError explained_variance(ret,v;epsilon=Inf)
    @test_throws DimensionMismatch grpo_loss(p,p,p,[1.])
    @test_throws ArgumentError grpo_loss(Float32[],Float32[],Float32[],Float32[])
    @test_throws ArgumentError policy_clip_fraction(p,p;clip_ratio=Inf)
    @test_throws ArgumentError ppo_loss(x,v,a,p,v,ret,adv;clip_ratio=Inf)
    @test_throws ArgumentError ppo_loss(x,v,a,p,v,ret,adv;value_clip=NaN)
end

@testset "PPO, GRPO and preference gradients" begin
    x = Float64[3 -1;-2 3]
    actions = [1,1]
    values = [0.,2.]
    returns = [1.,5.]
    adv = [1.,-1.]
    p = action_logprobs(x,actions)
    f(z,v) = ppo_loss(z,v,actions,permutedims(p),values,permutedims(returns),
                      permutedims(adv);entropy_coefficient=0.).loss
    gx,gv = Flux.gradient(f,x,permutedims(values))
    probs = exp.(x)./sum(exp.(x);dims=1)
    expected = (probs .- [1.,0.]) .* permutedims(adv)/2
    @test gx ≈ expected atol=1e-12
    @test gv ≈ permutedims((values-returns)/4)
    pg = Flux.gradient(z -> grpo_loss(z,permutedims(p),p,adv),p)[1]
    @test pg ≈ -adv/2
    dg = Flux.gradient(z -> dpo_loss(z,permutedims(p),p,p;beta=0.25),p)[1]
    @test dg ≈ fill(-0.0625,2)
    for d in (-1e-4,1e-8,-1e-12,1e-15,1.1,-0.3)
        ref = Float64(expm1(BigFloat(d))-BigFloat(d))
        @test approximate_kl([d],[0.]) ≈ ref rtol=1e-13
    end
    @test approximate_kl([1e12+0.25],[1e12]) ≈ expm1(0.25)-0.25
    @test clipped_importance_ratio([0.,-1000.],[-1000.,0.]) ≈ [1.2,0.8]
    for (old,now,weight,expected) in ((-1000.,0.,1.,-1.2),(0.,-1000.,-1.,0.8),
                                      (-1000.,0.,0.,0.))
        loss(z) = grpo_loss(z,[old],[now],[weight])
        @test loss([now]) ≈ expected
        @test Flux.gradient(loss,[now])[1] == [0.]
    end
    @test grpo_loss([-1000.],[-1000.],[0.],[1.];kl_coefficient=0)==-1
    # A representable product can have an unrepresentable intermediate ratio.
    @test grpo_loss([0.],[-800.],[0.],[-1e-300]) ≈ Float64(exp(big"800.0")*BigFloat(1e-300))
    clipped(z) = ppo_loss(z,values,actions,[-1000.,0.],values,returns,adv;
                          entropy_coefficient=0.,value_coefficient=0.).loss
    @test clipped(zeros(2,2)) ≈ -0.2
    @test all(iszero,Flux.gradient(clipped,zeros(2,2))[1])
    @test all(iszero,Flux.gradient(z -> sum(clipped_importance_ratio(z,[-1000.,0.])),[0.,-1000.])[1])
end

@testset "Masked categorical entropy and C51 selection" begin
    x = Float32[0 -Inf;-Inf 0]
    @test all(iszero,categorical_entropy(x))
    @test all(iszero,Flux.gradient(z -> sum(categorical_entropy(z)),x)[1])
    @test reinforce_loss(x,[1,2],[1.,2.]) == 0
    @test reinforce_loss(x,[2,1],[0.,0.]) == 0
    @test_throws ArgumentError categorical_entropy(fill(-Inf32,2,1))
    @test_throws ArgumentError categorical_entropy(Float32[1 NaN;0 2])
    logits = fill(NaN32,3,2,2)
    logits[:,1,1] = [0.,-Inf,0.]
    logits[:,2,2] = [-Inf,0.,-Inf]
    targets = Float32[1 0;0 1;0 0]
    f(z) = c51_loss(z,[1 2],targets)
    value,(grad,) = Flux.withgradient(f,logits)
    @test value ≈ log(2.)/2
    @test all(isfinite,grad)
    @test grad[:,1,1] ≈ [-0.25,0.,0.25]
    @test all(iszero,grad[:,2,1]) && all(iszero,grad[:,:,2])
    @test_throws ArgumentError c51_loss(logits,[true,false],targets)
    @test_throws BoundsError c51_loss(logits,[1,3],targets)
    @test_throws ArgumentError c51_loss(logits,[1,2],zeros(3,2))
    @test_throws ArgumentError c51_loss(logits,[1,2],[-1 0;2 1;0 0])
end

@testset "C51 projects on represented atoms and skips unavailable successors" begin
    rng = MersenneTwister(491)
    for n in (21,51,101,501), T in (Float32,Float64)
        z = collect(range(T(-10),T(10);length=n))
        p = rand(rng,T,n,5)
        p ./= sum(p;dims=1)
        @test c51_projection(p,zeros(5),falses(5),z;discount=1)==p
        atom = div(n,2)+1
        # Terminal targets need no next-state probabilities.
        inactive = fill(T(NaN),n,2)
        rewards = [z[atom],(Float64(z[atom])+z[atom+1])/2]
        terminal = c51_projection(inactive,rewards,trues(2),z)
        @test terminal[atom,1]==1 && count(!iszero,terminal[:,1])==1
        @test terminal[atom,2]==terminal[atom+1,2]==0.5
        @test c51_projection(inactive,rewards,falses(2),z;discount=0)==terminal
        @test_throws ArgumentError c51_projection(inactive,rewards,[true,false],z)
        shifted = c51_projection(p,[0.5,-0.25,1.25,0.375,-3.],falses(5),z;discount=0.5)
        @test all(>=(0),shifted)
        @test vec(sum(shifted;dims=1)) ≈ ones(5) atol=2e-6
        expectation = vec(sum(Float64.(p).*Float64.(z);dims=1))
        result = vec(sum(Float64.(shifted).*Float64.(z);dims=1))
        @test result ≈ 0.5expectation .+ [0.5,-0.25,1.25,0.375,-3.] atol=2e-6
    end
    @test_throws ArgumentError c51_projection(ones(3,1)/3,[0.],[true],[0.,0.8,2.])
end

@testset "Preference cancellation and large finite value losses" begin
    for common in (-1e30,-floatmax(Float64))
        loss(x) = dpo_loss(x,[common],[-2.],[common];beta=1.)
        @test loss([-1.]) ≈ log1p(exp(-1.))
        @test Flux.gradient(loss,[-1.])[1] ≈ [-1/(1+exp(1.))]
    end
    @test approximate_kl(fill(-1e308,3),zeros(3)) ≈ 1e308
    x = zeros(Float32,2,2)
    v = fill(1f20,2)
    r = zeros(Float32,2)
    a = [1,1]
    ac = actor_critic_loss(x,v,a,r,r)
    @test ac.value_loss ≈ 0.5*Float64(v[1])^2
    @test isfinite(ac.loss)
    @test isfinite(actor_critic_loss(x,v,a,r,r;value_coefficient=0).loss)
    ppo = ppo_loss(x,v,a,action_logprobs(x,a),v,r,r)
    @test ppo.value_loss ≈ ac.value_loss && isfinite(ppo.loss)
    @test isfinite(ppo_loss(x,v,a,action_logprobs(x,a),v,r,r;value_coefficient=0).loss)
end

@testset "Target synchronization leaves all parameters intact on a late error" begin
    for sync in (hard_update!, (dst,src)->polyak_update!(dst,src,0.5))
        dst = Flux.Chain(Flux.Dense(2=>4),Flux.Dense(4=>1))
        malformed = Flux.Chain(Flux.Dense(2=>4),Flux.Dense(4=>3))
        initial = copy.(Flux.trainables(dst))
        @test_throws DimensionMismatch sync(dst,malformed)
        @test Flux.trainables(dst)==initial
        broken = deepcopy(dst)
        broken[2].bias[1] = Inf32
        @test_throws ArgumentError sync(dst,broken)
        @test Flux.trainables(dst)==initial
    end
    # Swapping layers aliases both models. Every source read must see
    # the original values, including the second one.
    for tau in (0.25,1.)
        a = Flux.Dense(fill(1f0,2,2),false)
        b = Flux.Dense(fill(5f0,2,2),false)
        model = Flux.Chain(a,b)
        reversed = Flux.Chain(b,a)
        wa,wb = a.weight,b.weight
        tau==1 ? hard_update!(model,reversed) : polyak_update!(model,reversed,tau)
        @test a.weight===wa && b.weight===wb
        @test all(==(1+4tau),a.weight)
        @test all(==(5-4tau),b.weight)
    end
    keyed = (encoder=ones(Float32,2,2),head=zeros(Float32,2))
    other = (decoder=zeros(Float32,2,2),head=zeros(Float32,2))
    @test_throws DimensionMismatch polyak_update!(keyed,other,0.25)
    @test all(isone,keyed.encoder)
end
