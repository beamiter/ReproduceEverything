using Test, Flux, Statistics, Random

@testset "Per-example FPO weights and gradients" begin
    pred = reshape(Float32[1,9],1,1,2)
    goal = zero(pred)
    a = Float32[1,0]
    for weights in (a,reshape(a,1,:),reshape(a,:,1),reshape(a,1,1,:))
        f(x) = fpo_loss(x,goal,weights)
        @test f(pred)==0.5f0
        @test fpo_loss(pred,goal,1f0;hard_weights=weights)==0.5f0
        @test Flux.gradient(f,pred)[1]==reshape(Float32[1,0],1,1,2)
        r = reshape(Float32[1,3,2,8],1,2,2)
        @test advantages_from_rewards(r;hard_weights=weights)==reshape(Float32[0,2,0,0],1,2,2)
    end
    masked = reshape(Float32[1,NaN],1,1,2)
    fmask(x) = fpo_loss(x,goal,Float32[1,0])
    @test fmask(masked)==0.5f0
    @test Flux.gradient(fmask,masked)[1]==reshape(Float32[1,0],1,1,2)
    for weights in (ones(3),zeros(1,2,2),ones(2,2),ones(1,1,2,1))
        @test_throws DimensionMismatch fpo_loss(pred,goal,weights)
        @test_throws DimensionMismatch fpo_loss(pred,goal,a;hard_weights=weights)
    end
    @test_throws ArgumentError fpo_loss(pred,goal,[Inf,0.])
    @test_throws ArgumentError fpo_loss(pred,goal,NaN)
    @test_throws DimensionMismatch fpo_loss(zeros(2,0,1),zeros(2,0,1),1.)
    @test_throws DimensionMismatch advantages_from_rewards(ones(1,2,3);hard_weights=[1,2])
    @test fpo_loss(fill(1f20,1,1,2),goal,1f-30) ≈ 1f10
    @test fpo_loss(fill(1f30,1,1,2),goal,1f-30;hard_weights=1f-30) ≈ 1f0
    @test fpo_loss(fill(1.4f19,1,1,2),goal,1f0) ≈ 1.96f38
    @test fpo_loss(ones(Float16,2,30,6),zeros(Float16,2,30,6),Float16(1)) === 1f0
end

@testset "Explicit FPO time and coordinate weights" begin
    rng = MersenneTwister(815)
    p,y = randn(rng,2,4,3),randn(rng,2,4,3)
    a = [0.5,-1.,1.5]
    h = rand(rng,1,4,3)
    h[:,2,:] .= 0.
    loss(x) = fpo_loss(x,y,a;hard_weights=h)
    expected = sum(a[b]*h[1,t,b]*(p[c,t,b]-y[c,t,b])^2
                   for c in 1:2,t in 1:4,b in 1:3)/length(p)
    @test loss(p) ≈ expected
    gradient = Flux.gradient(loss,p)[1]
    @test all(iszero,gradient[:,2,:])
    for i in eachindex(p)
        step = zero(p)
        step[i] = 1e-5
        @test gradient[i] ≈ (loss(p+step)-loss(p-step))/2e-5 atol=2e-10
    end
    @test fpo_loss(p,y,a;hard_weights=h) ≈ fpo_loss(p,y,reshape(a,1,1,:).*h)
    @test fpo_loss(p,y,1.) ≈ mean(abs2,p-y)
    @test fpo_loss(p[:,:,1],y[:,:,1],1.) ≈ mean(abs2,p[:,:,1]-y[:,:,1])
end

@testset "GRPO uses independent scales, finite population variance and a reward-unit floor" begin
    for T in (Float32,Float64)
        for v in (T(1e20),T(0.875)*floatmax(T))
            r = reshape(T[-v,0,v],1,3,1)
            @test vec(grpo_advantages(r;mode=:minmax)) ≈ T[0,0.5,1]
            @test vec(grpo_advantages(r;mode=:zscore)) ≈ T[-1,0,1].*sqrt(T(1.5))
            @test vec(grpo_advantages(r;mode=:positive_normal)) ≈ T[0,1,2].*sqrt(T(1.5))
        end
        q = T(1e18)
        adjacent = reshape(T[q,nextfloat(q)],1,2,1)
        @test vec(grpo_advantages(adjacent;mode=:zscore)) ≈ T[-1,1]
        r = cat(adjacent,reshape(T[0,1e-8],1,2,1),fill(q,1,2,1);dims=3)
        actual = grpo_advantages(r;mode=:zscore,eps=1e-6)
        @test actual[1,:,1] ≈ T[-1,1]
        @test actual[1,:,2] ≈ T[-0.005,0.005]
        @test all(iszero,actual[1,:,3])
        @test grpo_advantages(r;mode=:minmax,eps=1e-6)[1,:,2] ≈ T[0,0.01]
    end
    extreme = reshape(Float32[-2f38,0,2f38],1,3,1)
    shifted = grpo_advantages(extreme)
    @test eltype(shifted)==Float64
    @test shifted[1,3,1]==2Float64(2f38)
    @test vec(advantages_from_rewards(extreme;mode=:minmax,hard_weights=10f0)) ≈ [0.,0.5,1.]
    @test_throws OverflowError grpo_advantages(Float64[-floatmax(Float64) floatmax(Float64);;;])
    for T in (Int,UInt,Int128)
        r = reshape(T[typemax(T)-1,typemax(T)],1,2,1)
        @test vec(grpo_advantages(r;mode=:zscore)) ≈ [-1,1]
        @test vec(advantages_from_rewards(r;hard_weights=[2])) ≈ [0.,2.]
    end
    for e in (0.,-1.,NaN,Inf,true)
        @test_throws ArgumentError grpo_advantages(extreme;eps=e)
    end
    @test_throws ArgumentError grpo_advantages(zeros(2,0,1))
    @test_throws ArgumentError grpo_advantages(fill(NaN,2,3,1))
end
