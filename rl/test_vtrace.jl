@testset "V-trace unrolls and clipped importance sampling" begin
    # rho = (1/2, 1), c1=1/4, pg_rho = (1/2, 2).
    r,v = [2.,4.],[1.,2.]
    lp,old = log.([0.25,0.5]),log.([0.5,0.25])
    done = [false,true]
    trace = vtrace_targets(r,v,[NaN,NaN],done,lp,old;discount=0.5,lambda=0.5,pg_rho_clip=2)
    @test trace.targets ≈ [2.25,4.]
    @test trace.advantages ≈ [1.5,4.]
    split = vtrace_targets(r,v,[8.,NaN],done,lp,old;discount=0.5,truncated=[true,false])
    @test split.targets ≈ [3.5,4.]
    @test split.advantages ≈ [2.5,2.]
    blocked = vtrace_targets(r,v,[NaN,NaN],done,[-Inf,0.],[-1.,-1e6])
    @test blocked.targets == [1.,4.]
    @test blocked.advantages == [0.,2.]
    large = vtrace_targets([1.,2.],[0.,1e100],[NaN,NaN],done,lp,lp;discount=1)
    @test large.targets == [3.,2.]
    cancelled = vtrace_targets([-1e30],[1.],[1e30],[false],[log(0.5)],[0.];discount=1)
    @test cancelled.targets == [0.5]
    @test cancelled.advantages == [-0.5]
    @test vtrace_targets(r,v,[NaN,NaN],falses(2),lp,lp;discount=0).targets == r
    @test_throws ArgumentError vtrace_targets(r,v,[NaN,NaN],falses(2),lp,lp)
    @test_throws ArgumentError vtrace_targets(r,v,v,done,lp,[-Inf,0])
    @test_throws ArgumentError vtrace_targets(r,v,v,done,lp,old;rho_clip=0.5)
    @test_throws ArgumentError vtrace_targets(r,v,v,done,lp,old;lambda=1.1)
    @test_throws DimensionMismatch vtrace_targets(r,v,v,done,lp,reshape(old,1,2))

    # Independent sum of TD corrections along each uninterrupted segment.
    rng = MersenneTwister(9829)
    r,v,y = (randn(rng,11,4) for _ in 1:3)
    lp,old = (log.(rand(rng,size(r)...)) for _ in 1:2)
    done,cut = (rand(rng,size(r)...) .< 0.2 for _ in 1:2)
    trace = vtrace_targets(r,v,y,done,lp,old;truncated=cut,discount=0.83,lambda=0.7,rho_clip=1.5,c_clip=0.8)
    for b in axes(r,2), t in axes(r,1)
        expected,w = v[t,b],1.0
        for k in t:size(r,1)
            laststep = cut[k,b] || k == size(r,1)
            n = done[k,b] ? 0.0 : laststep ? y[k,b] : v[k+1,b]
            ratio = exp(lp[k,b]-old[k,b])
            expected += w*min(1.5,ratio)*(r[k,b]+0.83*n-v[k,b])
            (done[k,b] || laststep) && break
            w *= 0.83*0.7*min(0.8,ratio)
        end
        @test trace.targets[t,b] ≈ expected atol=1e-12
    end
end

@testset "V-trace learner freezes targets and bootstraps only at boundaries" begin
    net = ActorCriticNetwork(identity,Dense(zeros(Float32,2,2),false),
                            Dense(Float32[0 2],false))
    opt = Flux.setup(Descent(0.1),net)
    x = Float32[1 0; 0 1]
    y = Float32[0 NaN; 1 NaN]
    step() = vtrace_update!(net,opt,x,[1,2],[1,3],fill(-log(2.),2),y,[false,true];
                            truncated=[true,false],discount=0.5,entropy_coefficient=0)
    stats = step()
    @test stats.targets ≈ [2,3] atol=1e-6
    @test stats.advantages ≈ [2,1] atol=1e-6
    @test net.actor.weight ≈ [0.05 -0.025; -0.05 0.025] atol=1e-6
    @test net.critic.weight ≈ [0.05 2.025] atol=1e-6
    snapshot = copy(net.critic.weight)
    y[2,1] = NaN
    @test_throws ArgumentError step()
    @test net.critic.weight == snapshot
end
