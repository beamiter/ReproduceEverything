@testset "Exact policy derivatives with terminating and masked actions" begin
    t = zeros(3,3,3)
    t[:,1,1] = [0.2,0.6,0]
    t[:,2,1] = [0.1,0.1,0]
    t[:,1,2] = [0.1,0.6,0]
    t[:,2,2] = [0.5,0,0]
    m = FiniteMDP([1. -1 0;2 0 1;1 2 3],t;discount=0.9,
                  legal=Bool[1 1 1;1 1 0;0 1 1])
    start = [0.75,0.25,0]
    x = [0.1 0.2 0.;0.3 -0.2 -3;1e3 0.1 0.]
    z = [1. -1 0.25;0.5 -1.5 2;1 2 -1]
    p = policy_gradient(m,x,start)
    @test p.objective ≈ dot(start,policy_evaluation(m,p.policy))
    @test p.values ≈ policy_evaluation(m,p.policy)
    @test p.occupancy[3]==0 && 1<sum(p.occupancy)<10
    @test all(iszero,p.gradient[:,3])
    @test all(iszero,p.gradient[.!m.legal]) && all(iszero,p.policy[.!m.legal])
    @test all(==(-Inf),p.q[.!m.legal])
    @test maximum(abs,sum(p.gradient;dims=1))<1e-12
    @test policy_gradient(m,x .+ 7,start).gradient ≈ p.gradient
    h = 1e-5
    grad(x) = policy_gradient(m,x,start).gradient
    Hv = policy_hessian_vector(m,x,start,z)
    @test Hv ≈ (grad(x+h*z)-grad(x-h*z))/(2h) atol=1e-8
    @test dot(Hv,x) ≈ dot(z,policy_hessian_vector(m,x,start,x)) atol=1e-11
    @test maximum(abs,policy_hessian_vector(m,x,start,ones(3,3))) < 1e-12
    for i in eachindex(x)
        dx = zeros(size(x))
        dx[i] = h
        delta = policy_gradient(m,x+dx,start).objective - policy_gradient(m,x-dx,start).objective
        @test p.gradient[i] ≈ delta/(2h) atol=1e-8
    end
    y = natural_policy_step(m,x,start)
    @test y[:,3]==x[:,3] && y[.!m.legal]==x[.!m.legal]
    @test policy_gradient(m,y,start).objective > p.objective
    for s in 1:3
        col = p.policy[:,s]
        F = p.occupancy[s]*(Diagonal(col)-col*col')
        @test F*(y-x)[:,s] ≈ p.gradient[:,s] atol=1e-12
    end
    @test_throws DimensionMismatch policy_gradient(m,x,[1])
    @test_throws DimensionMismatch policy_gradient(m,x[:,1:2],start)
    @test_throws DimensionMismatch policy_hessian_vector(m,x,start,ones(2,3))
    @test_throws ArgumentError policy_gradient(m,x,[1,1,0])
    @test_throws ArgumentError policy_gradient(m,x,[0.8,-0.1,0.3])
    @test_throws ArgumentError policy_gradient(m,x .* NaN,start)
    @test_throws ArgumentError natural_policy_step(m,x,start;step_size=0)
    @test_throws ArgumentError policy_gradient(FiniteMDP(m.rewards,t;discount=1),x,start)
end

@testset "TRPO checks actual old-to-new KL" begin
    m = FiniteMDP(reshape([0,1],2,1),zeros(1,2,1))
    x = reshape([0.,-4],2,1)
    p = policy_gradient(m,x,[1])
    step = tabular_trpo(m,x,[1];max_kl=0.02)
    q = policy_gradient(m,step.logits,[1])
    @test step.accepted && 0<step.fraction<1
    @test 0 < step.kl <= 0.02
    @test step.kl ≈ sum(p.policy .* log.(p.policy ./ q.policy))
    @test step.surrogate_gain ≈ q.objective-p.objective
    rejected = tabular_trpo(m,x,[1];max_kl=0.02,max_backtracks=1)
    @test !rejected.accepted && rejected.logits==x
    @test x==reshape([0.,-4],2,1)
    flat = FiniteMDP(ones(2,1),zeros(1,2,1))
    @test !tabular_trpo(flat,x,[1]).accepted
    @test_throws ArgumentError tabular_trpo(m,x,[1];max_kl=Inf)
    @test_throws ArgumentError tabular_trpo(m,x,[1];max_backtracks=0)
end

@testset "Policy derivatives retain small reward gaps and TRPO is scale invariant" begin
    x = zeros(2,1)
    for (offset,gamma) in ((1e12,0.999999),(0.,prevfloat(1.)))
        m = FiniteMDP(reshape([offset,offset+1],2,1),ones(1,2,1);discount=gamma)
        stats = policy_gradient(m,x,[1.])
        @test vec(stats.advantage) ≈ [-0.5,0.5]
        @test vec(stats.gradient) ≈ [-0.25,0.25]/(1-gamma)
        @test iszero(policy_hessian_vector(m,x,[1.],reshape([1.,-1.],2,1)))
    end
    transitions = zeros(3,2,3)
    transitions[2,1,1] = transitions[3,2,1] = 1
    tied = FiniteMDP([0. 1e18 1e18; 1. 1e18 1e18],transitions;discount=0.5)
    @test policy_gradient(tied,zeros(2,3),[1.,0.,0.]).gradient[:,1] ≈ [-0.25,0.25]
    opposite(r) = FiniteMDP(reshape([-r,r],2,1),zeros(1,2,1);discount=0)
    @test vec(policy_gradient(opposite(1e308),x,[1.]).gradient) ≈ [-5e307,5e307]
    step(r) = tabular_trpo(opposite(r),x,[1.])
    unit = step(1.)
    for r in (1e-180,1e160,1e308)
        result = step(r)
        @test result.accepted
        @test result.logits ≈ unit.logits
        @test result.kl ≈ unit.kl
        @test result.surrogate_gain/r ≈ unit.surrogate_gain
    end
    @test iszero(x)
end
