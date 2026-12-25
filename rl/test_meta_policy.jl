@testset "Meta gradients across multiple support and query states" begin
    transition = zeros(2,2,2)
    transition[:,1,1] .= [0.4,0.2]
    transition[:,2,1] .= [0.2,0.8]
    transition[:,1,2] .= [0.5,0.3]
    support = FiniteMDP([1. -1;0 1],transition;discount=0.8)
    query = FiniteMDP([0.1 0.9;-0.2 1.],transition;discount=0.6)
    a = (mdp=support,start=[1.,0.],query=(mdp=query,start=[0.,1.]))
    b = (mdp=query,start=[0.6,0.4])
    x = [0.3 -0.2;0.1 0.8]
    saved = copy(x)
    opts = (;inner_lr=0.35,steps=3)
    fit = meta_policy_gradient(x,[a,a];opts...)
    meta = meta_policy_gradient(x,(a,b);opts...)
    @test fit.direction ≈ meta_policy_gradient(x,(a,);opts...).direction
    @test meta.before ≈ (policy_gradient(query,x,[0,1]).objective +
                         policy_gradient(query,x,b.start).objective)/2
    function average(theta)
        aa = adapt_policy(support,theta,a.start;opts...)
        bb = adapt_policy(query,theta,b.start;opts...)
        return (policy_gradient(query,aa,a.query.start).objective +
                policy_gradient(query,bb,b.start).objective)/2
    end
    @test meta.after ≈ average(x)
    for i in eachindex(x)
        delta = zeros(size(x))
        delta[i] = 1e-5
        @test meta.direction[i] ≈ (average(x+delta)-average(x-delta))/2e-5 atol=1e-8
    end
    init = copy(x)
    for _ in 1:opts.steps
        init += opts.inner_lr .* policy_gradient(support,init,a.start).gradient
    end
    @test adapt_policy(support,x,a.start;opts...) ≈ init
    first_order = meta_policy_gradient(x,(a,);opts...,method=:fomaml)
    @test first_order.direction ≈ policy_gradient(query,init,a.query.start).gradient
    @test !isapprox(first_order.direction,fit.direction)
    reptile = meta_policy_gradient(x,(a,);opts...,method=:reptile)
    @test reptile.direction ≈ init-x
    @test x==saved
    for method in (:maml,:fomaml,:reptile)
        current = copy(x)
        stats = meta_policy_update!(current,(a,b);method,outer_lr=0.1,opts...)
        @test current ≈ x + 0.1 .* stats.direction
        @test stats.after ≈ meta.after
    end
    @test average(x+0.01*meta.direction) > average(x)
    @test_throws ArgumentError meta_policy_update!(x,(a,);method=:missing)
    @test_throws ArgumentError meta_policy_update!(x,();outer_lr=0.5)
    @test_throws ArgumentError meta_policy_update!(x,(a,);inner_lr=NaN)
    @test_throws ArgumentError meta_policy_update!(x,(a,);steps=0)
    @test_throws ArgumentError meta_policy_update!(x,(a,);outer_lr=-1)
    @test_throws ArgumentError meta_policy_update!(x,(a,(mdp=query,start=[1,1])))
    @test x==saved
end
