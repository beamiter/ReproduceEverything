@testset "Finite MDP policy evaluation and optimality" begin
    t = zeros(2,2,2)
    t[:,2,1] = [0.2,0.8]
    t[2,2,2] = 0.75
    m = FiniteMDP([1 2;0 0.5],t;discount=0.9)
    @test policy_evaluation(m,[1,1]) == [1,2]
    @test policy_evaluation(m,[1,2]) ≈ [1,0.5/(1-0.9*0.75)]
    mixed = policy_evaluation(m,[0.5 1.;0.5 0.])
    @test mixed ≈ [(0.5+0.9*0.4*2)/(1-0.9*0.1),2]
    v = value_iteration(m)
    p = policy_iteration(m;initial=[1,2])
    @test v.converged && p.converged
    @test v.policy == p.policy == [2,1]
    @test v.values ≈ [1.44/0.82,2.]
    @test p.values ≈ v.values
    @test v.residual == maximum(abs,vec(maximum(v.q;dims=1))-v.values)
    @test value_iteration(m;max_iterations=1).values == [1.,2.]
    @test !value_iteration(m;max_iterations=1).converged
    @test !policy_iteration(m;max_iterations=1).converged
    # Exhaust all eight deterministic policies on independent random tasks.
    rng = MersenneTwister(728)
    for _ in 1:8
        transitions = rand(rng,3,2,3)
        transitions ./= sum(transitions;dims=1)
        task = FiniteMDP(randn(rng,2,3),transitions;discount=0.85)
        best = fill(-Inf,3)
        for policy in Iterators.product(1:2,1:2,1:2)
            result = policy_evaluation(task,collect(policy))
            best = max.(best,result)
        end
        @test maximum(abs,value_iteration(task).values-best) < 1e-8
        @test maximum(abs,policy_iteration(task).values-best) < 1e-8
    end
end

@testset "Entropy and finite horizons" begin
    # Identical self-loops yield exactly log(2) entropy per step.
    m = FiniteMDP(fill(3.,3,1),ones(1,3,1);discount=0.75,legal=reshape(Bool[1,0,1],3,1))
    result = soft_value_iteration(m;temperature=0.2)
    @test result.values ≈ [(3+0.2log(2))/0.25]
    @test vec(result.policy) == [0.5,0,0.5]
    @test policy_evaluation(m,result.policy) ≈ [12.]
    @test result.q[2,1] == -Inf
    @test policy_iteration(m).policy == [1]
    @test soft_value_iteration(m;temperature=1e-100).values ≈ [12.]
    wide = FiniteMDP(reshape([1e308,-1e308],2,1),zeros(1,2,1))
    soft = soft_value_iteration(wide;temperature=1e308)
    @test vec(soft.policy) ≈ [1,exp(-2)] ./ (1+exp(-2))
    @test soft.values[1]/1e308 ≈ 1+log1p(exp(-2))
    masked = FiniteMDP(fill(-1e300,2,1),zeros(1,2,1);legal=reshape(Bool[0,1],2,1))
    @test vec(soft_value_iteration(masked;temperature=1e-100).policy) == [0.,1.]
    @test backward_induction(m,0;terminal_values=[4.]).values == fill(4.,1,1)
    @test backward_induction(m,2;terminal_values=[4.]).values == [7.5 6. 4.]
    @test_throws ArgumentError policy_evaluation(m,[2])
    @test_throws ArgumentError policy_evaluation(m,fill(1/3,3,1))
    @test_throws DimensionMismatch policy_evaluation(m,[1,2])
    @test_throws ArgumentError soft_value_iteration(m;temperature=0)
    @test_throws ArgumentError value_iteration(m;tolerance=NaN)
    @test_throws ArgumentError policy_iteration(m;max_iterations=0)
    @test_throws ArgumentError backward_induction(m,-1)
    @test_throws ArgumentError backward_induction(m,1;terminal_values=[Inf])

    t = zeros(2,2,2)
    t[2,2,1] = 1
    m = FiniteMDP([1 2;0 -1],t;discount=1)
    finite = backward_induction(m,2)
    @test finite.policy == [2 1;1 1]
    @test finite.values == [2 1 0;2 2 0]
    @test_throws ArgumentError value_iteration(m)
    @test_throws ArgumentError policy_evaluation(m,[1,1])
    @test_throws ArgumentError FiniteMDP(ones(2,2),ones(2,2,2))
    @test_throws ArgumentError FiniteMDP(ones(2,2),-t)
    @test_throws ArgumentError FiniteMDP(ones(2,2),t;legal=falses(2,2))
    @test_throws ArgumentError FiniteMDP(fill(NaN,2,2),t)
    @test_throws DimensionMismatch FiniteMDP(ones(2,2),zeros(2,2))
    @test_throws ArgumentError FiniteMDP(ones(2,2),t;discount=2)
end
