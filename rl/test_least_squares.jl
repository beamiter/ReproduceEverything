@testset "LSTDQ sample weights, terminal mass and ridge" begin
    rows = [Transition(1,1,0,1,false),Transition(1,1,3,0,true),Transition(1,2,-1,0,true)]
    data = TabularDataset(1,3,rows;discount=0.5)
    basis = reshape([1 0 -10;0 1 -10],2,3,1)
    p = reshape([0.25,0.75,0],3,1)
    fit = lstdq(data,basis,p)
    @test fit.weights ≈ [1.4,-1]
    @test fit.values ≈ [-0.4]
    @test fit.q[3,1] == -Inf
    @test fit.policy == p
    @test fit.residual < 1e-12
    @test fit.values ≈ fitted_q_evaluation(data,p).values
    @test lstdq(data,basis,[1]).values ≈ [2.0]

    # Shared scalar feature. Three rewards sum to 2, with one continuation.
    # A = (3 - 0.5)/3, b = 2/3. Scaling the sample count leaves ridge fixed.
    constant = ones(Float32,1,3,1)
    @test lstdq(data,constant,p).weights ≈ [0.8]
    @test lstdq(data,constant,p;ridge=0.5).weights ≈ [0.5]
    doubled = TabularDataset(1,3,vcat(rows,rows);discount=0.5)
    @test lstdq(doubled,constant,p;ridge=0.5).weights ≈ [0.5]
    redundant = ones(2,3,1)
    @test_throws ArgumentError lstdq(data,redundant,p)
    @test lstdq(data,redundant,p;ridge=1).weights ≈ [0.25,0.25]
    @test lspi(data,constant;initial=[2]).policy == [1]
end

@testset "LSTDQ against a per-transition instrumental-variable solve" begin
    rng = MersenneTwister(7291)
    for trial in 1:8
        rows = [Transition(s,a,randn(rng),rand(rng,1:4),rand(rng)<0.35)
                for s in 1:4 for a in 1:3 for j in 1:rand(rng,1:8)]
        data = TabularDataset(4,3,rows;discount=0.9)
        x = randn(rng,5,3,4)
        p = rand(rng,3,4)
        p ./= sum(p;dims=1)
        system = zeros(5,5)
        rhs = zeros(5)
        for t in rows
            z = x[:,t.action,t.state]
            future = t.terminated ? zeros(5) : x[:,:,t.next_state]*p[:,t.next_state]
            system .+= z*(z-0.9future)'
            rhs .+= z .* t.reward
        end
        estimate = lstdq(data,x,p;ridge=0.1)
        @test estimate.weights ≈ (system + (0.1length(rows))*LinearAlgebra.I) \ rhs
        @test estimate.values ≈ [dot(estimate.q[:,s],p[:,s]) for s in 1:4]
        @test estimate.residual < 1e-12
    end
end

@testset "LSPI learns a chain using four weights for six observed pairs" begin
    rows = [Transition(s,1,0.25,0,true) for s in 1:3]
    append!(rows,[Transition(1,2,0,2,false),Transition(2,2,0,3,false),Transition(3,2,2,0,true)])
    data = TabularDataset(3,3,rows;discount=0.75)
    x = zeros(4,3,3)
    x[1,1,:] .= 1
    x[1,3,:] .= 100 # unsupported action with a large predicted reward
    for s in 1:3
        x[s+1,2,s] = 1
    end
    initial = ones(Int,3)
    early = lspi(data,x;initial,max_iterations=1)
    @test early.policy == initial
    @test early.greedy == [1,1,2]
    @test early.termination == :limit && !early.converged
    @test early.values ≈ fill(0.25,3)
    result = lspi(data,x;initial)
    @test result.policy == result.greedy == [2,2,2]
    @test result.converged && result.termination == :stable && result.iterations==4
    @test result.weights ≈ [0.25,1.125,1.5,2]
    @test result.values ≈ policy_iteration(data.model).values
    @test all(==(-Inf),result.q[3,:])
    @test initial == ones(Int,3)
    @test lspi(data,x;initial=result.policy).iterations == 1

    # Off-policy projection can cycle. A changes sign between the two
    # policies, reversing which action has the higher predicted value.
    cyclic = TabularDataset(1,2,[Transition(1,a,1,1,false) for a in 1:2];discount=0.9)
    basis = reshape([1.,2.],1,2,1)
    result = lspi(cyclic,basis)
    @test !result.converged && result.termination == :cycle && result.iterations==2
    @test result.policy == [2] && result.greedy == [1]
    @test result.values ≈ lstdq(cyclic,basis,result.policy).values
end

@testset "Least squares contracts" begin
    d = TabularDataset(1,2,[Transition(1,1,1,0,true)])
    x = ones(1,2,1)
    @test_throws DimensionMismatch lstdq(d,ones(1,1,2),[1])
    @test_throws DimensionMismatch lspi(d,zeros(0,2,1))
    @test_throws ArgumentError lstdq(d,fill(NaN,1,2,1),[1])
    @test_throws ArgumentError lstdq(d,fill(floatmax(Float64),1,2,1),[1])
    @test_throws ArgumentError lstdq(d,x,[2])
    @test_throws ArgumentError lstdq(d,x,reshape([0.9,0.1],2,1))
    @test_throws ArgumentError lspi(d,x;initial=[2])
    @test_throws ArgumentError lspi(d,x;initial=ones(2,1))
    for ridge in (-1.0,Inf,NaN,true)
        @test_throws ArgumentError lstdq(d,x,[1];ridge)
        @test_throws ArgumentError lspi(d,x;ridge)
    end
    for limit in (false,true,0,-1)
        @test_throws ArgumentError lspi(d,x;max_iterations=limit)
    end
end
