@testset "Batch support and fitted Bellman equations" begin
    records = [Transition(1,1,0,1,false),Transition(1,1,3,0,true),Transition(1,2,-1,0,true)]
    d = TabularDataset(1,3,records;discount=0.5)
    @test d.counts == reshape([2,1,0],3,1)
    @test vec(d.model.rewards)==[1.5,-1,0]
    @test vec(d.model.transitions)==[0.5,0,0]
    policy = reshape([0.25,0.75,0],3,1)
    fit = fitted_q_evaluation(d,policy)
    @test fit.policy==policy
    @test fit.converged && fit.residual<=1e-10
    @test fit.values ≈ [-0.4]
    @test fit.q[1,1] ≈ 1.4
    @test fit.q[2,1]==-1 && fit.q[3,1]==-Inf
    @test fitted_q_evaluation(d,[1]).values ≈ [2]
    @test fitted_q_iteration(d).values ≈ [2]
    @test fitted_q_iteration(d).policy==reshape([1.,0,0],3,1)
    short = fitted_q_iteration(d;max_iterations=1)
    @test !short.converged && short.iterations==1
    @test short.q[1,1]==1.5 && short.values==[1.5] && short.residual==0.375
    # A missing action must never win because all recorded rewards are negative.
    negative = TabularDataset(1,3,[Transition(1,2,-5,0,true)])
    @test fitted_q_iteration(negative).values==[-5.]
    @test fitted_q_iteration(negative).policy==reshape([0,1,0],3,1)
    @test_throws ArgumentError fitted_q_evaluation(d,[3])
    @test_throws ArgumentError fitted_q_evaluation(d,reshape([0,0,1],3,1))
    @test_throws ArgumentError fitted_q_evaluation(d,reshape([0.5,0,0],3,1))
    @test_throws DimensionMismatch fitted_q_evaluation(d,ones(3,2))
    @test_throws ArgumentError fitted_q_iteration(d;max_iterations=0)
    @test_throws ArgumentError fitted_q_iteration(d;tolerance=NaN)
    @test_throws ArgumentError TabularDataset(2,3,records)
    @test_throws ArgumentError TabularDataset(1,1,records)
    @test_throws ArgumentError TabularDataset(1,2,records;discount=1)
    @test_throws ArgumentError TabularDataset(1,1,[Transition(1,1,0,0,false)])
    @test_throws ArgumentError TabularDataset(1,1,[Transition(1,1,0,1,false;n_steps=2)])
    @test_throws ArgumentError TabularDataset(1,1,[Transition(0,1,1,1,true)])
end

@testset "Constrained policy improvement on a logged MDP" begin
    # Rare actions are appealing in state 1. No pair is frequent in state 2.
    records = [Transition(1,1,0,2,false),Transition(1,1,0,2,false),
               Transition(1,2,0,0,true),Transition(1,2,0,0,true),
               Transition(1,3,20,0,true),Transition(2,1,4,0,true),Transition(2,2,2,0,true)]
    d = TabularDataset(2,3,records;discount=0.8)
    base = [0.2 0.5;0.5 0.5;0.3 0.]
    fit = spibb(d,base;min_count=2)
    @test fit.converged
    @test fit.policy ≈ [0.7 0.5;0 0.5;0.3 0.]
    @test fit.values ≈ [0.7*0.8*3+0.3*20,3]
    @test fit.values ≈ policy_evaluation(d.model,fit.policy)
    @test spibb(d,base;min_count=3).policy==base
    @test spibb(d,base;min_count=1).values ≈ fitted_q_iteration(d).values
    @test fitted_q_iteration(d).values ≈ value_iteration(d.model).values
    @test !spibb(d,base;max_iterations=1).converged
    @test_throws ArgumentError spibb(d,base;min_count=0)
    @test_throws ArgumentError spibb(d,[3,3])
    @test base == [0.2 0.5;0.5 0.5;0.3 0.]
    # Conditional variational identity with a nonuniform baseline.
    temp = 0.75
    result = kl_regularized_iteration(d,base;temperature=temp)
    @test result.converged && result.residual<=1e-10
    @test result.policy[3,2]==0
    for s in 1:2
        ids = findall(>(0),base[:,s])
        w = base[ids,s] .* exp.(result.q[ids,s]./temp)
        @test result.policy[ids,s] ≈ w./sum(w)
        @test result.values[s] ≈ temp*log(sum(w))
        pi = result.policy[ids,s]
        @test result.values[s] ≈ dot(pi,result.q[ids,s] .- temp.*log.(pi./base[ids,s]))
    end
    @test all(fitted_q_evaluation(d,result.policy).values .>= result.values .- 1e-9)
    fixed = kl_regularized_iteration(d,[1,2];temperature=1e-30)
    @test fixed.values ≈ policy_evaluation(d.model,[1,2])
    @test fixed.policy == [1. 0;0 1;0 0]
    @test kl_regularized_iteration(d,base;temperature=1e15).values ≈ policy_evaluation(d.model,base)
    @test_throws ArgumentError kl_regularized_iteration(d,base;temperature=0)
    @test_throws ArgumentError kl_regularized_iteration(d,base;temperature=NaN)
end
