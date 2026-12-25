using Test, Flux, Random

function rl2_fixture()
    p = Flux.f64(RL2Policy(1,2;hidden_dim=1,rng=MersenneTwister(92)))
    p.cell.Wi .= [0.2 0.3 -0.2 0.4 0.5]
    p.cell.Wh .= 0.7
    p.head.weight .= reshape([1.,-1.],2,1)
    obs = reshape([1.,0.,1.,0.],1,2,2)
    actions = [1 2; 2 1]
    rewards = [1. 0.; -1. 2.]
    ends = Bool[1 1; 1 1]
    starts = Bool[1 1; 0 1]
    return p,obs,actions,rewards,ends,starts
end

@testset "RL² causal feedback and task-local hidden states" begin
    p,x,a,r,done,starts = rl2_fixture()
    z = rl2_logits(p,x,a,r,done;task_starts=starts)
    @test size(z)==(2,2,2)
    h1 = tanh(0.2)
    h2 = tanh(0.7*h1 + 0.3 + 0.4 + 0.5)
    @test z[:,:,1] ≈ [h1 h2; -h1 -h2]
    @test z[:,:,2] ≈ [h1 0; -h1 0]
    first = rl2_step(p,[1.])
    second = rl2_step(p,[0.],first.hidden;previous_action=1,previous_reward=1,previous_done=true)
    @test first.logits ≈ z[:,1,1]
    @test second.logits ≈ z[:,2,1]
    @test rl2_step(p,[0.],second.hidden;task_start=true,previous_action=2,
                   previous_reward=5,previous_done=true) == rl2_step(p,[0.])
    # This action and reward must not leak into their own predictions.
    a[2,:] .= [1,2]
    r[2,:] .= 100
    @test rl2_logits(p,x,a,r,done;task_starts=starts)==z
    done[1,1] = false
    @test rl2_logits(p,x,a,r,done;task_starts=starts)[1,2,1] ≈ tanh(0.7*h1+0.7)
    # The only possible route from Wi[1,1] to the second logit is
    # through the previous hidden state, since x[1,2,b] is zero.
    done[1,1] = true
    derivative(b) = only(Flux.gradient(m -> rl2_logits(m,x,a,r,done;task_starts=starts)[1,2,b],p))
    @test derivative(1).cell.Wi[1,1] ≈ (1-h2^2)*0.7*(1-h1^2)
    @test iszero(derivative(2).cell.Wi[1,1])
end

@testset "RL² cross-episode credit, detached weights and SGD" begin
    p,x,a,r,done,starts = rl2_fixture()
    w = [3.,1.]
    loss(model,rewards,weights) = rl2_loss(model,x,a,rewards,done;task_starts=starts,
                                            discount=0.5,weights)
    # First task spans two episodes. The second column has two tasks.
    z = rl2_logits(p,x,a,r,done;task_starts=starts)
    lp = logsoftmax(z;dims=1)
    expected = -(0.75*(0.5lp[1,1,1]-0.5lp[2,2,1])+0.25*2lp[1,2,2])/2
    @test loss(p,r,w) ≈ expected
    grad,dr,dw = Flux.gradient(loss,p,r,w)
    @test isnothing(dr) && isnothing(dw)
    plus,minus = deepcopy(p),deepcopy(p)
    plus.cell.Wh[1] += 1e-5
    minus.cell.Wh[1] -= 1e-5
    @test grad.cell.Wh[1] ≈ (loss(plus,r,w)-loss(minus,r,w))/2e-5 rtol=1e-6
    old = deepcopy(p)
    opt = Flux.setup(Descent(0.1),p)
    result = rl2_update!(p,opt,x,a,r,done;task_starts=starts,discount=0.5,weights=w)
    @test result.loss ≈ expected
    @test result.returns == [0.5 0; -1 2]
    @test p.cell.Wh ≈ old.cell.Wh .- 0.1 .* grad.cell.Wh
    @test p.head.weight ≈ old.head.weight .- 0.1 .* grad.head.weight
    @test p.cell.Wi != old.cell.Wi && p.cell.Wh != old.cell.Wh
end

@testset "RL² input and boundary validation" begin
    p,x,a,r,done,starts = rl2_fixture()
    opt = Flux.setup(Descent(0.1),p)
    old = copy.(Flux.trainables(p))
    @test_throws ArgumentError RL2Policy(1,true)
    @test_throws ArgumentError RL2Policy(1,2;hidden_dim=0)
    @test_throws DimensionMismatch rl2_step(p,[0.,1.])
    @test_throws DimensionMismatch rl2_step(p,[0.],zeros(2);previous_action=2)
    @test_throws BoundsError rl2_step(p,[0.],[1.];previous_action=0)
    @test_throws ArgumentError rl2_step(p,[0.],[1.];previous_action=true)
    @test_throws ArgumentError rl2_step(p,[NaN])
    @test_throws ArgumentError rl2_update!(p,opt,x,a,r,done;weights=[0,0])
    @test_throws ArgumentError rl2_update!(p,opt,x,a,r,done;discount=Inf)
    @test_throws DimensionMismatch rl2_logits(p,x,a,vec(r),done)
    @test_throws ArgumentError rl2_logits(p,x,trues(2,2),r,done)
    @test_throws BoundsError rl2_logits(p,x,a .+ 1,r,done)
    @test_throws ArgumentError rl2_logits(p,x,a,r .* Inf,done)
    @test_throws ArgumentError rl2_logits(p,x,a,r,done;task_starts=falses(2,2))
    @test_throws ArgumentError rl2_logits(p,x,a,r,2 .* done)
    done[1,2] = false
    @test_throws ArgumentError rl2_update!(p,opt,x,a,r,done;task_starts=starts)
    done[end,1] = false
    @test_throws ArgumentError rl2_update!(p,opt,x,a,r,done)
    @test old == Flux.trainables(p)
end
