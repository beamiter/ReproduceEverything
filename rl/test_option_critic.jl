using Test, Random

@testset "Option-Critic frozen targets and three separate gradients" begin
    agent = OptionCriticAgent(2,2,2;discount=0.5,critic_lr=0.5,policy_lr=0.1,
                              termination_lr=0.2,termination_margin=0.2)
    agent.q .= [1 2; -1 6]
    agent.policy_logits[:,1,1] .= [0.,log(3)]
    agent.termination_logits[1,2] = log(3)
    before = deepcopy(agent)
    @test option_policy(agent,1,1) ≈ [0.25,0.75]
    @test option_termination(agent,2,1) ≈ 0.75
    g = option_critic_gradients(agent,1,1,1,1,2,false)
    @test g.target ≈ 1+0.5*(0.25*2+0.75*6)
    @test g.td_error ≈ 2.5
    @test g.q_gradient ≈ -2.5
    @test g.policy_gradient ≈ 2.5 .* [-0.75,0.75]
    @test g.termination_gradient ≈ 0.5*0.75*0.25*(-4+0.2)

    # Differentiate scalar objectives independently: fixed targets for Q,
    # fixed TD advantage for pi and fixed arrival values for beta.
    derivative(f,x) = (f(x+1e-5)-f(x-1e-5))/2e-5
    critic(q) = (q-3.5)^2/2
    actor(u,v) = -2.5*log(exp(u)/(exp(u)+exp(v)))
    termination(z) = 0.5*(-4+0.2)/(1+exp(-z))
    @test derivative(critic,1.) ≈ g.q_gradient
    @test derivative(z -> actor(z,log(3)),0.) ≈ g.policy_gradient[1]
    @test derivative(z -> actor(0,z),log(3)) ≈ g.policy_gradient[2]
    @test derivative(termination,log(3)) ≈ g.termination_gradient
    @test agent.q == before.q && agent.policy_logits == before.policy_logits
    @test agent.termination_logits == before.termination_logits

    @test option_critic_update!(agent,1,1,1,1,2,false) == g
    @test agent.q ≈ [2.25 2; -1 6]
    before.policy_logits[:,1,1] .-= 0.1 .* g.policy_gradient
    before.termination_logits[1,2] -= 0.2*g.termination_gradient
    @test agent.policy_logits ≈ before.policy_logits
    @test agent.termination_logits ≈ before.termination_logits
end

@testset "Option-Critic arrival, self-loop and shared policies" begin
    a = OptionCriticAgent(2,2,2;discount=1,critic_lr=1,policy_lr=0.1,termination_lr=1,
                          termination_margin=0.25,policy_groups=[1,1])
    a.q[:,1] .= [1,3]
    # Before the step option 1 is worse by 2. After the step it is best,
    # so using an updated Q in the termination derivative would flip sign.
    g = option_critic_update!(a,1,1,1,2,1,false)
    @test g.target == 4 && a.q[1,1] == 4
    @test a.termination_logits[1,1] == (2-0.25)/4
    @test option_policy(a,1,1) == option_policy(a,2,1)
    @test option_policy(a,2,1)[1] > 0.5
    @test option_policy(a,2,2) == [0.5,0.5]
    @test iszero(a.q[:,2]) && iszero(a.termination_logits[:,2])
    g2 = option_critic_update!(a,2,1,2,0,1,false)
    @test g2.target ≈ 4 && g2.termination_gradient > 0
    before = copy(a.termination_logits)
    g3 = option_critic_update!(a,1,2,2,-2,nothing,true)
    @test g3.target == -2 && iszero(g3.termination_gradient)
    @test before == a.termination_logits
    b = OptionCriticAgent(2,1,1;discount=0)
    @test option_critic_update!(b,1,1,1,1,nothing,false).target == 1
    @test iszero(b.termination_logits) && iszero(b.policy_logits)
end

@testset "Option-Critic execution and validation" begin
    a = OptionCriticAgent(2,2,2;rng=MersenneTwister(30),epsilon=1)
    ref = copy(a.rng)
    a.q[2,2] = 1
    a.termination_logits[:,1] .= -1000
    a.termination_logits[:,2] .= 1000
    a.policy_logits[:,1,1] .= [-1000,1000]
    @test option_policy(a,1,1) == [0,1]
    @test select_option(a,2;explore=false) == 2
    @test option_action(a,1,1;deterministic=true) == 2
    @test next_option(a,1,2,false;deterministic=true) == (;option=2,ended=true)
    @test next_option(a,2,2,false;deterministic=true) == (;option=2,ended=true)
    @test next_option(a,1,nothing,true) == (;option=nothing,ended=true)
    @test rand(a.rng) == rand(ref)
    @test option_action(a,1,1) == 2
    @test next_option(a,1,1,false) == (;option=1,ended=false)
    @test next_option(a,1,2,false;explore=false) == (;option=2,ended=true)

    @test_throws ArgumentError OptionCriticAgent(1,0,2)
    @test_throws ArgumentError OptionCriticAgent(1,1,true)
    @test_throws ArgumentError OptionCriticAgent(3,2,2;policy_groups=[1,3,1])
    @test_throws DimensionMismatch OptionCriticAgent(2,2,2;policy_groups=[1])
    for bad in ((;discount=NaN),(;epsilon=1.01),(;critic_lr=-1),(;policy_lr=true),
                (;termination_lr=Inf),(;termination_margin=-1))
        @test_throws ArgumentError OptionCriticAgent(2,2,2;bad...)
    end
    old = deepcopy(a)
    @test_throws ArgumentError option_critic_update!(a,1,1,1,Inf,2,false)
    @test_throws ArgumentError option_critic_update!(a,1,1,1,1,nothing,false)
    @test_throws ArgumentError option_critic_update!(a,1,true,1,1,2,false)
    @test_throws BoundsError option_critic_update!(a,1,1,3,1,2,false)
    @test_throws BoundsError option_critic_update!(a,1,1,1,1,3,false)
    @test a.q == old.q && a.policy_logits == old.policy_logits
    @test a.termination_logits == old.termination_logits
    huge = OptionCriticAgent(2,2,2;policy_lr=floatmax(Float64))
    @test_throws ArgumentError option_critic_update!(huge,1,1,1,4,2,false)
    @test iszero(huge.q) && iszero(huge.policy_logits) && iszero(huge.termination_logits)
end
