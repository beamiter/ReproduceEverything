@testset "R2D2 signed value transform and inverse" begin
    @test r2d2_rescale(-8) ≈ -2.008
    @test r2d2_unscale(2.008) ≈ 8
    @test r2d2_rescale(1e-24;epsilon=0) ≈ 5e-25
    @test r2d2_unscale(-1e-24;epsilon=0) ≈ -2e-24
    values = [-1e300,-1e40,-8.0,-1e-24,0.0,1e-24,3.0,1e40,1e300]
    for epsilon in (0,1e-20,0.001,0.25,10)
        predictions = r2d2_rescale.(values;epsilon)
        @test all(diff(predictions) .> 0)
        for (x,y) in zip(values,predictions)
            @test r2d2_unscale(y;epsilon) ≈ x rtol=2e-15
        end
    end
    @test r2d2_unscale(1e300;epsilon=1e300) ≈ 1
    wide = r2d2_rescale(floatmax(Float64);epsilon=0)
    @test r2d2_unscale(wide;epsilon=0) ≈ floatmax(Float64)
    for transform in (r2d2_rescale,r2d2_unscale)
        for epsilon in (true,-0.5,Inf,NaN,big"1e400")
            @test_throws ArgumentError transform(1;epsilon)
        end
        @test_throws ArgumentError transform(Inf)
        @test_throws ArgumentError transform(NaN)
    end
    @test_throws ArgumentError r2d2_rescale(floatmax(Float64);epsilon=2)
    @test_throws ArgumentError r2d2_unscale(1e200;epsilon=0)
end

@testset "R2D2 bootstrap, targets and priorities use consistent units" begin
    function constant_q(readout)
        cell = Flux.RNNCell(1=>1,identity;bias=false)
        cell.Wi .= 1
        cell.Wh .= 0
        return RecurrentQNetwork(cell,Dense(reshape(Float32.(readout),:,1),false))
    end
    online = constant_q([2,1])
    target = constant_q([-1.75,4])
    fragment(done,last) = RecurrentSequence(Float32[1 1 1 1 last],ones(Int,4),
                           [99,1,-2,4],[false,false,false,done])
    a,b = fragment(false,1),fragment(true,NaN)
    options = (;burn_in=1,n_steps=2,config=DQNConfig(discount=0.5))
    # With epsilon = 1/4 the target head represents raw returns [-3,8].
    # Double Q selects the first. Only the cut fragment bootstraps at the end.
    h(x) = sign(x) * (sqrt(1+abs(x)) - 1) + 0.25x
    y = recurrent_dqn_targets(online,target,[a,b];options...,rescale_epsilon=0.25)
    @test y ≈ h.([-0.75 -0.75; -0.75 0; 2.5 4])
    single = recurrent_dqn_targets(online,target,[a];options...,rescale_epsilon=0.25,
                                  config=DQNConfig(discount=0.5,double_q=false))
    @test vec(single) ≈ h.([2,2,8])
    plain = recurrent_dqn_targets(online,target,[a];options...,rescale_epsilon=nothing)
    @test vec(plain) == [-0.4375,-0.4375,3.125]
    full = recurrent_dqn_targets(online,target,[b];options...,n_steps=3,rescale_epsilon=0)
    @test vec(full) ≈ sqrt.([2,1,5]) .- 1

    opt = Flux.setup(Descent(0.1f0),online)
    config = DQNConfig(discount=0)
    seq = RecurrentSequence(Float32[1 1 NaN],[1,1],[3,-8],[false,false])
    saved = copy.(Flux.trainables(online))
    for rescale_epsilon in (true,-1,NaN,Inf)
        @test_throws ArgumentError recurrent_dqn_update!(online,target,opt,[seq];config,rescale_epsilon)
    end
    @test saved == Flux.trainables(online)
    buffer = PrioritizedReplayBuffer{RecurrentSequence}(1;rng=MersenneTwister(535))
    push!(buffer,seq)
    result = recurrent_dqn_replay_update!(online,target,opt,buffer,1;
                                          config,eta=0.5,rescale_epsilon=0.25)
    @test vec(result.targets) ≈ [1.75,-4]
    @test vec(result.errors) ≈ [0.25,6]
    @test result.loss ≈ (0.5*0.25^2 + 5.5)/2
    @test only(result.priorities) ≈ 0.5*6 + 0.5*(0.25+6)/2
    @test only(buffer.priorities) ≈ Float32(only(result.priorities)) + buffer.epsilon
    @test online.head.weight[1] ≈ 2 - 0.1*(0.25+1)/2
    @test target.head.weight[1] == -1.75
end
