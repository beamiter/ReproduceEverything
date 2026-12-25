# A linear cell makes both recurrent histories and BPTT hand-computable.
function linear_recurrent_q(input,recurrent,readout)
    cell = Flux.RNNCell(1=>1,identity;bias=false)
    cell.Wi .= input
    cell.Wh .= recurrent
    return RecurrentQNetwork(cell,Dense(reshape(Float32.(readout),:,1),false))
end

@testset "Double recurrent targets use separate histories and actual horizons" begin
    online = linear_recurrent_q(1,1,[2,1])
    target = linear_recurrent_q(2,0.5,[3,5])
    fragment(done,last) = RecurrentSequence(Float32[2 1 1 1 last],ones(Int,4),
                            [99,1,2,3],[false,false,false,done];initial_state=[4])
    a,b = fragment(false,1),fragment(true,NaN)
    config = DQNConfig(discount=0.5)
    y = recurrent_dqn_targets(online,target,[a,b];burn_in=1,n_steps=2,config)
    # Frozen h: 6 after burn-in, then 5, 4.5, 4.25, 4.125.
    # Online prefers action one. Target prefers action two.
    @test y == [5.1875 5.1875; 6.59375 3.5; 9.1875 3.0]
    single = recurrent_dqn_targets(online,target,[a];burn_in=1,n_steps=2,
                                   config=DQNConfig(discount=0.5,double_q=false))
    @test single[1,1] == 2 + 0.25*5*4.25
    @test single[end,1] == 3 + 0.5*5*4.125
    full = recurrent_dqn_targets(online,target,[b];burn_in=1,n_steps=99,config)
    @test vec(full) == [2.75,3.5,3.]
    unused = fragment(false,NaN)
    @test vec(recurrent_dqn_targets(online,target,[unused];burn_in=1,
              config=DQNConfig(discount=0))) == [1.,2.,3.]
    @test_throws ArgumentError recurrent_dqn_targets(online,target,[unused];config)
    @test_throws ArgumentError recurrent_dqn_targets(online,target,[a];burn_in=4)
    @test_throws ArgumentError recurrent_dqn_targets(online,target,[a];n_steps=false)
    @test_throws DimensionMismatch recurrent_dqn_targets(online,target,
        [a,RecurrentSequence(ones(1,2),[1],[1],[true])])
    @test_throws DimensionMismatch recurrent_dqn_targets(online,target,
        [RecurrentSequence(ones(1,2),[1],[1],[true];initial_state=[1,2])])
end

@testset "Burn-in is detached, suffix recurrence receives gradients" begin
    a = RecurrentSequence(Float32[2 0 0 NaN],[1,1,1],[99,0,1],[false,false,true])
    b = RecurrentSequence(Float32[2 0 0 NaN],[1,1,1],[99,6,1],[false,false,true])
    model = linear_recurrent_q(1,1,[1])
    frozen = deepcopy(model)
    opt = Flux.setup(Descent(0.1f0),model)
    config = DQNConfig(discount=0,huber_delta=10)
    result = recurrent_dqn_update!(model,frozen,opt,[a,b];burn_in=1,config,eta=0.75,weights=[1,0])
    @test result.errors == [2. -4.; 1. 1.]
    @test result.loss ≈ 1.25
    @test result.priorities == [1.875,3.625]
    # No input signal in the suffix: Wi must not get a gradient through
    # the prefix. dL/dWh=(2*2+1*4)/2, using both suffix steps.
    @test only(model.cell.Wi) == 1
    @test only(model.cell.Wh) ≈ 0.6f0
    @test only(model.head.weight) ≈ 0.7f0
    @test only(frozen.cell.Wh) == only(frozen.head.weight) == 1

    m = deepcopy(frozen)
    opt2 = Flux.setup(Descent(0.1f0),m)
    weighted = recurrent_dqn_update!(m,frozen,opt2,[a,b];burn_in=1,config,weights=[1,3])
    @test weighted.loss ≈ (1.25+3*4.25)/4
    saved = copy.(Flux.trainables(m))
    @test_throws ArgumentError recurrent_dqn_update!(m,m,opt2,[a])
    @test_throws ArgumentError recurrent_dqn_update!(m,frozen,opt2,[a];eta=1.1)
    @test_throws ArgumentError recurrent_dqn_update!(m,frozen,opt2,[a];weights=[0])
    @test_throws DimensionMismatch recurrent_dqn_update!(m,frozen,opt2,[a];weights=[1,1])
    @test saved == Flux.trainables(m)
end

@testset "Whole sequences sampled with importance weights" begin
    model = linear_recurrent_q(1,1,[1])
    frozen = deepcopy(model)
    opt = Flux.setup(Descent(0.1f0),model)
    buffer = PrioritizedReplayBuffer{RecurrentSequence}(4;alpha=1,rng=MersenneTwister(352))
    for i in 1:4
        push!(buffer,RecurrentSequence(Float32[i 0 NaN],[1,1],[0,0],[false,true]);priority=i)
    end
    samples,slots,weights = sample_batch(deepcopy(buffer),4;beta=0.6)
    @test_throws ArgumentError recurrent_dqn_replay_update!(model,frozen,opt,buffer,4;weights=nothing)
    result = recurrent_dqn_replay_update!(model,frozen,opt,buffer,4;burn_in=1,beta=0.6,
                                          config=DQNConfig(huber_delta=10))
    @test result.slots==slots && result.weights==weights
    @test result.priorities == slots
    @test result.loss ≈ sum(Float64.(weights) .* slots.^2)/(2sum(Float64.(weights)))
    @test buffer.priorities[slots] ≈ Float32.(result.priorities) .+ buffer.epsilon
    @test all(s -> length(s.actions)==2,samples)
end

@testset "Recurrent sequence shape and boundary validation" begin
    @test_throws ArgumentError RecurrentSequence(ones(1,3),[1,1],[1,1],[true,false])
    @test_throws ArgumentError RecurrentSequence(ones(1,2),[true],[1],[true])
    @test_throws ArgumentError RecurrentSequence(ones(1,2),[1],[NaN],[true])
    @test_throws ArgumentError RecurrentSequence(ones(1,2),[1],[1],[2])
    @test_throws DimensionMismatch RecurrentSequence(ones(1,3),[1],[1],[true])
    @test_throws DimensionMismatch RecurrentSequence(ones(1,2),[1],[1,2],[true])
    @test_throws ArgumentError RecurrentQNetwork(1,0,2)
    a = RecurrentQNetwork(2,3,2;rng=MersenneTwister(8))
    b = RecurrentQNetwork(2,3,2;rng=MersenneTwister(8))
    @test a(ones(Float32,2)) == b(ones(Float32,2))
    q,h = a(ones(Float32,2,4),zeros(Float32,3,4))
    @test size(q)==(2,4) && size(h)==(3,4)
end
