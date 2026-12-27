@testset "Recurrent actor" begin
    # h_t = h_{t-1} + x_t, Q = (h_t, -h_t).
    cell = Flux.RNNCell(1=>1,identity;bias=false)
    cell.Wi .= 1
    cell.Wh .= 1
    model = RecurrentQNetwork(cell,Flux.Dense(reshape(Float32[1,-1],2,1),false))

    @testset "Overlapping windows, tail alignment and episode boundaries" begin
        # The environment overwrites the same vector on every call.
        obs = zeros(Float32,1)
        start(rng) = fill!(obs,1)
        function advance(action,rng)
            t = Int(only(obs))
            obs[1] += 1
            return t == 9 ? nothing : obs,t,t == 9
        end
        full = collect_recurrent_episode(model,start,advance;sequence_length=4,stride=3,
                                         max_steps=12,rng=MersenneTwister(721))
        @test full.steps == 9 && full.return_sum == 45 && full.terminated
        a,b,c = full.sequences
        @test length(full.sequences) == 3
        @test [s.initial_state for s in full.sequences] == [[0],[6],[15]]
        @test all(s -> s.actions == ones(Int,4),full.sequences)
        @test vec(a.observations) == 1:5 && vec(b.observations) == 4:8
        @test vec(c.observations[:,1:4]) == 6:9 && isnan(c.observations[1,end])
        @test a.rewards == 1:4 && b.rewards == 4:7 && c.rewards == 6:9
        @test !any(a.terminated) && !any(b.terminated)
        @test c.terminated == Bool[0,0,0,1]

        # The first two windows bootstrap from h_5 = 15 and h_8 = 36.
        config = DQNConfig(discount=0.5)
        y = recurrent_dqn_targets(model,model,full.sequences;burn_in=1,config)
        @test y[end,:] == [4+0.5*15,7+0.5*36,9]

        cut = collect_recurrent_episode(model,start,advance;sequence_length=4,stride=3,
                                        max_steps=7,rng=MersenneTwister(722))
        @test cut.steps == 7 && cut.return_sum == 28 && !cut.terminated
        @test length(cut.sequences) == 2 && !any(last(cut.sequences).terminated)
        @test recurrent_dqn_targets(model,model,cut.sequences;burn_in=1,config) == y[:,1:2]
        a.observations[1,end] = -100
        @test b.observations[1,2] == 5

        short = collect_recurrent_episode(model,start,(a,rng) -> (nothing,2,true);
                                          sequence_length=2)
        @test short.steps == 1 && short.return_sum == 2 && short.terminated
        @test isempty(short.sequences)
    end

    @testset "Greedy and exploratory actions both advance memory" begin
        inputs = [-2,1,3]
        i = Ref(1)
        function advance_sign(action,rng)
            i[] += 1
            done = i[] > length(inputs)
            return done ? [NaN] : [inputs[i[]]],action,done
        end
        greedy = collect_recurrent_episode(model,rng -> [first(inputs)],advance_sign;
                                           sequence_length=1,max_steps=3,epsilon=0)
        @test [only(s.actions) for s in greedy.sequences] == [2,2,1]
        @test [only(s.initial_state) for s in greedy.sequences] == [0,-2,-1]
        @test greedy.terminated && greedy.return_sum == 5

        function sample_episode(seed)
            collect_recurrent_episode(model,rng -> [rand(rng,1:4)],
                (a,rng) -> ([1],rand(rng,1:10),false);sequence_length=4,
                max_steps=24,epsilon=1,rng=MersenneTwister(seed))
        end
        first_run,second_run = sample_episode(724),sample_episode(724)
        @test first_run.return_sum == second_run.return_sum
        @test all(s.actions == r.actions && s.rewards == r.rewards &&
                  s.observations == r.observations for (s,r) in
                  zip(first_run.sequences,second_run.sequences))
        @test Set(vcat((s.actions for s in first_run.sequences)...)) == Set([1,2])
        initial = first(first_run.sequences).observations[1,1]
        @test only(last(first_run.sequences).initial_state) == initial + 19
    end

    @testset "Invalid inputs and callbacks" begin
        fail(args...) = error("invalid configuration should fail before reset")
        for opts in ((;sequence_length=0),(;sequence_length=true),
                     (;sequence_length=2,stride=3),(;sequence_length=2,stride=0),
                     (;sequence_length=2,max_steps=0),(;sequence_length=2,epsilon=NaN),
                     (;sequence_length=2,epsilon=true),(;sequence_length=2,epsilon=1.1))
            @test_throws ArgumentError collect_recurrent_episode(model,fail,fail;opts...)
        end
        run_once(x,y) = collect_recurrent_episode(model,rng -> x,(a,rng) -> y;sequence_length=1)
        @test_throws ArgumentError run_once([NaN],nothing)
        @test_throws ArgumentError run_once([1],([1e100],0,false))
        @test_throws ArgumentError run_once([1],(nothing,Inf,true))
        @test_throws ArgumentError run_once([1],([1],0,2))
        @test_throws ArgumentError run_once([1],([1],0,false,true))
        @test_throws DimensionMismatch run_once(Float32[],nothing)
        @test_throws DimensionMismatch run_once([1],(nothing,0,false))
        @test_throws DimensionMismatch run_once([1],([1,2],0,false))
    end
end
