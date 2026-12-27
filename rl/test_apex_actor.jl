@testset "Ape-X actor" begin
    # Online picks action 1 for positive x. The target prefers action 2.
    online(x) = vcat(x,-x)
    target(x) = vcat(-x,2x)
    config = DQNConfig(discount=0.5)
    # The environment mutates one observation buffer across the entire run.
    obs = zeros(Float32,1)
    start(rng) = fill!(obs,1)
    function advance(action,rng)
        t = Int(only(obs))
        obs[1] += 1
        return t == 4 ? nothing : obs,t,t == 4
    end
    @testset "Double DQN residuals, n-step returns and final windows" begin
        full = collect_apex_episode(online,target,start,advance;max_steps=6,n_steps=2,config)
        @test full.steps == 4 && full.return_sum == 10 && full.terminated
        @test full.items isa Vector{Transition{Vector{Float32}}}
        @test [only(t.state) for t in full.items] == 1:4
        @test [t.action for t in full.items] == [1,1,1,1]
        @test [t.n_steps for t in full.items] == [2,2,2,1]
        @test [t.terminated for t in full.items] == [false,false,true,true]
        @test [t.reward for t in full.items] == [2,3.5,5,4]
        @test [only(t.next_state) for t in full.items[1:2]] == [3,4]
        @test all(t -> isnan(only(t.next_state)),full.items[3:4])
        # The first target is 1 + 0.5*2 + 0.25*(-3) = 1.25.
        @test full.errors == [-0.25,-0.5,-2,0]

        cut = collect_apex_episode(online,target,start,advance;max_steps=3,n_steps=2,config)
        @test cut.steps == 3 && cut.return_sum == 6 && !cut.terminated
        @test [t.n_steps for t in cut.items] == [2,2,1]
        @test !any(t -> t.terminated,cut.items)
        @test [only(t.next_state) for t in cut.items] == [3,4,4]
        # The last time-limited step bootstraps with 0.5, not 0.25.
        @test cut.errors == [-0.25,-0.5,2]
        single = collect_apex_episode(online,target,start,advance;max_steps=3,n_steps=2,
                                      config=DQNConfig(discount=0.5,double_q=false))
        @test single.errors == [-2.5,-3.5,-4]

        unused(x) = error("no active bootstrap values")
        short = collect_apex_episode(online,unused,start,(a,rng) -> (nothing,3,true);
                                     max_steps=10,config)
        @test short.errors == [-2] && only(short.items).n_steps == 1
        immediate = collect_apex_episode(online,unused,start,advance;max_steps=2,
                                         config=DQNConfig(discount=0))
        @test immediate.errors == [0,0]
    end

    @testset "Exploratory action values and private random streams" begin
        episode() = collect_apex_episode(online,target,start,(a,rng) -> ([1],0,false);
            max_steps=32,epsilon=1,rng=MersenneTwister(501),config=DQNConfig(discount=0))
        first_run,second_run = episode(),episode()
        actions = [t.action for t in first_run.items]
        @test Set(actions) == Set([1,2])
        @test [t.action for t in second_run.items] == actions
        @test first_run.errors == [a == 1 ? 1 : -1 for a in actions]
    end

    @testset "Invalid inputs, observations and Q values" begin
        fail(args...) = error("invalid settings should fail before reset")
        for opts in ((;max_steps=0),(;max_steps=true),(;max_steps=1,n_steps=false),
                     (;max_steps=1,n_steps=0),(;max_steps=1,epsilon=NaN),
                     (;max_steps=1,epsilon=true),(;max_steps=1,epsilon=1.1))
            @test_throws ArgumentError collect_apex_episode(online,target,fail,fail;opts...)
        end
        run_once(x,y;model=online,frozen=target) =
            collect_apex_episode(model,frozen,rng -> x,(a,rng) -> y;max_steps=1)
        @test_throws ArgumentError run_once([NaN],nothing)
        @test_throws ArgumentError run_once([1],([1e100],0,false))
        @test_throws ArgumentError run_once([1],(nothing,Inf,true))
        @test_throws ArgumentError run_once([1],([1],0,2))
        @test_throws ArgumentError run_once([1],([1],0,false,true))
        @test_throws DimensionMismatch run_once(Float32[],nothing)
        @test_throws DimensionMismatch run_once([1],(nothing,0,false))
        @test_throws DimensionMismatch run_once([1],([1,2],0,false))
        @test_throws DimensionMismatch run_once([1],nothing;model=vec)
        @test_throws DimensionMismatch run_once([1],([1],0,false);frozen=identity)
        @test_throws ArgumentError run_once([1],nothing;model=x -> x .* NaN)
        @test_throws ArgumentError run_once([1],([1],0,false);frozen=x -> target(x) .* Inf)
        @test_throws ArgumentError run_once([floatmax(Float32)],(nothing,-floatmax(Float32),true))
    end
end
