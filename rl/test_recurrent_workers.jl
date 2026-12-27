import Distributed

@testset "Recurrent actors share a policy snapshot and commit in actor order" begin
    model = linear_recurrent_q(1,0,[1,-1])
    replay = IndexedReplayBuffer{RecurrentSequence}(8)
    # Positive observation => greedy action 1, then 2 after a weight flip.
    # Record both the actor index and a draw from its private stream.
    environment = i -> (rng -> Float32[i], (a,rng) -> (nothing,rand(rng,Float32),true))
    opts = (;epsilons=[0,0],episodes_per_actor=2,sequence_length=1,seed=291)
    collect_round!(buffer,pids;kwargs...) =
        collect_recurrent_round!(buffer,model,environment,pids;opts...,kwargs...)
    @test_throws ArgumentError collect_round!(replay,Int[])
    @test_throws ArgumentError collect_round!(replay,[Distributed.myid()])

    project = dirname(Base.active_project())
    pids = Distributed.addprocs(2;exeflags=`--project=$project --startup-file=no`)
    try
        entry = joinpath(@__DIR__,"rl_final.jl")
        Distributed.@everywhere pids include($entry)
        @test_throws ArgumentError collect_round!(replay,[pids[1],pids[1]])
        @test_throws DimensionMismatch collect_round!(replay,pids;epsilons=[0])
        @test_throws ArgumentError collect_round!(replay,pids;epsilons=[0,NaN])
        @test_throws ArgumentError collect_round!(replay,pids;episodes_per_actor=0)
        @test isempty(replay)

        stats = collect_round!(replay,pids).actors
        @test [s.pid for s in stats] == pids
        @test all(s -> s.episodes == s.terminated == s.steps == s.sequences == 2,stats)
        @test [s.observations[1,1] for s in replay.storage] == [1,1,2,2]
        @test all(s -> s.actions == [1],replay.storage)
        rewards = [only(s.rewards) for s in replay.storage]
        @test rewards[1:2] != rewards[3:4]
        @test [s.return_sum for s in stats] == vec(sum(reshape(Float64.(rewards),2,2);dims=1))

        # Moving a logical actor to a different process must not change its
        # stream. Both actors must receive the new network this round.
        model.head.weight .*= -1
        other = PrioritizedReplayBuffer{RecurrentSequence}(4)
        swapped = collect_round!(other,reverse(pids)).actors
        @test [s.pid for s in swapped] == reverse(pids)
        @test all(s -> s.actions == [2],other.storage)
        @test [only(s.rewards) for s in other.storage] == rewards
        collect_round!(replay,pids;seed=292)
        @test [only(s.rewards) for s in replay.storage[5:8]] != rewards
        @test all(s -> s.actions == [2],replay.storage[5:8])

        # Exercise unequal exploration rates, overlapping windows and a
        # nonterminal time limit in the same remote call. The actor index
        # determines settings even when execution order changes.
        continuing = i -> (rng -> Float32[i], (a,rng) -> (Float32[i],a,false))
        windows = IndexedReplayBuffer{RecurrentSequence}(6)
        report = collect_recurrent_round!(windows,model,continuing,pids;
            epsilons=[0,1],episodes_per_actor=1,sequence_length=3,stride=2,max_steps=6,seed=291)
        @test all(s -> s.steps == 6 && s.sequences == 3 && s.terminated == 0,report.actors)
        @test all(s -> !any(s.terminated),windows.storage)
        @test all(s -> s.actions == [2,2,2],windows.storage[1:3])
        # Reconstruct the exploratory actor locally from the same stream.
        reset,step = continuing(2)
        seed = rand(MersenneTwister(291),UInt64,2)[2]
        local_run = collect_recurrent_episode(model,reset,step;sequence_length=3,
            stride=2,max_steps=6,epsilon=1,rng=MersenneTwister(seed))
        @test [s.actions for s in windows.storage[4:6]] == [s.actions for s in local_run.sequences]
        @test report.actors[2].return_sum == local_run.return_sum < 12

        # One worker can complete normally while its peer throws. Neither
        # may overwrite old items, even when the replay ring is full.
        failing = i -> (i == 2 ? error("actor unavailable") : environment(i))
        before = copy(replay.storage)
        @test_throws CompositeException collect_recurrent_round!(replay,model,failing,pids;opts...)
        @test replay.storage == before && replay.next_index == 1

        # Width changes cannot invalidate stored state, even if the first
        # item has an implicit zero state. Reject before any dispatch.
        old = IndexedReplayBuffer{RecurrentSequence}(4)
        push!(old,RecurrentSequence(ones(1,2),[1],[1],[true]))
        push!(old,RecurrentSequence(ones(1,2),[1],[1],[true];initial_state=[0,0]))
        @test_throws DimensionMismatch collect_round!(old,pids)
        @test length(old) == 2 && old.next_index == 3

        mixed = IndexedReplayBuffer{RecurrentSequence}(4)
        push!(mixed,RecurrentSequence(ones(1,3),[1,1],[0,1],[false,true]))
        @test_throws DimensionMismatch collect_round!(mixed,pids)
        @test length(mixed) == 1
    finally
        Distributed.rmprocs(pids)
    end
end
