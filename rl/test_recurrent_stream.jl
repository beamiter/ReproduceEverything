function test_recurrent_stream(pids)
    @testset "Independent recurrent actors and policy lag" begin
        model = linear_recurrent_q(1,0,[1,-1])
        replay = IndexedReplayBuffer{RecurrentSequence}(4)
        opts = (;epsilons=[0,0],batches_per_actor=2,episodes_per_batch=1,
                sequence_length=1,seed=731,policy_version=3)

        # Keep actor 1 on its first observation while actor 2 contributes
        # both batches. Use a handshake instead of relying on worker speed.
        entered = Distributed.RemoteChannel()
        release = Distributed.RemoteChannel()
        environment = i -> begin
            reset = rng -> begin
                if i == 1 && !isready(release)
                    put!(entered,nothing)
                    timedwait(() -> isready(release),60) == :ok || error("actor timed out")
                end
                Float32[i]
            end
            reset,(a,rng) -> (nothing,rand(rng,Float32),true)
        end
        @test_throws ArgumentError start_recurrent_stream(model,environment,pids;
            opts...,batches_per_actor=0)
        stream = start_recurrent_stream(model,environment,pids;opts...)
        next_batch(version;lag=1) = next_recurrent_batch!(replay,stream,model;
            policy_version=version,max_lag=lag)
        try
            @test timedwait(() -> isready(entered),60) == :ok
            @test_throws ArgumentError next_batch(2)
            @test_throws ArgumentError next_batch(4;lag=-1)
            model.head.weight .*= -1
            a = next_batch(4)
            @test_throws ArgumentError next_batch(3)
            b = next_batch(5)
            @test (a.actor,b.actor,a.batch,b.batch) == (2,2,1,2)
            @test (a.policy_version,b.policy_version) == (3,4)
            @test a.accepted && b.accepted && a.lag_updates == b.lag_updates == 1
            @test [only(s.actions) for s in replay.storage] == [1,2]
            @test all(s -> s.observations[1,1] == 2,replay.storage)

            # The slow batch is stale. It must not enter replay, but its
            # actor is immediately eligible to collect with the new policy.
            before = copy(replay.storage)
            # A second consumer and close must be rejected while the first
            # consumer is waiting for actor 1. Only one task can claim it.
            attempts = map(1:2) do _
                @async try
                    next_batch(6)
                catch err
                    err isa ArgumentError || rethrow()
                    nothing
                end
            end
            @test timedwait(() -> count(istaskdone,attempts) == 1,20) == :ok
            @test_throws ArgumentError close(stream)
            put!(release,nothing)
            c = only(filter(!isnothing,fetch.(attempts)))
            @test !c.accepted && c.policy_version == 3 && c.lag_updates == 3
            @test replay.storage == before && replay.next_index == 3
            d = next_batch(7)
            @test (c.actor,d.actor,c.batch,d.batch) == (1,1,1,2)
            @test d.accepted && d.policy_version == 6 && d.lag_updates == 1
            @test length(replay) == 3 && last(replay.storage).actions == [2]
            @test isnothing(next_batch(7))

            # Compare draws by logical actor and batch, independent of
            # completion order and of the process assigned to each actor.
            reference = PrioritizedReplayBuffer{RecurrentSequence}(4)
            for seed in opts.seed:opts.seed+1
                collect_recurrent_round!(reference,model,environment,reverse(pids);
                    epsilons=opts.epsilons,episodes_per_actor=1,sequence_length=1,seed)
            end
            @test [r.stats.pid for r in (c,a,d,b)] == repeat(pids,2)
            @test [r.stats.return_sum for r in (c,a,d,b)] ==
                  [only(s.rewards) for s in reference.storage]
        finally
            isready(release) || put!(release,nothing)
            close(stream)
        end
        close(stream)
        @test_throws ArgumentError next_batch(7)

        # With the gate open, force one actor to deliver twice in a row.
        # This can buffer the other actor's result until its assigned turn.
        for invalid in ([1,2,1],[1,1,1,2],[1,2,3,1],Any[true,1,2,2])
            @test_throws ArgumentError start_recurrent_stream(model,environment,pids;
                opts...,arrival_order=invalid)
        end
        order = [2,2,1,1]
        scheduled = start_recurrent_stream(model,environment,pids;opts...,arrival_order=order)
        ordered = PrioritizedReplayBuffer{RecurrentSequence}(4)
        try
            reports = [next_recurrent_batch!(ordered,scheduled,model;policy_version=3)
                       for _ in order]
            @test [r.actor for r in reports] == order
            @test [r.batch for r in reports] == [1,2,1,2]
            @test [s.observations[1,1] for s in ordered.storage] == order
        finally
            close(scheduled)
        end

        # Stop early with requests outstanding in either delivery mode.
        for schedule in (nothing,order)
            abandoned = start_recurrent_stream(model,environment,pids;opts...,arrival_order=schedule)
            close(abandoned)
            @test_throws ArgumentError next_recurrent_batch!(replay,abandoned,model;policy_version=3)
        end

        failing = i -> error("worker unavailable")
        broken = start_recurrent_stream(model,failing,pids[1:1];opts...,epsilons=[0])
        before = copy(replay.storage)
        try
            @test_throws Distributed.RemoteException next_recurrent_batch!(replay,broken,model;
                policy_version=3)
            @test_throws ArgumentError next_recurrent_batch!(replay,broken,model;policy_version=3)
            @test replay.storage == before
        finally
            close(broken)
        end
    end
end
