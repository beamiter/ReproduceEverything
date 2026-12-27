function test_recurrent_failover(pids)
    @testset "Recurrent spares stay idle for live workers" begin
        active,spare = pids
        model = linear_recurrent_q(1,0,[1,-1])
        opts = (;epsilons=[0],batches_per_actor=2,episodes_per_batch=1,sequence_length=1)
        for invalid in ([active],[spare,spare],[Distributed.myid()],[typemax(Int)])
            @test_throws ArgumentError start_recurrent_stream(model,identity,[active];
                opts...,spare_pids=invalid)
        end

        # A callback may throw an exit or timeout exception naming its own
        # process. It is still a remote application error.
        for failure in (nothing,ArgumentError("bad observation"),
                        Distributed.ProcessExitedException(active),
                        RecurrentActorTimeout(1,active,2,1.0))
            calls = Distributed.RemoteChannel(() -> Channel{Int}(8))
            environment = i -> begin
                second = isready(calls)
                put!(calls,Distributed.myid())
                second && !isnothing(failure) && throw(failure)
                rng -> Float32[i], (a,rng) -> (nothing,1,true)
            end
            replay = IndexedReplayBuffer{RecurrentSequence}(2)
            stream = start_recurrent_stream(model,environment,[active];opts...,spare_pids=[spare])
            next_batch() = next_recurrent_batch!(replay,stream,model;policy_version=0)
            try
                a = next_batch()
                @test a.stats.pid == active && a.actor == a.batch == 1
                @test length(replay) == 1
                if isnothing(failure)
                    b = next_batch()
                    @test b.stats.pid == active && b.actor == 1 && b.batch == 2
                    @test length(replay) == 2 && isnothing(next_batch())
                else
                    before = copy(replay.storage)
                    caught = try
                        next_batch()
                    catch err
                        err
                    end
                    @test caught isa Distributed.RemoteException && caught.pid == active &&
                          caught.captured.ex == failure
                    @test_throws ArgumentError next_batch()
                    @test replay.storage == before && replay.next_index == 2
                end
            finally
                close(stream)
            end
            # Check actual executions, including any discarded retries.
            seen = Int[]
            while isready(calls)
                push!(seen,take!(calls))
            end
            @test seen == [active,active]
        end
    end

    # Run last, using the two workers created by test_recurrent_workers.
    # Interrupt batch 2 after batch 1 has already been committed.
    @testset "Replace an exited actor without changing its policy or seed" begin
        active,spare = pids
        model = linear_recurrent_q(1,0,[1,-1])
        replay = IndexedReplayBuffer{RecurrentSequence}(3)
        started = Distributed.RemoteChannel()
        blocked = Distributed.RemoteChannel()
        release = Distributed.RemoteChannel()
        environment = i -> begin
            if Distributed.myid() == active
                if isready(started)
                    put!(blocked,nothing)
                    timedwait(() -> isready(release),60) == :ok || error("actor timed out")
                else
                    put!(started,nothing)
                end
            end
            rng -> Float32[i], (a,rng) -> (nothing,rand(rng,Float32),true)
        end
        stream = start_recurrent_stream(model,environment,[active];spare_pids=[spare],
            epsilons=[0],batches_per_actor=3,episodes_per_batch=1,sequence_length=1,seed=71)
        try
            next_batch(v) = next_recurrent_batch!(replay,stream,model;policy_version=v)
            a = next_batch(4)
            @test a.stats.pid == active && length(replay) == 1
            @test timedwait(() -> isready(blocked),60) == :ok
            model.head.weight .*= -1
            Distributed.rmprocs(active;waitfor=30)
            b = next_batch(7)
            c = next_batch(9)
            @test b.stats.pid == c.stats.pid == spare
            @test (b.batch,b.policy_version,b.lag_updates) == (2,4,3)
            @test (c.batch,c.policy_version,c.lag_updates) == (3,7,2)
            @test [only(s.actions) for s in replay.storage] == [1,1,2]
            @test isnothing(next_batch(9))
            reference = PrioritizedReplayBuffer{RecurrentSequence}(3)
            for seed in 71:73
                collect_recurrent_round!(reference,model,environment,[spare];
                    epsilons=[0],episodes_per_actor=1,sequence_length=1,seed)
            end
            @test [s.rewards for s in replay.storage] == [s.rewards for s in reference.storage]
        finally
            put!(release,nothing)
            close(stream)
        end
    end
end
