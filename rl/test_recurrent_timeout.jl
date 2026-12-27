function test_recurrent_timeout(pids)
    @testset "Timed out actors cannot commit late batches" begin
        active,spare = pids
        model = linear_recurrent_q(1,0,[1,-1])
        opts = (;epsilons=[0],batches_per_actor=3,episodes_per_batch=1,
                sequence_length=1,policy_version=3,arrival_order=[1,1,1])
        function gated_environment()
            entered,release,finished = ntuple(_ -> Distributed.RemoteChannel(),3)
            environment = i -> begin
                blocked = Distributed.myid() == active
                if blocked
                    put!(entered,nothing)
                    timedwait(() -> isready(release),60) == :ok || error("gate timed out")
                end
                step = (a,rng) -> begin
                    blocked && put!(finished,nothing)
                    nothing,blocked ? -1 : 1,true
                end
                rng -> Float32[i],step
            end
            return environment,entered,release,finished
        end

        # Queue batch 1 and warm up the replacement's callbacks before
        # imposing any deadline. Only new dispatches use the resumed PIDs.
        environment,entered,release,finished = gated_environment()
        original = start_recurrent_stream(model,environment,[spare];opts...)
        saved = try
            snapshot_recurrent_stream(original)
        finally
            close(original)
        end
        for invalid in (false,true,0,-1,Inf,NaN,floatmax(Float64),"1")
            @test_throws ArgumentError start_recurrent_stream(model,environment,[spare];
                opts...,actor_timeout=invalid)
            @test_throws ArgumentError resume_recurrent_stream(saved,environment,[spare];
                actor_timeout=invalid)
        end

        stream = resume_recurrent_stream(saved,environment,[active];spare_pids=[spare],actor_timeout=3)
        replay = IndexedReplayBuffer{RecurrentSequence}(4)
        next_batch(v) = next_recurrent_batch!(replay,stream,model;policy_version=v)
        try
            @test isempty(recurrent_timeouts(stream))
            @test next_batch(4).batch == 1
            @test timedwait(() -> isready(entered),60) == :ok
            model.head.weight .*= -1
            # Snapshot must recover the in-flight batch from its original
            # policy. Release the old callback before consuming the retry.
            snapshot_recurrent_stream(stream)
            @test length(replay) == 1
            history = recurrent_timeouts(stream)
            err = only(history)
            @test err isa RecurrentActorTimeout
            @test (err.actor,err.pid,err.batch,err.timeout) == (1,active,2,3)
            empty!(history)
            put!(release,nothing)
            @test timedwait(() -> isready(finished),60) == :ok
            b,c = next_batch(7),next_batch(9)
            @test b.stats.pid == c.stats.pid == spare
            @test (b.batch,b.policy_version,b.lag_updates) == (2,4,3)
            @test (c.batch,c.policy_version,c.lag_updates) == (3,7,2)
            @test isnothing(next_batch(9))
            @test [only(s.actions) for s in replay.storage] == [1,1,2]
            @test [only(s.rewards) for s in replay.storage] == [1,1,1]
            @test only(recurrent_timeouts(stream)) == err
        finally
            isready(release) || put!(release,nothing)
            close(stream)
        end

        # No spare. Both the error and close must precede release, and
        # the consumer must not have to remove a caller-owned worker.
        environment,entered,release,finished = gated_environment()
        failed = start_recurrent_stream(model,environment,[active];opts...,actor_timeout=0.5)
        before = copy(replay.storage)
        try
            @test timedwait(() -> isready(entered),60) == :ok
            @test_throws RecurrentActorTimeout next_recurrent_batch!(replay,failed,model;policy_version=3)
            @test only(recurrent_timeouts(failed)).pid == active
            @test_throws ArgumentError snapshot_recurrent_stream(failed)
            close(failed)
            @test active in Distributed.workers() && replay.storage == before
        finally
            put!(release,nothing)
            close(failed)
        end
        @test timedwait(() -> isready(finished),60) == :ok

        # Closing with a pending request should observe its deadline without
        # waiting for release or dispatching a replacement.
        environment,entered,release,finished = gated_environment()
        abandoned = start_recurrent_stream(model,environment,[active];opts...,
            spare_pids=[spare],actor_timeout=0.5)
        try
            @test timedwait(() -> isready(entered),60) == :ok
            close(abandoned)
            @test only(recurrent_timeouts(abandoned)).pid == active
            @test !isready(finished)
            @test_throws ArgumentError next_recurrent_batch!(replay,abandoned,model;policy_version=3)
        finally
            put!(release,nothing)
            close(abandoned)
        end
        @test timedwait(() -> isready(finished),60) == :ok
    end
end
