import Serialization

function test_recurrent_resume(pids)
    @testset "Recurrent snapshots preserve in-flight batches across worker changes" begin
        model = linear_recurrent_q(1,0,[1,-1])
        environment = i -> (rng -> Float32[i], (a,rng) -> (nothing,rand(rng,Float32),true))
        order = [2,1,1,2,2,1]
        replay = IndexedReplayBuffer{RecurrentSequence}(6)
        stream = start_recurrent_stream(model,environment,pids;epsilons=[0,0],
            batches_per_actor=3,episodes_per_batch=1,sequence_length=1,seed=874,
            policy_version=3,arrival_order=order)

        function finish!(buffer,source)
            next_batch(v) = next_recurrent_batch!(buffer,source,model;policy_version=v)
            @test_throws ArgumentError next_batch(4)
            reports = [next_batch(v) for v in 6:10]
            @test isnothing(next_batch(10))
            @test [r.actor for r in reports] == order[2:end]
            @test [r.batch for r in reports] == [1,2,2,3,3]
            @test [r.policy_version for r in reports] == [3,6,5,8,7]
            @test [r.lag_updates for r in reports] == [3,1,3,1,3]
            return reports
        end

        state = try
            first_batch = next_recurrent_batch!(replay,stream,model;policy_version=5)
            @test first_batch.actor == 2
            saved = snapshot_recurrent_stream(stream)
            @test length(replay) == 1
            # Actor 1's first batch and actor 2's second batch already use
            # action 1. Only new dispatches should see the changed weights.
            model.head.weight .*= -1
            finish!(replay,stream)
            @test [only(s.actions) for s in replay.storage] == [1,1,2,1,2,2]
            saved
        finally
            close(stream)
        end
        @test_throws ArgumentError snapshot_recurrent_stream(stream)
        expected = deepcopy(replay.storage[2:end])
        replay.storage[2].actions[1] = 99

        io = IOBuffer()
        Serialization.serialize(io,state)
        restored = Serialization.deserialize(seekstart(io))
        @test_throws DimensionMismatch resume_recurrent_stream(restored,environment,pids[1:1])
        @test_throws ArgumentError resume_recurrent_stream(restored,environment,fill(pids[1],2))
        @test_throws ArgumentError resume_recurrent_stream(restored,environment,pids;spare_pids=pids)

        # A damaged queue must fail before it can block a channel operation.
        invalid = deepcopy(restored)
        push!(invalid.events,first(invalid.events))
        @test_throws ArgumentError resume_recurrent_stream(invalid,environment,pids)
        pop!(invalid.events)
        pop!(invalid.events)
        @test_throws ArgumentError resume_recurrent_stream(invalid,environment,pids)
        truncated = deepcopy(restored)
        pop!(truncated.order)
        @test_throws ArgumentError resume_recurrent_stream(truncated,environment,pids)

        for assigned in (reverse(pids),pids)
            resumed = resume_recurrent_stream(restored,environment,assigned)
            buffer = PrioritizedReplayBuffer{RecurrentSequence}(5)
            try
                reports = finish!(buffer,resumed)
                @test [r.stats.pid for r in reports] ==
                      [pids[1],assigned[1],pids[2],assigned[2],assigned[1]]
                @test length(buffer) == length(expected)
                @test all(isequal(getfield(a,f),getfield(b,f))
                          for (a,b) in zip(buffer.storage,expected)
                          for f in fieldnames(RecurrentSequence))
                # A learner may mutate replay after resuming. A second
                # restore from the same in-memory state must be independent.
                buffer.storage[3].rewards[1] = -1
            finally
                close(resumed)
            end
        end
    end

    @testset "Live snapshots deliver ready batches once and propagate failures" begin
        model = linear_recurrent_q(1,0,[1,-1])
        opts = (;epsilons=[0,0],batches_per_actor=1,episodes_per_batch=1,sequence_length=1)
        env = i -> (rng -> Float32[i], (a,rng) -> (nothing,i,true))
        fail = i -> error("unexpected collection")
        stream = start_recurrent_stream(model,env,pids;opts...)
        restored = try
            # The last two results must be delivered in the same live
            # order on both streams, with no further environment calls.
            resume_recurrent_stream(snapshot_recurrent_stream(stream),fail,reverse(pids))
        catch
            close(stream)
            rethrow()
        end
        function consume(s)
            buffer = IndexedReplayBuffer{RecurrentSequence}(2)
            take_batch(v) = next_recurrent_batch!(buffer,s,model;policy_version=v,max_lag=1)
            first,second = take_batch(1),take_batch(2)
            @test first.accepted && !second.accepted
            @test first.actor != second.actor && only(only(buffer.storage).rewards) == first.actor
            @test isnothing(take_batch(2))
            return first,second
        end
        try
            @test consume(stream) == consume(restored)
        finally
            close(stream)
            close(restored)
        end
        broken = start_recurrent_stream(model,fail,pids;opts...)
        try
            @test_throws Distributed.RemoteException snapshot_recurrent_stream(broken)
            @test_throws ArgumentError snapshot_recurrent_stream(broken)
        finally
            close(broken)
        end
    end
end
