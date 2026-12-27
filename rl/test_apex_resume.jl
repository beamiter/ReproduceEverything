import Serialization

function test_apex_resume(pids)
    @testset "Ape-X snapshots retain pending transitions and TD errors" begin
        Item = Transition{Vector{Float32}}
        online = Flux.Dense(reshape(Float32[2,-1],2,1),false)
        target = Flux.Dense(reshape(Float32[6,10],2,1),false)
        env = i -> (rng -> Float32[i], (a,rng) -> (Float32[i],rand(rng,Float32),false))
        order = [2,1,1,2,2,1]
        source = start_apex_stream(online,target,env,pids;epsilons=[0,1],
            batches_per_actor=3,episodes_per_batch=1,max_steps=2,n_steps=2,
            config=DQNConfig(discount=0.5),seed=743,policy_version=3,arrival_order=order)
        replay = PrioritizedReplayBuffer{Item}(12;epsilon=0.25)
        receive!(b,s,v) = next_apex_batch!(b,s,online,target;policy_version=v)
        function finish!(buffer,stream)
            @test_throws ArgumentError receive!(buffer,stream,4)
            reports = [receive!(buffer,stream,v) for v in 6:10]
            @test isnothing(receive!(buffer,stream,10))
            return reports
        end

        saved,reference = try
            @test receive!(replay,source,5).actor == 2
            snapshot = snapshot_apex_stream(source)
            @test length(replay) == 2
            @test sort([(e.actor,e.batch,e.policy_version) for e in snapshot.events]) ==
                [(1,1,3),(2,2,5)]
            # Actor 1 is greedy. Its queued actions and priorities came from
            # the original networks. Only new requests see the changed heads.
            online.weight .*= -1
            target.weight .*= -1
            snapshot,finish!(replay,source)
        finally
            close(source)
        end
        @test_throws ArgumentError snapshot_apex_stream(source)
        @test [r.actor for r in reference] == order[2:end]
        @test [r.policy_version for r in reference] == [3,6,5,8,7]
        @test [t.action for t in replay.storage[3:6]] == [1,1,2,2]
        @test [t.n_steps for t in replay.storage] == repeat([2,1],6)
        expected = deepcopy(replay.storage[3:end])
        replay.storage[3].state[1] = -1  # must not mutate the saved event
        io = IOBuffer()
        Serialization.serialize(io,saved)
        state = Serialization.deserialize(seekstart(io))
        @test_throws MethodError resume_recurrent_stream(state,env,pids)
        @test_throws DimensionMismatch resume_apex_stream(state,env,pids[1:1])
        @test_throws ArgumentError resume_apex_stream(state,env,fill(first(pids),2))
        bad = deepcopy(state)
        push!(bad.events,first(bad.events))
        @test_throws ArgumentError resume_apex_stream(bad,env,pids)
        bad = deepcopy(state)
        pop!(bad.order)
        @test_throws ArgumentError resume_apex_stream(bad,env,pids)
        bad = deepcopy(state)
        first(bad.events).result.errors[1] = NaN32
        @test_throws ArgumentError resume_apex_stream(bad,env,pids)

        # Queued batches keep the producing PID. Newly dispatched batches
        # use the reassigned worker, with the original logical actor's RNG.
        for workers in (reverse(pids),pids)
            stream = resume_apex_stream(state,env,workers)
            buffer = PrioritizedReplayBuffer{Item}(10;epsilon=0.25)
            try
                reports = finish!(buffer,stream)
                owners = [pids[1],workers[1],pids[2],workers[2],workers[1]]
                @test reports == [merge(r,(;stats=merge(r.stats,(;pid))))
                                  for (r,pid) in zip(reference,owners)]
                @test length(buffer) == length(expected) == 10
                @test all(isequal(getfield(a,f),getfield(b,f))
                          for (a,b) in zip(buffer.storage,expected) for f in fieldnames(Item))
                @test buffer.priorities == replay.priorities[3:end]
                buffer.storage[1].state[1] = -2  # the next restore owns its own copy
                done = snapshot_apex_stream(stream)
                @test isempty(done.events) && isempty(done.order)
            finally
                close(stream)
            end
        end
    end

    @testset "Ape-X training checkpoint includes optimizer, pending work and remote replay" begin
        mktempdir() do dir
            path = joinpath(dir,"training.jls")
            ring = joinpath(dir,"replay.jls")
            online = Flux.Dense(reshape(Float32[2,-1],2,1),false)
            target = deepcopy(online)
            optimizer = Flux.setup(Flux.Momentum(),online)
            env = i -> (rng -> Float32[i], (a,rng) -> (nothing,0,true))
            stream = start_apex_stream(online,target,env,pids[1:1];epsilons=[0],
                batches_per_actor=2,episodes_per_batch=1,max_steps=1)
            service = start_apex_replay(pids[1],3)
            load(file) = load_apex_training(file,env,pids[2:2],pids[2])
            advance!(l,b) = apex_replay_update!(l.online,l.target,l.optimizer,b;batch_size=1)
            try
                next_apex_batch!(service,stream,online,target;policy_version=0)
                apex_replay_update!(online,target,optimizer,service;batch_size=1)
                learner = (;online,target,updates=1,optimizer)
                weights = copy(online.weight)
                _,old,_ = sample_batch(service,1)
                update_priorities!(service,old,[1])
                save_apex_training(path,learner,stream,service)
                bytes = read(path)
                @test_throws ArgumentError save_apex_training(path,learner,stream,service)
                @test read(path) == bytes
                @test_throws ArgumentError load_apex_replay(path,pids[2])
                save_apex_replay(ring,service)
                @test_throws ArgumentError load(ring)
                report = next_apex_batch!(service,stream,online,target;policy_version=1)
                expected = advance!(learner,service)
                restored = load(path)
                try
                    l = restored.learner
                    @test l.updates == 1 && l.online.weight == weights != online.weight
                    @test l.target.weight == target.weight && l.target.weight !== target.weight
                    @test_throws ArgumentError update_priorities!(restored.replay,old,[1])
                    @test next_apex_batch!(restored.replay,restored.stream,l.online,l.target;
                                           policy_version=1) == report
                    @test advance!(l,restored.replay) == expected
                    @test l.online.weight == online.weight
                finally
                    close(restored.stream)
                    close(restored.replay)
                end
                bad = joinpath(dir,"bad.jls")
                write(bad,bytes[1:end-1])
                @test_throws ArgumentError load(bad)
                bytes[end] ⊻= 0x01
                write(bad,bytes)
                @test_throws ArgumentError load(bad)
            finally
                close(stream)
                close(service)
            end
        end
    end
end
