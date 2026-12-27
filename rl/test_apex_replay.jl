function test_apex_replay(pids)
    @testset "Ape-X replay on a separate worker" begin
        actor,owner = pids
        @test_throws ArgumentError start_apex_replay(Distributed.myid(),2)
        @test_throws ArgumentError start_apex_replay(owner,0)
        settings = (;alpha=1,epsilon=0.25)
        seed = 1011
        reference = IndexedReplayBuffer{Transition{Vector{Float32}}}(2;
            settings...,rng=MersenneTwister(seed))
        online = Flux.Dense(reshape(Float32[0.75,-1],2,1),false)
        target = deepcopy(online)
        environment = i -> (rng -> Float32[1], (a,rng) -> (nothing,0,true))
        service = start_apex_replay(owner,2;settings...,seed)
        stream = nothing
        try
            @test length(service) == 0
            @test_throws ArgumentError sample_batch(service,1)
            stream = start_apex_stream(online,target,environment,[actor];epsilons=[0],
                batches_per_actor=7,episodes_per_batch=1,max_steps=1)
            function receive!(version,action)
                report = next_apex_batch!(service,stream,online,target;policy_version=version)
                @test report.accepted && report.stats.pid == actor
                item = Transition(Float32[1],action,0,Float32[NaN],true)
                push!(reference,item;priority=0.75)
            end
            receive!(0,1)
            # The second request is in flight. Later ones see action 2.
            online.weight[:,1] .= (-1,0.75)
            receive!(1,1)
            @test length(service) == 2

            # Seeded draws with replacement. A bad second error must not
            # change slot 1 or the next two draws would both hit that slot.
            _,twice,_ = sample_batch(service,2)
            _,slots,_ = sample_batch(reference,2)
            @test getproperty.(twice,:slot) == slots == [1,1]
            @test update_priorities!(service,twice,[1e6,0.75]) == (updated=2,stale=0)
            @test_throws DimensionMismatch update_priorities!(service,twice,[1])
            @test_throws ArgumentError update_priorities!(service,twice,[1e6,NaN])
            items,keys,weights = sample_batch(service,2)
            _,slots,expected = sample_batch(reference,2)
            @test getproperty.(keys,:slot) == slots == [1,2]
            @test weights == expected
            items[2].state[1] = NaN32  # local samples cannot mutate server storage
            # Match worker, capacity and generations. Only the pool differs.
            other = start_apex_replay(owner,2;settings...,seed)
            try
                for _ in 1:2
                    next_apex_batch!(other,stream,online,target;policy_version=1)
                end
                @test length(other) == 2
                @test_throws ArgumentError update_priorities!(other,keys,[1,1])
            finally
                close(other)
            end

            # Overwrite only slot 1. Its old error must not reach the new item.
            receive!(1,2)
            @test_throws ArgumentError update_priorities!(service,keys,[Inf,-1.25])
            @test update_priorities!(service,keys,[1e6,-1.25]) == (updated=1,stale=1)
            update_priorities!(reference,[2],[-1.25])
            replica = deepcopy(online)
            opt(m) = Flux.setup(Flux.Descent(0.25f0),m)
            learned = apex_replay_update!(online,target,opt(online),service;batch_size=2,beta=1)
            local_step = apex_replay_update!(replica,target,opt(replica),reference;batch_size=2,beta=1)
            @test learned.indices == local_step.indices == [2,1]
            @test learned.weights == local_step.weights == Float32[2/3,1]
            @test learned.loss == local_step.loss && learned.errors == local_step.errors
            @test online.weight == replica.weight
            @test (learned.updated,learned.stale) == (2,0)

            items,current,weights = sample_batch(service,2)
            _,slots,expected = sample_batch(reference,2)
            @test getproperty.(current,:slot) == slots == [1,2]
            @test weights == expected && [t.action for t in items] == [2,1]
            @test current[1].generation != keys[1].generation
            @test current[2].generation == keys[2].generation
            stats = apex_replay_stats(service)
            @test (stats.pid,stats.capacity,stats.size,stats.inserted) == (owner,2,2,3)
            @test (stats.sampled,stats.updated,stats.stale) == (8,5,1)

            # Several outstanding minibatches can outlive a complete ring
            # turn. Synchronize at the turn so no timing assumption is needed.
            readers = map(1:4) do _
                @async sample_batch(service,2)
            end
            samples = fetch.(readers)
            receive!(2,2)
            receive!(2,2)
            writers = map(samples) do (_,old_keys,_)
                @async update_priorities!(service,old_keys,[1e6,1e6])
            end
            @test all(==((updated=0,stale=2)),fetch.(writers))
            final = apex_replay_stats(service)
            @test (final.inserted,final.sampled,final.updated,final.stale) == (5,16,5,9)
            @test isnothing(next_apex_batch!(service,stream,online,target;policy_version=2))
        finally
            isnothing(stream) || close(stream)
            close(service)
        end
        close(service)
        @test_throws ArgumentError sample_batch(service,1)
        @test owner in Distributed.workers()
    end
end
