function test_apex_workers(pids)
    Item = Transition{Vector{Float32}}
    config = DQNConfig(discount=0.5)
    @testset "Ape-X actors send priorities from their dispatched networks" begin
        online = Flux.Dense(reshape(Float32[2,-1],2,1),false)
        target = Flux.Dense(reshape(Float32[6,10],2,1),false)
        environment = i -> (rng -> Float32[i], (a,rng) -> (Float32[i],1,false))
        order = [2,2,1,1]
        opts = (;epsilons=[0,0],batches_per_actor=2,episodes_per_batch=1,
                max_steps=1,n_steps=3,config,seed=731,policy_version=3,arrival_order=order)
        start(ids;kw...) = start_apex_stream(online,target,environment,ids;opts...,kw...)
        @test_throws ArgumentError start(fill(first(pids),2))
        @test_throws DimensionMismatch start(pids;epsilons=[0])
        @test_throws ArgumentError start(pids;epsilons=[0,NaN])
        @test_throws ArgumentError start(pids;n_steps=0)
        @test_throws ArgumentError start(pids;arrival_order=[2,2,2,1])

        buffer = PrioritizedReplayBuffer{Item}(4;epsilon=0.25)
        stream = start(pids)
        receive(v) = next_apex_batch!(buffer,stream,online,target;policy_version=v)
        try
            # Both actors already have version 3. Only newly dispatched
            # batches may see the reversed greedy action and new bootstrap.
            online.weight .*= -1
            target.weight[:,1] .= (-6,-8)
            @test_throws ArgumentError receive(2)
            reports = [receive(v) for v in 4:7]
            @test [r.actor for r in reports] == order
            @test [r.batch for r in reports] == [1,2,1,2]
            @test [r.stats.pid for r in reports] == pids[order]
            @test [r.policy_version for r in reports] == [3,4,3,6]
            @test [r.lag_updates for r in reports] == [1,1,3,1]
            @test all(r -> r.stats.steps == r.stats.episodes == r.stats.return_sum == 1 &&
                           r.stats.terminated == 0,reports)
            @test [only(t.state) for t in buffer.storage] == order
            @test [t.action for t in buffer.storage] == [1,2,1,2]
            @test all(t -> !t.terminated && t.n_steps == 1,buffer.storage)
            # At x=i, Double DQN residuals are 2i-(1+3i) for the first
            # batch and i-(1-4i) for the second, before adding replay epsilon.
            @test buffer.priorities == Float32[3,9,2,4] .+ 0.25f0
            @test isnothing(receive(7))
        finally
            close(stream)
        end
        @test_throws ArgumentError receive(7)

        # Ignoring an outdated batch must still dispatch the actor's
        # next collection. The other actor retains its original version.
        indexed = IndexedReplayBuffer{Item}(1;epsilon=0.25)
        lagged = start(pids)
        try
            take_batch() = next_apex_batch!(indexed,lagged,online,target;policy_version=4,max_lag=0)
            @test !take_batch().accepted && isempty(indexed)
            @test take_batch().accepted && only(indexed.storage).action == 2
            @test indexed.tree[1].peak == 9.25f0
            @test !take_batch().accepted && only(indexed.storage).state == [2]
            @test take_batch().accepted && only(indexed.storage).state == [1]
            @test indexed.tree[1].peak == 4.25f0
        finally
            close(lagged)
        end

        # An incompatible batch cannot overwrite an existing replay ring.
        incompatible = start_apex_stream(online,target,environment,pids[1:1];epsilons=[0],
            batches_per_actor=1,episodes_per_batch=2,max_steps=1)
        wrong = PrioritizedReplayBuffer{Item}(1)
        push!(wrong,Transition(ones(Float32,2),1,7,zeros(Float32,2),true))
        try
            @test_throws DimensionMismatch next_apex_batch!(wrong,incompatible,online,target;
                policy_version=0)
            @test only(wrong.storage).reward == 7
        finally
            close(incompatible)
        end

        # A worker that fails on episode two must not commit episode one.
        failing = i -> begin
            calls = Ref(0)
            reset = rng -> ((calls[] += 1) == 2 ? error("second episode") : Float32[i])
            reset,(a,rng) -> (nothing,1,true)
        end
        old = IndexedReplayBuffer{Item}(1)
        push!(old,Transition(Float32[1],1,11,Float32[0],true);priority=7)
        before = copy(old.storage),copy(old.tree)
        broken = start_apex_stream(online,target,failing,pids[1:1];epsilons=[0],
            batches_per_actor=1,episodes_per_batch=2,max_steps=1)
        try
            @test_throws Distributed.RemoteException next_apex_batch!(old,broken,online,target;
                policy_version=0)
            @test_throws ArgumentError next_apex_batch!(old,broken,online,target;policy_version=0)
            @test (old.storage,old.tree) == before
        finally
            close(broken)
        end
    end

    @testset "Ape-X weights the gradient and writes back unweighted residuals" begin
        x = Float32[1,0]
        online = Flux.Dense(Float32[0 1; 0 0],false)
        target = Flux.Dense(Float32[0 4; 0 12],false)
        opt = Flux.setup(Flux.Descent(0.75f0),online)
        replay = IndexedReplayBuffer{Item}(2;alpha=1,epsilon=0.25,rng=MersenneTwister(2))
        push!(replay,Transition(x,1,0,Float32[0,1],false;n_steps=2);priority=0.75)
        push!(replay,Transition(x,2,-3,fill(NaN32,2),true);priority=1.75)
        expected = deepcopy(replay)
        # Targets are 0.5^2 * 4 and -3. Sampling weights normalize to 2/3
        # and 1/3 in slot order, so the two clipped SGD steps are +0.5, -0.25.
        result = apex_replay_update!(online,target,opt,replay;batch_size=2,beta=1,config)
        @test result.indices == [2,1]
        @test result.weights == [0.5,1]
        @test result.loss ≈ 7/6
        @test online.weight ≈ Float32[0.5 1; -0.25 0]
        @test target.weight == Float32[0 4; 0 12]
        @test result.errors ≈ Float32[2.75,-0.5]
        update_priorities!(expected,[1,2],[-0.5,2.75])
        @test replay.tree == expected.tree
    end
end
