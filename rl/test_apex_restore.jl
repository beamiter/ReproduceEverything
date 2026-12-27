function test_apex_restore(pids)
    @testset "Ape-X replay checkpoint preserves the ring and random stream" begin
        actor,owner = pids
        mktempdir() do dir
            path = joinpath(dir,"wrapped.jls")
            source = start_apex_replay(owner,3;seed=17,alpha=1,epsilon=0.25)
            stream = restored = nothing
            try
                blank = joinpath(dir,"empty.jls")
                save_apex_replay(blank,source)
                empty_copy = load_apex_replay(blank,actor)
                try
                    @test isempty(empty_copy)
                    @test apex_replay_stats(empty_copy) == merge(apex_replay_stats(source),(;pid=actor))
                finally
                    close(empty_copy)
                end

                # Give each generation its own greedy action, with equal initial
                # TD error. Each receive sends the next policy before returning.
                online = Flux.Dense(reshape(Float32[1,0,0,0,0],5,1),false)
                target = deepcopy(online)
                env = i -> (rng -> Float32[1], (a,rng) -> (nothing,0,true))
                stream = start_apex_stream(online,target,env,[actor];epsilons=[0],
                    batches_per_actor=5,episodes_per_batch=1,max_steps=1)
                function receive!(pool,n)
                    fill!(online.weight,0)
                    online.weight[min(n+1,5),1] = 1
                    @test next_apex_batch!(pool,stream,online,target;policy_version=n).accepted
                end
                receive!(source,1)
                _,expired,_ = sample_batch(source,1)
                for n in 2:4
                    receive!(source,n)
                end
                @test update_priorities!(source,expired,[10]) == (updated=0,stale=1)
                _,old,_ = sample_batch(source,3)
                @test getproperty.(old,:slot) == [3,2,1]
                # Set priorities 1, 2, 3 in physical slot order.
                update_priorities!(source,old,[2.75,1.75,0.75])
                saved = apex_replay_stats(source)
                save_apex_replay(path,source)
                bytes = read(path)
                restored = load_apex_replay(path,actor)
                @test apex_replay_stats(restored) == merge(saved,(;pid=actor))
                @test_throws ArgumentError update_priorities!(restored,old,ones(3))

                draw(pool) = sample_batch(pool,3;beta=1)
                fields(t) = (t.state,t.action,t.reward,t.next_state,t.terminated,t.n_steps)
                draws = [draw(restored) for _ in 1:3]
                items,keys,weights = first(draws)
                @test apex_replay_stats(source) == saved
                @test getproperty.(keys,:slot) == [3,1,2]
                @test getproperty.(keys,:generation) == [3,4,2]
                @test getproperty.(items,:action) == [3,4,2]
                @test weights == Float32[1/3,1,1/2]
                for (b,kb,wb) in draws
                    a,ka,wa = draw(source)
                    @test isequal(fields.(a),fields.(b))
                    @test getproperty.(ka,:slot) == getproperty.(kb,:slot)
                    @test getproperty.(ka,:generation) == getproperty.(kb,:generation)
                    @test wa == wb
                end
                # Only slot 2 should hold the fifth action. Its new priority
                # is 1 + epsilon, while the other two slots now have priority 1.
                receive!(restored,5)
                @test update_priorities!(restored,keys,[0.75,0.75,1e6]) == (updated=2,stale=1)
                after,next_keys,next_weights = draw(restored)
                @test getproperty.(next_keys,:slot) == [3,2,3]
                @test getproperty.(after,:action) == [3,5,3]
                @test next_weights == Float32[1,4/5,1]
                @test apex_replay_stats(source).inserted == 4
                @test_throws ArgumentError save_apex_replay(path,restored)
                @test read(path) == bytes

                bad = joinpath(dir,"bad.jls")
                header = readline(path)
                version = replace(header,"Julia $(VERSION)" => "Julia 0.0.0")
                @test version != header
                damaged = copy(bytes)
                damaged[end] ⊻= 0x01
                for payload in (damaged,bytes[1:end-1],vcat(codeunits(version),bytes[sizeof(header)+1:end]))
                    write(bad,payload)
                    @test_throws ArgumentError load_apex_replay(bad,owner)
                end
                # A valid digest cannot make a nonfinite priority usable.
                record = open(JuliaFunRL._read_apex_replay,path)
                record.priorities[1] = NaN32
                io = IOBuffer()
                JuliaFunRL.Serialization.serialize(io,record)
                payload = take!(io)
                write(bad,header,"\n",JuliaFunRL.SHA.sha256(payload),payload)
                @test_throws ArgumentError load_apex_replay(bad,owner)
            finally
                isnothing(stream) || close(stream)
                isnothing(restored) || close(restored)
                close(source)
            end
        end
    end
end
