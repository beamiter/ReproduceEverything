# Run via apex_restart.jl. Only load checkpoints created in its private directory.
using Distributed, Flux, Random
using Test: @test_throws

const ENTRY = normpath(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
include(ENTRY)
using .JuliaFunRL

function draw(service)
    items, keys, weights = sample_batch(service, 5; beta=0.73)
    # One line per batch with exact numeric values. Pool IDs change on restart.
    io = IOBuffer()
    for (item, key, weight) in zip(items, keys, weights)
        write(io, item.state, item.action, item.reward, item.next_state,
              item.terminated, item.n_steps, key.slot, key.generation, weight)
    end
    return bytes2hex(take!(io)), keys
end

function advance!(service)
    return map(1:32) do batch
        record, keys = draw(service)
        errors = Float32[(i * batch + 1) / (i + batch + 2) for i in eachindex(keys)]
        @assert update_priorities!(service, keys, errors) == (updated=5, stale=0)
        record
    end
end

function populate!(service, pid)
    online = Flux.Dense(reshape(Float32[0.25, -1.25], 2, 1), false)
    target = deepcopy(online)
    env = _ -> (rng -> Float32[rand(rng, Float32)], (a, rng) -> (nothing, rand(rng, Float32), true))
    stream = start_apex_stream(online, target, env, [pid]; epsilons=[0.45], max_steps=1,
                               seed=3371, batches_per_actor=2, episodes_per_batch=7)
    try
        @assert next_apex_batch!(service, stream, online, target; policy_version=0).accepted
        _, old = draw(service)
        @assert next_apex_batch!(service, stream, online, target; policy_version=1).accepted
        @assert update_priorities!(service, old, ones(5)) == (updated=0, stale=5)
        @assert isnothing(next_apex_batch!(service, stream, online, target; policy_version=1))
    finally
        close(stream)
    end
    _, keys = draw(service)
    for errors in ([0.25, 3, 0.875, 6, 2], [5, -1.5, 3.5, 0.125, 1])
        @assert update_priorities!(service, keys, errors) == (updated=5, stale=0)
    end
    return first(keys)
end

function counters(pid, sampled=10, updated=sampled)
    return (; pid, size=5, capacity=5, inserted=14, sampled, updated, stale=5)
end

function save_reference(dir, pid)
    service = start_apex_replay(pid, 5; seed=1503, alpha=0.91, epsilon=0.125)
    try
        key = populate!(service, pid)
        open(joinpath(dir, "identity.txt"), "w") do io
            println(io, Distributed.remoteref_id(service.channel))
            println(io, key.pool, ' ', key.slot, ' ', key.generation)
        end
        save_apex_replay(joinpath(dir, "pool.jls"), service)
        @assert apex_replay_stats(service) == counters(pid)
        println("checkpoint ", apex_replay_stats(service))
        write(joinpath(dir, "reference.txt"), join(advance!(service), '\n'))
        @assert apex_replay_stats(service) == counters(pid, 170)

        # Bracket the concurrent operations with one draw on either side.
        # Give the writer a turn between requests even if the sampler can
        # immediately reacquire the service lock.
        records = [first(draw(service))]
        @sync begin
            @async for _ in 2:11
                push!(records, first(draw(service)))
                yield()
            end
            @async save_apex_replay(joinpath(dir, "concurrent.jls"), service)
        end
        push!(records, first(draw(service)))
        write(joinpath(dir, "concurrent.txt"), join(records, '\n'))
    finally
        close(service)
    end
end

function check_restart(dir, pid)
    service = load_apex_replay(joinpath(dir, "pool.jls"), pid)
    try
        rrid, fields = readlines(joinpath(dir, "identity.txt"))
        same_rrid = string(Distributed.remoteref_id(service.channel)) == rrid
        pool, slot, generation = split(fields)
        old = JuliaFunRL._ApexKey(parse(UInt128, pool), parse(Int, slot), parse(Int, generation))
        @assert apex_replay_stats(service) == counters(pid)
        @test_throws ArgumentError update_priorities!(service, [old], [123f0])
        @assert apex_replay_stats(service) == counters(pid)
        println("same_rrid=$same_rrid old_key_rejected=true")
        @assert advance!(service) == readlines(joinpath(dir, "reference.txt"))
        @assert apex_replay_stats(service) == counters(pid, 170)
        println("identical_batches=32/32 ", apex_replay_stats(service))
    finally
        close(service)
    end

    snapshot = load_apex_replay(joinpath(dir, "concurrent.jls"), pid)
    try
        stats = apex_replay_stats(snapshot)
        completed, remainder = divrem(stats.sampled - 170, 5)
        @assert remainder == 0 && 1 <= completed <= 11
        @assert stats == counters(pid, stats.sampled, 170)
        records = readlines(joinpath(dir, "concurrent.txt"))
        @assert first(draw(snapshot)) == records[completed + 1]
        println("concurrent_snapshot_completed=$completed next_batch_identical=true")
    finally
        close(snapshot)
    end
end

function main(args)
    length(args) == 2 && args[1] in ("save", "load") && isdir(args[2]) ||
        error("run examples/apex_restart.jl")
    mode, dir = args
    project = dirname(Base.active_project())
    pids = addprocs(1; exeflags=`--project=$project --startup-file=no -O0`)
    try
        @everywhere pids include($ENTRY)
        mode == "save" ? save_reference(dir, only(pids)) : check_restart(dir, only(pids))
    finally
        rmprocs(pids; waitfor=45)
    end
end

main(ARGS)
