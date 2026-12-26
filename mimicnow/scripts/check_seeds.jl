# Reproduce the 10-seed direct .pt vs upstream CPU PyTorch check.
using MimicNow, LinearAlgebra, NPZ, JSON3

function verify_actor_oracle(model, oracle)
    refs = reference_state.(eachrow(oracle["oracle_ref"]))
    history = ActorHistory(model)
    errors = zeros(Float32, 4)
    for i in eachindex(refs)
        state = reference_state(oracle["oracle_sim"][i,:])
        offset = oracle["oracle_offset"][i,:]
        obs = actor_observation(state, oracle["oracle_prev"][i,:], refs[i].R; offset)
        goal = actor_goal(refs, i)
        act = actor_action(model, push!(history, obs), goal)
        target = action_target(act; offset)
        for (j, (key, actual)) in enumerate(zip(("obs","goal","action","target"), (obs,goal,act,target)))
            errors[j] = max(errors[j], maximum(abs, actual - oracle["oracle_$key"][i,:]))
        end
    end
    length(refs), errors
end

function check_seeds(upstream, output)
    BLAS.set_num_threads(1)
    python = get(ENV, "PYTHON", "python3")
    converter = joinpath(@__DIR__, "convert_actor.py")
    rows = NamedTuple[]
    samples = 23
    mktempdir() do dir
        archive = joinpath(dir, "oracle.npz")
        for seed in 0:9
            path = joinpath(upstream, "checkpoints", "mimicnow_seed$seed.pt")
            model = load_actor(path) # reject unknown hashes before calling PyTorch
            model.seed == seed || error("unexpected checkpoint for seed $seed")
            run(addenv(`$python $converter $path $archive --upstream $upstream`, "OMP_NUM_THREADS"=>"1"))
            names = ["ref", "sim", "offset", "prev", "obs", "goal", "action", "target"]
            oracle = npzread(archive, ["oracle_" * k for k in names])
            n, errors = verify_actor_oracle(model, oracle)
            n == samples && all(errors .< [2e-6, 2e-6, 2e-5, 2e-5]) ||
                error("seed $seed: failed parity on $n frames, max errors $errors")
            push!(rows, (;seed, sha256=ACTOR_SHA256[seed+1], max_action_error=errors[3]))
            println("seed $seed: max action error ", errors[3])
        end
    end
    open(output, "w") do io
        JSON3.pretty(io, (;samples, seeds=rows))
        println(io)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("check_seeds.jl UPSTREAM REPORT.json (set PYTHON to a CPU PyTorch interpreter)")
    check_seeds(ARGS...)
end
