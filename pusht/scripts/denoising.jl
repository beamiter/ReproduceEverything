using PushT, LinearAlgebra
import JSON3

function main()
    BLAS.set_num_threads(1)
    dir = isempty(ARGS) ? joinpath(@__DIR__, "..", "runs") : only(ARGS)
    mkpath(dir)
    seed = 100000
    p = load_policy()
    Table(seed) do env
        obs = observe(env)
        prediction = plan_trace(p, hcat(obs,obs), noise_stream(seed+1_000_000))
        paths = map(prediction.snapshots) do x
            pixels = (x .- p.act_offset) ./ p.act_scale
            collect(eachcol(pixels))
        end
        JSON3.write(joinpath(dir, "denoising.json"), (; seed, pose=state(env), paths))
    end
end

main()
