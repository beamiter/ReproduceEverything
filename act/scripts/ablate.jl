# Compare learned policies on paired live resets, independently of the benchmark seeds.
using BimanualACT, LinearAlgebra
import JSON3, SHA

function ablation_policies(dir)
    saved = load_learner(joinpath(dir,"progress.jls"))
    config = saved.metadata.config
    m = saved.model
    path = joinpath(dir,"policy.zip")
    record = JSON3.read(read(joinpath(dir,"training.json"),String))
    bytes2hex(open(SHA.sha256,path)) == record.policy_sha || error("Unexpected policy digest")
    final = load_handoff(path)
    last(saved.metadata.history).epoch == config.epochs && m.step == record.updates &&
        config.seed == record.seed && config.data_sha == record.data_sha ||
        error("Expected the completed Adam checkpoint from the same run")
    !haskey(m.params,:calibration) && haskey(final.model.params,:calibration) &&
        all(final.model.params[k] == w for (k,w) in m.params) ||
        error("Expected the final policy to add calibration to unchanged Adam weights")

    init = ScratchACT(m.nfeatures,m.chunk; width=m.width,heads=m.heads,latent=m.latent,
                      patch=m.patch,residual_scale=m.residual_scale,
                      skip=haskey(m.params,:skip),seed=config.seed)
    # Zero standardized actions recover the training mean. Keep vision and gripper
    # clamping on the same path as every other policy.
    constant = deepcopy(init)
    fill!(constant.params[:output],0)
    haskey(constant.params,:skip) && fill!(constant.params[:skip],0)
    wrap(model) = HandoffPolicy(model,final.mean,final.scale)
    policies = (;mean_only=wrap(constant),random=wrap(init),adam=wrap(m),final)
    (;policies,config,updates=m.step,policy_sha=record.policy_sha)
end

function ablate(dir; seeds=4000:4031)
    (;policies,config,updates,policy_sha) = ablation_policies(dir)
    episodes = map(_ -> NamedTuple[], policies)
    World() do env
        for seed in seeds
            initial = nothing
            for (name,p) in pairs(policies)
                r = rollout(env,p,seed)
                initial === nothing && (initial = first(r.poses))
                @assert initial == first(r.poses)
                @assert length(r.rewards) == r.summary.steps == 300
                push!(episodes[name],r.summary)
            end
        end
    end
    summary = map(episodes) do rows
        (;n=length(rows),success=count(r->r.success,rows),left_hold=count(r->r.left_hold,rows))
    end
    open(joinpath(dir,"ablation.json"),"w") do io
        JSON3.pretty(io,(;config,updates,policy_sha,summary,episodes))
        println(io)
    end
    summary
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    dir = isempty(ARGS) ? joinpath(@__DIR__,"..","runs","handoff") : only(ARGS)
    println(ablate(dir))
end
