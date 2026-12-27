# CPU training. Inputs are reset-position features. No simulation, saved policy
# or earlier evaluation files are needed to generate the demonstrations.
using BimanualACT, LinearAlgebra
import JSON3, SHA

function train(dir; epochs=120, grid=14, validation=64, seed=7, resume=false, stop_at=epochs)
    # Zero epochs is a control: fit the same readout on the initial random features.
    if epochs == 0
        !resume && stop_at == 0 || throw(ArgumentError("A readout-only run cannot resume or pause"))
        ispath(dir) && throw(ArgumentError("Choose a new directory for the readout-only run"))
    else
        1 <= stop_at <= epochs || throw(ArgumentError("Require 1 <= stop_at <= epochs"))
    end
    mkpath(dir)
    data = demonstrations(grid,validation;seed)
    target = data.Y .* data.scale .+ data.mean
    config = (;epochs,grid,validation,seed,data_sha=bytes2hex(SHA.sha256(reinterpret(UInt8,vec(target)))))
    checkpoint = joinpath(dir,"progress.jls")
    if resume
        saved = load_learner(checkpoint)
        config == saved.metadata.config || error("Resume requires the same settings and demonstrations")
        m,history = saved.model, saved.metadata.history
        from = history[end].epoch
        from <= stop_at || error("Checkpoint already beyond requested stop")
    else
        m = ScratchACT(5,300;width=32,heads=2,latent=4,patch=30,seed=seed,skip=false,residual_scale=1)
        history = NamedTuple[]
        from = 0
    end
    p = HandoffPolicy(m,data.mean,data.scale)
    function measure(epoch,recon=nothing,kl=nothing)
        train_mae = prediction_mae(p,data.X,target)
        valid_mae = prediction_mae(p,data.validX,data.validY)
        row = (;epoch,train_mae,valid_mae,recon,kl)
        println(row)
        flush(stdout)
        row
    end
    isempty(history) && push!(history,measure(0))
    for epoch in from+1:stop_at
        # End with deterministic latent input to match deployment.
        lr = 0.002 * (0.05 + 0.95*cospi(epoch/(2epochs))^2)
        latent_scale = max(0,1-epoch/(0.55epochs))
        r = train_epoch!(m,data.X,data.Y;batch_size=32,lr,beta=0.001,latent_scale,loss=:mse)
        if epoch==1 || epoch%10==0 || epoch==stop_at
            push!(history,measure(epoch,r.recon,r.kl))
            save_learner(checkpoint,m;metadata=(;config,history))
        end
    end
    stop_at == epochs || return
    adam = epochs == 0 ? nothing : last(history)
    # A final linear readout of learned decoder features. No skip from x,y.
    fit_decoder!(m,data.X,data.Y;ridge=1e-5)
    push!(history,measure(epochs+1))
    policy_path = save_handoff(joinpath(dir,"policy.zip"),p)
    deployed = load_handoff(policy_path)
    for x in eachcol(data.validX)
        @assert predict_chunk(m,x) == predict_chunk(deployed.model,x)
    end
    record = (;config...,examples=grid^2,updates=m.step,history,adam,
              calibration=(;epoch=epochs+1,ridge=1e-5),
              parameters=sum(length,values(m.params)), policy_sha=bytes2hex(open(SHA.sha256,policy_path)))
    open(joinpath(dir,"training.json"),"w") do io
        JSON3.pretty(io,record)
        println(io)
    end
    println(policy_path)
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    args = filter(!=("--resume"),ARGS)
    dir = isempty(args) ? joinpath(@__DIR__,"..","runs","handoff") : args[1]
    epochs = length(args)>1 ? parse(Int,args[2]) : 120
    stop_at = length(args)>2 ? parse(Int,args[3]) : epochs
    train(dir;epochs,stop_at,resume="--resume" in ARGS)
end
