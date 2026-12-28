# Julia 1.12.6, scripts/phase_readout.jl TRAINING_DIR NEW_OUTPUT_DIR
module ReadoutExperiment
include("query_ablation.jl")

const METHODS = (:raw,:shared,:query,:phase,:mean)
const RIDGES = (1.0,1e-2,1e-4,1e-6,1e-8)
const SEEDS = [9000:9011; 15000:15011]

function check_samples(data)
    n = size(data.h,2)
    n > 0 && n%300 == 0 && size(data.h) == (512,n) && size(data.a) == (14,n) ||
        throw(DimensionMismatch("Expected three consecutive 100-step chunks per demonstration"))
    all(isfinite,data.h) && all(isfinite,data.a) || throw(ArgumentError("Nonfinite training data"))
end

# Each column is one whole chunk, with the actuator index varying fastest.
# The phase is the controller's chunk counter. No simulator state enters the fit.
function pooled(h)
    size(h,1) == 512 && size(h,2)%100 == 0 || throw(DimensionMismatch("Incomplete chunk"))
    Float32.(reshape(sum(Float64,reshape(h,512,100,:),dims=2),512,:)./100)
end

function fit_phase(train,ridge)
    check_samples(train)
    x = pooled(train.h)
    y = reshape(train.a,1400,:)
    [ACT.ridge_head(x[:,j:3:end],y[:,j:3:end],ridge) for j in 1:3]
end

function project(head,h)
    w,b = head
    w' * h .+ b
end

function phase_plan(heads,h,j)
    1 <= j <= 3 || throw(ArgumentError("Invalid chunk number"))
    size(h)==(512,100) || throw(DimensionMismatch("Expected one chunk"))
    reshape(project(heads[j],pooled(h)),14,100)
end

function fit_method(key,p,train,ridge)
    if key == :raw
        return (p.w["action_head.weight"],p.w["action_head.bias"])
    elseif key == :shared
        return ACT.ridge_head(train.h,ACT.normalize_input(p,"action",train.a),ridge)
    elseif key == :query
        return fit_query_heads(train,ridge)
    elseif key == :phase
        return fit_phase(train,ridge)
    elseif key == :mean
        n = size(train.a,2)÷300
        return Float32.(reshape(sum(Float64,reshape(train.a,14,300,n),dims=3),14,300)./n)
    end
    throw(ArgumentError("Unknown method $key"))
end

function decode(key,model,p,h,j)
    if key == :mean
        return model[:,100j-99:100j]
    elseif key == :phase
        return phase_plan(model,h,j)
    elseif key == :query
        return decode_queries(model,h)
    elseif key in (:raw,:shared)
        return project(model,h) .* p.stats["action.std"] .+ p.stats["action.mean"]
    end
    throw(ArgumentError("Unknown method $key"))
end

function errors(key,model,p,data)
    blocks = size(data.h,2)÷100
    totals = zeros(3)
    for i in 1:blocks
        j = mod1(i,3)
        cols = 100i-99:100i
        diff = decode(key,model,p,data.h[:,cols],j) .- data.a[:,cols]
        totals[j] += sum(abs,diff)/length(diff)
    end
    (;mae=sum(totals)/blocks,phase_mae=totals./(blocks÷3))
end

function calibrate(key,p,train,valid)
    check_samples(train)
    check_samples(valid)
    sweep = map(key in (:raw,:mean) ? (nothing,) : RIDGES) do ridge
        model = fit_method(key,p,train,ridge)
        a,b = errors(key,model,p,train),errors(key,model,p,valid)
        all(isfinite,(a.mae,b.mae)) || error("Nonfinite fit")
        (;ridge,train=a,validation=b)
    end
    best = argmin(row -> row.validation.mae,sweep)
    (;model=fit_method(key,p,train,best.ridge),best,sweep)
end

function episode(env,p,key,model,seed)
    reset!(env,seed)
    poses = [pose(env)]
    rewards = Int[]
    actions = Vector{Float32}[]
    held = 0
    for j in 1:3
        h = if key != :mean
            last(ACT.predict(p,camera(env),ACT.normalized_state(p,state(env)),zeros(Float32,32)))
        end
        for a in eachcol(decode(key,model,p,h,j))
            push!(actions,a)
            push!(rewards,step!(env,a))
            push!(poses,pose(env))
            held = left_holds(env) ? held+1 : 0
        end
    end
    # Only the retrospective diagnostic uses the expert's target for this seed.
    diff = reduce(hcat,actions) .- expert_actions(cube_pose(seed)[1:2]...)
    phase_mae = [sum(abs,view(diff,:,100j-99:100j))/1400 for j in 1:3]
    first_success = something(findfirst(==(4),rewards),0)
    summary = (;seed,steps=length(rewards),peak=maximum(rewards),total=sum(rewards),
               success=first_success>0,first_success,left_hold=held>=10,hold_steps=held,
               phase_mae,max_height=maximum(q[19] for q in poses[102:end]))
    (;summary,actions,rewards,poses)
end

function check_split(config,seeds)
    1 <= config.demos <= 1000 && 1 <= config.validation <= 1000 ||
        throw(ArgumentError("Invalid train/validation splits"))
    !isempty(seeds) && allunique(seeds) && all(x->x isa Integer && !(x isa Bool) && 0<=x<=typemax(UInt32),seeds) &&
        isdisjoint(seeds,6000:5999+config.demos) && isdisjoint(seeds,7000:6999+config.validation) ||
        throw(ArgumentError("Use distinct test seeds outside training and calibration"))
    nothing
end

function write_features(path,p,train,valid)
    ZipArchives.ZipWriter(path) do zip
        for (name,a) in (("train.h",train.h),("train.a",train.a),("valid.h",valid.h),
                         ("valid.a",valid.a),("raw.weight",p.w["action_head.weight"]),
                         ("raw.bias",p.w["action_head.bias"]),("action.mean",p.stats["action.mean"]),
                         ("action.std",p.stats["action.std"]))
            ZipArchives.zip_newfile(zip,name*".f32";compress=true)
            write(zip,htol.(a))
        end
    end
end

digest(path) = bytes2hex(open(SHA.sha256,path))
function benchmark(dir,out)
    ispath(out) && throw(ArgumentError("Choose a new output directory"))
    # Only deserialize a checkpoint created by your own training run.
    ckpt = Serialization.deserialize(joinpath(dir,"full.jls"))
    (;config,policy,opt,history,metrics) = ckpt
    get(config,:normalized,false) && config.mujoco=="3.3.7" && ACT.library()==ACT.LIB ||
        error("Expected --normalized and the default MuJoCo backend")
    check_split(config,SEEDS)
    epoch = last(metrics).epoch
    epoch > 0 && policy.name == :random && opt.step == length(history) == 3*config.demos*epoch &&
        length(metrics)==epoch+1 && demonstration_sha(config.demos)==config.data_sha ||
        error("Inconsistent training checkpoint")
    mkpath(dirname(abspath(out)))
    mktempdir(dirname(abspath(out))) do tmp
        path = joinpath(tmp,"features.zip")
        modelpath = save_full_policy(joinpath(tmp,"policy.zip"),policy)
        p = load_full_policy(modelpath)
        p.w == policy.w && p.stats == policy.stats || error("Deployment round trip failed")
        World() do env
            train = observation_cache(p,env,1:config.demos)
            valid = observation_cache(p,env,1001:1000+config.validation)
            write_features(path,p,train,valid)
            # Fix all ridge choices before evaluating the first test episode.
            fits = [calibrate(key,p,train,valid) for key in METHODS]
            isapprox(first(fits).best.validation.mae,last(metrics).mae;atol=1e-5) ||
                error("Validation data differ from training")
            rows = NamedTuple[]
            initial = Dict{Int,Vector{Float64}}()
            tracks = joinpath(tmp,"trajectories.zip")
            ZipArchives.ZipWriter(tracks) do zip
                for (key,fit) in Base.zip(METHODS,fits)
                    episodes = map(SEEDS) do seed
                        r = episode(env,p,key,fit.model,seed)
                        get!(initial,seed,first(r.poses)) == first(r.poses) || error("Reset mismatch")
                        ZipArchives.zip_newfile(zip,entry(string(key),seed);compress=true)
                        write(zip,trace(r))
                        r.summary
                    end
                    push!(rows,(;method=key,best=fit.best,sweep=fit.sweep,episodes))
                    println((;key,mae=fit.best.validation.mae,success=count(r->r.success,episodes),
                              held=count(r->r.left_hold,episodes)))
                    flush(stdout)
                end
            end
            report = (;config,epoch,updates=opt.step,metrics,policy_sha=digest(modelpath),
                      features_sha=digest(path),trajectories_sha=digest(tracks),methods=rows)
            open(io->JSON3.pretty(io,report),joinpath(tmp,"comparison.json"),"w")
        end
        mv(tmp,out)
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==2 || error("Usage: phase_readout.jl TRAINING_DIR NEW_OUTPUT_DIR")
    BLAS.set_num_threads(1)
    benchmark(ARGS...)
end
end
