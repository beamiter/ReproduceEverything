"""Vision-conditioned single-chunk controller with training-set action normalization."""
struct HandoffPolicy
    model::ScratchACT
    mean::Matrix{Float32}
    scale::Matrix{Float32}
    function HandoffPolicy(m, μ, σ)
        m.nfeatures == 5 && m.chunk == 300 || throw(DimensionMismatch("Expected five inputs and 300 targets"))
        size(μ)==size(σ)==(14,300) || throw(DimensionMismatch("Expected 14 × 300 statistics"))
        all(isfinite,μ) && all(x->isfinite(x) && x>0,σ) || throw(ArgumentError("Invalid normalization"))
        new(m,μ,σ)
    end
end

function handoff_features(x,y)
    u,v = Float32(10x-1),Float32(10y-5)
    Float32[u,v,u*v,2u*u-1,2v*v-1]
end

function handoff_actions(p::HandoffPolicy, x, y)
    a = predict_chunk(p.model,handoff_features(x,y))
    a .= p.mean .+ p.scale .* a
    for i in (7,14)
        @views a[i,:] .= clamp.(a[i,:],0f0,1f0)
    end
    a
end

"""Predict once at reset. There is no access to the seed or the simulator in this method."""
plan(p::HandoffPolicy,rgb) = handoff_actions(p,locate_cube(rgb)...)

function rollout(env::World, policy::HandoffPolicy, seed::Integer)
    reset!(env,seed)
    actions = plan(policy,camera(env))
    poses = [pose(env)]
    rewards = Int[]
    hold_steps = 0
    # Continue past the official success event to independently measure release and retention.
    for a in eachcol(actions)
        push!(rewards,step!(env,a))
        push!(poses,pose(env))
        hold_steps = left_holds(env) ? hold_steps+1 : 0
    end
    first_success = something(findfirst(==(4),rewards),0)
    summary = (;seed, steps=300, peak=maximum(rewards), total=sum(rewards), success=first_success>0,
               first_success, left_hold=hold_steps>=10, hold_steps)
    (;summary,model=:scratch,interval=300,ensemble=nothing,actions=collect(eachcol(actions)),poses,rewards)
end

# Stratified demonstrations cover the spawn rectangle. Validation uses independent
# random coordinates. Neither split uses the archived policies or the benchmark seeds.
function demonstrations(grid::Int=14, validation::Int=64; seed::Integer=42)
    2<=grid<=128 && 1<=validation<=4096 || throw(ArgumentError("Invalid split sizes"))
    rng = Random.Xoshiro(seed)
    n=grid^2
    X=Matrix{Float32}(undef,5,n+validation)
    targets=Array{Float32}(undef,14,300,n+validation)
    for i in 1:n+validation
        if i<=n
            x,y = (i-1)%grid/(grid-1), (i-1)÷grid/(grid-1)
        else
            x,y = rand(rng),rand(rng)
        end
        x,y = x/5,0.4+y/5
        X[:,i] .= handoff_features(x,y)
        targets[:,:,i] .= expert_actions(x,y)
    end
    train = view(targets,:,:,1:n)
    μ = Float32.(dropdims(sum(Float64,train,dims=3),dims=3) ./ n)
    σ = sqrt.(dropdims(sum(abs2,train .- μ,dims=3),dims=3) ./ n)
    σ .= max.(σ,1f-3)
    (;X=X[:,1:n],Y=(train .- μ)./σ,validX=X[:,n+1:end],validY=targets[:,:,n+1:end],
      mean=μ,scale=σ)
end

# Error in native actuator coordinates, averaged across channels and time.
function prediction_mae(p::HandoffPolicy, X, Y)
    err = 0.0
    for i in axes(X,2)
        u = predict_chunk(p.model,view(X,:,i))
        err += sum(abs,p.mean .+ p.scale .* u .- view(Y,:,:,i))
    end
    err/length(Y)
end

# Store inference weights as named arrays, without executable serialization,
# Python state, demonstrations, optimizer buffers, or robot state.
function save_handoff(path::AbstractString,p::HandoffPolicy)
    m = p.model
    meta = (;format="ACT-handoff-v1",width=m.width,heads=m.heads,latent=m.latent,
            patch=m.patch,residual_scale=m.residual_scale,skip=haskey(m.params,:skip),
            calibrated=haskey(m.params,:calibration))
    mktempdir(mkpath(dirname(abspath(path)))) do dir
        tmp = joinpath(dir,"policy.zip")
        ZipArchives.ZipWriter(tmp) do zip
            ZipArchives.zip_newfile(zip,"config.json")
            JSON3.write(zip,meta)
            for (key,data) in (("mean",p.mean),("scale",p.scale))
                ZipArchives.zip_newfile(zip,"$key.f32";compress=true)
                write(zip,data)
            end
            for key in sort!(collect(keys(m.params)))
                ZipArchives.zip_newfile(zip,"weights/$key.f32";compress=true)
                write(zip,m.params[key])
            end
        end
        mv(tmp,path;force=true)
    end
    path
end

function load_handoff(path::AbstractString=joinpath(@__DIR__,"..","results","handoff","policy.zip"))
    zip = ZipArchives.ZipReader(read(path))
    meta = JSON3.read(String(ZipArchives.zip_readentry(zip,"config.json")))
    meta.format=="ACT-handoff-v1" || error("Unknown policy format")
    4 <= meta.width <= 256 && 1 <= meta.latent <= 64 && 1 <= meta.patch <= 300 ||
        error("Unsupported architecture")
    m = ScratchACT(5,300;width=meta.width,heads=meta.heads,latent=meta.latent,
                   patch=meta.patch,skip=meta.skip,residual_scale=meta.residual_scale)
    function read_matrix!(a,file)
        idx = ZipArchives.zip_findlast_entry(zip,file)
        !isnothing(idx) && length(a)*4 == ZipArchives.zip_uncompressed_size(zip,idx) || error("Incorrect size for $file")
        data = ZipArchives.zip_readentry(zip,file)
        read!(IOBuffer(data),a)
        all(isfinite,a) || error("Nonfinite values in $file")
        a
    end
    if meta.calibrated
        n = m.width*cld(m.chunk,m.patch)+1
        n<=4096 || error("Unsupported calibration size")
        m.params[:calibration] = Matrix{Float32}(undef,4200,n)
    end
    for (key,a) in m.params
        read_matrix!(a,"weights/$key.f32")
    end
    HandoffPolicy(m,read_matrix!(zeros(Float32,14,300),"mean.f32"),
                  read_matrix!(zeros(Float32,14,300),"scale.f32"))
end
