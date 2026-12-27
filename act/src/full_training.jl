"""
    full_gradient(policy, rgb, state, actions; valid_steps=100, noise, beta=10)

Differentiate the full ACT masked L1 + beta * KL objective on a single chunk.
Dropout is off. The ResNet uses frozen batch normalization. Gradients use the
same axis order as `policy.w`; no gradient is stored for fixed buffers.
"""
function full_gradient(p::Policy, rgb, q::AbstractVector, actions::AbstractMatrix;
                       valid_steps::Integer=100, noise=zeros(Float32,32), beta=10f0)
    1 <= valid_steps <= 100 || throw(ArgumentError("Invalid valid_steps"))
    size(actions)==(14,100) && all(isfinite,actions) || throw(ArgumentError("Expected 14×100 targets"))
    size(noise)==(32,) && all(isfinite,noise) || throw(ArgumentError("Expected 32 finite noise values"))
    isfinite(beta) && beta>=0 || throw(ArgumentError("Invalid KL weight"))
    g = Weights()
    qn = normalized_state(p,q)
    target = normalize_input(p,"action",actions)
    v = hcat(p.w["vae_encoder_cls_embed.weight"],dense(p,"vae_encoder_robot_state_input_proj",qn),
             dense(p,"vae_encoder_action_input_proj",target))
    pos = reshape(p.w["vae_encoder_pos_enc"],512,102)
    enc_v,vae = record_encoder(p,g,"vae_encoder",v,pos,(1:102) .> (2+valid_steps))
    cls = enc_v[:,1]
    params = dense(p,"vae_encoder_latent_output_proj",cls)
    mu,logvar = params[1:32],params[33:64]
    scaled = Float32.(noise) .* exp.(logvar ./ 2f0)
    z = mu+scaled
    features,backbone = record_backbone(p,g,rgb)
    tokens = hcat(dense(p,"encoder_latent_input_proj",z),
                  dense(p,"encoder_robot_state_input_proj",qn),
                  dense(p,"encoder_img_feat_input_proj",features))
    memory,encoder = record_encoder(p,g,"encoder",tokens,p.positions)
    hidden,decoder = record_decoder(p,g,memory)
    diff = dense(p,"action_head",hidden) .- target
    diff[:,valid_steps+1:end] .= 0
    l1 = sum(abs,diff)/length(diff)
    kl = -0.5f0 * sum(@. 1f0 + logvar - mu^2 - exp(logvar))
    total = l1 + Float32(beta)*kl
    isfinite(total) || error("Nonfinite loss; check input scaling")

    dh = dense_back!(g,p,"action_head",hidden,sign.(diff) ./ length(diff))
    dm,dp = decoder(dh)
    dt,de = encoder(dm)
    g["encoder_1d_feature_pos_embed.weight"] = dp[:,1:2]+de[:,1:2]
    dz = dense_back!(g,p,"encoder_latent_input_proj",z,dt[:,1])
    dense_back!(g,p,"encoder_robot_state_input_proj",qn,dt[:,2])
    df = dense_back!(g,p,"encoder_img_feat_input_proj",features,dt[:,3:end])
    dmu = dz .+ Float32(beta).*mu
    dlv = 0.5f0 .* (dz .* scaled .+ Float32(beta).*(exp.(logvar) .- 1f0))
    denc = zeros(Float32,size(enc_v))
    denc[:,1] .= dense_back!(g,p,"vae_encoder_latent_output_proj",cls,vcat(dmu,dlv))
    dv,_ = vae(denc)
    g["vae_encoder_cls_embed.weight"] = dv[:,1:1]
    dense_back!(g,p,"vae_encoder_robot_state_input_proj",qn,dv[:,2])
    dense_back!(g,p,"vae_encoder_action_input_proj",target,dv[:,3:end])
    backbone(df)
    (;l1,kl,total,grad=g)
end

"""AdamW moments for the full-sized policy, allocated on the first update."""
mutable struct ACTOptimizer
    step::Int
    m::Weights
    v::Weights
end
ACTOptimizer() = ACTOptimizer(0,Weights(),Weights())

function _adamw!(w,m,v,g,scale,rate,wd,a,b)
    @inbounds @simd for i in eachindex(w,m,v,g)
        h = scale*g[i]
        m[i] = 0.9f0*m[i] + 0.1f0*h
        v[i] = 0.999f0*v[i] + 0.001f0*h*h
        w[i] -= rate*(a*m[i]/(sqrt(b*v[i])+1f-8) + wd*w[i])
    end
end

function apply_gradient!(p::Policy,opt::ACTOptimizer,grad::Weights;
                         lr=1f-5, backbone_lr=lr, weight_decay=1f-4, clip=1f0)
    all(r->0 < Float32(r) < Inf32, (lr,backbone_lr,clip)) &&
        0 <= weight_decay && isfinite(Float32(weight_decay)) ||
        throw(ArgumentError("Invalid optimizer settings"))
    # A dropped key would advance the shared bias-correction step while
    # leaving that tensor's moments behind. Reject it before mutating state.
    0 <= opt.step < typemax(Int) || throw(ArgumentError("Invalid AdamW step"))
    if opt.step == 0
        isempty(opt.m) && isempty(opt.v) || throw(ArgumentError("Expected empty AdamW state"))
    else
        keys(grad) == keys(opt.m) == keys(opt.v) ||
            throw(ArgumentError("AdamW parameter set changed"))
    end
    pos = "encoder_1d_feature_pos_embed.weight"
    if haskey(grad,pos)
        size(grad[pos]) == (size(p.positions,1),2) && size(p.positions,2) >= 2 ||
            throw(DimensionMismatch(pos))
    end
    squared = 0.0
    for (key,d) in grad
        size(p.w[key]) == size(d) || throw(DimensionMismatch(key))
        if opt.step != 0
            size(opt.m[key]) == size(opt.v[key]) == size(d) || throw(DimensionMismatch(key))
            all(isfinite,opt.m[key]) && all(x->0 <= x < Inf32,opt.v[key]) ||
                throw(ArgumentError("Invalid AdamW moments for $key"))
        end
        squared += sum(abs2,d)
    end
    isfinite(squared) && squared>0 || error("Empty, zero or nonfinite gradient")
    norm = sqrt(squared)
    scale = Float32(min(1,clip/norm))
    opt.step += 1
    a,b = Float32(inv(1-0.9^opt.step)), Float32(inv(1-0.999^opt.step))
    for (key,d) in grad
        if opt.step == 1
            opt.m[key] = zero(d)
            opt.v[key] = zero(d)
        end
        rate = Float32(startswith(key,"backbone.") ? backbone_lr : lr)
        _adamw!(p.w[key],opt.m[key],opt.v[key],d,scale,rate,Float32(weight_decay),a,b)
    end
    haskey(grad,pos) && (p.positions[:,1:2] .= p.w[pos])
    norm
end
