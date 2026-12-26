# The full 512-wide model uses the same storage and inference path as the public policies.
# Only running statistics, frozen batch norms and fixed positional codes are buffers.
function random_policy(seed::Integer=0; action_mean=zeros(Float32,14), action_std=ones(Float32,14),
                       state_mean=zeros(Float32,14), state_std=ones(Float32,14))
    rng = Random.Xoshiro(seed)
    w, stats = Weights(), Weights()
    for (key, μ, σ) in (("action",action_mean,action_std),("observation.state",state_mean,state_std))
        size(μ) == size(σ) == (14,) && all(isfinite,μ) && all(x->isfinite(x) && x>0,σ) ||
            throw(ArgumentError("Expected 14 means and positive standard deviations"))
        stats[key*".mean"],stats[key*".std"] = Float32.(μ),Float32.(σ)
    end
    stats["observation.images.top.mean"] = fill(0.5f0,3)
    stats["observation.images.top.std"] = fill(0.5f0,3)
    function matrix(n,m)
        randn(rng,Float32,n,m) .* sqrt(2f0/(n+m))
    end
    function linear(key,n,m)
        w[key*".weight"] = matrix(n,m)
        w[key*".bias"] = zeros(Float32,m)
    end
    function norm(key,n=512)
        w[key*".weight"] = ones(Float32,n)
        w[key*".bias"] = zeros(Float32,n)
    end
    function attention_block(key)
        w[key*".in_proj_weight"] = matrix(512,1536)
        w[key*".in_proj_bias"] = zeros(Float32,1536)
        linear(key*".out_proj",512,512)
    end
    function conv_block(key,bn,k,c,d)
        w[key*".weight"] = randn(rng,Float32,k*k*c,d) .* sqrt(2f0/(k*k*d))
        norm(bn,d)
        w[bn*".running_mean"] = zeros(Float32,d)
        w[bn*".running_var"] = ones(Float32,d)
    end
    conv_block("backbone.conv1","backbone.bn1",7,3,64)
    for i in 1:4, j in 0:1
        s = "backbone.layer$i.$j."
        d = 64 << (i-1)
        c = i>1 && j==0 ? d÷2 : d
        conv_block(s*"conv1",s*"bn1",3,c,d)
        conv_block(s*"conv2",s*"bn2",3,d,d)
        c != d && conv_block(s*"downsample.0",s*"downsample.1",1,c,d)
    end
    for (block,n) in (("encoder",4),("vae_encoder",4),("decoder",1)), i in 0:n-1
        s = "$block.layers.$i."
        attention_block(s*"self_attn")
        norm(s*"norm1")
        norm(s*"norm2")
        if block=="decoder"
            attention_block(s*"multihead_attn")
            norm(s*"norm3")
        end
        linear(s*"linear1",512,3200)
        linear(s*"linear2",3200,512)
    end
    norm("decoder.norm")
    linear("encoder_img_feat_input_proj",512,512)
    linear("encoder_latent_input_proj",32,512)
    linear("encoder_robot_state_input_proj",14,512)
    linear("vae_encoder_robot_state_input_proj",14,512)
    linear("vae_encoder_action_input_proj",14,512)
    linear("vae_encoder_latent_output_proj",512,64)
    linear("action_head",512,14)
    w["encoder_1d_feature_pos_embed.weight"] = randn(rng,Float32,512,2)
    w["decoder_pos_embed.weight"] = randn(rng,Float32,512,100)
    w["vae_encoder_cls_embed.weight"] = randn(rng,Float32,512,1)
    w["vae_encoder_pos_enc"] = reshape(Float32[
        (isodd(i) ? sin : cos)(t / 10000.0^((i-1)÷2 / 256)) for i in 1:512, t in 0:101],512,102,1)
    Policy(:random,w,stats,hcat(w["encoder_1d_feature_pos_embed.weight"],spatial_positions()))
end
