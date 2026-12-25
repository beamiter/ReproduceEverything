# CPU implementation of the model-based actor-critic in recipes._ours.
# All arrays are feature × batch, and time is the final axis.
Base.@kwdef struct TrainingConfig
    actor_hidden::Tuple = (64,64,64,64)
    feature_dim::Int = 32
    dynamics_hidden::Tuple = (128,128,128)
    critic_hidden::Tuple = (128,64)
    wm_steps::Int = 7  # eight states
    horizon::Int = 32
    wm_updates::Int = 10  # independent replay minibatches per policy update
    critic_epochs::Int = 5
    replay_windows::Int = 32
    lr::Float32 = 2f-4
    gamma::Float32 = 0.99f0
    lambda::Float32 = 0.95f0
    latent_bc::Float32 = 0.1f0
    exploration::Float32 = 0.1f0
    camera_noise::Bool = true
    proprio_noise::Bool = true
    recipe::Symbol = :ours
end

function _validate(cfg)
    cfg.recipe in (:ours,:no_tracker) || throw(ArgumentError("expected :ours or :no_tracker"))
    for group in (cfg.actor_hidden,cfg.dynamics_hidden,cfg.critic_hidden)
        !isempty(group) && all(x -> x isa Int && x>0, group) || throw(ArgumentError("invalid widths"))
    end
    all(>(0), (cfg.feature_dim,cfg.wm_steps,cfg.horizon,cfg.wm_updates,
               cfg.critic_epochs,cfg.replay_windows)) || throw(ArgumentError("expected positive counts"))
    0 < cfg.gamma < 1 && 0 <= cfg.lambda <= 1 && 0 < cfg.lr < Inf &&
        0 <= cfg.latent_bc < Inf && 0 <= cfg.exploration < Inf || throw(ArgumentError("invalid learning parameters"))
end

function _tracker_count(cfg,batch)
    batch > 0 || throw(ArgumentError("expected a positive batch"))
    cfg.recipe == :no_tracker && return 0
    iseven(batch) || throw(ArgumentError("use an even batch for the 50/50 slot split"))
    batch ÷ 2
end

# Online population moments, applied to each frame with the same transform.
mutable struct _Moments
    count::Int
    mu::Vector{Float32}
    variance::Vector{Float32}
end
_Moments(n) = _Moments(0, zeros(Float32,n), ones(Float32,n))
function _observe!(m, x)
    avg = vec(mean(x; dims=2))
    fraction = Float32(size(x,2) / (m.count+size(x,2)))
    delta = avg .- m.mu
    m.variance .= (1-fraction) .* m.variance .+
        fraction .* (vec(mean(abs2, x .- avg; dims=2)) .+ (1-fraction) .* delta.^2)
    m.mu .+= fraction .* delta
    m.count += size(x,2)
end
_scale(m) = sqrt.(m.variance) .+ 0.01f0
_normal(m,x) = (x .- m.mu) ./ _scale(m)
_history(m,h) = reshape(_normal(m,reshape(h,93,:)),930,:)

struct _Network{P,O}
    params::P
    optimizer::O
end
_network(p,lr; actor=false) = _Network(p,_optimizer(p,lr; actor))
function _update!(net, f)
    value, grad = Zygote.withgradient(f, net.params)
    isfinite(value) || error("nonfinite objective")
    g = only(grad)
    _finite(g) || error("nonfinite gradient")
    _optimize!(net.optimizer, net.params, g)
    value
end
_finite(x::AbstractArray) = all(isfinite,x)
_finite(x::Union{NamedTuple,Tuple}) = all(_finite,x)
_finite(::Nothing) = true

struct Trainer{A,W,V,R}
    config::TrainingConfig
    task::GenCoordTask
    probe::TerrainProbe
    camera::DepthCamera
    actor::A
    world::W
    critic::V
    obs::_Moments
    goal::_Moments
    state::_Moments
    target::_Moments
    replay::Vector{NamedTuple}
    rng::R
end

"""Initialize both encoders, the shared decoder, terrain-conditioned dynamics and critic from scratch."""
function Trainer(s::Simulator; config=TrainingConfig(), seed=1, joint_residual=false)
    _validate(config)
    rng = Xoshiro(seed)
    probe = TerrainProbe(s)
    actor = init_actor(rng,670; hidden=config.actor_hidden,feature_dim=config.feature_dim)
    dynamics = _actor_mlp(rng,68+29+probe.dim,config.dynamics_hidden,35)
    critic = _actor_mlp(rng,68+670+probe.dim,config.critic_hidden,1)
    world = _network(dynamics,config.lr)
    joint_residual && (world = _residual_world(world,29))
    Trainer(config, training_task(s), probe, DepthCamera(s.meta), _network(actor,config.lr;actor=true),
            world, _network(critic,config.lr),
            _Moments(93), _Moments(670), _Moments(68), _Moments(29), NamedTuple[], rng)
end

"""Snapshot only the deployable vision pathway and shared history statistics."""
function vision_policy(tr::Trainer)
    a = tr.actor.params
    params = deepcopy((cnn=a.cnn,project=a.project,encoder=a.encoder,decoder=a.decoder))
    VisionPolicy(copy(tr.obs.mu),_scale(tr.obs),params)
end

function _predict(tr, params, x, action, terrain)
    state = _normal(tr.state,state_features(tr.task,x))
    command = processed_action(tr.task,action)
    target = _normal(tr.target,command)
    delta = _policy_mlp(params,vcat(state,target,terrain))
    if tr.world isa _ResidualWorld
        delta = _joint_residual(tr.world,tr.task,x,command,delta)
    end
    integrate_state(tr.task,x,delta)
end

"""Soft-termination GAE for batch × time arrays. Supply a bootstrap value per batch member."""
function gae_returns(values,last,rewards,dones; gamma=0.99f0,lambda=0.95f0)
    size(values) == size(rewards) == size(dones) && size(values,1) == length(last) ||
        throw(DimensionMismatch("inconsistent GAE trajectory"))
    all(d -> 0 <= d <= 1,dones) || throw(ArgumentError("invalid termination probability"))
    out = similar(values)
    adv = zeros(eltype(values),size(values,1))
    next = vec(last)
    for t in reverse(axes(values,2))
        keep = gamma .* (1 .- dones[:,t])
        adv .= rewards[:,t] .+ keep .* (next .+ lambda .* adv) .- values[:,t]
        next = values[:,t]
        out[:,t] .= adv .+ next
    end
    out
end

function _tracking(task,x,ref,a,prev)
    p, r = _sm_parts(task,x), _sm_parts(task,ref)
    pred = body_kinematics(task,x)
    target = ignore_derivatives(() -> body_kinematics(task,ref))
    # Re-anchor poses only. The two velocity terms are in world coordinates.
    yaw = reshape(_sm_yaw(_sm_qmul(p.q,_sm_conj(r.q))),4,:,1)
    anchor = vcat(p.p[1:2,:],r.p[3:3,:])
    pos = anchor .+ _sm_rotate(yaw, target.position .- r.p)
    rot = _sm_qmul(yaw,target.quaternion)
    sq(v) = sum(abs2,v; dims=1)
    across(v) = dropdims(mean(v; dims=3); dims=3)
    reward = 0.5f0 .* exp.(-sq(p.p .- r.p) ./ 0.3f0^2) .+
        0.5f0 .* exp.(-_sm_angle_error(p.q,r.q) ./ 0.4f0^2) .+
        exp.(-across(sq(pred.position .- pos)) ./ 0.3f0^2) .+
        exp.(-across(reshape(_sm_angle_error(reshape(pred.quaternion,4,:),reshape(rot,4,:)),1,size(x,2),:)) ./ 0.4f0^2) .+
        exp.(-across(sq(pred.linear_velocity .- target.linear_velocity))) .+
        exp.(-across(sq(pred.angular_velocity .- target.angular_velocity)) ./ 3.14f0^2)
    limits = sum(max.(0f0, task.joint_lower .- p.joint) .+
                 max.(0f0,p.joint .- task.joint_upper); dims=1)
    reward = task.dt .* (reward .- 0.1f0 .* sq(a .- prev) .- 2f0 .* limits)
    return (;reward,done=_termination(task,p,r))
end

function _termination(task,p,r)
    height = abs.(p.p[3:3,:] .- r.p[3:3,:]) ./ task.height_threshold
    tilt = abs.(_sm_gravity(p.q)[3:3,:] .- _sm_gravity(r.q)[3:3,:]) ./ task.orientation_threshold
    far = sqrt.(sum(abs2,p.p .- r.p;dims=1) .+ eps(Float32)^2) # anchor_far = 1 metre
    NNlib.sigmoid.((max.(height,tilt,far) .- 1f0) ./ task.termination_softness)
end
