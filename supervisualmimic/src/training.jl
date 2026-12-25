# Real MuJoCo transitions for model learning. Use the same state ordering as
# the shared GenCoord integrator, including WORLD angular velocity.
function _full(qpos,qvel)
    q,v = Float32.(qpos),Float32.(qvel)
    vcat(q,v[1:3,:],_sm_rotate(q[4:7,:],v[4:6,:]),v[7:end,:])
end
function _full(s::Simulator)
    q,v = sim_state(s)
    vec(_full(reshape(q,:,1),reshape(v,:,1)))
end
const _GOAL_OFFSETS = 0:5:45
function _frame_window(ref,k)
    ref[:,min.(k .+ _GOAL_OFFSETS,size(ref,2))]
end

# Copy only reference frames reachable from a pre-action state in this
# window, including the critic bootstrap and its furthest lookahead goal.
# Keeping a view into the whole clip would retain it in replay/checkpoints.
function _replay_reference(clip,start,cfg)
    stop = min(clip.frames,start + cfg.wm_steps - 1 + cfg.horizon)
    frames = start:min(clip.frames,stop + last(_GOAL_OFFSETS))
    ref = _full(view(clip.positions,:,frames),view(clip.velocities,:,frames))
    (;ref, commands=clip.directions[:,start:stop])
end

const _PROPRIO_WIDTHS = vcat(fill(0.05f0,3), fill(0.2f0,3), fill(0.01f0,29),
                             fill(0.5f0,29), zeros(Float32,29))
_proprio_noise(rng,n) = _PROPRIO_WIDTHS .* (2f0 .* rand(rng,Float32,93,n) .- 1f0)

# Start each sequence from the original motion (RSI). Keep a complete window
# within one reference, padding the sensor history only at episode start.
function _collect_window!(tr,s,clip,start,tracker)
    cfg = tr.config
    steps = cfg.wm_steps
    0 <= clip.variant <= 7 || throw(ArgumentError("training requires terrain variants 0 to 7"))
    1 <= start <= clip.frames-steps || throw(ArgumentError("insufficient frames for a world-model window"))
    ref, commands = _replay_reference(clip,start,cfg)
    p = Player(s,tr.camera,nothing,zeros(Float32,93,10),Vector{Float32}[],0,rand(tr.rng,UInt32))
    reset!(s,clip.positions[:,start],clip.velocities[:,start],clip.boxes)
    noise = DepthNoise(tr.rng)
    states = zeros(Float32,71,steps+1)
    actions = zeros(Float32,29,steps)
    obs = zeros(Float32,93,steps)
    sensors = similar(obs)
    goals = zeros(Float32,670,steps)
    states[:,1] = _full(s)
    last_step = steps
    # The motion encoder never consumes pixels. Keep the mixed-action
    # interface without raycasting or running camera noise for its slots.
    blank = tracker ? zeros(Float32,5046) : nothing
    for k in 1:steps
        image = if tracker
            _sense_history!(p,k == 1)
            blank
        else
            clean = _sense!(p)
            cfg.camera_noise ? noisy_depth(tr.rng,noise,tr.camera,clean) : clean
        end
        sensors[:,k] .= p.history[:,end]
        if cfg.proprio_noise
            p.history[:,end] .+= vec(_proprio_noise(tr.rng,1))
            k == 1 && (p.history .= p.history[:,end])
        end
        obs[:,k] = p.history[:,end]
        h = _history(tr.obs,p.history)
        goals[:,k] = policy_goal(tr.task,states[:,k:k],reshape(_frame_window(ref,k),71,1,10)).critic
        g = _normal(tr.goal,goals[:,k:k])
        out = mixed_action(tr.actor.params,h,reshape(image,:,1),commands[:,k:k],g;
                           tracker_count=Int(tracker))
        actions[:,k] .= clamp.(vec(out.action) .+ cfg.exploration .* randn(tr.rng,Float32,29),-10f0,10f0)
        apply!(s,actions[:,k])
        states[:,k+1] = _full(s)
        post = _sm_parts(tr.task,states[:,k+1:k+1])
        target = _sm_parts(tr.task,ref[:,k:k])
        if only(_termination(tr.task,post,target)) >= 0.5f0
            last_step = k
            break
        end
    end
    # Never learn a transition across an episode reset, or seed imagination
    # with a terminal (fallen) robot. Keep the last transition for dynamics.
    (;states=states[:,1:last_step+1],actions=actions[:,1:last_step],
      sensors=sensors[:,1:last_step],obs=obs[:,1:last_step],goals=goals[:,1:last_step],
      boxes=s.boxes,tracker,ref,commands)
end

function _observe_window!(tr,w)
    w.tracker && _observe!(tr.goal,w.goals)
    _observe!(tr.obs,w.obs)
    _observe!(tr.state,state_features(tr.task,w.states[:,1:end-1]))
    _observe!(tr.target,processed_action(tr.task,w.actions))
    # Normalization consumes actual noisy observations once. Future imagined
    # rollouts draw fresh noise from the clean sensors, like sample_causal.
    push!(tr.replay,(;w.states,w.actions,w.sensors,w.boxes,w.ref,w.commands))
    length(tr.replay) <= tr.config.replay_windows || popfirst!(tr.replay)
end

function _fit_world!(tr,s,batch)
    windows = rand(tr.rng,tr.replay,batch)
    boxes = [w.boxes for w in windows]
    len = minimum(size(w.actions,2) for w in windows)
    states = stack(w.states[:,1:len+1] for w in windows; dims=2)
    actions = stack(w.actions[:,1:len] for w in windows; dims=2)
    function loss(params)
        x = states[:,:,1]
        total = 0f0
        for t in axes(actions,3)
            terrain = terrain_features(s,tr.probe,x,boxes)
            x = _predict(tr,params,x,actions[:,:,t],terrain)
            total += dynamics_error(tr.task,x,states[:,:,t+1])
        end
        total / size(actions,3)
    end
    _update!(tr.world,loss)
end

# Supply lagged images of imagined poses, not future frames of the reference.
# Rasterization and sampled sensor corruption do not carry a policy gradient.
function _render_at(s,cam,x,boxes)
    _checkopen(s)
    GC.@preserve s begin
        copyto!(_buffer(s.data,_DATA.qpos,36),1,x,1,36)
        ccall(_mj(s,:mj_kinematics),Cvoid,(_Ptr,_Ptr),s.model,s.data)
        render_depth(cam,_buffer(s.data,_DATA.xpos,(3,48)),
                     _buffer(s.data,_DATA.xmat,(9,48)),boxes)
    end
end

# Sample pre-action states uniformly, including in short, terminated windows.
# The last post-action state is a dynamics target only. Sampling windows
# uniformly first would overrepresent short episodes.
function _sample_causal(rng,replay,batch)
    isempty(replay) && throw(ArgumentError("cannot sample empty replay"))
    ends = cumsum([size(w.actions,2) for w in replay])
    map(rand(rng,1:last(ends),batch)) do i
        j = searchsortedfirst(ends,i)
        current = i - (j == 1 ? 0 : ends[j-1])
        (replay[j],current)
    end
end

function _imagination(tr,samples)
    cfg = tr.config
    b = length(samples)
    tmax = cfg.horizon+1
    refs = Array{Float32}(undef,71,b,10,tmax)
    commands = Array{Float32}(undef,15,b,tmax)
    history = Array{Float32}(undef,9*93,b)
    poses = Array{Float32}(undef,71,b,tmax+4)
    prev = zeros(Float32,29,b)
    for (j,(w,current)) in enumerate(samples)
        for t in 1:tmax
            k = min(current+t-1,size(w.commands,2))
            refs[:,j,:,t] .= _frame_window(w.ref,k)
            commands[:,j,t] .= w.commands[:,k]
        end
        # Noise each real predecessor once before repeating the oldest
        # reading to fill reset padding. The current sensor is synthesized
        # from the model state in _actor_loss.
        first = max(1,current-9)
        past = w.sensors[:,first:max(1,current-1)]
        cfg.proprio_noise && (past .+= _proprio_noise(tr.rng,size(past,2)))
        history[:,j] .= vec(past[:,max.(1,size(past,2)-8:size(past,2))])
        poses[:,j,1:5] .= w.states[:,max.(1,current-4:current)]
        current > 1 && (prev[:,j] .= w.actions[:,current-1])
    end
    noise = [DepthNoise(tr.rng) for _ in samples]
    boxes = [w.boxes for (w,_) in samples]
    lags = rand(tr.rng,3:4,b,cfg.horizon)
    jitter = cfg.proprio_noise ? _proprio_noise(tr.rng,b*cfg.horizon) : zeros(Float32,93,b*cfg.horizon)
    (;refs,commands,history,poses,prev,boxes,noise,lags,jitter=reshape(jitter,93,b,:))
end

function _read_camera!(tr,s,data,x,t)
    n = size(x,2)
    data.poses[:,:,t+4] .= x
    pixels = zeros(Float32,5046,n)
    for j in _tracker_count(tr.config,n)+1:n
        old = view(data.poses,:,j,t+4-data.lags[j,t])
        frame = _render_at(s,tr.camera,old,data.boxes[j])
        pixels[:,j] = tr.config.camera_noise ? noisy_depth(tr.rng,data.noise[j],tr.camera,frame) : frame
    end
    pixels
end

function _actor_loss(tr,s,data,trace,params)
    cfg = tr.config
    x = data.poses[:,:,5]
    prev, history = data.prev, data.history
    survival = ones(Float32,1,size(x,2))
    objective = 0f0
    for t in 1:cfg.horizon+1
        rep = state_features(tr.task,x)
        goal = policy_goal(tr.task,x,data.refs[:,:,:,t]).critic
        terrain = terrain_features(s,tr.probe,x,data.boxes)
        privileged = vcat(rep,goal,terrain)
        ignore_derivatives() do
            trace.obs[:,:,t] .= privileged
        end
        if t > cfg.horizon
            maxvalue = 5f0*tr.task.dt/(1f0-cfg.gamma)
            v = min.(_policy_mlp(tr.critic.params,privileged),maxvalue)
            return objective - cfg.gamma^cfg.horizon * mean(survival .* v)
        end
        sensed = vcat(rep[2:4,:],rep[8:10,:],rep[11:39,:] .- tr.task.neutral_position,rep[40:68,:],prev)
        history = vcat(history,sensed .+ data.jitter[:,:,t])
        pixels = ignore_derivatives(() -> _read_camera!(tr,s,data,x,t))
        out = mixed_action(params,_history(tr.obs,history),pixels,data.commands[:,:,t],_normal(tr.goal,goal);
                           tracker_count=_tracker_count(cfg,size(x,2)))
        a = clamp.(out.action,-10f0,10f0)
        x = _predict(tr,tr.world.params,x,a,terrain)
        reward, done = _tracking(tr.task,x,data.refs[:,:,1,t],a,prev)
        ignore_derivatives() do
            trace.rewards[:,t] .= vec(reward)
            trace.dones[:,t] .= vec(done)
            trace.aux[:,t] .= vec(out.aux)
        end
        objective += cfg.latent_bc*mean(out.aux) - cfg.gamma^(t-1)*mean(survival .* reward)
        survival = survival .* (1f0 .- done)
        prev = a
        history = history[94:end,:]
    end
end

function _fit_critic!(tr,trace)
    cfg = tr.config
    d,b,t = size(trace.obs)
    values = reshape(_policy_mlp(tr.critic.params,reshape(trace.obs,d,:)),b,t)
    returns = gae_returns(values[:,1:end-1],values[:,end],trace.rewards,trace.dones;
                          gamma=cfg.gamma,lambda=cfg.lambda)
    y = min.(vec(returns),5f0*tr.task.dt/(1-cfg.gamma))
    inputs = reshape(trace.obs[:,:,1:end-1],d,:)
    loss, count = 0f0, 0
    perm = randperm(tr.rng,length(y))
    for _ in 1:cfg.critic_epochs
        for ids in Iterators.partition(perm,cld(length(y),4))
            x, target = inputs[:,ids],y[ids]
            loss += _update!(tr.critic, p -> mean(abs2,vec(_policy_mlp(p,x)) .- target))
            count += 1
        end
    end
    loss/count
end

"""
    train_iteration!(trainer, simulator, clips; starts=nothing)

Collect equal motion/vision batches (`:ours`) or vision only (`:no_tracker`),
fit multi-step dynamics from replay, then differentiate the survival-weighted
imagined return through those dynamics. Vision-only training skips latent BC.
Each imagined trajectory starts at a uniformly sampled pre-action replay
frame with its own causal sensor history, terrain and reference.
The simulator is scratch space and is reset at the start of each sample.
"""
function train_iteration!(tr::Trainer,s::Simulator,clips; starts=nothing, sampler=nothing, clip_ids=eachindex(clips))
    cfg, b = tr.config,length(clips)
    trackers = _tracker_count(cfg,b)
    all(c -> c.frames > cfg.wm_steps && 0 <= c.variant <= 7,clips) ||
        throw(ArgumentError("expected training clips with a full model window and variant 0 to 7"))
    isnothing(starts) && (starts = [rand(tr.rng,1:c.frames-cfg.wm_steps) for c in clips])
    length(starts) == b || throw(DimensionMismatch("one start per clip"))
    windows = [_collect_window!(tr,s,c,starts[i],i<=trackers) for (i,c) in enumerate(clips)]
    if !isnothing(sampler)
        length(clip_ids) == b || throw(DimensionMismatch("one sampler ID per clip"))
        for (w,c,idx,start) in zip(windows,clips,clip_ids,starts)
            k = start:start+size(w.actions,2)-1
            ref = w.ref[:,1:length(k)]
            prev = hcat(zeros(Float32,29),w.actions[:,1:end-1])
            real = _tracking(tr.task,w.states[:,2:end],ref,w.actions,prev)
            for j in eachindex(k)
                terminated = real.done[j] >= 0.5f0
                record_step!(sampler,idx,k[j],real.reward[j]; terminated,
                    clip_end=k[j]+1 == c.frames,timed_out=j == length(k))
                terminated && break
            end
        end
    end
    foreach(w -> _observe_window!(tr,w), windows)
    tr.world isa _ResidualWorld && _fit_response!(tr.world,tr.task,tr.replay)
    world = mean(_fit_world!(tr,s,b) for _ in 1:cfg.wm_updates)
    data = _imagination(tr,_sample_causal(tr.rng,tr.replay,b))
    h = cfg.horizon
    trace = (obs=zeros(Float32,68+670+tr.probe.dim,b,h+1),rewards=zeros(Float32,b,h),
             dones=zeros(Float32,b,h),aux=zeros(Float32,b,h))
    actor = _update!(tr.actor,p -> _actor_loss(tr,s,data,trace,p))
    critic = _fit_critic!(tr,trace)
    (; world, actor, critic, reward=mean(trace.rewards), latent_bc=mean(trace.aux),
       survival=mean(prod(1f0 .- trace.dones;dims=2)), transitions=sum(size(w.actions,2) for w in windows))
end
