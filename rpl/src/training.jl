"""One training tile and all of its episode-local histories. Owns a Simulator."""
mutable struct TrainingEnv{R,S,F}
    sim::Simulator
    rng::R
    commands::S
    motions::Vector{String}
    forces::F
    curriculum::Curriculum
    rewards::RewardHistory
    history::ObservationHistory
    delay::DepthDelay
    rig::DepthRig
    linear::Matrix{Float32}
    loads::Matrix{Float32}
    previous::Vector{Float32}
    arm_delay::Bool
    randomize::Bool
    fast::Bool
    max_steps::Int
    observation::NamedTuple
end
Base.close(env::TrainingEnv) = close(env.sim)

function TrainingEnv(root,kind; preset=:expert, difficulty=0.2, motion=nothing, motions=String[], rng=Random.default_rng(),
                     fast=false, randomize=true, max_steps=500, kwargs...)
    max_steps > 0 || throw(ArgumentError("invalid episode length"))
    terrain = Terrain(kind;difficulty,rng)
    commands = CommandSampler(kind;rng,preset,motion)
    forces = ForceManager(;preset,rng)
    sim = Simulator(root;terrain,preset,randomize,rng,kwargs...)
    try
        env = TrainingEnv(sim,rng,commands,Vector{String}(motions),forces,Curriculum(preset),RewardHistory(),ObservationHistory(),
                          DepthDelay(),DepthRig(),zeros(Float32,3,5),zeros(Float32,6,5),zeros(Float32,29),
                          false,randomize,fast,max_steps,(;))
        reset_training!(env)
        return env
    catch
        close(sim)
        rethrow()
    end
end

function reset_training!(e::TrainingEnv)
    (;sim,rng,commands,curriculum) = e
    last = sim.ticks
    last > 0 && advance!(curriculum,last)
    commands.height_scale = curriculum.height
    commands.waist_scale = curriculum.waist
    commands.scale = curriculum.upper
    isempty(e.motions) || (commands.motion = load_upper_motion(rand(rng,e.motions)))
    reset_commands!(commands)
    reset_forces!(e.forces;episode_length=last>0 ? last : nothing)
    reset_rewards!(e.rewards)
    # FALCON retains the last observations and restarts only the push clock.
    reset_history!(e.history;clear=false)
    reset_depth!(e.delay)
    fill!(e.previous,0)
    e.rig = DepthRig(;randomize=e.randomize,rng)
    e.arm_delay = e.randomize && rand(rng,Bool)
    reset_sim!(sim)
    pose = upper_reset(commands;previous_steps=last)
    x = _qv(sim)
    if e.randomize
        x[1] = rand(rng)*1.5 - 0.75
        x[2] = (rand(rng)-0.5) * (sim.terrain.kind == :stepping_stones_columns ? 0.5 : 1.5)
        x[8:22] .*= 0.5 .+ rand(rng,15)
    end
    x[23:36] .= pose.position
    x[58:71] .= pose.velocity
    _set_state!(sim,x,6)
    _forward!(sim)
    e.observation = _training_obs!(e,sim_state(sim))
    return e.observation
end

function _training_obs!(e,x)
    (;sim,rng,history,commands) = e
    root = _reward_root(x)
    yaw = atan(root[2,1],root[1,1])
    cmd = command_step!(commands,yaw)
    _push_frame!(e.loads,vec(e.forces.base))
    if commands.step > 1 && commands.step % 500 == 1
        reset_forces!(e.forces)
    end
    student = commands.preset === :distill
    noise = e.randomize
    frame = if history.tick % 5 == 0
        if student
            pose = body_pose(sim,sim.ids.torso)
            img = depth_pair(sim.terrain,pose.position,pose.rotation;
                             rig=e.rig,fast=e.fast,noise,occlusion=noise,rng)
            delay_depth!(e.delay,img)
        else
            fill(1.05f0,48,27,2)   # experts do not consume any camera inputs
        end
    end
    obs = observe!(history,x,cmd,e.previous,frame;noise,rng,preclipped=true)
    _push_frame!(e.linear,transpose(root)*x[37:39])
    # In PPO, the two history buffers represent actor and privileged
    # critic. Apply noise once as a frame enters the history, after scaling.
    if !student && noise
        perturb!(a,ids,radius) = a[ids,end] .+= radius .* (2f0 .* rand(rng,Float32,length(ids)) .- 1f0)
        for rows in (30:32,99:101)
            perturb!(history.actor,rows,0.05f0)
            perturb!(history.teacher,rows,0.005f0)
        end
        perturb!(history.teacher,41:69,0.001f0)
        perturb!(history.teacher,70:98,0.0005f0)
    end
    clean = copy(vec(history.teacher))
    critic = vec(expert_critic_state(reshape(clean,:,1),reshape(e.linear,:,1),reshape(e.loads,:,1)))
    scan = height_scan(sim.terrain,x[1:3],yaw)
    stairs = sim.terrain.kind in (:stairs_up,:stairs_down)
    noisy(delta) = scan .+ delta .* (2f0 .* rand(rng,Float32,160) .- 1f0)
    actor_scan = noise && !student && !stairs ? noisy(0.1f0) : scan
    critic_scan = noise && (student || !stairs) ? noisy(0.01f0) : scan
    return (;cmd,state=copy(vec(history.actor)),teacher=clean,depth=obs.perception_obs,
            velocity=obs.command_lin_vel_obs,scan=actor_scan,critic_state=critic,critic_scan)
end

function _reward!(e,x,action)
    s = e.sim
    torso = body_pose(s,s.ids.torso)
    feet = map(id -> body_pose(s,id),s.ids.feet)
    knees = map(id -> body_pose(s,id),s.ids.knees)
    hands = map(id -> body_pose(s,id),s.ids.hands)
    columns(pair,key) = hcat(getproperty.(pair,key)...)
    motion = e.commands.motion
    return reward_step!(e.rewards,s.terrain,x,e.observation.cmd,action;
        torques=s.controls[7:end],torso_rotation=torso.rotation,torso_angular_velocity=torso.omega,
        foot_positions=columns(feet,:position), foot_rotations=getproperty.(feet,:rotation),
        foot_velocities=columns(feet,:velocity), foot_forces=foot_forces(s), knee_positions=columns(knees,:position),
        hand_velocities=columns(hands,:velocity),hand_angular_velocities=columns(hands,:omega),
        hand_force_z=sum(e.forces.base[3,:]),heading=e.commands.heading,
        max_steps=e.max_steps,motion_length=isnothing(motion) ? Inf : motion.duration,
        motion_start=e.commands.start_time,penalty_scale=e.curriculum.penalty,preset=e.commands.preset)
end

"""Advance one control tick. Preserve the terminal observation for timeout bootstrapping."""
function training_step!(e::TrainingEnv,action)
    a = _motor_action(action)
    applied = e.arm_delay ? vcat(a[1:15],e.previous[16:29]) : a
    forces = hand_forces!(e.forces,e.sim,e.observation.cmd)
    torques = hand_torques(e.forces,e.sim,forces)
    x = sim_step!(e.sim,applied;forces,torques)
    r = _reward!(e,x,a)
    e.previous .= a
    final = _training_obs!(e,x)
    if r.done
        reset_training!(e)
    else
        e.observation = final
    end
    return (;reward=r,final)
end

function _check_streams(envs,preset,steps)
    steps > 0 && length(envs)>0 || throw(ArgumentError("empty rollout"))
    allunique(e.sim for e in envs) || throw(ArgumentError("each stream needs its own simulator"))
    all(e -> e.commands.preset === preset && e.sim.data != C_NULL,envs) ||
        throw(ArgumentError("closed simulator or incorrect training preset"))
end

_obs(envs,key) = stack(getproperty(e.observation,key) for e in envs)

"""Collect PPO-MA trajectories with timeout bootstrapping and separate GAE for both bodies."""
function expert_rollout!(model::Expert,envs; steps::Int=24, rng=Random.default_rng(), gamma=0.99f0)
    _check_streams(envs,:expert,steps)
    n = length(envs)
    arrays = (state=575,scan=160,critic_state=620,critic_scan=160,actions=29,means=29,
              std=29,logprob=2,values=2)
    data = map(d -> Matrix{Float32}(undef,d,n*steps),arrays)
    rewards = zeros(Float32,2,n,steps)
    dones = falses(n,steps)
    for t in 1:steps
        cols = (t-1)*n+1:t*n
        for key in (:state,:scan,:critic_state,:critic_scan)
            data[key][:,cols] .= _obs(envs,key)
        end
        draw = sample_expert(rng,model,data.state[:,cols],data.scan[:,cols])
        for key in keys(draw)
            data[key][:,cols] .= draw[key]
        end
        data.values[:,cols] .= expert_value(model,data.critic_state[:,cols],data.critic_scan[:,cols])
        for i in eachindex(envs)
            (;reward,final) = training_step!(envs[i],draw.actions[:,i])
            dones[i,t] = reward.done
            rewards[:,i,t] .= (reward.lower_body,reward.upper_body)
            if reward.timeout
                last_v = expert_value(model,reshape(final.critic_state,:,1),reshape(final.critic_scan,:,1))
                rewards[:,i,t] .+= gamma .* vec(last_v)
            end
        end
    end
    bootstrap = expert_value(model,_obs(envs,:critic_state),_obs(envs,:critic_scan))
    gae = expert_gae(rewards,reshape(data.values,2,n,steps),dones,bootstrap;gamma)
    return (;data...,returns=reshape(gae.returns,2,:),advantages=reshape(gae.advantages,2,:),
            dones,rewards)
end

"""Roll the student forward, labelling the visited states with terrain-specific teacher means."""
function dagger_rollout!(model::Student,teachers,envs;steps::Int=24)
    _check_streams(envs,:distill,steps)
    length(teachers)==4 || throw(ArgumentError("expected four teacher routes"))
    n = length(envs)
    arrays = (state=575,depth=5184,velocity=2,labels=29,actions=29)
    data = map(d -> Matrix{Float32}(undef,d,n*steps),arrays)
    routes = [findfirst(==(e.sim.terrain.kind),TERRAINS)-1 for e in envs]
    dones = falses(n,steps)
    for t in 1:steps
        cols = (t-1)*n+1:t*n
        for key in (:state,:depth,:velocity)
            data[key][:,cols] .= _obs(envs,key)
        end
        data.labels[:,cols] .= expert_action(teachers,_obs(envs,:teacher),_obs(envs,:critic_scan),routes)
        actions = student_action(model,data.state[:,cols],data.depth[:,cols],data.velocity[:,cols])
        data.actions[:,cols] .= actions
        for i in eachindex(envs)
            dones[i,t] = training_step!(envs[i],actions[:,i]).reward.done
        end
    end
    return (;data...,routes=repeat(routes,steps),dones)
end

function dagger_update!(trainer::DAgger,batch;kwargs...)
    return distill!(trainer,batch.state,batch.depth,batch.velocity,batch.labels;kwargs...)
end
