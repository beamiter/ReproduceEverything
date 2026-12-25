"""Replay the same geometry and randomized robot when rebuilding a training world."""
struct WorldSetup
    root::String
    library::String
    difficulty::Float64
    terrain_rng::AbstractRNG
    dynamics_rng::AbstractRNG
end

_training_tile(kind;difficulty,rng) =
    Terrain(kind;difficulty,rng,neighbors=kind === :stepping_stones_columns)

function _course_tile(kind,c)
    rng = Xoshiro(c.seed+UInt64(c.level))
    difficulty = c.level/10
    # Cross a boundary into the same stones that a promotion or demotion
    # will later put at the centre of the training world.
    if kind === :stepping_stones_columns
        return Terrain(kind;difficulty,rng,neighbors=true,course_seed=c.seed)
    end
    return Terrain(kind;difficulty,rng)
end

"""One training tile and all of its episode-local histories. Owns a Simulator."""
mutable struct TrainingEnv{R,S,F}
    sim::Simulator
    setup::WorldSetup
    course::Union{Nothing,TerrainCourse}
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

"""Create a training world. For an independent stepping-stone assessment,
`crossing_vx` starts only the first clip at time zero with a fixed walk command."""
function TrainingEnv(root,kind; preset=:expert, difficulty=0.2, motion=nothing, motions=String[], rng=Random.default_rng(),
                     fast=false, randomize=true, max_steps=500, crossing_vx=nothing,
                     library=get(ENV,"MUJOCO_LIBRARY","libmujoco"))
    max_steps > 0 || throw(ArgumentError("invalid episode length"))
    course = difficulty === :auto ? TerrainCourse(rng) : nothing
    terrain_rng = copy(rng)
    terrain = isnothing(course) ? _training_tile(kind;difficulty,rng) : _course_tile(kind,course)
    commands = CommandSampler(kind;rng,preset,motion)
    forces = ForceManager(;preset,rng)
    setup = WorldSetup(abspath(root),library,isnothing(course) ? difficulty : course.level/10,terrain_rng,copy(rng))
    sim = Simulator(root;terrain,preset,randomize,rng,library)
    try
        env = TrainingEnv(sim,setup,course,rng,commands,Vector{String}(motions),forces,Curriculum(preset),RewardHistory(),ObservationHistory(),
                          DepthDelay(),DepthRig(),zeros(Float32,3,5),zeros(Float32,6,5),zeros(Float32,29),
                          false,randomize,fast,max_steps,(;))
        reset_training!(env;crossing_vx)
        return env
    catch
        close(sim)
        rethrow()
    end
end

function _advance_terrain!(e::TrainingEnv,x,timeout)
    c = e.course
    motion = e.commands.motion
    (isnothing(c) || isnothing(motion)) && return
    cmd = e.observation.cmd
    remaining = max(0f0,motion.duration-e.commands.start_time)
    updated = next_terrain(c,hypot(x[1],x[2]),hypot(cmd.vx,cmd.vy),remaining,timeout,e.rng)
    if updated.level != c.level
        # Build the next scene before releasing the previous one. Reuse the
        # robot's original domain randomization and retain the episode length
        # for the independent command, force and penalty curricula.
        old = e.sim
        setup = e.setup
        terrain = _course_tile(old.terrain.kind,updated)
        e.sim = Simulator(setup.root;terrain,library=setup.library,preset=e.commands.preset,
                          randomize=e.randomize,rng=copy(setup.dynamics_rng))
        e.sim.ticks = old.ticks
        close(old)
    end
    e.course = updated
end

function reset_training!(e::TrainingEnv;crossing_vx=nothing)
    (;sim,rng,commands,curriculum) = e
    last = sim.ticks
    last > 0 && advance!(curriculum,last)
    commands.height_scale = curriculum.height
    commands.waist_scale = curriculum.waist
    commands.scale = curriculum.upper
    isempty(e.motions) || (commands.motion = load_upper_motion(rand(rng,e.motions)))
    reset_commands!(commands;crossing_vx)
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
    # Holosoma training spawns the G1 at 0.8 m above the maximum elevation
    # of the tile's central square [-0.5,0.5)², before applying XY jitter.
    # The sim2sim deployment scene uses its own fixed initial pose.
    radius = round(Int,0.5/_CELL)
    center(n) = (1+n÷2-radius):(n÷2+radius)
    h = sim.terrain.heights
    x[3] = 0.8 + maximum(view(h,center(size(h,1)),center(size(h,2))))
    if e.randomize
        x[1] = rand(rng)*1.5 - 0.75
        x[2] = (rand(rng)-0.5) * (sim.terrain.kind == :stepping_stones_columns ? 0.5 : 1.5)
        x[8:22] .*= 0.5 .+ rand(rng,15)
        # Root orientation is identity at reset, so world and body angular
        # velocities agree in MuJoCo's free-joint state.
        x[37:42] .= rand(rng,6) .- 0.5
    end
    x[23:36] .= pose.position
    x[58:71] .= pose.velocity
    _set_state!(sim,x,6)
    _forward!(sim)
    e.observation = _training_obs!(e,sim_state(sim),command_step!(commands,0f0))
    return e.observation
end

function _training_obs!(e,x,cmd; modify_history=true,root=_reward_root(x))
    (;sim,rng,history,commands,linear,loads,delay) = e
    # A terminal observation is used for value bootstrapping only. The
    # next episode inherits the frames actually consumed by the policy.
    if !modify_history
        history = deepcopy(history)
        linear,loads = copy(linear),copy(loads)
        history.tick % 5 == 0 && commands.preset === :distill && (delay = deepcopy(delay))
    end
    yaw = _heading_of(root)
    _push_frame!(loads,vec(e.forces.base))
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
            delay_depth!(delay,img)
        else
            fill(1.05f0,48,27,2)   # experts do not consume any camera inputs
        end
    end
    obs = observe!(history,x,cmd,e.previous,frame;noise,rng,preclipped=true)
    _push_frame!(linear,transpose(root)*x[37:39])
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
    critic = vec(expert_critic_state(reshape(clean,:,1),reshape(linear,:,1),reshape(loads,:,1)))
    scan = height_scan(sim.terrain,x[1:3],yaw)
    stairs = sim.terrain.kind in (:stairs_up,:stairs_down)
    noisy(delta) = scan .+ delta .* (2f0 .* rand(rng,Float32,160) .- 1f0)
    actor_scan = noise && !student && !stairs ? noisy(0.1f0) : scan
    critic_scan = noise && (student || !stairs) ? noisy(0.01f0) : scan
    return (;cmd,state=copy(vec(history.actor)),teacher=clean,depth=obs.perception_obs,
            velocity=obs.command_lin_vel_obs,scan=actor_scan,critic_state=critic,critic_scan)
end

function _reward!(e,x,cmd,action)
    s = e.sim
    torso = body_pose(s,s.ids.torso)
    feet = map(id -> body_pose(s,id),s.ids.feet)
    knees = map(id -> body_pose(s,id),s.ids.knees)
    hands = map(id -> body_pose(s,id),s.ids.hands)
    columns(pair,key) = hcat(getproperty.(pair,key)...)
    motion = e.commands.motion
    return reward_step!(e.rewards,s.terrain,x,cmd,action;
        torques=s.controls[7:end],torso_rotation=torso.rotation,torso_angular_velocity=torso.omega,
        foot_positions=columns(feet,:position), foot_rotations=getproperty.(feet,:rotation),
        foot_velocities=columns(feet,:velocity), foot_forces=foot_forces(s), knee_positions=columns(knees,:position),
        hand_velocities=columns(hands,:velocity),hand_angular_velocities=columns(hands,:omega),
        hand_force_z=sum(e.forces.base[3,:]),heading=e.commands.heading,
        max_steps=e.max_steps,motion_length=isnothing(motion) ? Inf : motion.duration,
        motion_start=e.commands.start_time,penalty_scale=e.curriculum.penalty,preset=e.commands.preset)
end

"""Advance one control tick. Return the post-physics `state` and `final`
observation before any automatic reset, including on a timeout."""
function training_step!(e::TrainingEnv,action)
    a = _motor_action(action)
    applied = e.arm_delay ? vcat(a[1:15],e.previous[16:29]) : a
    forces = hand_forces!(e.forces,e.sim,e.observation.cmd)
    torques = hand_torques(e.forces,e.sim,forces)
    x = sim_step!(e.sim,applied;forces,torques)
    # As in the IsaacGym task, advance once after physics. Both the reward
    # and next observation track the updated heading and motion reference.
    root = _reward_root(x)
    cmd = command_step!(e.commands,_heading_of(root))
    r = _reward!(e,x,cmd,a)
    e.previous .= a
    final = _training_obs!(e,x,cmd; modify_history=!r.done,root)
    if r.done
        _advance_terrain!(e,x,r.timeout)
        reset_training!(e)
    else
        e.observation = final
    end
    return (;reward=r,final,state=x)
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
