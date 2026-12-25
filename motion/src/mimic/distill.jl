# Offline imitation from frozen residual policies. Compute each teacher's
# targets with its own lookahead and normalizers before differentiating.
import Lux

function _check_distill_policy(policy, task)
    policy isa Policy && policy.base.representation === :gencoord ||
        throw(ArgumentError("expected a generalized-coordinate residual policy"))
    policy.head.neutral == task.neutral_position && policy.head.scale == task.action_scale ||
        throw(ArgumentError("policy and task use different joint offsets or scales"))
    policy.base.goal_frames > 0 && policy.base.goal_stride > 0 ||
        throw(ArgumentError("invalid policy lookahead"))
end

function _distill_data(task, library, teachers, states, student)
    clips = library.clips
    length(teachers) == length(clips) == length(states) ||
        throw(DimensionMismatch("provide one teacher and one state trajectory per clip"))
    all(x -> isfinite(x) && x > 0, task.action_scale) && all(isfinite,task.neutral_position) ||
        throw(ArgumentError("invalid joint scale or offset"))
    size(first(clips),1) == SM.state_dim(task) ||
        throw(DimensionMismatch("reference state width does not match task"))
    foreach(p -> _check_distill_policy(p, task), teachers)
    all(i -> size(states[i]) == size(clips[i]), eachindex(clips)) ||
        throw(DimensionMismatch("recorded states and references must be frame aligned"))
    measured = states === clips ? clips : SM.MotionLibrary(states).clips
    counts = [size(c,2) - 1 for c in clips]
    return _distill_labels(task,clips,teachers,measured,student,counts)
end

# Prefixes can end on a fall. A short measured prefix must still look ahead
# into the full reference clip, including goals beyond the last visited state.
function _distill_labels(task,clips,teachers,measured,student,counts)
    total = sum(counts)
    ranges = UnitRange{Int}[]
    sensor = Matrix{Float32}(undef, 10 + 2task.joints, total)
    goal = Matrix{Float32}(undef, (6 + 2task.joints) * student.goal_frames, total)
    targets = Matrix{Float32}(undef, task.joints, total)
    offset = 0
    for (i,n) in pairs(counts)
        teacher = teachers[i]
        columns = offset+1:offset+n
        push!(ranges, columns)
        for frames in Iterators.partition(1:n, 512)
            cols = offset .+ frames
            x = measured[i][:,frames]
            window(p) = SM.motion_window(clips, fill(i,length(frames)), frames,
                                         p.goal_frames, p.goal_stride; advance=1)
            action = policy_action(teacher, task, x, window(teacher.base))
            targets[:,cols] .= SM.processed_action(task, action)
            sensor[:,cols] .= SM.state_features(task, x)
            goal[:,cols] .= SM.actor_goal(task, x, window(student))
        end
        offset += n
    end
    all(m -> all(isfinite,m), (sensor,goal,targets)) ||
        throw(ArgumentError("nonfinite features or teacher targets"))
    return _distill_dataset(sensor,goal,targets,ranges)
end

function _distill_dataset(sensor,goal,targets,ranges)
    # Equal total weight for each clip, including when a student falls
    # early and contributes fewer extra labels to one clip than another.
    total = size(sensor,2)
    weights = Matrix{Float32}(undef,1,total)
    for idx in ranges
        weights[1,idx] .= total / (length(ranges)*length(idx))
    end
    return (; sensor, goal, targets, weights, ranges)
end

function _distill_student(rng, task, data, cfg)
    inputs, goals = size(data.sensor,1), size(data.goal,1)
    encoder = SM.mimic_mlp(goals,cfg.actor_hidden,cfg.latent_dim)
    decoder = SM.mimic_mlp(inputs+cfg.latent_dim,cfg.actor_hidden,task.joints)
    ep, es = Lux.setup(rng,encoder)
    dp, ds = Lux.setup(rng,decoder)
    small_output!(dp)
    sensors = SM.update_moments!(SM.RunningMoments(inputs),data.sensor)
    references = SM.update_moments!(SM.RunningMoments(goals),data.goal)
    base = SM.MotionPolicy(encoder,decoder,(encoder=ep,decoder=dp),(encoder=es,decoder=ds),
        sensors,references,cfg.goal_frames,cfg.goal_stride,cfg.action_clip,:gencoord)
    return Policy(base,Residual(copy(task.neutral_position),copy(task.action_scale)),:distilled)
end

function _distill_metrics(policy, task, data)
    mse = map(data.ranges) do columns
        total = 0.0
        for idx in Iterators.partition(columns,512)
            action = policy.head(policy.base,data.sensor[:,idx],data.goal[:,idx],policy.base.parameters)
            delta = SM.processed_action(task,action) .- data.targets[:,idx]
            total += sum(abs2, Float64.(delta))
        end
        total / (length(columns)*task.joints)
    end
    all(isfinite,mse) || throw(DomainError(mse,"nonfinite student predictions"))
    return (; rmse=sqrt(mean(mse)), per_clip=sqrt.(mse), samples=length.(data.ranges))
end

"""
    distillation_error(policy, task, library, teachers; states=library.clips)

Compare deployed joint targets in radians at each state and its next reference
window. Return per-clip RMSE, sample counts and the root of the equal-clip
mean squared error. Neither the policy nor its input statistics change.
"""
function distillation_error(policy::Policy, task::SM.GenCoordTask, library::SM.MotionLibrary,
                            teachers; states=library.clips)
    _check_distill_policy(policy,task)
    data = _distill_data(task,library,teachers,states,policy.base)
    return _distill_metrics(policy,task,data)
end

"""
    distill_policy(task, library, teachers; states=library.clips, config, epochs=20,
                   batch_size=128, rng=MersenneTwister(1))

Train a new residual policy on the actions of one deployed teacher per clip.
All policies must share the task's joint order, offsets and scales. Each
teacher and the student can use different goal lengths and strides. Supply
recorded state matrices aligned with the reference clips to imitate from
off-reference states. Frame t targets reference t+1, including near the end
where the last reference repeats. Each clip has equal weight.

The actor widths, latent dimension, goal settings, action clip and Adam rate
come from a SuperMimic.TrainingConfig. Return the deployable policy, in-sample
before/after error and one mean pre-update squared loss per epoch (rad²).
"""
function distill_policy(task::SM.GenCoordTask, library::SM.MotionLibrary, teachers;
                        states=library.clips, config=SM.TrainingConfig(actor_hidden=(64,32),
                            latent_dim=16, goal_frames=3, goal_stride=2, learning_rate=1f-3),
                        epochs::Int=20, batch_size::Int=128, rng::AbstractRNG=MersenneTwister(1))
    epochs > 0 && batch_size > 0 || throw(ArgumentError("positive epochs and batch size required"))
    SM.validate(config)
    data = _distill_data(task,library,teachers,states,config)
    policy = _distill_student(rng,task,data,config)
    before = _distill_metrics(policy,task,data)
    params = policy.base.parameters
    opt = Optimisers.setup(Optimisers.Adam(config.learning_rate),params)
    losses = _distill_fit!(policy,task,data,opt,epochs,batch_size,rng)
    after = _distill_metrics(policy,task,data)
    return (; policy, before, after, losses)
end

function _distill_fit!(policy,task,data,opt,epochs,batch_size,rng)
    params = policy.base.parameters
    n = size(data.sensor,2)
    losses = Float64[]
    for _ in 1:epochs
        loss = 0.0
        for idx in Iterators.partition(randperm(rng,n), min(batch_size,n))
            x, g = data.sensor[:,idx], data.goal[:,idx]
            y, w = data.targets[:,idx], data.weights[:,idx]
            fit = Zygote.withgradient(params) do p
                prediction = policy.head(policy.base,x,g,p)
                mean(w .* abs2.(SM.processed_action(task,prediction) .- y))
            end
            grad = only(fit.grad)
            norm = sqrt(SM.gradient_energy(grad))
            isfinite(fit.val) && isfinite(norm) ||
                throw(DomainError((fit.val,norm),"nonfinite distillation loss or gradient"))
            norm > 1f0 && SM.scale_gradient!(grad,inv(norm))
            Optimisers.update!(opt,params,grad)
            loss += length(idx)*Float64(fit.val)
        end
        push!(losses,loss/n)
    end
    return losses
end

include("dagger.jl")
