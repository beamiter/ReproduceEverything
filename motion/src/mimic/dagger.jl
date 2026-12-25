# The student alone controls the simulator. Teachers see all visited
# pre-action states in a frozen batch after the rollout.
function _dagger_rollout(env,policy,library,i)
    task, p = env.task, policy.base
    clip = library.clips[i]
    requested = size(clip,2)-1
    states = Matrix{Float32}(undef,size(clip,1),requested)
    previous = zeros(Float32,task.joints,1)
    steps, samples = 0, 0
    total, failed, unstable = 0f0, false, false
    SM.reset!(env,clip[:,1])
    for t in 1:requested
        x = SM.state(env)
        all(isfinite,x) || throw(ArgumentError("nonfinite DAgger observation"))
        states[:,t] .= x
        samples += 1
        refs = SM.motion_window(library.clips,(i,),(t+1,),p.goal_frames,p.goal_stride)
        a = policy_action(policy,task,reshape(x,:,1),refs)
        all(isfinite,a) || throw(DomainError(a,"nonfinite DAgger action"))
        after = try
            SM.step!(env,vec(SM.processed_action(task,a)))
        catch err
            err isa SM.UnstableSimulation || rethrow()
            failed = unstable = true
            break
        end
        r,done = SM.tracking_reward(task,reshape(after,:,1),clip[:,t+1:t+1],a,previous)
        isfinite(only(r)) && isfinite(only(done)) || throw(ArgumentError("invalid tracking result"))
        total += only(r)
        steps += 1
        previous = a
        failed = only(done) >= 0.5f0
        failed && break
    end
    score = (; clip=i, requested, steps, samples, failed, unstable,
             normalized_return=total/(5f0*task.dt*requested))
    return (; states=view(states,:,1:samples), score)
end

function _dagger_append(old, fresh)
    offset = size(old.sensor,2)
    ranges = [vcat(a,offset .+ b) for (a,b) in zip(old.ranges,fresh.ranges)]
    return _distill_dataset(hcat(old.sensor,fresh.sensor),hcat(old.goal,fresh.goal),
                            hcat(old.targets,fresh.targets),ranges)
end

"""
    dagger_policy(env, student, library, teachers; states=library.clips, rounds=3,
                  epochs=5, batch_size=64, learning_rate=3f-4, rng=MersenneTwister(214))

Refine a residual policy by dataset aggregation (DAgger). Each round resets
the simulator to the beginning of every clip and runs only the current
student. A frozen teacher for each clip labels the student's actual states
with its own lookahead. Retain the last valid observation before a fall or
unstable step. Never use observations from a simulator's automatic reset.

Continue training on the original aligned data and all collected labels
with equal weight per clip. Keep the original student's normalizers fixed
and carry Adam moments between rounds. Only the returned policy is trained.
The simulator is advanced and the supplied RNG consumed. Return the policy,
original-data errors before and after training, and a history of rollout
scores and errors on each fresh batch and the cumulative dataset.
"""
function dagger_policy(env,student::Policy,library::SM.MotionLibrary,teachers;
                       states=library.clips,rounds::Int=3,epochs::Int=5,batch_size::Int=64,
                       learning_rate::Real=3f-4,rng::AbstractRNG=MersenneTwister(214))
    rounds > 0 && epochs > 0 && batch_size > 0 ||
        throw(ArgumentError("positive rounds, epochs and batch size required"))
    rate = Float32(learning_rate)
    !(learning_rate isa Bool) && isfinite(rate) && rate > 0 ||
        throw(ArgumentError("positive finite learning rate required"))
    task = env.task
    _check_distill_policy(student,task)
    initial = _distill_data(task,library,teachers,states,student.base)
    policy = Policy(deepcopy(student.base),deepcopy(student.head),:dagger)
    before = _distill_metrics(policy,task,initial)
    opt = Optimisers.setup(Optimisers.Adam(rate),policy.base.parameters)
    data = initial
    history = NamedTuple[]
    for round in 1:rounds
        runs = [_dagger_rollout(env,policy,library,i) for i in eachindex(library.clips)]
        rollouts = [run.score for run in runs]
        fresh = _distill_labels(task,library.clips,teachers,[run.states for run in runs],
                                policy.base,[s.samples for s in rollouts])
        data = _dagger_append(data,fresh)
        visited_before = _distill_metrics(policy,task,fresh)
        aggregate_before = _distill_metrics(policy,task,data)
        losses = _distill_fit!(policy,task,data,opt,epochs,batch_size,rng)
        visited_after = _distill_metrics(policy,task,fresh)
        aggregate_after = _distill_metrics(policy,task,data)
        push!(history,(; round, rollouts, visited_before, visited_after,
                       aggregate_before, aggregate_after, losses))
    end
    after = _distill_metrics(policy,task,initial)
    return (; policy, before, after, history)
end
