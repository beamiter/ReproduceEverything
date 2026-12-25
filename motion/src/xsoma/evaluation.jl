function _profile_vector(x, n)
    x isa Union{Tuple,AbstractVector} && length(x) == n &&
        all(v -> v isa Real && !(v isa Bool) && isfinite(Float32(v)), x) ||
        throw(ArgumentError("expected $n finite coordinates"))
    return Tuple(Float32.(x))
end

function _profile_commands(segments)
    segments isa Union{Tuple,AbstractVector} && !isempty(segments) ||
        throw(ArgumentError("a command profile must contain at least one segment"))
    commands = NamedTuple{(:steps,:velocity),Tuple{Int,NTuple{3,Float32}}}[]
    requested = 0
    for s in segments
        s isa NamedTuple && haskey(s,:steps) && haskey(s,:velocity) ||
            throw(ArgumentError("each segment needs steps and velocity"))
        s.steps isa Integer && !(s.steps isa Bool) && 0 < s.steps <= typemax(Int)-requested ||
            throw(ArgumentError("expected positive step counts with a representable total"))
        push!(commands,(steps=Int(s.steps), velocity=_profile_vector(s.velocity,3)))
        requested += Int(s.steps)
    end
    return commands,requested
end

"""
    evaluate_profile!(env, terrain, policy, segments; origin=(0f0,0f0))

Run one continuous rollout over a vector or tuple of commands such as
`[(steps=50, velocity=(0,0,0)), (steps=100, velocity=(0.4,0,0.3))]`.
Command components are body-frame vx, vy (m/s) and yaw rate (rad/s).
Only the first segment resets the state, previous action and gait clock.

Return per-segment and overall mean planar speed-vector error and absolute
yaw-rate error across observed steps. A fall counts its final observation.
A discarded unstable step contributes no measurement. Status is
`:completed`, `:fall` or `:unstable`, with later segments marked `:unreached`.
When no observations are available both means are `nothing`.
"""
function evaluate_profile!(env, terrain, policy, segments; origin=(0f0,0f0))
    commands,requested = _profile_commands(segments)
    xy = _profile_vector(origin,2)
    task = env.task
    x = reshape(SM.reset!(env,initial_state(task,terrain,xy...)),:,1)
    cmd = reshape(Float32[0,0,0,1,0],5,1)
    a = zeros(Float32,task.joints,1)
    results = NamedTuple[]
    steps, linear, yaw = 0, 0.0, 0.0
    status = :completed
    errors(n,v,w) = (; mean_velocity_error=n == 0 ? nothing : v/n,
                        mean_yaw_rate_error=n == 0 ? nothing : w/n)
    for segment in commands
        n, ev, ew = 0, 0.0, 0.0
        reached = status == :completed
        if reached
            cmd[1:3,1] .= segment.velocity
            for _ in 1:segment.steps
                a = policy_action(policy,task,x,a,cmd)
                x = try
                    reshape(SM.step!(env,vec(target(task,a))),:,1)
                catch err
                    err isa SM.UnstableSimulation || rethrow()
                    status = :unstable
                    break
                end
                s = SM._sm_parts(task,x)
                invq = SM._sm_conj(s.q)
                v, w = SM._sm_rotate(invq,s.v), SM._sm_rotate(invq,s.w)
                ev += hypot(Float64(v[1])-cmd[1], Float64(v[2])-cmd[2])
                ew += abs(Float64(w[3])-cmd[3])
                n += 1
                if only(geometry(task,terrain,x).done) == 1f0
                    status = :fall
                    break
                end
                cmd = advance(cmd,task.dt)
            end
        end
        steps += n
        linear += ev
        yaw += ew
        push!(results,(; segment.velocity, requested=segment.steps, steps=n,
            status=reached ? status : :unreached, errors(n,ev,ew)...))
    end
    return (; steps, requested, failed=status != :completed, status, origin,
            errors(steps,linear,yaw)..., segments=results)
end

"""Evaluate one constant command, retaining the original single-command report fields."""
function evaluate!(env, terrain, policy; steps=100, velocity=Float32[0.4,0,0], origin=(0f0,0f0))
    r = evaluate_profile!(env,terrain,policy,((; steps,velocity),); origin)
    return (; r.steps, r.requested, r.failed, velocity, origin, r.mean_velocity_error)
end
