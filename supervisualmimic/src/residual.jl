# Optional CPU experiment, independent of the choice of actor. The network
# predicts the remaining velocity change after a per-joint motor response.
# The two coefficients are fitted on measured replay transitions only.
struct _ResidualWorld{P,O}
    params::P
    optimizer::O
    stiffness::Vector{Float32}
    damping::Vector{Float32}
end

function _residual_world(net,n)
    # Initially recover constant base velocity and the fitted joint response.
    fill!(net.params.output.w,0f0)
    fill!(net.params.output.b,0f0)
    _ResidualWorld(net.params,net.optimizer,zeros(Float32,n),zeros(Float32,n))
end

function _fit_response!(model::_ResidualWorld,task,replay)
    # Per joint, solve dt Δv = k (q_target - q) - d dt v. Both regressors
    # have units of radians. A 0.01 rad ridge keeps quiet joints well posed.
    n = task.joints
    gram = zeros(Float64,5,n)
    samples = 0
    for w in replay
        target = processed_action(task,w.actions)
        samples += size(target,2)
        for t in axes(target,2), i in 1:n
            e = Float64(target[i,t]) - w.states[7+i,t]
            v = Float64(w.states[13+n+i,t])
            u = -task.dt*v
            y = task.dt*(w.states[13+n+i,t+1] - v)
            gram[1,i] += e*e
            gram[2,i] += e*u
            gram[3,i] += u*u
            gram[4,i] += e*y
            gram[5,i] += u*y
        end
    end
    samples > 0 || throw(ArgumentError("empty replay for actuator fit"))
    for i in 1:n
        a,b,c,f,g = view(gram,:,i)
        a += samples*1e-4
        c += samples*1e-4
        determinant = a*c - b*b
        # Do not turn contact-induced correlations into accelerating feedback.
        model.stiffness[i] = clamp((c*f-b*g)/determinant,0,1) / task.dt
        model.damping[i] = clamp((a*g-b*f)/determinant,0,1)
    end
end

function _joint_residual(model,task,x,target,delta)
    state = _sm_parts(task,x)
    dv = model.stiffness .* (target .- state.joint) .- model.damping .* state.jointv
    vcat(delta[1:6,:],delta[7:end,:] .+ dv)
end
