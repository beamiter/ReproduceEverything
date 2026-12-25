import ..NablaEngine

"""
    G1Balance(task, joint_names)

Standing G1 reference controller for arm motions. The neural policy predicts
a residual around a gravity-compensated target with local balance feedback.
All corrections are in radians, in the model's joint order.
"""
struct G1Balance
    neutral::Vector{Float32}
    scale::Vector{Float32}
    bias::Vector{Float32}
    feedback::Matrix{Float32}
    feedforward::Matrix{Float32}
end

function G1Balance(task::SM.GenCoordTask, joint_names)
    n = task.joints
    n == 29 && !isnothing(joint_names) && length(joint_names) == n &&
        Set(joint_names) == NablaEngine._G1_JOINT_NAMES ||
        throw(ArgumentError("G1 balance requires all 29 G1 joint names in model order"))
    index = Dict(name=>i for (i,name) in enumerate(joint_names))
    bias = zeros(Float32,n)
    feedback = zeros(Float32,n,10+2n)
    feedforward = zeros(Float32,n,2n)
    pair(part) = [index["$(side)_$(part)_joint"] for side in ("left","right")]
    hip, knee, ankle = pair("hip_pitch"), pair("knee"), pair("ankle_pitch")
    waist = index["waist_pitch_joint"]
    shoulder = pair("shoulder_pitch")
    signs = Float32[1,-1]

    # Static support: each sole takes half the weight at the sagittal COM
    # projection. Convert the resulting joint torques to servo offsets τ/kp.
    # The shoulder columns approximate the change as either arm rises.
    bias[hip] .= 0.0124
    bias[knee] .= -0.1074
    bias[ankle] .= 0.1789
    bias[pair("hip_roll")] .= -0.0036f0 .* signs
    bias[pair("hip_yaw")] .= 0.0045f0 .* signs
    bias[waist] = -0.055
    bias[shoulder] .= -0.0383
    bias[pair("shoulder_roll")] .= 0.089f0 .* signs
    bias[pair("shoulder_yaw")] .= 0.0251f0 .* signs
    bias[pair("elbow")] .= -0.0835
    bias[pair("wrist_pitch")] .= -0.0163
    feedforward[hip,shoulder] .= -0.0701
    feedforward[knee,shoulder] .= -0.0284
    feedforward[ankle,shoulder] .= -0.0989
    feedforward[waist,shoulder] .= 0.1977
    feedforward[index["waist_roll_joint"],shoulder] .= 0.0306f0 .* signs
    for i in 1:2
        feedforward[shoulder[i],shoulder[i]] = 0.3801
        feedforward[pair("elbow")[i],shoulder[i]] = 0.0736
    end
    # Lead the moving target by kd/kp, accounting for the first future
    # frame being one control tick ahead of the current observation.
    for j in 1:n
        feedforward[j,n+j] = 4/(20pi) - task.dt/2
    end

    # Reduced sagittal LQR at 60 Hz with both soles fixed. State order:
    # pelvis pitch (gravity x near upright), mean hip pitch, mean knee,
    # waist pitch, and the corresponding rates. Output order: hip, knee,
    # ankle, waist pitch. Coefficients include the negative feedback sign.
    sagittal = zeros(Float32,8,10+2n)
    sagittal[1,2] = sagittal[5,9] = 1
    for (i, ids) in enumerate((hip,knee,[waist]))
        sagittal[1+i,10 .+ ids] .= 1/length(ids)
        sagittal[5+i,10+n .+ ids] .= 1/length(ids)
    end
    gain = Float32[1.576  0.750  0.233  0.288  0.363  0.219  0.095  0.077
                   1.293  0.926  0.295  0.159  0.359  0.255  0.111  0.054
                   5.152  4.068  2.133  0.510  1.662  1.249  0.625  0.204
                  -0.878 -0.306 -0.179 -0.568 -0.304 -0.165 -0.081 -0.097]
    pitch = gain * sagittal
    for (i, ids) in enumerate((hip,knee,ankle,[waist]))
        feedback[ids,:] .= pitch[i:i,:]
    end
    # Lateral sway: gravity y minus mean hip roll estimates the pelvis
    # displacement angle relative to the stance feet. Dampen it with vy.
    lateral = zeros(Float32,10+2n)
    lateral[3], lateral[6] = 1, 0.6
    lateral[10 .+ pair("hip_roll")] .= -0.5
    feedback[pair("hip_roll"),:] .= transpose(lateral)
    feedback[pair("ankle_roll"),:] .= -0.6f0 .* transpose(lateral)
    return G1Balance(copy(task.neutral_position),copy(task.action_scale),bias,feedback,feedforward)
end

"""Batched joint targets in radians, before adding the learned residual."""
function balance_target(head::G1Balance, features, goals)
    n = length(head.scale)
    reference = goals[1:n,:]
    current = vcat(features[1:10,:],features[11:10+n,:] .- head.neutral,features[11+n:end,:])
    goal = vcat(reference .- head.neutral,goals[n+1:2n,:])
    correction = head.bias .+ head.feedback * current .+ head.feedforward * goal
    return reference .+ clamp.(correction, -0.4f0, 0.4f0)
end

function (head::G1Balance)(policy, features, goals, parameters)
    residual = SM.predict_action(policy, features, goals, parameters)
    target = (balance_target(head,features,goals) .- head.neutral) ./ head.scale
    return clamp.(target .+ residual, -policy.action_clip, policy.action_clip)
end
