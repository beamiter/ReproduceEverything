"""
    RecoveryGait(policy::GaitLQRPolicy, restart=zeros(36))

Track the initial heading across starts, stops and restarts. `restart` holds
three sets of twelve leg target offsets in radians. These are applied only
on launches after braking. The original tracker is copied and left untouched.
The orientation estimate uses only gyro readings and projected gravity.
"""
mutable struct RecoveryGait
    const gait::GaitLQRPolicy
    const heading::HeadingState
    const restart::Vector{Float64}
    braked::Bool
    function RecoveryGait(gait::GaitLQRPolicy,restart::AbstractVector=zeros(36))
        length(restart)==36 || throw(DimensionMismatch("expected three sets of 12 leg offsets"))
        offsets = Vector{Float64}(restart)
        all(isfinite,offsets) || throw(ArgumentError("nonfinite restart offsets"))
        new(reset!(deepcopy(gait)),HeadingState(),offsets,false)
    end
end

function reset!(p::RecoveryGait)
    reset!(p.gait)
    reset!(p.heading)
    p.braked = false
    p
end
_reset_policy!(p::RecoveryGait) = reset!(p)

# Piecewise linear residual at frames 1, 13, 25 and 37. Fading the last
# knot to zero leaves the steady stride and braking targets unmodified.
function _restart_action!(action,scale,offsets,t)
    1 <= t <= 36 || return action
    x = (t-1)/12
    k = floor(Int,x)
    u = x-k
    for j in 1:12
        delta = (1-u)*offsets[12k+j] + (k==2 ? 0. : u*offsets[12k+j+12])
        action[j] += delta/scale[j]
    end
    action
end

function gait_action!(p::RecoveryGait,obs::AbstractVector,command::Integer)
    was_tracking = p.gait.index != 0
    action = gait_action!(p.gait,obs,command)
    was_tracking && p.gait.index==0 && (p.braked=true)
    _steer!(p.heading,p.gait,obs,action)
    if p.braked
        _restart_action!(action,p.gait.base.standing.scale,p.restart,p.heading.walking_steps)
    end
    action
end

function policy_action(p::RecoveryGait,history::AbstractMatrix,depth::AbstractVector,command::Integer)
    size(history)==(93,10) || throw(DimensionMismatch("expected 93 × 10 history"))
    gait_action!(p,view(history,:,10),command)
end
