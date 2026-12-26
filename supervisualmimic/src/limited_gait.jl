"""
    LimitedGait(policy::RecoveryGait; limit=0.05)

Restrict leg target corrections on initial launch. Once in the repeating
stride, attenuate unusually large tracking corrections as a group and
discard the corresponding next-step observer prediction. The launch limit
is in radians. Restarts keep their fitted feedforward targets. Each instance
owns a fresh copy of the supplied policy.
"""
struct LimitedGait
    recovery::RecoveryGait
    limit::Float64
    function LimitedGait(policy::RecoveryGait;limit::Real=0.05)
        cap = Float64(limit)
        isfinite(cap) && cap>0 || throw(ArgumentError("expected a finite positive launch limit"))
        new(reset!(deepcopy(policy)),cap)
    end
end

function reset!(p::LimitedGait)
    reset!(p.recovery)
    p
end
_reset_policy!(p::LimitedGait) = reset!(p)

# Work in joint radians. The policy outputs normalized actions with different
# scales per joint. Leave unmodified actions bit-identical to the base policy.
function _limit_tracking!(p::LimitedGait,action)
    g = p.recovery.gait
    i = g.index
    1 <= i <= g.walk || return action
    # Short custom trackers can enter their repeating stride before the
    # 36-frame restart residual has faded. Preserve that fitted transition.
    p.recovery.braked && p.recovery.heading.walking_steps<=36 && return action
    scale = g.base.standing.scale
    delta(j) = action[j]*scale[j] + g.base.neutral[j] - g.targets[j,i]
    if i > g.walk-g.period
        # Impact near the end of a stride can amplify a sensor innovation
        # across both legs. Preserve the direction of the correction and
        # leave headroom below the 0.10 rad trigger on the affected frame.
        peak = maximum(j->abs(delta(j)),1:12)
        if peak > 0.10
            adjustment = 0.08/peak-1
            for j in 1:12
                action[j] += adjustment*delta(j)/scale[j]
            end
            # The forecast assumed the large, unapplied action. Reacquire
            # from the next reading. The brake transition has its own prior.
            fill!(g.prior,0)
        end
    elseif !p.recovery.braked && i <= 4*g.period
        for j in 1:12
            d = delta(j)
            if abs(d)>p.limit
                action[j] += (clamp(d,-p.limit,p.limit)-d)/scale[j]
            end
        end
    end
    action
end

function gait_action!(p::LimitedGait,obs::AbstractVector,command::Integer)
    action = gait_action!(p.recovery,obs,command)
    _limit_tracking!(p,action)
end

function policy_action(p::LimitedGait,history::AbstractMatrix,depth::AbstractVector,command::Integer)
    size(history)==(93,10) || throw(DimensionMismatch("expected 93 × 10 history"))
    gait_action!(p,view(history,:,10),command)
end
