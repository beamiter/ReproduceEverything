# Relative heading from the G1 gyro and projected gravity. No magnetic north
# or pelvis pose is available to the controller. Keep the original forward
# direction across stops, but never reuse an incomplete cycle on restart.
mutable struct HeadingState
    yaw::Float64
    yaw_sum::Float64
    correction::Float64
    walking_steps::Int
end
HeadingState() = HeadingState(0.,0.,0.,0)

function reset!(h::HeadingState)
    h.yaw = h.yaw_sum = h.correction = 0.
    h.walking_steps = 0
    h
end

function _steer!(h::HeadingState,p::GaitLQRPolicy,obs,action)
    # Euler yaw rate = (sin(roll)*gyro_y + cos(roll)*gyro_z)/cos(pitch).
    # Bound the denominator for near-vertical pitch during a fall.
    gy,gz = Float64(obs[2]),Float64(obs[3])
    h.yaw -= 0.02*(gy*obs[5]+gz*obs[6])/max(gy^2+gz^2,0.1)
    i = p.index
    if !(1 <= i <= p.walk)
        h.yaw_sum = h.correction = 0.
        h.walking_steps = 0
        return action
    end

    h.walking_steps += 1
    h.yaw_sum += h.yaw
    if h.walking_steps > p.walk
        # Opposite hip yaw offsets steer the stance leg and the next swing
        # foot. The sine vanishes at the transition to braking.
        offset = h.correction*sinpi(2i/p.period)
        action[3] += offset/p.base.standing.scale[3]
        action[9] -= offset/p.base.standing.scale[9]
    end
    if i % p.period == 0
        # Average a full stride to reject the large periodic pelvis rotation.
        # The nominal training rollout translates about 0.14 rad to the left
        # of its mean pelvis heading, so compensate that angle at steady gait.
        error = h.yaw_sum/p.period + 0.14
        h.correction = clamp(0.15*error,-0.015,0.015)
        h.yaw_sum = 0.
    end
    action
end
