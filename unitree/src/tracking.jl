"""
    reference_step((x,y,yaw), command, dt) -> (x′,y′,yaw′)

Integrate a constant (forward, lateral, yaw rate) body velocity for `dt`
seconds, in metres and radians. Yaw remains unwrapped across turns.
"""
function reference_step(pose,command,dt::Real)
    _check_control_input(pose,3,"planar pose")
    _check_control_input(command,3,"command")
    isfinite(dt) && dt >= 0 || throw(ArgumentError("invalid reference interval"))
    x,y,yaw = pose
    vx,vy,ω = command
    θ = ω*dt
    # The displacement is the chord at the midpoint heading. Normalized
    # sinc gives the straight-line limit without division by a small rate.
    sn,cs = sincos(yaw + θ/2)
    scale = dt*sinc(θ/(2π))
    return (x + scale*(cs*vx-sn*vy), y + scale*(sn*vx+cs*vy), yaw+θ)
end

# Map the world position error into the measured heading frame. Bound the
# norm of the velocity correction, preserving direction even at saturation.
function _position_feedback(dx,dy,yaw,gain)
    r = hypot(dx,dy)
    k = iszero(r) ? 0.0 : min(gain,0.25/r)
    sn,cs = sincos(yaw)
    return k*(cs*dx+sn*dy), k*(cs*dy-sn*dx)
end
