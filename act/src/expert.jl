# Analytic joint targets for the two VX300S arms in the TransferCube XML.
# With the forearm roll fixed at zero the shoulder, elbow and wrist pitch
# form a planar linkage. The positive elbow branch keeps the elbow up.
function _arm_target(right, x, y, z, pitch, roll, opening, reach)
    dx, dy = right ? (0.469 - x, 0.5 - y) : (0.469 + x, y - 0.5)
    waist = atan(dy, dx)
    radial = hypot(dx, dy) - reach * cos(pitch)
    vertical = z - (0.079 + 0.04805) + reach * sin(pitch)
    upper = hypot(0.05955, 0.3)
    fore = 0.2 + 0.1
    offset = atan(0.3, 0.05955)
    angle = acos((radial^2 + vertical^2 - upper^2 - fore^2) / (2 * upper * fore))
    shoulder = offset - atan(vertical, radial) - atan(fore * sin(angle), upper + fore * cos(angle))
    elbow = angle - offset
    # For a downward grasp the wrist roll cancels waist rotation, keeping
    # the jaw plane parallel to the faces of the axis-aligned cube.
    wrist = isnothing(roll) ? waist : roll
    (waist, shoulder, elbow, 0.0, pitch - shoulder - elbow, wrist, opening)
end

"""
    expert_actions(x, y) -> Matrix{Float32}

Generate a 14×300 demonstration at 50 Hz for a cube initially centered at
(x, y) in world meters. Finite estimates are projected to the spawn area.
The plan is deterministic and uses no state or contact feedback. Run all 300
targets to observe release after the benchmark's first reward of 4.
"""
function expert_actions(x::Real, y::Real)
    isfinite(x) && isfinite(y) || throw(ArgumentError("Expected a finite cube position"))
    x = clamp(Float64(x), 0.0, 0.2)
    y = clamp(Float64(y), 0.4, 0.6)

    # Reach measures from the wrist to the grasp center between the finger pads.
    rest = (0.0, -0.96, 1.16, 0.0, -0.3, 0.0, 0.1)
    above = _arm_target(true, x, y, 0.115, π/2, nothing, 1.0, 0.21)
    grasp = _arm_target(true, x, y, 0.024, π/2, nothing, 1.0, 0.21)
    closed = Base.setindex(grasp, 0.0, 7)
    lift = _arm_target(true, x, y, 0.140, π/2, nothing, 0.0, 0.21)
    turn = _arm_target(true, 0.11, 0.5, 0.22, 0.8, 0.0, 0.0, 0.21)
    give = _arm_target(true, 0.0, 0.5, 0.24, 0.0, 0.0, 0.0, 0.205)
    release = Base.setindex(give, 1.0, 7)

    # The receiving fingers close vertically while the donor grips laterally.
    wait_left = _arm_target(false, -0.085, 0.5, 0.24, 0.0, π/2, 0.965, 0.211)
    # Keep the contact patch on the distal pads. Reaching farther under the
    # cube leaves the receiving top finger intermittently unloaded.
    receive = _arm_target(false, -0.025, 0.5, 0.24, 0.0, π/2, 0.965, 0.21)
    hold = Base.setindex(receive, 0.0, 7)
    knots = (
        (0, rest, rest),
        (70, wait_left, above), (80, wait_left, above),
        (108, wait_left, grasp), (118, wait_left, grasp),
        (130, wait_left, closed), (148, wait_left, closed),
        (175, wait_left, lift), (200, wait_left, turn),
        (230, wait_left, give), (240, wait_left, give),
        (260, receive, give), (275, hold, give),
        (280, hold, release), (300, hold, release),
    )
    actions = Matrix{Float32}(undef, 14, 300)
    for k in 2:length(knots)
        start, l0, r0 = knots[k-1]
        stop, l1, r1 = knots[k]
        for t in start+1:stop
            f = (t - start) / (stop - start)
            w = f^2 * (3 - 2f)
            for j in 1:7
                actions[j,t] = (1-w)*l0[j] + w*l1[j]
                actions[j+7,t] = (1-w)*r0[j] + w*r1[j]
            end
        end
    end
    actions
end

"""Both left fingers support a raised cube with neither right finger nor table touching it."""
function left_holds(env::World)
    c = contacts(env)
    c.left && !c.right && !c.table || return false
    function touching(name)
        id = ccall((:geom_id,library()), Cint, (Ptr{Cvoid},Cstring), handle(env), name)
        id < 0 && error("Missing contact geometry $name")
        ccall((:touching,library()), Cint, (Ptr{Cvoid},Cint,Cint), handle(env), env.ids[1], id) != 0
    end
    GC.@preserve env begin
        _positions(env)[19] > 0.10 &&
            touching("vx300s_left/10_right_gripper_finger") &&
            !touching("vx300s_right/10_left_gripper_finger")
    end
end
