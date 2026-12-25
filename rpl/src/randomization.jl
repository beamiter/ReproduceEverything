# RPL's startup randomization terms use the G1 link set from Holosoma's
# config_values/robot.py. The pelvis receives both scale and added mass.
const _MASS_LINKS = ("pelvis", "left_hip_yaw_link", "left_hip_roll_link", "left_hip_pitch_link",
                     "left_knee_link", "right_hip_yaw_link", "right_hip_roll_link",
                     "right_hip_pitch_link", "right_knee_link")

# Small edits to the released G1 MJCF and the two terrain tags built by
# _scene. Keep comments, cameras, class defaults and mesh paths intact.
function _mjattr(tag,key)
    m = match(Regex("\\s$key\\s*=\\s*[\"']([^\"']*)[\"']"),tag)
    return isnothing(m) ? "" : m[1]
end

function _set_mjattr(tag,key,value)
    pattern = Regex("\\s$key\\s*=\\s*[\"'][^\"']*[\"']")
    attr = " $key=\"$value\""
    occursin(pattern,tag) && return replace(tag,pattern=>attr)
    return replace(tag,r"/?>" => ending -> attr * ending)
end

function _vary_inertial(tag,body,rng)
    if body == "torso_link"
        pos = parse.(Float64,split(_mjattr(tag,"pos")))
        delta = (2rand(rng,3) .- 1) .* (0.025,0.05,0.05)
        return _set_mjattr(tag,"pos",join(pos .+ delta," "))
    end
    mass = parse(Float64,_mjattr(tag,"mass"))
    adjusted = mass * (0.9 + 0.3rand(rng))
    body == "pelvis" && (adjusted += 4rand(rng) - 1)
    mass > 0 && adjusted > 0 || throw(ArgumentError("invalid mass for $body"))
    # Preserve principal axes and scale moments by the same net factor.
    moments = parse.(Float64,split(_mjattr(tag,"diaginertia")))
    length(moments) == 3 || throw(ArgumentError("expected three moments for $body"))
    tag = _set_mjattr(tag,"mass",adjusted)
    return _set_mjattr(tag,"diaginertia",join(moments .* (adjusted / mass)," "))
end

function _ground_friction(kind,preset,rng)
    # Holosoma's uniform bucket quantiles are (i+0.5)/64. Some released
    # presets have negative robot friction. Approximate the PhysX average
    # with the terrain's unit friction using one positive contact value.
    low = preset === :expert && kind in (:stairs_up,:stairs_down,:stepping_stones_columns) ? -0.6 : -0.1
    robot = low + (1-low) * ((rand(rng,0:63) + 0.5) / 64)
    return (1 + robot) / 2
end

"""
    training_xml(robot, scene, kind; preset=:expert, rng=Random.default_rng(), randomize=true)

Return training copies of the G1 model and a generated terrain scene. Both
presets use FALCON armature, effort limits and joint friction even with
randomization disabled. When enabled,
sample mass, torso COM and ground contact friction once per simulated world.
Use the unmodified pair for sim2sim.
"""
function training_xml(robot,scene,kind; preset=:expert, rng=Random.default_rng(), randomize::Bool=true)
    preset in (:expert,:distill) || throw(ArgumentError("expected :expert or :distill"))
    kind in (:slopes,:slope_up,:slope_down,:stairs_up,:stairs_down,:stepping_stones_columns) ||
        throw(ArgumentError("unsupported terrain $kind"))
    joints = Dict(name => i for (i,name) in pairs(G1_JOINT_NAMES))
    motors = copy(joints)
    effort(i) = (limit = Int(MOTOR_EFFORT[i]); "$(-limit) $limit")
    remaining = Set((_MASS_LINKS...,"torso_link"))
    # All G1 inertial tags follow their opening body tag, before child
    # bodies. Cameras and commented-out alternatives can occur in between.
    body = ""
    function edit_robot(tag)
        if startswith(tag,"<joint")
            name = _mjattr(tag,"name")
            haskey(joints,name) || return tag
            i = pop!(joints,name)
            tag = _set_mjattr(tag,"armature",MOTOR_ARMATURE[i])
            tag = _set_mjattr(tag,"frictionloss",0.01)
            return _set_mjattr(tag,"actuatorfrcrange",effort(i))
        elseif startswith(tag,"<motor")
            # MuJoCo independently limits the control and the net joint torque.
            name = _mjattr(tag,"joint")
            haskey(motors,name) && return _set_mjattr(tag,"ctrlrange",effort(pop!(motors,name)))
        elseif startswith(tag,"<body")
            body = _mjattr(tag,"name")
        elseif randomize && startswith(tag,"<inertial") && body in remaining
            delete!(remaining,body)
            return _vary_inertial(tag,body,rng)
        end
        return tag
    end
    model = replace(robot,r"<!--.*?-->|<(?:joint|motor|body|inertial)\b[^>]*>"s => edit_robot)
    isempty(joints) || throw(ArgumentError("missing G1 joints: $(join(keys(joints),", "))"))
    isempty(motors) || throw(ArgumentError("missing G1 motors: $(join(keys(motors),", "))"))
    randomize || return model,scene
    isempty(remaining) || throw(ArgumentError("missing G1 inertials: $(join(remaining,", "))"))
    mu = _ground_friction(kind,preset,rng)
    found = false
    function edit_ground(tag)
        startswith(tag,"<geom") || return tag
        shape = _mjattr(tag,"type")
        stone = kind === :stepping_stones_columns && shape == "box" &&
                startswith(_mjattr(tag,"name"),"rpl_stone_")
        stone || shape in ("plane","hfield") || return tag
        found = true
        # Equal priorities would select max(robot, ground), leaving the
        # robot's default 1.0 in effect for every bucket.
        tag = _set_mjattr(tag,"priority",1)
        return _set_mjattr(tag,"friction","$mu 0.005 0.0001")
    end
    ground = replace(scene,r"<!--.*?-->|<geom\b[^>]*>"s => edit_ground)
    found || throw(ArgumentError("missing terrain geom in training scene"))
    return model,ground
end
