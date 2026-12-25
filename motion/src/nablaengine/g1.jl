# The mjlab G1 file is self-contained. Visual mesh files have no role in
# the explicitly supplied body inertias or in the ground collision samples.
const _G1_JOINT_NAMES = let
    paired = ("hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll",
              "shoulder_pitch","shoulder_roll","shoulder_yaw","elbow","wrist_roll","wrist_pitch","wrist_yaw")
    names = Set("$(side)_$(part)_joint" for side in ("left","right") for part in paired)
    union!(names, ("waist_yaw_joint","waist_roll_joint","waist_pitch_joint"))
end

_g1_children(node,tag) = [x for x in XML.eachelement(node) if XML.tag(x)==tag]

function _g1_check_structure(node)
    XML.tag(node) in ("include","attach","replicate","frame") &&
        throw(ArgumentError("expected self-contained G1 MJCF without $(XML.tag(node))"))
    foreach(_g1_check_structure, XML.eachelement(node))
end

function _g1_numbers(node,key,n,default="")
    v = parse.(Float64,split(get(node,key,default)))
    length(v)==n && all(isfinite,v) || throw(ArgumentError("expected $n finite values for $key"))
    return v
end

function _g1_unit(node,key,n,default)
    v = _g1_numbers(node,key,n,default)
    len = norm(v)
    isfinite(len) && len > 1e-12 || throw(ArgumentError("invalid $key"))
    return v ./ len
end

function _g1_quat(node)
    any(k -> haskey(node,k), ("euler","axisangle","xyaxes","zaxis")) &&
        throw(ArgumentError("G1 orientations require explicit quaternions"))
    return _g1_unit(node,"quat",4,"1 0 0 0")
end

function _g1_inertia(node)
    diagonal = _g1_numbers(node,"diaginertia",3)
    all(>(0),diagonal) && 2maximum(diagonal) <= sum(diagonal) ||
        throw(ArgumentError("invalid principal moments of inertia"))
    # MJCF's scalar-first quaternion maps principal axes into the body's
    # local frame. The tensor stays at the COM (no parallel-axis shift).
    w,x,y,z = _g1_quat(node)
    R = [1-2(y*y+z*z)  2(x*y-z*w)    2(x*z+y*w)
         2(x*y+z*w)    1-2(x*x+z*z)  2(y*z-x*w)
         2(x*z-y*w)    2(y*z+x*w)    1-2(x*x+y*y)]
    return Matrix(Symmetric(R*Diagonal(diagonal)*R'))
end

function _g1_geom_defaults(root)
    classes = Dict("main"=>Dict{String,String}())
    function visit(node,parent)
        name = get(node,"class",isnothing(parent) ? "main" : "")
        isempty(name) && throw(ArgumentError("nested default needs a class name"))
        !isnothing(parent) && haskey(classes,name) && throw(ArgumentError("duplicate default $name"))
        attrs = isnothing(parent) ? Dict{String,String}() : copy(classes[parent])
        isempty(_g1_children(node,"joint")) || throw(ArgumentError("specify G1 joints explicitly"))
        for geom in _g1_children(node,"geom"), key in keys(geom)
            attrs[key] = geom[key]
        end
        classes[name] = attrs
        for child in _g1_children(node,"default")
            visit(child,name)
        end
    end
    for node in _g1_children(root,"default")
        visit(node,nothing)
    end
    return classes
end

function _g1_contacts!(contacts,id,body,classes,childclass)
    for node in _g1_children(body,"geom")
        name = get(node,"class",childclass)
        haskey(classes,name) || throw(ArgumentError("unknown geom class $name"))
        geom = copy(classes[name])
        for key in keys(node)
            geom[key] = node[key]
        end
        # The ground plane has contype=conaffinity=1.
        mask = parse(Int,get(geom,"contype","1")) | parse(Int,get(geom,"conaffinity","1"))
        isodd(mask) || continue
        kind = get(geom,"type","sphere")
        radius = only(_g1_numbers(geom,"size",1))
        radius > 0 || throw(ArgumentError("expected a positive collision radius"))
        if kind == "sphere"
            point = _g1_numbers(geom,"pos",3,"0 0 0")
            push!(contacts,ContactPoint(id,point;radius))
        elseif kind == "capsule"
            ends = _g1_numbers(geom,"fromto",6)
            ends[1:3] != ends[4:6] || throw(ArgumentError("zero-length collision capsule"))
            push!(contacts,ContactPoint(id,ends[1:3];radius))
            push!(contacts,ContactPoint(id,ends[4:6];radius))
        else
            throw(ArgumentError("unsupported G1 collision geometry $kind"))
        end
    end
end

function _g1_tree(root)
    world = only(_g1_children(root,"worldbody"))
    bodies,parents,defaults = XML.Node{String}[],Int[],String[]
    function visit(body,parent,default)
        id = length(bodies)+1
        cls = get(body,"childclass",default)
        push!(bodies,body)
        push!(parents,parent)
        push!(defaults,cls)
        for child in _g1_children(body,"body")
            visit(child,id,cls)
        end
    end
    visit(only(_g1_children(world,"body")),0,"main")
    length(bodies)==30 || throw(ArgumentError("expected 30 G1 bodies"))
    names = [get(b,"name","") for b in bodies]
    allunique(names) && all(!isempty,names) || throw(ArgumentError("invalid body names"))
    all(in(names),SM.G1_TRACKED_BODIES) || throw(ArgumentError("missing tracked G1 body"))
    tracked = [findfirst(==(name),names)::Int for name in SM.G1_TRACKED_BODIES]
    joints = [only(_g1_children(b,"joint")) for b in bodies[2:end]]
    length(_g1_children(first(bodies),"freejoint"))==1 && isempty(_g1_children(first(bodies),"joint")) &&
        all(b -> isempty(_g1_children(b,"freejoint")),bodies[2:end]) ||
        throw(ArgumentError("expected a single freejoint at the root"))
    for j in joints
        get(j,"type","hinge")=="hinge" && get(j,"limited","auto") in ("auto","true") &&
            all(k -> iszero(only(_g1_numbers(j,k,1,"0"))),("ref","damping","frictionloss","stiffness")) ||
            throw(ArgumentError("expected limited hinges with zero reference and no passive forces"))
    end
    skeleton = SM.DifferentiableSkeleton(; parents, tracked_bodies=tracked, joint_bodies=2:30,
        body_positions=stack(_g1_numbers(b,"pos",3,"0 0 0") for b in bodies),
        body_quaternions=stack(_g1_quat(b) for b in bodies),
        joint_positions=stack(_g1_numbers(j,"pos",3,"0 0 0") for j in joints),
        joint_axes=stack(_g1_unit(j,"axis",3,"0 0 1") for j in joints))
    return (; bodies,defaults,joints,skeleton)
end

"""
    load_g1(xml; dt=0.02f0, decimation=4, contact=ContactConfig())

Read the self-contained mjlab 29-DOF G1 MJCF with explicit inertial frames,
radian hinge ranges and quaternion orientations. Uses only Julia and the XML
file. Each ground-enabled sphere contributes its center and each capsule
its two local endpoints with the corresponding radius. Contacts are sampled
against the ground only. Visual assets and self-collision pairs are unused.
The dynamics use the full joint limits and G1 motor armatures. The tracking
task uses the central 90% of each range as in SuperMimic.
"""
function load_g1(xml::AbstractString;dt=0.02f0,decimation=4,contact=ContactConfig())
    isfile(xml) || throw(ArgumentError("G1 XML not found: $xml"))
    dt isa Real && !(dt isa Bool) && isfinite(Float32(dt)) && Float32(dt)>0 &&
        decimation isa Integer && !(decimation isa Bool) && decimation>0 ||
        throw(ArgumentError("invalid G1 timestep or decimation"))
    root = only(XML.elements(read(xml,XML.Node;wellformed=:strict,doctype=:refuse)))
    XML.tag(root)=="mujoco" || throw(ArgumentError("expected MJCF"))
    _g1_check_structure(root)
    compiler = only(_g1_children(root,"compiler"))
    get(compiler,"angle","degree")=="radian" || throw(ArgumentError("G1 ranges must be radians"))
    (;bodies,defaults,joints,skeleton) = _g1_tree(root)
    classes = _g1_geom_defaults(root)
    contacts = ContactPoint[]
    for (id,body) in pairs(bodies)
        _g1_contacts!(contacts,id,body,classes,defaults[id])
    end
    inertials = [only(_g1_children(b,"inertial")) for b in bodies]
    mass = [only(_g1_numbers(i,"mass",1)) for i in inertials]
    all(>(0),mass) || throw(ArgumentError("G1 masses must be positive"))
    com = stack(_g1_numbers(i,"pos",3) for i in inertials)
    inertia = stack(_g1_inertia(i) for i in inertials)
    joint_names = [get(j,"name","") for j in joints]
    Set(joint_names)==_G1_JOINT_NAMES || throw(ArgumentError("expected all 29 distinct G1 joints"))
    limits = [_g1_numbers(j,"range",2) for j in joints]
    lower,upper = first.(limits),last.(limits)
    all(lower .< upper) || throw(ArgumentError("invalid hinge range"))
    motors = SM._g1_motor.(joint_names)
    armature = getproperty.(motors,:armature)
    stiffness = getproperty.(motors,:stiffness)
    damping = getproperty.(motors,:damping)
    effort_limit = getproperty.(motors,:effort)
    lo,hi = Float32.(lower),Float32.(upper)
    margin = 0.05f0 .* (hi .- lo)
    task = SM.GenCoordTask(29; dt,decimation,skeleton,
        action_scale=Float32.(0.25 .* effort_limit ./ stiffness),
        neutral_position=SM._g1_neutral.(joint_names),joint_lower=lo .+ margin,joint_upper=hi .- margin)
    return Model(task;mass,com,inertia,armature,stiffness,damping,effort_limit,
                 lower,upper,joint_names,contacts,contact)
end
