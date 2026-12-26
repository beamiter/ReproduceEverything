# Nine local points selected by the original Pygame raster + farthest-point
# sampler (seed 0). See validation/reference.py for regeneration.
const KEYPOINTS = (
    (9.269786713763871, 90.04097352393619), (-60.983472364471474, -1.1867297607997276),
    (60.91275557727772, -1.3933642242328201), (-0.2705034390160016, 25.54362499146542),
    (-14.064927576212233, 122.81585355412153), (39.002738500170146, 32.857404276587566),
    (-39.966414424694534, 32.729655446429945), (-16.82434437939744, 62.86317892234989),
    (23.54146122024909, -1.7002881094626152))
const GOAL = (256., 256., π/4)
const Vec2 = NTuple{2,Float64}
const Handle = Ptr{Cvoid}
const BAR = Vec2[(-60,30), (60,30), (60,0), (-60,0)]
const STEM = Vec2[(-15,30), (-15,120), (15,120), (15,30)]
const WALLS = (((5.,506.), (5.,5.)), ((5.,5.), (506.,5.)),
               ((506.,5.), (506.,506.)), ((5.,506.), (506.,506.)))

"""A single Chipmunk2D space. Use the do-block constructor or close manually."""
mutable struct Table
    space::Handle
    agent::Handle
    block::Handle
    shapes::Vector{Handle}
end

Base.isopen(env::Table) = env.space != C_NULL
check_open(env) = isopen(env) || throw(ArgumentError("table is closed"))

function Base.close(env::Table)
    isopen(env) || return
    ccall((:cpSpaceFree, LIB), Cvoid, (Handle,), env.space)
    for shape in env.shapes
        ccall((:cpShapeFree, LIB), Cvoid, (Handle,), shape)
    end
    for body in (env.agent, env.block)
        body == C_NULL || ccall((:cpBodyFree, LIB), Cvoid, (Handle,), body)
    end
    env.space = env.agent = env.block = C_NULL
    empty!(env.shapes)
    nothing
end

position(body) = ccall((:cpBodyGetPosition, LIB), Vec2, (Handle,), body)
set_position(body, p) = ccall((:cpBodySetPosition, LIB), Cvoid, (Handle,Vec2), body,p)
set_angle(body, a) = ccall((:cpBodySetAngle, LIB), Cvoid, (Handle,Cdouble), body,a)
tick(space) = ccall((:cpSpaceStep, LIB), Cvoid, (Handle,Cdouble), space,0.01)
function add_shape!(env, shape)
    push!(env.shapes, shape)
    ccall((:cpSpaceAddShape, LIB), Handle, (Handle,Handle), env.space,shape)
end

function Table(pose::AbstractVector; legacy=true)
    length(pose) == 5 && all(isfinite, pose) || throw(ArgumentError("invalid initial pose"))
    isfile(LIB) || error("Build the physics library with scripts/setup.jl")
    space = ccall((:cpSpaceNew, LIB), Handle, ())
    env = Table(space, C_NULL, C_NULL, Handle[])
    try
        ccall((:cpSpaceSetDamping, LIB), Cvoid, (Handle,Cdouble), space,0.)
        fixed = ccall((:cpSpaceGetStaticBody, LIB), Handle, (Handle,), space)
        for (a,b) in WALLS
            add_shape!(env, ccall((:cpSegmentShapeNew, LIB), Handle,
                                  (Handle,Vec2,Vec2,Cdouble), fixed,a,b,2.))
        end
        env.agent = ccall((:cpBodyNewKinematic, LIB), Handle, ())
        set_position(env.agent, (256.,400.))
        ccall((:cpSpaceAddBody, LIB), Handle, (Handle,Handle), space,env.agent)
        add_shape!(env, ccall((:cpCircleShapeNew, LIB), Handle,
                              (Handle,Cdouble,Vec2), env.agent,15.,(0.,0.)))
        # The upstream add_tee uses the bar moment twice and averages the
        # two shape centroids without weighting by area. Preserve both choices.
        inertia = ccall((:cpMomentForPoly, LIB), Cdouble,
                        (Cdouble,Cint,Ptr{Vec2},Vec2,Cdouble), 1.,4,BAR,(0.,0.),0.)
        env.block = ccall((:cpBodyNew, LIB), Handle, (Cdouble,Cdouble), 1.,2inertia)
        ccall((:cpBodySetCenterOfGravity, LIB), Cvoid, (Handle,Vec2), env.block,(0.,45.))
        set_position(env.block, (256.,300.))
        set_angle(env.block, 0.)
        ccall((:cpSpaceAddBody, LIB), Handle, (Handle,Handle), space,env.block)
        identity = (1.,0.,0.,1.,0.,0.)
        for part in (BAR, STEM)
            add_shape!(env, ccall((:cpPolyShapeNew, LIB), Handle,
                                  (Handle,Cint,Ptr{Vec2},NTuple{6,Float64},Cdouble),
                                  env.block,4,part,identity,0.))
        end
        ax, ay, x, y, angle = Float64.(pose)
        set_position(env.agent, (ax,ay))
        # The published test configuration sets position before rotation.
        legacy || set_angle(env.block, angle)
        set_position(env.block, (x,y))
        legacy && set_angle(env.block, angle)
        tick(space)
        finalizer(close, env)
    catch
        close(env)
        rethrow()
    end
end

Table(seed::Integer; kwargs...) = Table(initial_pose(seed); kwargs...)
function Table(f::Function, init; kwargs...)
    env = Table(init; kwargs...)
    try
        f(env)
    finally
        close(env)
    end
end

"""Position of the pusher and the unwrapped block pose in world coordinates."""
function state(env::Table)
    check_open(env)
    GC.@preserve env begin
        ax, ay = position(env.agent)
        x, y = position(env.block)
        θ = ccall((:cpBodyGetAngle, LIB), Cdouble, (Handle,), env.block)
        (ax, ay, x, y, θ)
    end
end

function observe(pose)
    ax, ay, x, y, θ = pose
    s, c = sincos(θ)
    obs = Vector{Float32}(undef, 20)
    for (i,(u,v)) in enumerate(KEYPOINTS)
        obs[2i-1] = x + c*u - s*v
        obs[2i] = y + s*u + c*v
    end
    obs[19], obs[20] = ax, ay
    obs
end
observe(env::Table) = observe(state(env))

# Clip a convex polygon against one axis-aligned half-plane. The bar and
# stem have disjoint interiors, so the four pairwise areas can be summed.
function clip(points, axis, bound, sign)
    isempty(points) && return points
    result = Vec2[]
    a = last(points)
    da = (a[axis]-bound)*sign
    for b in points
        db = (b[axis]-bound)*sign
        if (da >= 0) != (db >= 0)
            t = da/(da-db)
            push!(result, (a[1]+t*(b[1]-a[1]), a[2]+t*(b[2]-a[2])))
        end
        db >= 0 && push!(result, b)
        a, da = b, db
    end
    result
end

function area_in(points, xmin, xmax, ymin, ymax)
    for (axis, bound, side) in ((1,xmin,1), (1,xmax,-1), (2,ymin,1), (2,ymax,-1))
        points = clip(points, axis, bound, side)
    end
    length(points) < 3 && return 0.
    a = last(points)
    acc = 0.
    for b in points
        acc += a[1]*b[2] - a[2]*b[1]
        a = b
    end
    abs(acc)/2
end

"""Fraction of the target T covered by the block, computed by polygon intersection."""
function coverage(x, y, θ)
    gx, gy, gθ = GOAL
    sg, cg = sincos(gθ)
    dx, dy = cg*(x-gx) + sg*(y-gy), -sg*(x-gx) + cg*(y-gy)
    s, c = sincos(θ-gθ)
    area = 0.
    for part in (BAR, STEM)
        poly = [(dx+c*u-s*v, dy+s*u+c*v) for (u,v) in part]
        area += area_in(poly, -60,60,0,30) + area_in(poly, -15,15,30,120)
    end
    clamp(area/6300, 0., 1.)
end
coverage(env::Table) = coverage(state(env)[3:5]...)

"""Apply one world-space target through ten 100 Hz PD and contact substeps."""
function step!(env::Table, target)
    check_open(env)
    length(target) == 2 && all(isfinite, target) || throw(ArgumentError("invalid pusher target"))
    tx, ty = Float64.(target)
    GC.@preserve env begin
        for _ in 1:10
            x, y = position(env.agent)
            vx, vy = ccall((:cpBodyGetVelocity, LIB), Vec2, (Handle,), env.agent)
            vel = (vx+0.01*(100*(tx-x)-20vx), vy+0.01*(100*(ty-y)-20vy))
            ccall((:cpBodySetVelocity, LIB), Cvoid, (Handle,Vec2), env.agent,vel)
            tick(env.space)
        end
    end
    pose = state(env)
    overlap = coverage(pose[3:5]...)
    (; pose, obs=observe(pose), coverage=overlap, reward=min(1.,overlap/0.95), done=overlap > 0.95)
end
