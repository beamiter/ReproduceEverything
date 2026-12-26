# Only four MT19937 outputs are needed for RandomState(seed).uniform(x, y).
function cube_pose(seed::Integer)
    0 <= seed <= typemax(UInt32) || throw(ArgumentError("expected a UInt32 seed"))
    w = Vector{UInt32}(undef, 401)
    w[1] = seed
    for i in 2:401
        x = w[i-1]
        w[i] = 0x6c078965 * (x ⊻ (x >> 30)) + UInt32(i-1)
    end
    function word(i)
        y = (w[i] & 0x80000000) | (w[i+1] & 0x7fffffff)
        x = w[i+397] ⊻ (y >> 1) ⊻ (isodd(y) ? 0x9908b0df : 0x00000000)
        x ⊻= x >> 11
        x ⊻= (x << 7) & 0x9d2c5680
        x ⊻= (x << 15) & 0xefc60000
        x ⊻ (x >> 18)
    end
    uniform(i) = ((word(i) >> 5)*67108864.0 + (word(i+1) >> 6)) / 9007199254740992
    [uniform(1)*0.2, 0.4 + uniform(3)*(0.6-0.4), 0.05, 1., 0., 0., 0.]
end

const REST = repeat([0., -0.96, 1.16, 0., -0.3, 0., 0.02239, -0.02239], 2)
const CLOSED = 0.01844
const SPAN = 0.058 - CLOSED
const GEOMS = ("red_box", "vx300s_left/10_left_gripper_finger",
               "vx300s_right/10_right_gripper_finger", "table")

mutable struct World
    ptr::Ptr{Cvoid}
    model::Ptr{Cvoid}
    data::Ptr{Cvoid}
    ids::NTuple{4,Cint}
end

function World()
    isfile(library()) && isfile(SCENE) || error("Run scripts/setup.jl first")
    buf = zeros(UInt8, 1024)
    w = ccall((:create_world,library()), Ptr{Cvoid}, (Cstring,Ptr{UInt8},Cint), SCENE,buf,length(buf))
    w == C_NULL && error("MuJoCo could not load scene: ", unsafe_string(pointer(buf)))
    ids = map(name -> ccall((:geom_id,library()),Cint,(Ptr{Cvoid},Cstring),w,name), GEOMS)
    if minimum(ids) < 0
        ccall((:destroy_world,library()), Cvoid,(Ptr{Cvoid},), w)
        error("Missing contact geometry")
    end
    env = World(w, ccall((:model,library()),Ptr{Cvoid},(Ptr{Cvoid},),w),
                ccall((:data_ptr,library()),Ptr{Cvoid},(Ptr{Cvoid},),w), ids)
    finalizer(close, env)
end

function World(f::Function)
    env = World()
    try
        f(env)
    finally
        close(env)
    end
end

Base.isopen(e::World) = e.ptr != C_NULL
function Base.close(e::World)
    isopen(e) && ccall((:destroy_world,library()),Cvoid,(Ptr{Cvoid},),e.ptr)
    e.ptr = C_NULL
    nothing
end

handle(e) = isopen(e) ? e.ptr : error("World is closed")
_positions(e) = unsafe_wrap(Array, ccall((:positions,library()),Ptr{Float64},(Ptr{Cvoid},),handle(e)), 23)
_controls(e) = unsafe_wrap(Array, ccall((:controls,library()),Ptr{Float64},(Ptr{Cvoid},),handle(e)), 16)
pose(e::World) = GC.@preserve e copy(_positions(e))

function reset!(e::World, seed::Integer)
    cube = cube_pose(seed)
    handle(e)
    GC.@preserve e begin
        ccall((:mj_resetData,library()),Cvoid,(Ptr{Cvoid},Ptr{Cvoid}),e.model,e.data)
        ccall((:forward_at_reset,library()),Cvoid,(Ptr{Cvoid},),e.ptr)
        q = _positions(e)
        q[1:16] .= REST
        q[17:23] .= cube
        _controls(e) .= REST
        # Both the task and the outer dm_control Environment exit a reset context.
        for _ in 1:2
            ccall((:forward_at_reset,library()),Cvoid,(Ptr{Cvoid},),e.ptr)
        end
    end
    state(e)
end

function state(e::World)
    q = pose(e)
    vcat(q[1:6], (q[7]-CLOSED)/SPAN, q[9:14], (q[15]-CLOSED)/SPAN)
end

"""RGB bytes in channel × width × height order, top row first."""
function camera(e::World, name="top")
    out = Array{UInt8}(undef,3,640,480)
    ret = GC.@preserve e ccall((:rgb,library()),Cint,(Ptr{Cvoid},Cstring,Ptr{UInt8}),handle(e),name,out)
    ret == -1 && throw(ArgumentError("Unknown camera"))
    ret == 1 || error("Could not create an EGL 1.5 surfaceless OpenGL context")
    reverse!(out; dims=3)
end

function contacts(e::World)
    target, left, right, table = e.ids
    touch(id) = ccall((:touching,library()), Cint, (Ptr{Cvoid},Cint,Cint),handle(e),target,id) != 0
    GC.@preserve e (left=touch(left),right=touch(right),table=touch(table))
end

reward(c) = c.left ? (c.table ? 3 : 4) : c.right ? (c.table ? 1 : 2) : 0

function step!(e::World, action::AbstractVector{<:Real})
    length(action) == 14 && all(isfinite,action) || throw(ArgumentError("Expected 14 finite targets"))
    GC.@preserve e begin
        u = _controls(e)
        for (a,b) in ((0,0),(7,8))
            for i in 1:6
                u[b+i] = action[a+i]
            end
            g = Float32(action[a+7])*Float32(SPAN) + Float32(CLOSED)
            u[b+7], u[b+8] = g, -g
        end
        # dm_control legacy_step keeps kinematics and contacts current after integration.
        ccall((:mj_step2,library()),Cvoid,(Ptr{Cvoid},Ptr{Cvoid}),e.model,e.data)
        for _ in 2:10
            ccall((:mj_step,library()),Cvoid,(Ptr{Cvoid},Ptr{Cvoid}),e.model,e.data)
        end
        ccall((:mj_step1,library()),Cvoid,(Ptr{Cvoid},Ptr{Cvoid}),e.model,e.data)
    end
    reward(contacts(e))
end
