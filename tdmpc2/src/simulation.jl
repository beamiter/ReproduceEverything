# MuJoCo uses row-major arrays and zero-based body indices. The data views never
# leave the world, and public observations/poses are always owned copies.
const Handle = Ptr{Cvoid}
mutable struct World
    task::ControlTask
    model::Handle
    data::Handle
    rk4::Bool
    steps::Int
    q::Vector{Float64}
    v::Vector{Float64}
    ctrl::Vector{Float64}
    pos::Vector{Float64}
    rot::Vector{Float64}
    geom_pos::Vector{Float64}
    geom_rot::Vector{Float64}
    site_pos::Vector{Float64}
    sensor::Vector{Float64}
    sizes::Vector{Float64}
    offsets::Vector{Float64}
    ranges::Vector{Float64}
    target::Int
    finger::Int
end

Base.isopen(w::World) = w.data != C_NULL
function Base.close(w::World)
    if isopen(w)
        ccall((:mj_deleteData,LIB),Cvoid,(Handle,),w.data)
        ccall((:mj_deleteModel,LIB),Cvoid,(Handle,),w.model)
        w.data = w.model = C_NULL
    end
    nothing
end

# The bridge is compiled against the same MuJoCo release as the shared library.
for name in (:field_qpos,:field_qvel,:field_ctrl,:field_xpos,:field_xmat,:field_geom_xpos,
             :field_geom_xmat,:field_site_xpos,:field_sensordata,:geom_pos,:geom_size,:limits)
    @eval function $name(ptr,n)
        n==0 && return Float64[]
        unsafe_wrap(Vector{Float64},ccall(($(QuoteNode(name)),LIB),Ptr{Cdouble},(Handle,),ptr),n)
    end
end
for name in (:mj_step,:mj_step1,:mj_step2,:mj_resetData,:forward_reset)
    @eval $name(w::World) = ccall(($(QuoteNode(name)),LIB),Cvoid,(Handle,Handle),w.model,w.data)
end

function World(t::ControlTask;seed=1)
    isfile(LIB) || error("Run scripts/setup.jl before using MuJoCo")
    domain = first(split(t.name,'-'))
    file = joinpath(ASSETS,"suite","$domain.xml")
    msg = zeros(UInt8,1024)
    m = ccall((:mj_loadXML,LIB),Handle,(Cstring,Handle,Ptr{UInt8},Cint),file,C_NULL,msg,length(msg))
    m==C_NULL && error("Failed to load $domain XML: "*String(filter(!iszero,msg)))
    d = ccall((:mj_makeData,LIB),Handle,(Handle,),m)
    w = try
        d==C_NULL && error("mj_makeData failed")
        dims = zeros(Cint,8)
        ccall((:dimensions,LIB),Cvoid,(Handle,Ptr{Cint}),m,dims)
        nq,nv,nu,nb,ng,ns,nd,rk = Int.(dims)
        expected = t.id<=4 ? 9 : t.id==8 ? 1 : 2
        nq==nv==expected && nu==t.act || error("Unexpected DOF count")
        nb >= (t.id<=3 ? 8 : t.id in (4,5,6,8) ? 2 : 3) || error("Unexpected body count")
        findgeom(name) = Int(ccall((:geom,LIB),Cint,(Handle,Cstring),m,name))
        target,finger = findgeom("target"),findgeom("finger")
        t.id in (5,6) && min(target,finger)<0 && error("Missing reacher geoms")
        World(t,m,d,rk==1,0,field_qpos(d,nq),field_qvel(d,nv),field_ctrl(d,nu),
              field_xpos(d,3nb),field_xmat(d,9nb),field_geom_xpos(d,3ng),field_geom_xmat(d,9ng),
              field_site_xpos(d,3ns),field_sensordata(d,nd),geom_size(m,3ng),geom_pos(m,3ng),
              limits(m,2nq),target,finger)
    catch
        d!=C_NULL && ccall((:mj_deleteData,LIB),Cvoid,(Handle,),d)
        ccall((:mj_deleteModel,LIB),Cvoid,(Handle,),m)
        rethrow()
    end
    finalizer(close,w)
    reset!(w;seed)
    w
end

checkopen(w) = isopen(w) || throw(ArgumentError("World is closed"))

# dm_control's legacy stepping mode returns up-to-date positions and velocities.
function advance!(w,n)
    if w.rk4
        mj_step(w)
    else
        mj_step2(w)
    end
    for _ in 2:n
        mj_step(w)
    end
    mj_step1(w)
end

function reset!(w::World;seed=1)
    checkopen(w)
    rng = LegacyRNG(seed)
    sample(a,b) = a+(b-a)*uniform!(rng)
    limited(j) = sample(w.ranges[2j-1],w.ranges[2j])
    GC.@preserve w begin
        w.steps = 0
        mj_resetData(w)
        forward_reset(w)
        i,q,v = w.task.id,w.q,w.v
        if i<=4
            i<=3 && (q[3] = sample(-π,π))
            for j in 4:9
                q[j] = limited(j)
            end
            if i==4
                advance!(w,200)
                ccall((:reset_time,LIB),Cvoid,(Handle,),w.data)
            end
        elseif i<=6
            q[1],q[2] = sample(-π,π),limited(2)
            u = 3w.target+1
            w.sizes[u] = i==5 ? 0.05 : 0.015
            angle,radius = sample(0,2π),sample(0.05,0.2)
            w.offsets[u],w.offsets[u+1] = radius*sin(angle),radius*cos(angle)
        elseif i<=8
            for j in eachindex(q)
                q[j] = sample(-π,π)
            end
        else
            if i<=10
                q[1],q[2] = sample(-0.1,0.1),sample(-0.034,0.034)
            else
                q[1],q[2] = 0.01gaussian!(rng),π+0.01gaussian!(rng)
            end
            v[1],v[2] = 0.01gaussian!(rng),0.01gaussian!(rng)
        end
        forward_reset(w)
        forward_reset(w)
    end
    observe(w)
end

offset(w,j) = w.geom_pos[3w.target+j]-w.geom_pos[3w.finger+j]

function observe(w::World)
    checkopen(w)
    GC.@preserve w begin
        i,q,v,R = w.task.id,w.q,w.v,w.rot
        if i<=3
            x = [R[9b+j] for b in 1:7 for j in (1,3)]
            [x;w.pos[6];v]
        elseif i==4
            [q[2:end];v]
        elseif i<=6
            [q;offset(w,1);offset(w,2);v]
        elseif i==7
            [R[12];R[21];R[18];R[27];v]
        elseif i==8
            [R[18];R[12];v]
        else
            [q[1];R[27];R[21];v]
        end
    end
end

gaussian_tolerance(x) = exp(-log(10.0)*x^2)
function reward(w)
    i = w.task.id
    if i<=3
        standing = gaussian_tolerance(max(0,1.2-w.pos[6])/0.6)
        stand = (3standing+(1+w.rot[18])/2)/4
        i==1 && return stand
        speed = i==2 ? 1 : 8
        return stand*(5clamp(w.sensor[1]/speed,0,1)+1)/6
    elseif i==4
        return clamp(w.sensor[1]/10,0.0,1.0)
    elseif i<=6
        radius = w.sizes[3w.target+1]+w.sizes[3w.finger+1]
        return Float64(hypot(offset(w,1),offset(w,2))<=radius)
    elseif i==7
        s = w.site_pos
        distance = sqrt(sum(j->abs2(s[j]-s[j+3]),1:3))
        return gaussian_tolerance(max(0,distance-0.2))
    elseif i==8
        return Float64(cosd(8)<=w.rot[18]<=1)
    end
    cart,up = w.q[1],w.rot[27]
    iseven(i) && return Float64(abs(cart)<=0.25 && 0.995<=up<=1)
    center = (1+gaussian_tolerance(cart/2))/2
    slow = (1+gaussian_tolerance(w.v[2]/5))/2
    (1+up)/2*((5-w.ctrl[1]^2)/5)*slow*center
end

"""Apply a normalized control twice. Return the final observation and summed reward."""
function step!(w::World,a::AbstractVector)
    checkopen(w)
    w.steps<500 || throw(ArgumentError("Episode finished. Reset the world."))
    length(a)==w.task.act || throw(DimensionMismatch("Wrong action length"))
    all(x->-1<=x<=1,a) || throw(ArgumentError("Action outside [-1,1]"))
    GC.@preserve w begin
        w.ctrl .= a
        total = 0.0
        for _ in 1:2
            advance!(w,w.task.id<=3 ? 10 : 1)
            total += reward(w)
        end
        w.steps += 1
        (observe(w),total)
    end
end
