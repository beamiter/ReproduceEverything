const LIB_SHA = "23841520ecf60ad648405674a757f260949f7cf6b44deb284398b9851b3f061d"

# Offsets are for the exact x86_64 binary above (validation/offsets.c).
# Native arrays never leave the simulator. Public state is copied.
mutable struct Physics
    lib::Ptr{Cvoid}
    model::Ptr{Cvoid}
    data::Ptr{Cvoid}
    nq::Int
    nv::Int
    nu::Int
end

function Base.close(p::Physics)
    isopen(p) || return
    if p.data != C_NULL
        ccall(Libdl.dlsym(p.lib, :mj_deleteData), Cvoid, (Ptr{Cvoid},), p.data)
        p.data = C_NULL
    end
    if p.model != C_NULL
        ccall(Libdl.dlsym(p.lib, :mj_deleteModel), Cvoid, (Ptr{Cvoid},), p.model)
        p.model = C_NULL
    end
    Libdl.dlclose(p.lib)
    p.lib = C_NULL
    nothing
end
Base.isopen(p::Physics) = p.lib != C_NULL

int(ptr, offset) = Int(unsafe_load(Ptr{Cint}(ptr + offset)))
arrayptr(ptr, offset, T=Float64) = unsafe_load(Ptr{Ptr{T}}(ptr + offset))
int_at(ptr, offset, id) = Int(unsafe_load(arrayptr(ptr, offset, Cint), id + 1))
vec_at(ptr, offset, n, skip=0) =
    unsafe_wrap(Vector{Float64}, arrayptr(ptr, offset) + skip * sizeof(Float64), n)

qpos(p) = vec_at(p.data, 161656, p.nq)
qvel(p) = vec_at(p.data, 161664, p.nv)
ctrl(p) = vec_at(p.data, 161696, p.nu)
goal(p) = vec_at(p.data, 161736, 4)
simtime(p) = unsafe_load(Ptr{Float64}(p.data + 161616))

function object_id(p, kind, name)
    id = ccall(Libdl.dlsym(p.lib, :mj_name2id), Cint, (Ptr{Cvoid}, Cint, Cstring),
               p.model, kind, name)
    id >= 0 || error("missing MuJoCo object $name")
    Int(id)
end

function sensor(p, name, n=3)
    id = object_id(p, 20, name)
    int_at(p.model, 4232, id) == n || error("invalid sensor dimension for $name")
    vec_at(p.data, 161768, n, int_at(p.model, 4240, id))
end

function scene(robot)
    robot == :leap_reorient && return "pg/_src/manipulation/leap_hand/xmls/scene_mjx_cube.xml"
    folder = robot == :bh ? "berkeley_humanoid" : string(robot)
    terrain = robot in (:go1, :t1) ? "rough" : "flat"
    "pg/_src/locomotion/$folder/xmls/scene_mjx_feetonly_$(terrain)_terrain.xml"
end

function Physics(root, robot, timestep)
    Sys.islinux() && Sys.ARCH === :x86_64 || error("simulator requires Linux x86_64")
    lib = joinpath(root, "mujoco", "libmujoco.so.3.3.7")
    isfile(lib) || error("run playground/scripts/download.jl first")
    bytes2hex(open(SHA.sha256, lib)) == LIB_SHA || error("MuJoCo library mismatch")
    p = Physics(Libdl.dlopen(lib), C_NULL, C_NULL, 0, 0, 0)
    try
        ccall(Libdl.dlsym(p.lib, :mj_version), Cint, ()) == 337 || error("MuJoCo ABI mismatch")
        path = abspath(root, scene(robot))
        msg = zeros(UInt8, 2048)
        p.model = ccall(Libdl.dlsym(p.lib, :mj_loadXML), Ptr{Cvoid},
                        (Cstring, Ptr{Cvoid}, Ptr{UInt8}, Cint), path, C_NULL, msg, length(msg))
        p.model == C_NULL && error(rstrip(String(msg), '\0'))
        p.nq, p.nv, p.nu = (int(p.model, i) for i in (0, 4, 8))
        p.nq == p.nu + 7 && p.nv == p.nu + 6 && p.nu == DIMS[robot][2] ||
            error("unexpected joint layout for $robot")
        int(p.model, 248) == (robot == :leap_reorient ? 1 : 0) || error("invalid mocap layout")
        int(p.model, 592) in (0, 3) || error("only Euler and implicitfast are supported")
        unsafe_store!(Ptr{Float64}(p.model + 352), timestep)
        p.data = ccall(Libdl.dlsym(p.lib, :mj_makeData), Ptr{Cvoid}, (Ptr{Cvoid},), p.model)
        p.data == C_NULL && error("mj_makeData failed")
        finalizer(close, p)
    catch
        close(p)
        rethrow()
    end
end

function advance(p, method)
    ccall(Libdl.dlsym(p.lib, method), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}), p.model, p.data)
end
