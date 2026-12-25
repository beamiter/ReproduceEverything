# MuJoCo 3.3.7, include/mujoco/{mjdata,mjmodel,mjxmacro,mjthread}.h.
# mj_getState does not expose contact or sensor arrays. mj_rnePostConstraint
# updates the public cfrc_ext field. Its ABI changed even within 3.3.x, so
# this narrow binding is optional and never infers a layout from a version
# range. Compute offsets from Julia's C-compatible fields, without copying
# the sizable solver diagnostics or wrapping borrowed simulation memory.
struct _MJData337Header
    narena::UInt64
    nbuffer::UInt64
    nplugin::Cint
    pstack::Csize_t
    pbase::Csize_t
    parena::Csize_t
    maxuse_stack::UInt64
    maxuse_threadstack::NTuple{128,UInt64}
    maxuse_arena::UInt64
    maxuse_con::Cint
    maxuse_efc::Cint
    solver::NTuple{20*200,Tuple{Cdouble,Cdouble,Cdouble,Cint,Cint,Cint,Cint}}
    solver_niter::NTuple{20,Cint}
    solver_nnz::NTuple{20,Cint}
    solver_fwdinv::NTuple{2,Cdouble}
    warning::NTuple{8,Tuple{Cint,Cint}}
    timer::NTuple{15,Tuple{Cdouble,Cint}}
    counts::NTuple{9,Cint} # ncon, ne, nf, nl, nefc, nJ, nA, nisland, nidof
    time::Cdouble
    energy::NTuple{2,Cdouble}
end

struct _MJData337Pointers
    buffer::Ptr{Cvoid}
    arena::Ptr{Cvoid}
    qpos::Ptr{Cdouble}
    qvel::Ptr{Cdouble}
    # Opaque main-buffer pointers, act through qfrc_inverse.
    remainder::NTuple{84,Ptr{Cvoid}}
    cacc::Ptr{Cdouble}
    cfrc_int::Ptr{Cdouble}
    cfrc_ext::Ptr{Cdouble}
end

# A float build can only overwrite half this buffer, so it cannot return
# the expected quaternion. This check requires no mjData access.
function _mj_is_double(s::Simulator)
    probe = fill(NaN,4)
    ccall(_mj(s,:mju_unit4),Cvoid,(Ptr{Cdouble},),probe)
    return probe[1] == 1.0 && all(iszero,view(probe,2:4))
end

function _contact_abi(s::Simulator)
    Sys.islinux() && Sys.ARCH === :x86_64 && Sys.WORD_SIZE == 64 || return false
    ccall(_mj(s,:mj_version),Cint,()) == 337 || return false
    label = ccall(_mj(s,:mj_versionString),Cstring,())
    return label != C_NULL && unsafe_string(label) == "3.3.7" && _mj_is_double(s)
end

# All main-buffer arrays begin on a 64-byte boundary. In the 3.3.7
# MJDATA_POINTERS macro the first two are qpos and qvel and the final three
# are contiguous spatial vectors with alignment padding between arrays.
function _contact_layout_ok(p,nbuffer,nq,nbody)
    0 < nbody <= typemax(Cint) && 0 < nq <= typemax(Cint) || return false
    aligned(n) = 64cld(n,64)
    unit = sizeof(Cdouble)
    span = 6nbody*unit
    stride = aligned(span)
    lo = UInt(p.buffer)
    lo != 0 && lo % 64 == 0 && lo <= typemax(UInt)-nbuffer || return false
    nbuffer >= aligned(nq*unit)+2stride+span || return false
    # Check the entire cfrc_ext span against the end of the buffer without
    # adding to an unchecked pointer or using unverified counts as indices.
    last = lo+nbuffer-span
    return UInt(p.qpos) == lo && UInt(p.qvel) == lo+aligned(nq*unit) &&
           last % 64 == 0 && UInt(p.cfrc_ext) == last &&
           UInt(p.cfrc_int) == last-stride && UInt(p.cacc) == last-2stride
end

# The upstream G1 MJCF places the four left collision spheres on fixed
# children of ankle_roll_link, but the right spheres on the link itself.
# Sum both the parent and its four children on each side.
const _SOLE_BODIES = ntuple(i -> ntuple(j -> "dummy_$(i==1 ? "lf" : "rf")_$j",4),2)

"""
    foot_forces(simulator)

Net contact forces on the left and right feet in world axes,
as an owned 3×2 matrix in newtons. Call after a forward pass or simulation
step. Available for double-precision MuJoCo 3.3.7 on Linux x86-64. Returns
`nothing` if the library or its data layout does not match the binding.
"""
function foot_forces(s::Simulator)
    _contact_abi(s) || return nothing
    GC.@preserve s begin
        s.data != C_NULL && s.model != C_NULL || return nothing
        nbody = size(s.forces,2)
        size(s.forces,1) == 6 && _state_size(s,128) == 6nbody || return nothing
        name2id = _mj(s,:mj_name2id)
        body(name) = Int(ccall(name2id,Cint,(_HANDLE,Cint,Cstring),s.model,1,name))
        bodies = ntuple(i -> (s.ids.feet[i],map(body,_SOLE_BODIES[i])...),2)
        all(id -> 0 <= id < nbody,Iterators.flatten(bodies)) || return nothing
        nbuffer = unsafe_load(Ptr{UInt64}(s.data+fieldoffset(_MJData337Header,2)))
        p = unsafe_load(Ptr{_MJData337Pointers}(s.data+sizeof(_MJData337Header)))
        _contact_layout_ok(p,nbuffer,_state_size(s,2),nbody) || return nothing
        ccall(_mj(s,:mj_rnePostConstraint),Cvoid,(_HANDLE,_HANDLE),s.model,s.data)
        result = zeros(3,2)
        for i in 1:2, id in bodies[i], axis in 1:3
            # cfrc_ext is torque then force, whereas xfrc_applied is
            # force then torque. Exclude any directly imposed ankle load.
            result[axis,i] += unsafe_load(p.cfrc_ext,6id+3+axis)-s.forces[axis,id+1]
        end
        all(isfinite,result) || error("nonfinite MuJoCo foot force")
        return result
    end
end
