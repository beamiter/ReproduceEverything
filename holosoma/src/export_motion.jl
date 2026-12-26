# The retargeting model has extra links for collision spheres and fingers.
const RETARGET_XML_SHA = "8c586e4747da85804180fe44d8692e0fd8231356728b6327e256dca498087a78"

function _resample_climb(poses,fps)
    size(poses,1) == 36 && size(poses,2) >= 5 || throw(DimensionMismatch("expected 36×T qpos"))
    isfinite(fps) && fps>0 && all(isfinite,poses) || throw(ArgumentError("invalid poses or rate"))
    source = Float64.(poses[:,1:4:end])
    for (i,q) in enumerate(eachcol(@view source[4:7,:]))
        abs(norm(q)-1)<1e-6 || throw(ArgumentError("expected unit root quaternions"))
        normalize!(q)
        i>1 && dot(q,source[4:7,i-1])<0 && (q .*= -1)
    end
    t = collect(0:size(source,2)-1) ./ fps
    # Bound the largest array (51 quaternions per sample) to the reader's size limit.
    2 <= t[end]*50 < (256*1024^2-128)÷(51*4*8) || throw(ArgumentError("invalid motion duration"))
    out = Matrix{Float64}(undef,36,floor(Int,t[end]*50)+1)
    for (i,q) in enumerate(eachcol(out))
        u = (i-1)/50
        j = clamp(searchsortedfirst(t,u)-1,1,length(t)-1)
        a,b = source[:,j],source[:,j+1]
        dt = t[j+1]-t[j]
        q .= a .+ (b .- a) ./ dt .* (u-t[j])
        # Shortest-arc spherical interpolation. sinc keeps the limit at zero finite.
        r,s = a[4:7],b[4:7]
        θ = acos(clamp(dot(r,s),-1.,1.))/π
        λ = (u-t[j])/dt
        q[4:7] = normalize(((1-λ)*sinc((1-λ)*θ)) .* r .+ (λ*sinc(λ*θ)) .* s)
    end
    out
end

function _world_motion(s,q)
    function label(kind,i)
        ptr = ccall(_fn(s,:mj_id2name),Cstring,(MJ,Cint,Cint),s.model,kind,i)
        ptr == C_NULL && error("missing MuJoCo name")
        unsafe_string(ptr)
    end
    joints = [label(3,i) for i in 1:29]
    bodies = [label(1,i) for i in 0:50]
    Set(joints)==Set(s.policy.names) || error("unexpected G1 joint set")
    order = [only(findall(==(name),s.policy.names)) for name in joints]
    q[8:end,:] = q[7 .+ order,:]
    n = size(q,2)
    v = zeros(35,n)
    pos,quat = zeros(3,51,n),zeros(4,51,n)
    linear,angular = similar(pos),similar(pos)
    origin,unit = zeros(3),[1.,0.,0.,0.]
    mat,rot,xyz,vel = zeros(9),zeros(4),zeros(3),zeros(6)
    for i in 1:n
        a,b = max(1,i-1),min(n,i+1)
        ccall(_fn(s,:mj_differentiatePos),Cvoid,
              (MJ,Ptr{Cdouble},Cdouble,Ptr{Cdouble},Ptr{Cdouble}),
              s.model,view(v,:,i),(b-a)/50,view(q,:,a),view(q,:,b))
        _place!(s,[q[:,i];v[:,i]])
        for j in 1:51
            ccall(_fn(s,:mj_local2Global),Cvoid,
                  (MJ,Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Cint,UInt8),
                  s.data,xyz,mat,origin,unit,j-1,0)
            ccall(_fn(s,:mju_mat2Quat),Cvoid,(Ptr{Cdouble},Ptr{Cdouble}),rot,mat)
            # Resolve the double cover consistently across frames.
            prev = i>1 ? view(quat,:,j,i-1) : j==1 ? unit : view(q,4:7,1)
            dot(prev,rot)<0 && (rot .*= -1)
            ccall(_fn(s,:mj_objectVelocity),Cvoid,
                  (MJ,MJ,Cint,Cint,Ptr{Cdouble},Cint),s.model,s.data,1,j-1,vel,0)
            pos[:,j,i] = xyz
            quat[:,j,i] = rot
            angular[:,j,i] = vel[1:3]
            linear[:,j,i] = vel[4:6]
        end
    end
    all(a->all(isfinite,a),(q,v,pos,quat,linear,angular)) || error("nonfinite world motion")
    (;fps=Int64[50],joint_pos=q,joint_vel=v,body_pos_w=pos,body_quat_w=quat,
      body_lin_vel_w=linear,body_ang_vel_w=angular,joint_names=joints,body_names=bodies)
end

# NumPy v1.0 stores little-endian, row-major arrays. The time axis comes last in Julia.
function _write_array(w,key,a)
    shape = reverse(size(a))
    if a isa Vector{String}
        width = maximum(length,a)
        dtype = "<U$width"
        chars = zeros(UInt32,width,length(a))
        for (i,name) in enumerate(a)
            chars[1:length(name),i] .= UInt32.(collect(name))
        end
        a = chars
    else
        dtype = eltype(a) == Int64 ? "<i8" : "<f8"
    end
    header = "{'descr': '$dtype', 'fortran_order': False, 'shape': $shape, }"
    header *= " "^mod(-11-length(header),64)*"\n"
    ZipArchives.zip_newfile(w,"$key.npy";compress=true)
    write(w,UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59,1,0],UInt16(sizeof(header)),header,a)
end

"""Export fitted G1 qpos as a 50 Hz WBT archive. fps is the rate after taking every fourth pose."""
function export_motion(poses::AbstractMatrix,path::AbstractString;fps=30.,
                       root=get(ENV,"HOLOSOMA_ROOT",DEFAULT_ROOT),
                       library=get(ENV,"MUJOCO_LIBRARY","libmujoco"))
    export_wbt(_resample_climb(poses,fps),path;root,library)
end

"""Write a 36×T, already sampled 50 Hz G1 qpos trajectory in policy joint order."""
function export_wbt(poses::AbstractMatrix,path::AbstractString;
                    root=get(ENV,"HOLOSOMA_ROOT",DEFAULT_ROOT),
                    library=get(ENV,"MUJOCO_LIBRARY","libmujoco"))
    ispath(path) && throw(ArgumentError("output already exists"))
    Base.ENDIAN_BOM == 0x04030201 || error("little-endian host required")
    size(poses,1)==36 && 2 <= size(poses,2) <= (256*1024^2-128)÷(51*4*8) ||
        throw(DimensionMismatch("expected 36×T poses at 50 Hz"))
    q = Float64.(poses)
    all(isfinite,q) && all(r->abs(norm(r)-1)<1e-6,eachcol(@view q[4:7,:])) ||
        throw(ArgumentError("invalid poses or non-unit root quaternion"))
    xml = joinpath(root,"src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml")
    bytes2hex(sha256(read(xml))) == RETARGET_XML_SHA || error("unexpected retargeting MJCF")
    s = _load_mjcf(load_policy(:g1_ppo),xml,library;actuated=false)
    arrays = try
        _world_motion(s,q)
    finally
        close(s)
    end
    mktempdir(dirname(abspath(path))) do dir
        tmp = joinpath(dir,"motion.npz")
        ZipArchives.ZipWriter(tmp) do w
            for (k,v) in pairs(arrays)
                _write_array(w,k,v)
            end
        end
        mv(tmp,path)
    end
    (;frames=size(q,2),bodies=51,seconds=(size(q,2)-1)/50,fps=50)
end
