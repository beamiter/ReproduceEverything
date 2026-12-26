# The 53-joint mocap layout in holosoma_retargeting/config_types/data_type.py.
const CLIMB_SHA = "0d10253c34f26148c40e96261033b7e5955bcd5d784b76a02be8847aa2b75d8d"
function load_climb(root=get(ENV,"HOLOSOMA_ROOT",DEFAULT_ROOT))
    path = joinpath(root,"src/holosoma_retargeting/holosoma_retargeting/demo_data/climb",
                    "mocap_climb_seq_0","mocap_climb_seq_0_joint_positions_f900-3700.npy")
    bytes = read(path)
    bytes2hex(sha256(bytes)) == CLIMB_SHA || error("unexpected mocap input")
    # NPY v1, C order (time, marker, xyz), Float32 little endian. Never load pickle.
    start = 11 + Int(bytes[9]) + 256Int(bytes[10])
    reshape(copy(reinterpret(Float32,bytes[start:end])),3,53,2801)
end

# Joint bounds from the pinned G1 MJCF, in the same order as the policy.
const G1_LO = [-2.5307,-.5236,-2.7576,-.087267,-.87267,-.2618,
              -2.5307,-2.9671,-2.7576,-.087267,-.87267,-.2618,-2.618,-.52,-.52,
              -3.0892,-1.5882,-2.618,-1.0472,-1.97222,-1.61443,-1.61443,
              -3.0892,-2.2515,-2.618,-1.0472,-1.97222,-1.61443,-1.61443]
const G1_HI = [2.8798,2.9671,2.7576,2.8798,.5236,.2618,
               2.8798,.5236,2.7576,2.8798,.5236,.2618,2.618,.52,.52,
               2.6704,2.2515,2.618,2.0944,1.97222,1.61443,1.61443,
               2.6704,1.5882,2.618,2.0944,1.97222,1.61443,1.61443]
const MARKERS = [44,45,46,47, 48,49,50,51, 7,8,9, 26,27,28]
const CHAINS = ((1,2,3,4),(5,6,7,8),(9,10,11),(12,13,14))
function _landmarks(s)
    ids = Int[]
    offsets = Vector{Float64}[]
    for (side,limb) in (("left",:leg),("right",:leg),("left",:arm),("right",:arm))
        names = limb == :leg ? ("hip_pitch","knee","ankle_roll","ankle_roll") :
                               ("shoulder_roll","elbow","wrist_yaw")
        for (i,name) in enumerate(names)
            body = "$(side)_$(name)_link"
            id = ccall(_fn(s,:mj_name2id),Cint,(MJ,Cint,Cstring),s.model,1,body)
            id > 0 || error("missing marker $body")
            push!(ids,id)
            push!(offsets,i == 4 ? [.12,0.,-.035] : zeros(3))
        end
    end
    (;ids,offsets)
end

# One FK pass covers all sites. jacp is a row-major 3 x 35 matrix.
function _markers(s,x::Vector{Float64},sites; jacobian=true)
    _check(x,71)
    ccall(_fn(s,:mj_setState),Cvoid,(MJ,MJ,Ptr{Cdouble},Cuint),s.model,s.data,x,6)
    ccall(_fn(s,:mj_kinematics),Cvoid,(MJ,MJ),s.model,s.data)
    ccall(_fn(s,:mj_comPos),Cvoid,(MJ,MJ),s.model,s.data)
    out = zeros(3,14)
    J = zeros(42,29)
    A = zeros(35,3)
    pos,mat,quat = zeros(3),zeros(9),[1.,0,0,0]
    for (i,id) in enumerate(sites.ids)
        ccall(_fn(s,:mj_local2Global),Cvoid,
              (MJ,Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Cint,UInt8),
              s.data,pos,mat,sites.offsets[i],quat,id,0)
        out[:,i] = pos
        jacobian || continue
        ccall(_fn(s,:mj_jac),Cvoid,(MJ,MJ,Ptr{Cdouble},MJ,Ptr{Cdouble},Cint),
              s.model,s.data,A,C_NULL,pos,id)
        J[3i-2:3i,:] = transpose(A[7:end,:])
    end
    out,J
end

function _fit_matrix()
    # Emphasize feet and preserve local directions along the limbs.
    W = Matrix{Float64}(I,14,14)
    for i in (3,4,7,8)
        W[i,i] = 3
    end
    for chain in CHAINS, (a,b) in zip(chain,chain[2:end])
        W[a,a] += .5
        W[b,b] += .5
        W[a,b] -= .5
        W[b,a] -= .5
    end
    kron(W,Matrix{Float64}(I,3,3))
end

"""Map 3×53×T human markers to G1 poses by bounded damped least squares.
Returns kinematic qpos only. The input is not treated as a dynamically feasible trajectory."""
function retarget(s::Simulator,markers; iterations=6, scale=1.32/1.78)
    s.policy.robot == :g1 || throw(ArgumentError("G1 required"))
    ndims(markers) == 3 && size(markers)[1:2] == (3,53) && size(markers,3)>0 ||
        throw(DimensionMismatch("expected 3×53×T marker positions"))
    isfinite(scale) && scale > 0 && iterations > 0 && all(isfinite,markers) ||
        throw(ArgumentError("invalid retarget inputs"))
    x = reset!(s)
    sites = _landmarks(s)
    W = _fit_matrix()
    poses = zeros(36,size(markers,3))
    prior = copy(G1_HOME)
    neutral = fitted = 0.
    distances(a,b) = sum(norm(a[:,i]-b[:,i]) for i in 1:14)
    for t in axes(poses,2)
        human = Float64.(markers[:,:,t]) .* scale
        lateral = human[:,44] - human[:,48]
        hypot(lateral[1],lateral[2]) > 1e-5 || throw(ArgumentError("undefined pelvis heading"))
        yaw = atan(-lateral[1],lateral[2])
        x[1:3] = human[:,1]
        x[4:7] = [cos(yaw/2),0,0,sin(yaw/2)]
        t > 1 && dot(x[4:7],poses[4:7,t-1]) < 0 && (x[4:7] .*= -1)
        target = human[:,MARKERS]
        x[8:36] = G1_HOME
        neutral += distances(first(_markers(s,x,sites;jacobian=false)),target)
        q = copy(prior)
        smooth = t == 1 ? 0. : .006
        for _ in 1:iterations
            x[8:36] = q
            actual,J = _markers(s,x,sites)
            JW = J'*W
            gradient = JW*vec(target-actual) + .001*(G1_HOME-q) + smooth*(prior-q)
            step = (JW*J + (.003 + smooth)*I) \ gradient
            q = clamp.(q .+ clamp.(step,-.25,.25),G1_LO,G1_HI)
        end
        x[8:36] = prior = q
        fitted += distances(first(_markers(s,x,sites;jacobian=false)),target)
        poses[:,t] = x[1:36]
    end
    _place!(s,x)
    count = 14size(poses,2)
    (;poses,home_mpjpe=neutral/count,mpjpe=fitted/count)
end
