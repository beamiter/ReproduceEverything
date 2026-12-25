"""FALCON hand loads for one G1. Both released presets mask x and y with probability one."""
mutable struct ForceManager{G<:AbstractRNG}
    rng::G
    preset::Symbol
    scale::Float32
    ratio::NTuple{2,Float32}
    z_weight::Float32
    duration::Int
    phase::NTuple{2,Float32}
    muted::NTuple{2,Bool}
    base::Matrix{Float32}
end

function ForceManager(; preset=:expert, rng=Random.default_rng())
    preset in (:expert,:distill) || throw(ArgumentError("expected :expert or :distill"))
    # The two position ratios and the shared Dirichlet(.01,.01,1) sample
    # persist across episodes. Its z marginal is Beta(1,.02).
    ratio = ntuple(_ -> rand(rng,Float32),2)
    z = 1f0 - rand(rng,Float32)^50
    return reset_forces!(ForceManager(rng,preset,0.1f0,ratio,z,0,(0f0,0f0),
                                      (false,false),zeros(Float32,3,2)))
end

"""Resample with the command. Pass the completed episode length only at episode boundaries."""
function reset_forces!(m::ForceManager; episode_length=nothing)
    n = episode_length
    if !isnothing(n)
        n isa Integer && n >= 0 || throw(ArgumentError("expected a nonnegative episode length"))
        step = m.preset == :expert ? 0.02f0 : 0.05f0
        m.scale = clamp(m.scale + (n > 210 ? step : n < 200 ? -step : 0f0),0f0,1f0)
    end
    # Upstream samples duration but holds phase until commands change.
    m.duration = rand(m.rng,150:250)
    m.phase = ntuple(_ -> rand(m.rng,Float32),2)
    m.muted = ntuple(_ -> rand(m.rng,Float32) < 0.25f0,2)
    fill!(m.base,0)
    return m
end

function _vertical_budget(m, jac, arm)
    # Six free-base coordinates precede the 29 motors. Both presets use
    # the full nominal joint effort and a 0.01 Jacobian regularizer.
    margin(j) = MOTOR_EFFORT[j] / (abs(jac[6+j,3]) + 0.01)
    return m.z_weight * minimum(margin,arm)
end

function _vertical_load(m,i,budget,scale,noise)
    m.muted[i] && return 0.0
    low = m.preset == :expert ? -60.0 : -100.0
    a, b = max(low,-budget), min(5.0,budget)
    # Noise is added *after* curriculum scaling, even at scale zero.
    return clamp((a + (b-a)*m.phase[i])*scale + noise,low,5.0)
end

"""One control tick of 3×2 world-frame loads (N). Cache pelvis-frame loads in m.base."""
function hand_forces!(m::ForceManager,s::Simulator,cmd::Command; scale=m.scale)
    0 <= scale <= 1 || throw(ArgumentError("expected force scale in [0,1]"))
    # Walking/tapping projection affects only xy, masked for both presets.
    loads = zeros(3,2)
    jac = Matrix{Float64}(undef,35,3) # MuJoCo stores 3×nv in row-major order
    for (i,id) in pairs(s.ids.hands)
        ccall(_mj(s,:mj_jacBody),Cvoid,(_HANDLE,_HANDLE,Ptr{Cdouble},Ptr{Cdouble},Cint),
              s.model,s.data,jac,C_NULL,id)
        budget = _vertical_budget(m,jac,i == 1 ? (16:22) : (23:29))
        loads[3,i] = _vertical_load(m,i,budget,scale,rand(m.rng,Float32))
    end
    m.base .= transpose(body_pose(s,s.ids.pelvis).rotation)*loads
    return loads
end

"""Equivalent moments (N⋅m) about the wrist centres of mass for MuJoCo xfrc_applied."""
function hand_torques(m::ForceManager,s::Simulator,forces)
    size(forces)==(3,2) && all(isfinite,forces) || throw(ArgumentError("expected 3×2 hand loads"))
    moments = zeros(3,2)
    com = zeros(3)
    for (i,id) in pairs(s.ids.hands)
        # mjSAMEFRAME_INERTIA = 2 reads xipos. The G1 rubber hand and
        # wrist yaw frames coincide, so their interpolant starts at the wrist.
        ccall(_mj(s,:mj_local2Global),Cvoid,
              (_HANDLE,Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Cint,UInt8),
              s.data,com,zeros(3,3),zeros(3),[1.,0,0,0],id,2)
        wrist = body_pose(s,id)
        point = wrist.position + wrist.rotation*[0.18,-0.025,0]*m.ratio[i]
        moments[:,i] .= cross(point-com,forces[:,i])
    end
    return moments
end
