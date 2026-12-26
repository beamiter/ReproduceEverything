# Collision shapes from the pinned actuator MJCF. Group capsules on each sole
# so a single foot contact does not carry seven times the weight of a shin.
function _collision_ids(s)
    s.policy.robot === :g1 && s.terrain === :climb || throw(ArgumentError("G1 climbing scene required"))
    function lookup(kind,name)
        id = ccall(_fn(s,:mj_name2id),Cint,(MJ,Cint,Cstring),s.model,kind,name)
        id >= 0 || error("missing $name")
        id
    end
    surfaces = [lookup(5,name) for name in ("floor","box1","box2","box3")]
    sides = ("left","right")
    groups = [(lookup(1,"$(side)_ankle_roll_link"),[lookup(5,"$(side)_foot$(i)_collision") for i in 1:7])
              for side in sides]
    push!(groups,(lookup(1,"pelvis"),[lookup(5,"pelvis_collision")]))
    push!(groups,(lookup(1,"torso_link"),[lookup(5,"torso_collision$i") for i in 1:3]))
    push!(groups,(lookup(1,"torso_link"),[lookup(5,"head_collision")]))
    for side in sides, (body,shape) in (("hip_roll","thigh"),("knee","shin"),
            ("shoulder_yaw","shoulder_yaw_collision"),("elbow","elbow_yaw_collision"),
            ("wrist_yaw","hand_collision"))
        push!(groups,(lookup(1,"$(side)_$(body)_link"),[lookup(5,"$(side)_$shape")]))
    end
    n = length(groups)
    (;surfaces,groups,gaps=zeros(4,n),points=zeros(6,4,n),jac=zeros(35,3))
end

# The signed distance and witness points refer to MuJoCo's actual collision
# geometry, including capsule radii. The closest pair can switch on each step.
function _distances!(s,ids,q)
    _place!(s,[q;zeros(35)])
    pair = zeros(6)
    fill!(ids.gaps,Inf)
    for (i,(_,geoms)) in enumerate(ids.groups), (j,surface) in enumerate(ids.surfaces), g in geoms
        d = ccall(_fn(s,:mj_geomDistance),Cdouble,(MJ,MJ,Cint,Cint,Cdouble,Ptr{Cdouble}),
                  s.model,s.data,g,surface,10.,pair)
        if d < ids.gaps[j,i]
            ids.gaps[j,i] = d
            ids.points[:,j,i] = pair
        end
    end
    (minimum(view(ids.gaps,:,1)),minimum(view(ids.gaps,:,2)),minimum(view(ids.gaps,:,3:size(ids.gaps,2))))
end

const MOVABLE = [1:3;8:36]  # translation and hinges, preserving the measured root orientation
const MOBILITY = [.15^2,.15^2,.18^2,ones(29)...]

# Project onto successive linearized separating half-spaces. The Jacobian at
# the robot witness point maps joint velocity into outward normal velocity.
function _separate!(s,ids,q,original,iterations,anchors)
    lo = [original[1:3] .- .12; max.(G1_LO,original[8:36] .- .45)]
    hi = [original[1:3] .+ .12; min.(G1_HI,original[8:36] .+ .45)]
    step = zeros(32)
    for pass in 1:iterations
        _distances!(s,ids,q)
        active = findall(<(0.),ids.gaps)
        # Try to recover the original near-contact with upward-facing surfaces.
        # Reserve the second half of the iterations for separation alone.
        if pass <= iterations÷2
            for k in anchors
                ids.gaps[k] > .001 && pushfirst!(active,k)
            end
        end
        isempty(active) && break
        fill!(step,0.)
        x = q[MOVABLE]
        for k in active
            d = ids.gaps[k]
            abs(d) <= 1e-10 && continue
            pair = ids.points[:,k]
            normal = (pair[1:3]-pair[4:6])/d
            body = first(ids.groups[k[2]])
            ccall(_fn(s,:mj_jac),Cvoid,(MJ,MJ,Ptr{Cdouble},MJ,Ptr{Cdouble},Cint),
                  s.model,s.data,ids.jac,C_NULL,pair,body)
            v = ids.jac*normal
            g = [v[1:3];v[7:35]]
            if d > 0
                normal[3] > .98 || continue
                g .*= -1
                residual = d-.0004-dot(g,step)
            else
                residual = .0004-d-dot(g,step)
            end
            residual <= 0 && continue
            direction = MOBILITY .* g
            for i in eachindex(g)
                if (x[i]+step[i]<=lo[i] && g[i]<0) || (x[i]+step[i]>=hi[i] && g[i]>0)
                    direction[i] = 0
                end
            end
            step .+= (residual/(dot(direction,g)+.0003)) .* direction
            step .= clamp.(step,lo.-x,hi.-x)
        end
        step[1:3] .= clamp.(step[1:3],-.02,.02)
        step[4:end] .= clamp.(step[4:end],-.055,.055)
        q[MOVABLE] = x+step
        norm(step)<1e-8 && break
    end
end

"""Reduce G1 terrain interpenetration at 50 Hz. Return corrected qpos and signed
left foot, right foot and remaining-body gaps (metres) before and after projection.
This geometric constraint does not enforce equilibrium or non-slip contact."""
function correct_contacts(s::Simulator,poses::AbstractMatrix;iterations=16,preserve_support=true)
    ids = _collision_ids(s)
    n = size(poses,2)
    size(poses,1)==36 && n>=2 || throw(DimensionMismatch("expected 36×T qpos"))
    iterations isa Integer && iterations>0 && all(isfinite,poses) ||
        throw(ArgumentError("invalid poses or iteration count"))
    all((G1_LO .- 1e-12) .<= poses[8:end,:] .<= (G1_HI .+ 1e-12)) || throw(ArgumentError("G1 joint limits exceeded"))
    original = Float64.(poses)
    result = copy(original)
    before,after = zeros(3,n),zeros(3,n)
    anchors = [CartesianIndex{2}[] for _ in 1:n]
    for i in 1:n
        before[:,i] .= _distances!(s,ids,original[:,i])
        for foot in 1:2
            j = argmin(view(ids.gaps,:,foot))
            d = ids.gaps[j,foot]
            if preserve_support && d < .02
                nz = abs(d) < 1e-10 ? 1. : (ids.points[3,j,foot]-ids.points[6,j,foot])/d
                nz > .98 && push!(anchors[i],CartesianIndex(j,foot))
            end
        end
        _separate!(s,ids,view(result,:,i),original[:,i],iterations,anchors[i])
    end
    # Smooth *offsets*, not the measured motion. Reproject after filtering.
    weights = exp.(-.5 .* ((-6:6)./2).^2)
    weights ./= sum(weights)
    for pass in 1:3
        offsets = result-original
        for i in 1:n
            q = view(result,:,i)
            q .= original[:,i] + offsets[:,clamp.(i-6:i+6,1,n)]*weights
            q[8:end] .= clamp.(q[8:end],G1_LO,G1_HI)
            _separate!(s,ids,q,original[:,i],iterations,anchors[i])
        end
    end
    _substeps!(s,ids,result,original,iterations)
    for i in 1:n
        after[:,i] .= _distances!(s,ids,result[:,i])
    end
    (;poses=result,before,after)
end

# A closest point can jump from one face of a box to another at an edge.
# Correct any crossing between 50 Hz samples, distributing the correction
# back to the two endpoints via the interpolation weights.
function _substeps!(s,ids,result,original,iterations)
    n = size(result,2)
    dirty = trues(n-1)
    velocity = zeros(35)
    for pass in 1:12
        affected = falses(n)
        for i in findall(dirty)
            a,b = result[:,i],result[:,i+1]
            ccall(_fn(s,:mj_differentiatePos),Cvoid,
                  (MJ,Ptr{Cdouble},Cdouble,Ptr{Cdouble},Ptr{Cdouble}),s.model,velocity,.02,a,b)
            for j in (2,1,3)
                q = copy(a)
                ccall(_fn(s,:mj_integratePos),Cvoid,(MJ,Ptr{Cdouble},Ptr{Cdouble},Cdouble),
                      s.model,q,velocity,.005*j)
                minimum(_distances!(s,ids,q)) >= -1e-6 && continue
                corrected = copy(q)
                _separate!(s,ids,corrected,q,iterations,())
                t = j/4
                delta = (corrected-q)/((1-t)^2+t^2)
                result[:,i] .+= (1-t).*delta
                result[:,i+1] .+= t.*delta
                affected[i:i+1] .= true
                break
            end
        end
        any(affected) || break
        for i in findall(affected)
            q = view(result,:,i)
            q[1:3] .= clamp.(q[1:3],original[1:3,i].-.12,original[1:3,i].+.12)
            q[8:end] .= clamp.(q[8:end],max.(G1_LO,original[8:end,i].-.45),min.(G1_HI,original[8:end,i].+.45))
            _separate!(s,ids,q,original[:,i],iterations,())
        end
        dirty = affected[1:end-1] .| affected[2:end]
    end
end
