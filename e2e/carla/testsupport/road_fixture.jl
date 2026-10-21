# Test fixture ONLY: not CARLA, never selected by a runtime entrypoint.
export RoadCamera, VisualRoadScenario, visual_scenarios, render_road, visual_teacher, visual_step, write_road_ppm

# Task-local, analytic pinhole renderer. It is a small synthetic road simulator,
# not an adapter to a real robot, a photorealistic simulator or a sensor model.

struct RoadCamera
    width::Int
    height::Int
    focal::Float32
    horizon::Float32
    mounting_height::Float32
end

function RoadCamera(;width=64,height=40,focal=42f0,horizon=10f0,mounting_height=1.2f0)
    width >= 16 && height >= 16 || throw(ArgumentError("camera is too small"))
    all(x->isfinite(x)&&x>0,(focal,horizon,mounting_height)) && horizon < height ||
        throw(ArgumentError("invalid camera calibration"))
    RoadCamera(width,height,Float32(focal),Float32(horizon),Float32(mounting_height))
end

struct VisualRoadScenario
    id::String
    split::Symbol
    seed::Int
    amplitude::Float32
    frequency::Float32
    phase::Float32
    half_width::Float32
    state0::NTuple{4,Float32}
    finish_x::Float32
    desired_speed::Float32
    max_steps::Int
    cones::Vector{NTuple{3,Float32}}
    brightness::Float32
end

road_center(s::VisualRoadScenario,x) = s.amplitude*(sin(s.frequency*x+s.phase)-sin(s.phase))
road_heading(s::VisualRoadScenario,x) = atan(s.amplitude*s.frequency*cos(s.frequency*x+s.phase))

function visual_scenarios(;split::Symbol=:test,seed::Integer=90001,count::Int=12)
    split in (:train,:validation,:test) || throw(ArgumentError("unknown split"))
    count > 0 || throw(ArgumentError("count must be positive"))
    # Disjoint seeds and IDs; all splits still belong to the same synthetic family.
    offset = split === :train ? 0 : split === :validation ? 1_000_000 : 2_000_000
    rng = MersenneTwister(seed+offset)
    map(1:count) do i
        amplitude = i % 4 == 0 ? 0f0 : 1f0+2rand(rng,Float32)
        frequency = 0.03f0+0.045f0*rand(rng,Float32)
        phase = 2f0*Float32(pi)*rand(rng,Float32)
        theta = atan(amplitude*frequency*cos(phase))+0.12f0*(2rand(rng,Float32)-1)
        y0 = 0.65f0*(2rand(rng,Float32)-1)
        v0 = 3.5f0+1.5f0*rand(rng,Float32)
        cones = NTuple{3,Float32}[]
        for x in (18f0,35f0,52f0)
            side = rand(rng,Bool) ? 1f0 : -1f0
            cy = amplitude*(sin(frequency*x+phase)-sin(phase))
            push!(cones,(x,cy+side*1.9f0,0.25f0))
        end
        VisualRoadScenario("$split-road-$seed-$i",split,seed+offset+i,amplitude,frequency,phase,
            2.5f0,(0f0,y0,theta,v0),60f0,4.5f0,150,cones,0.85f0+0.3f0*rand(rng,Float32))
    end
end

"""Actual front-camera RGB `[width,height,3]` in [0,1], rendered from current state."""
function render_road(s::VisualRoadScenario,state;camera::RoadCamera=RoadCamera())
    length(state)==4 && all(isfinite,state) || throw(ArgumentError("finite x,y,heading,speed required for rendering"))
    W,H=camera.width,camera.height
    image=Array{Float32}(undef,W,H,3)
    x,y,theta,_=state
    c,sn=cos(theta),sin(theta)
    for row in 1:H, col in 1:W
        if row <= camera.horizon
            rgb=(0.45f0,0.68f0,0.88f0)
        else
            forward=camera.focal*camera.mounting_height/(row-camera.horizon)
            lateral=-(col-(W+1)/2)*forward/camera.focal
            wx,wy=x+forward*c-lateral*sn,y+forward*sn+lateral*c
            offset=wy-road_center(s,wx)
            if abs(offset) <= s.half_width
                rgb=(0.29f0,0.30f0,0.32f0)
                if abs(abs(offset)-s.half_width)<0.12f0
                    rgb=(0.92f0,0.92f0,0.88f0)
                elseif abs(offset)<0.09f0 && mod(wx,6f0)<3f0
                    rgb=(0.95f0,0.82f0,0.18f0)
                end
            else
                rgb=(0.15f0,0.40f0,0.16f0)
            end
        end
        for channel in 1:3
            image[col,row,channel]=clamp(rgb[channel]*s.brightness,0f0,1f0)
        end
    end
    # Opaque upright roadside cones, painted back-to-front in camera depth.
    projected=Tuple{Float32,Float32,Float32,Float32,Float32}[]
    for (ox,oy,radius) in s.cones
        dx,dy=ox-x,oy-y
        depth=dx*c+dy*sn
        depth > 0.5f0 || continue
        right=dx*sn-dy*c
        u=(W+1)/2+camera.focal*right/depth
        bottom=camera.horizon+camera.focal*camera.mounting_height/depth
        top=camera.horizon+camera.focal*(camera.mounting_height-0.9f0)/depth
        push!(projected,(Float32(depth),Float32(u),Float32(top),Float32(bottom),camera.focal*radius/depth))
    end
    sort!(projected;by=first,rev=true)
    for (_,u,top,bottom,radius) in projected
        for row in max(1,ceil(Int,top)):min(H,floor(Int,bottom))
            half=max(0.5f0,radius*(row-top)/max(bottom-top,0.1f0))
            for col in max(1,ceil(Int,u-half)):min(W,floor(Int,u+half))
                image[col,row,:] .= (0.95f0,0.20f0,0.05f0)
            end
        end
    end
    return image
end

"""Teacher-only geometric supervision. Never called by VisualDrivingPolicy."""
function visual_teacher(s::VisualRoadScenario,state;wheelbase=2.7f0)
    x,y,theta,v=state
    lookahead=5f0
    desired=atan(road_center(s,x+lookahead)-y,lookahead)
    error=atan(sin(desired-theta),cos(desired-theta))
    steer=atan(2wheelbase*sin(error)/lookahead)
    return Float32[clamp(steer,-0.4f0,0.4f0),clamp(2f0*(s.desired_speed-v),-3f0,2f0)]
end

function visual_step(s::VisualRoadScenario,state,command,previous;
                     kinematics=BicycleKinematics(),limits=SafetyLimits(ego_radius=0.45f0))
    checked=safe_action(command;previous,dt=kinematics.dt,limits)
    rolled=rollout_actions(reshape(checked.action,2,1,1);kinematics,state0=reshape(collect(state),4,1))
    next=Float32[rolled.xy[1,1,1],rolled.xy[2,1,1],rolled.heading[1,1,1],
                 clamp(rolled.speed[1,1,1],0f0,limits.speed_max)]
    collision=any(s.cones) do obstacle
        ox,oy,r=obstacle
        _offline_segment_distance(state[1],state[2],next[1],next[2],ox,oy)<=r+limits.ego_radius
    end
    departure=abs(next[2]-road_center(s,next[1]))+limits.ego_radius>s.half_width
    return (;state=next,action=checked.action,valid=checked.valid,intervened=checked.intervened,collision,departure)
end

"""Portable image output, row-major RGB PPM; no plotting/image dependency."""
function write_road_ppm(path,image)
    W,H,C=size(image)
    C==3 || throw(DimensionMismatch("RGB required"))
    open(path,"w") do io
        write(io,"P6\n$W $H\n255\n")
        for y in 1:H,x in 1:W,c in 1:3
            write(io,round(UInt8,255clamp(image[x,y,c],0f0,1f0)))
        end
    end
    path
end
