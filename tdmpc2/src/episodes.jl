# Project the MuJoCo geometry onto the plane of motion. Each segment holds
# endpoint coordinates and a radius. Spheres use coincident endpoints.
function pose(w::World)
    checkopen(w)
    GC.@preserve w begin
        i = w.task.id
        indices = i<=3 ? (1:7) : i==4 ? (1:8) : i<=6 ? (5:9) :
                  i==7 ? (2:3) : i==8 ? (1:3) : (3:4)
        axis = i in (5,6) ? 2 : 3
        parts = Float64[]
        for j in indices
            b = 3j
            x,y = w.geom_pos[b+1],w.geom_pos[b+axis]
            r,len = w.sizes[b+1],w.sizes[b+2]
            if i>=9 && j==3 # box-shaped cart
                dx,dy,r = r,0.0,w.sizes[b+3]
            else
                dx,dy = len*w.geom_rot[9j+3],len*w.geom_rot[9j+3axis]
            end
            append!(parts,(x-dx,y-dy,x+dx,y+dy,r))
        end
        parts
    end
end

"""Run one fresh, seeded closed loop. Pass config=PlanConfig() to enable MPPI."""
function rollout(m::Model,t::ControlTask;seed=1,steps=500,config=nothing,record=true)
    1<=steps<=500 || throw(ArgumentError("Expected 1 to 500 decisions"))
    planner = isnothing(config) ? nothing : Planner(t,config;seed)
    w = World(t;seed)
    try
        obs = observe(w)
        observations = [obs]
        poses = record ? [pose(w)] : Vector{Float64}[]
        actions = Vector{Float64}[]
        rewards = Float64[]
        for step in 1:steps
            a = isnothing(planner) ? vec(prior(m,t,encode(m,t,obs))) : plan!(planner,m,obs;t0=step==1)
            obs,r = step!(w,a)
            all(isfinite,obs) && isfinite(r) || error("Nonfinite step $step")
            push!(rewards,r)
            if record
                push!(actions,Float64.(a))
                push!(observations,obs)
                push!(poses,pose(w))
            end
        end
        result = (;model=string(m.name),task=t.name,seed,steps,
                   mode=isnothing(config) ? "prior" : "mppi",config,score=sum(rewards))
        record ? (;result...,observations,actions,rewards,poses) : result
    finally
        close(w)
    end
end
