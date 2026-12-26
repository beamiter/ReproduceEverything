# At 50 Hz the cube has settled by step 30. Its centre is 2 cm above the
# table and the visible top face is 4 cm above it. No simulator data enters
# the estimate or the new plan.
const SETTLED_METRES_PER_PIXEL = (0.8 - 0.04) * tand(78/2) / 240
const BUMP_LIMIT = 0.04

function _settled_cube(rgb::AbstractArray{UInt8,3})
    size(rgb) == (3,640,480) || throw(DimensionMismatch("Expected 3×640×480 top RGB"))
    Base.require_one_based_indexing(rgb)
    kw = (;scale=SETTLED_METRES_PER_PIXEL, margin=BUMP_LIMIT, occluded=true)
    x = _outer_edge(rgb,320,240;kw...)
    y = 0.6 - _outer_edge(PermutedDimsArray(rgb,(1,3,2)),240,320;kw...)
    # The compact policy was trained only on the spawn rectangle. Tolerate
    # subpixel error at its boundary, but avoid extrapolating a grasp.
    -0.002 <= x <= 0.202 && 0.398 <= y <= 0.602 ||
        throw(ArgumentError("Cube outside the trained workspace"))
    (clamp(x,0.0,0.2),clamp(y,0.4,0.6))
end

# Only the benchmark may move the cube. Rebuild kinematics and contacts
# without advancing time, altering velocities, or lifting the object.
function move_cube!(env::World,offset)
    length(offset) == 2 && all(d -> d isa Real && abs(d) <= BUMP_LIMIT,offset) ||
        throw(ArgumentError("Expected horizontal offsets of at most 4 cm per axis"))
    handle(env)
    GC.@preserve env begin
        q = _positions(env)
        q[17] += offset[1]
        q[18] += offset[2]
        ccall((:mj_forward,library()),Cvoid,(Ptr{Cvoid},Ptr{Cvoid}),env.model,env.data)
    end
    nothing
end

function _reacquire!(actions,p::HandoffPolicy,rgb)
    xy = try
        _settled_cube(rgb)
    catch err
        err isa ArgumentError || rethrow()
        return false
    end
    updated = handoff_actions(p,xy...)
    # Both chunks are indexed from episode start. Crossfade the remaining
    # approach, reaching the updated plan before the arm descends.
    for t in 31:60
        u = (t-30)/30
        w = Float32(u^2*(3-2u))
        @views actions[:,t] .= (1f0-w).*actions[:,t] .+ w.*updated[:,t]
    end
    @views actions[:,61:end] .= updated[:,61:end]
    true
end

"""
    recover_rollout(env, policy, seed; offset=(0.02,0.0), recover=true)

Run a 300-step handoff with a horizontal displacement (metres) immediately
after recording step 30. With recovery enabled the controller observes one
more top RGB frame before step 31. If the cube cannot be located within the
trained workspace or recovery is disabled, `replanned` is false and the
original plan remains unchanged.
Only the perturbation harness sees the offset.
"""
function recover_rollout(env::World,p::HandoffPolicy,seed::Integer;
                         offset=(0.02,0.0), recover::Bool=true)
    reset!(env,seed)
    actions = plan(p,camera(env))
    poses = [pose(env)]
    rewards = Int[]
    hold_steps = 0
    replanned = false
    for t in 1:300
        if t == 31
            move_cube!(env,offset)
            replanned = recover && _reacquire!(actions,p,camera(env))
        end
        push!(rewards,step!(env,view(actions,:,t)))
        push!(poses,pose(env))
        hold_steps = left_holds(env) ? hold_steps+1 : 0
    end
    first_success = something(findfirst(==(4),rewards),0)
    summary = (;seed,steps=300,peak=maximum(rewards),total=sum(rewards),success=first_success>0,
               first_success,left_hold=hold_steps>=10,hold_steps)
    (;summary,model=:scratch,interval=300,ensemble=nothing,actions=collect(eachcol(actions)),poses,rewards,replanned)
end
