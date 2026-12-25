# Post-step comparisons from upstream scripts/sim2sim.py, with the route and
# tracking scores of scripts/evaluate.py. The recorder only reads robot state.
Base.@kwdef mutable struct _Deviation
    frame::Int = 1
    first_stray::Union{Nothing,Int} = nothing
    first_stray_frame::Union{Nothing,Int} = nothing
    first_stray_cause::Union{Nothing,Symbol} = nothing
    lost::Bool = false
    off_steps::Int = 0
    near_steps::Int = 0
    roll_steps::Int = 0
    max_height_error::Float64 = 0
    max_tilt_error::Float64 = 0
    distance::Float64 = 0
    heading_sum::Float64 = 0
    velocity_sum::Float64 = 0
end

_pelvis_up(q) = 1-2*(q[5]^2+q[6]^2)

_reference_frame!(::Nothing,step,q) = step+1
function _reference_frame!(c::Commander,step,q)
    steer!(c,q[1],q[2],_pelvis_yaw(q))
    return c.frame+1
end

function _deviation!(d,clip,step,frame,q,v,anchor_height,anchor_tilt,course_radius)
    r = @view clip.positions[:,frame]
    velocity = @view clip.velocities[:,frame]
    up, expected = _pelvis_up(q), _pelvis_up(r)
    height, tilt = abs(q[3]-r[3]), abs(up-expected)
    high, tilted = height > anchor_height, tilt > anchor_tilt
    d.frame = frame
    d.lost = high || tilted
    if d.lost && isnothing(d.first_stray)
        d.first_stray = step
        d.first_stray_frame = frame
        d.first_stray_cause = high ? (tilted ? :both : :height) : :tilt
    end
    d.max_height_error = max(d.max_height_error,height)
    d.max_tilt_error = max(d.max_tilt_error,tilt)
    d.distance = hypot(q[1]-r[1],q[2]-r[2])
    d.heading_sum += abs(_wrap_angle(_pelvis_yaw(q)-_pelvis_yaw(r)))
    d.velocity_sum += hypot(v[1]-velocity[1],v[2]-velocity[2])
    d.off_steps += d.lost
    d.near_steps += !d.lost && d.distance < course_radius
    d.roll_steps += !d.lost && up < 0 && expected < 0
    return d
end

function _diagnostic_summary(d,stats,clip,goal_radius)
    n = max(1,stats.steps)
    finished = d.frame == clip.frames
    failed = !finished || d.lost || stats.distance >= goal_radius
    strayed = !isnothing(d.first_stray)
    crossed_all = stats.obstacles > 0 && stats.crossed == stats.obstacles
    return (;stats...,finished,failed,strayed,d.lost,recovered=strayed && !d.lost,
            d.first_stray,d.first_stray_frame,d.first_stray_cause,
            stray_share=d.off_steps/n,on_course=d.near_steps/n,d.roll_steps,
            d.max_height_error,d.max_tilt_error,reference_frame=d.frame,
            reference_distance=d.distance,heading_error=d.heading_sum/n,
            velocity_error=d.velocity_sum/n,crossed_all,
            crossed_all_on_feet=crossed_all && !d.lost)
end

# Score the recorded post-step poses in blocks. FK only needs qpos for position
# errors. Pack both paths together, leaving the velocity slots at zero.
function _tracking_errors(task,positions,trace,batch)
    world = local_sum = joints = 0.0
    for range in Iterators.partition(eachindex(trace.frames),batch)
        n = length(range)
        robot, reference = 1:n,n+1:2n
        x = zeros(Float32,state_dim(task),2n)
        rows = axes(positions,1)
        x[rows,robot] .= stack(view(trace.poses,range))
        x[rows,reference] .= view(positions,:,view(trace.frames,range))
        bodies = body_kinematics(task,x).position
        actual = @view bodies[:,robot,:]
        target = @view bodies[:,reference,:]
        p = _sm_parts(task,view(x,:,robot))
        r = _sm_parts(task,view(x,:,reference))
        # Match MotionCommand.update_relative_body_poses: translate in xy and
        # rotate by the yaw of the relative quaternion. Retain reference z.
        yaw = reshape(_sm_yaw(_sm_qmul(p.q,_sm_conj(r.q))),4,n,1)
        anchor = vcat(p.p[1:2,:],r.p[3:3,:])
        aligned = anchor .+ _sm_rotate(yaw,target .- r.p)
        world += sum(Float64,sqrt.(sum(abs2,actual .- target;dims=1)))
        local_sum += sum(Float64,sqrt.(sum(abs2,actual .- aligned;dims=1)))
        joints += sum(Float64,abs.(p.joint .- r.joint))
    end
    steps = max(1,length(trace.frames))
    bodies = steps*length(task.skeleton.tracked_bodies)
    return (body_global_error=world/bodies,body_local_error=local_sum/bodies,
            joint_error=joints/(steps*task.joints))
end

"""
    diagnose!(player, tables, clip; mode=:commander, seed=1, robot=true, record=nothing, web_demo=false,
              anchor_height=0.25, anchor_tilt=0.8, goal_radius=0.5, course_radius=1.0,
              tracking=false, tracking_batch=256)

Play a `load_clip` recording and extend `play!`'s result with post-step scores.
In clock mode, step `t` is scored at frame `t+1`. In commander mode, the
measured position and yaw advance the same route as the next steering call.
The default route uses full NPZ precision without the special course 269
roll cue. Set `web_demo=true` to reproduce web steering instead.
Steps and reference frames are one-based. `record` has the `play!` signature.

A step strays when pelvis height (m) or vertical projected gravity differs
from that frame by more than the corresponding threshold. `first_stray` is the
first such step or `nothing`, `lost` scores the final state, and `recovered`
means a deviation cleared by the end. A matched inversion counts toward
`roll_steps`. `on_course` is the fraction within `course_radius` and on pose.
`heading_error` (rad) and `velocity_error` (m/s, horizontal) are step means.

`finished` requires the last reference frame. `failed` also tests final pose and
distance to the goal. `reference_distance` uses the last active reference
frame, while `distance` always uses the endpoint. `crossed_all_on_feet`
requires at least one obstacle, all crossings and no final deviation.

With `tracking=true`, record poses and run batched forward kinematics after
playback. `body_global_error` and `body_local_error` average Euclidean distances
(m) over 14 G1 bodies and all steps. The local target follows the robot's xy
and relative yaw, keeping the reference height. `joint_error` averages absolute
joint differences (rad). `tracking_batch` bounds the steps per FK block.
"""
function diagnose!(p::Player,tables,clip;mode=:commander,seed=1,robot=true,record=nothing,web_demo=false,
                   anchor_height=0.25,anchor_tilt=0.8,goal_radius=0.5,course_radius=1.0,
                   tracking=false,tracking_batch::Integer=256)
    hasproperty(clip,:positions) && hasproperty(clip,:velocities) ||
        throw(ArgumentError("diagnostics require a full NPZ reference from load_clip"))
    size(clip.positions) == (36,clip.frames) && size(clip.velocities) == (35,clip.frames) ||
        throw(DimensionMismatch("expected 36 positions and 35 velocities per frame"))
    all(x -> isfinite(x) && x >= 0,(anchor_height,anchor_tilt)) &&
        all(x -> isfinite(x) && x > 0,(goal_radius,course_radius)) ||
        throw(ArgumentError("expected finite, nonnegative tolerances and positive radii"))
    tracking_batch > 0 || throw(ArgumentError("tracking_batch must be positive"))
    trace = tracking ? (poses=SVector{36,Float32}[],frames=Int[]) : nothing
    # Mirror the pre-action steering in play! without modifying its commander.
    # Prime it once at reset so that timed stops and bounded advances stay in sync.
    c = mode == :commander ? Commander(tables,p.sim.meta,clip;web_demo) : nothing
    d = _Deviation()
    d.frame = _reference_frame!(c,0,clip.qpos)
    function observe(step,cmd,action,q,v)
        frame = _reference_frame!(c,step,q)
        _deviation!(d,clip,step,frame,q,v,anchor_height,anchor_tilt,course_radius)
        if !isnothing(trace)
            push!(trace.poses,SVector{36,Float32}(q))
            push!(trace.frames,frame)
        end
        isnothing(record) || record(step,cmd,action,q,v)
    end
    stats = play!(p,tables,clip;mode,seed,robot,web_demo,record=observe)
    if stats.steps == 0
        # A one-frame clip ends at reset. There are no error samples to average.
        stats = (;stats...,lowest=clip.qpos[3])
        d.distance = stats.distance
    end
    scores = _diagnostic_summary(d,stats,clip,goal_radius)
    isnothing(trace) && return scores
    errors = _tracking_errors(training_task(p.sim),clip.positions,trace,tracking_batch)
    return merge(scores,errors)
end

"""
    compare_policies!(baseline, candidate, tables, clip; kwargs...)

Run `diagnose!` twice with the same seed, clip and settings. Return both scores
and `delta` (candidate minus baseline, including signed changes of booleans).
"""
function compare_policies!(baseline::Player,candidate::Player,tables,clip;kwargs...)
    a = diagnose!(baseline,tables,clip;kwargs...)
    b = diagnose!(candidate,tables,clip;kwargs...)
    delta = (failed=b.failed-a.failed,lost=b.lost-a.lost,strayed=b.strayed-a.strayed,
             crossed=b.crossed-a.crossed,crossed_all_on_feet=b.crossed_all_on_feet-a.crossed_all_on_feet,
             distance=b.distance-a.distance,stray_share=b.stray_share-a.stray_share,
             on_course=b.on_course-a.on_course,heading_error=b.heading_error-a.heading_error,
             velocity_error=b.velocity_error-a.velocity_error,steps=b.steps-a.steps)
    if hasproperty(a,:joint_error)
        delta = (;delta...,body_global_error=b.body_global_error-a.body_global_error,
                 body_local_error=b.body_local_error-a.body_local_error,
                 joint_error=b.joint_error-a.joint_error)
    end
    return (baseline=a,candidate=b,delta)
end
