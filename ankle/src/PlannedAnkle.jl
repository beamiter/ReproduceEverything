"""Optional TOPICO-to-parallel-ankle analysis, using Julia's standard library."""
module PlannedAnkle

# Reuse modules already loaded by the caller, preserving their Geometry and
# Limits types. Otherwise keep both dependencies inside this optional module.
if isdefined(parentmodule(@__MODULE__), :ParallelAnkle)
    import ..ParallelAnkle
else
    include("ParallelAnkle.jl")
end
if isdefined(parentmodule(@__MODULE__), :JuliaFunTraj)
    import ..JuliaFunTraj
else
    include(joinpath(@__DIR__, "..", "..", "traj", "traj_final.jl"))
end

export plan_ankle_trajectory, mechanical_margins

"""
    mechanical_margins(segments)

Evaluate all six faces of the fitted G1 stop polygon over a TOPICO pitch/roll
plan. Each face reports its minimum signed perpendicular margin in radians,
the segment and the global time of that extremum. Negative margins are
violations. This check concerns only the piecewise-cubic joint positions.
"""
function mechanical_margins(segments::AbstractVector{<:JuliaFunTraj.SyncResult})
    faces=map(ParallelAnkle.MECHANICAL_STOPS) do f
        extrema=JuliaFunTraj.position_extrema(segments,[f.a,f.b])
        margin=(f.bound-extrema.p_max)/hypot(f.a,f.b)
        (face=f.face,margin=margin,time=extrema.t_max,segment=extrema.segment_max)
    end
    worst=argmin(f -> f.margin,faces)
    return (valid=worst.margin>=0,worst=worst,faces=faces)
end

function _finite_matrix(input, shape, name)
    input isa AbstractArray && size(input)==shape || throw(ArgumentError("$name must have shape $shape"))
    all(x -> x isa Real && !(x isa Bool) && isfinite(x), input) ||
        throw(ArgumentError("$name must contain finite non-Boolean real values"))
    result=Float64.(input)
    all(isfinite,result) || throw(ArgumentError("$name must remain finite in Float64"))
    return result
end

"""
    plan_ankle_trajectory(initial, waypoints; limits=…, dt=0.02, …)

Plan static pitch/roll waypoints with the existing synchronized TOPICO driver,
then analyze every sampled frame with `analyze_trajectory`. Positions are
radians, velocities rad/s, accelerations rad/s² and times seconds. `initial`
has length 2; waypoint positions, velocities and accelerations have shape
(2, W). Default waypoint velocities and accelerations are zero.

`limits` contains two `JuliaFunTraj.Limits`, one per axis, constant across
segments. The default values are numerical example settings, not hardware
ratings. `ankle_options` forwards a NamedTuple to `analyze_trajectory`.

Only `success=true` means planning, continuous mechanical stops and sampled
ankle checks all passed.
Planning failure returns empty sample arrays and `ankle=nothing`. An ankle
failure retains the sampled plan and diagnostics with `success=false`.
The stop polygon check does not establish continuous IK or motor feasibility.
"""
function plan_ankle_trajectory(initial::AbstractVector, waypoints::AbstractMatrix;
        initial_velocity=zeros(2), initial_acceleration=zeros(2),
        waypoint_velocities=zeros(size(waypoints)), waypoint_accelerations=zeros(size(waypoints)),
        limits=[JuliaFunTraj.Limits(0.4,-0.4,0.8,-0.8,4.0,-4.0) for _ in 1:2],
        dt::Real=0.02, sync_mode::JuliaFunTraj.SyncMode=JuliaFunTraj.SyncPhase,
        geometry=ParallelAnkle.g1_geometry(), ankle_options::NamedTuple=(;),
        max_samples::Integer=100_000)
    q0=_finite_matrix(initial,(2,),"initial")
    v0=_finite_matrix(initial_velocity,(2,),"initial_velocity")
    a0=_finite_matrix(initial_acceleration,(2,),"initial_acceleration")
    size(waypoints,1)==2 && size(waypoints,2)>0 ||
        throw(ArgumentError("waypoints must have shape (2, W), W > 0"))
    q=_finite_matrix(waypoints,size(waypoints),"waypoints")
    v=_finite_matrix(waypoint_velocities,size(q),"waypoint_velocities")
    a=_finite_matrix(waypoint_accelerations,size(q),"waypoint_accelerations")
    limits isa AbstractVector && length(limits)==2 &&
        all(l -> l isa JuliaFunTraj.Limits,limits) ||
        throw(ArgumentError("limits must contain two JuliaFunTraj.Limits"))
    !(dt isa Bool) && isfinite(dt) && dt>0 ||
        throw(ArgumentError("dt must be finite and positive"))
    spacing=Float64(dt)
    isfinite(spacing) && spacing>0 || throw(ArgumentError("dt must remain finite and positive in Float64"))
    !(max_samples isa Bool) && 1 <= max_samples <= typemax(Int) ||
        throw(ArgumentError("max_samples must be a positive platform integer"))
    for key in (:ankle_velocities,:ankle_accelerations)
        key in keys(ankle_options) &&
            throw(ArgumentError("$key are supplied by the planner"))
    end
    n=size(q,2)
    state=hcat(q0,v0,a0)
    targets=zeros(2,5,n)
    targets[:,1,:]=q
    targets[:,2,:]=v
    targets[:,3,:]=a
    bound(key)=hcat((fill(Float64(getproperty(l,key)),n) for l in limits)...)'
    segments,durations,_=JuliaFunTraj.topico(
        state,targets,bound(:v_max),bound(:v_min),bound(:a_max),bound(:a_min),
        bound(:j_max),bound(:j_min);sync_mode,ts_rollout=0)

    # Keep failed planner results for inspection. Never ask the sampler or
    # ankle analysis to manufacture a continuation from a failed segment.
    failed=findfirst(segment -> !isfinite(segment.duration) ||
                     any(i -> !segment.trajectories[i].feasible ||
                         !JuliaFunTraj.within_limits(segment.trajectories[i],limits[i];
                             tol=(limits[i].v_min==limits[i].v_max ||
                                  limits[i].a_min==limits[i].a_max) ? 0 : 1e-7),
                         1:2),segments)
    empty_samples=(times=Float64[],positions=zeros(2,0),velocities=zeros(2,0),
                   accelerations=zeros(2,0),frame_valid=falses(0),ankle=nothing,mechanical=nothing)
    if failed!==nothing
        return merge((success=false,status=:planning_failed,segments=segments,
                      waypoint_durations=durations,
                      failure=(stage=:planning,segment=failed,frame=nothing,
                               message="TOPICO segment is not feasible or violates joint limits")),empty_samples)
    end
    samples=JuliaFunTraj.sample_trajectory(segments; dt=spacing, max_samples)
    times=Float64.(samples.t)
    positions=permutedims(hcat(samples.P...))
    velocities=permutedims(hcat(samples.V...))
    accelerations=permutedims(hcat(samples.A...))
    # Require one finite, strictly increasing shared grid before joining the
    # two modules. This also rejects an overflowing global duration.
    if isempty(times) || !all(isfinite,times) ||
       !all(i -> times[i]>times[i-1],2:length(times)) ||
       !all(isfinite,positions) || !all(isfinite,velocities) || !all(isfinite,accelerations)
        return merge((success=false,status=:rollout_invalid,segments=segments,
                      waypoint_durations=durations,
                      failure=(stage=:rollout,segment=nothing,frame=nothing,
                               message="rollout lacks a finite increasing shared grid")),empty_samples)
    end
    mechanical=mechanical_margins(segments)
    ankle=ParallelAnkle.analyze_trajectory(geometry,times,positions;
        ankle_velocities=velocities,ankle_accelerations=accelerations,ankle_options...)
    frame_valid=copy(ankle.valid)
    bad=findfirst(!,frame_valid)
    # Preserve the existing sampled failure and its frame when available.
    # A purely inter-sample violation has a time and segment, never a frame.
    status=:ok
    failure=if bad!==nothing
        status=:ankle_invalid
        (stage=:ankle,segment=nothing,frame=bad,message=ankle.diagnostics[bad].message)
    elseif !mechanical.valid
        status=:mechanical_violation
        (stage=:mechanical,segment=mechanical.worst.segment,frame=nothing,
         message="continuous trajectory exceeds the measured G1 stop polygon")
    end
    return (success=status==:ok,status=status,mechanical=mechanical,
            segments=segments,waypoint_durations=durations,failure=failure,
            times=times,positions=positions,velocities=velocities,accelerations=accelerations,
            frame_valid=frame_valid,ankle=ankle)
end

end
