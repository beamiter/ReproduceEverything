# MuJoCo 3.3 mjSTATE_INTEGRATION. This includes qacc_warmstart, applied loads,
# mocap, actuator inputs and time. Never serialize process-local native pointers.
const _INTEGRATION_STATE = (1 << 13) - 1

function _integration_state(sim)
    state = Vector{Float64}(undef,_state_size(sim,_INTEGRATION_STATE))
    ccall(_mj(sim,:mj_getState),Cvoid,(_HANDLE,_HANDLE,Ptr{Cdouble},Cuint),
          sim.model,sim.data,state,_INTEGRATION_STATE)
    return state
end

_mjversion(sim) = unsafe_string(ccall(_mj(sim,:mj_versionString),Cstring,()))

# The same height samples produce different contact constraints with boxes
# and a height field. Keep the collision model separate from the sample hash.
_terrain_contact(kind) = kind === :stepping_stones_columns ? :stone_strip_v1 : :heightfield_v1

function _stream_state(e::TrainingEnv)
    s = e.sim
    return (;mujoco=_mjversion(s),kind=s.terrain.kind,
            terrain_contact=_terrain_contact(s.terrain.kind),
            terrain_sha256=SHA.sha256(reinterpret(UInt8,vec(s.terrain.heights))),
            terrain_rng=e.setup.terrain_rng,dynamics_rng=e.setup.dynamics_rng,
            difficulty=e.setup.difficulty,integration=_integration_state(s),ticks=s.ticks,
            controls=s.controls,loads=s.forces,clips=basename.(e.motions),
            stream=(;e.course,e.rng,e.commands,e.forces,e.curriculum,e.rewards,e.history,e.delay,
                     e.rig,e.linear,e.loads,e.previous,e.arm_delay,e.randomize,e.fast,e.max_steps,e.observation))
end

"""
    rollout_snapshot(envs, rng)

Freeze the full CPU training state at an iteration boundary. Use an explicit
RNG such as MersenneTwister. Shared references between environments and the
optimizer RNG are preserved. The trainer itself is saved by the caller.
"""
function rollout_snapshot(envs,rng)
    isempty(envs) && throw(ArgumentError("no environments to snapshot"))
    any(e -> e.rng isa Random.TaskLocalRNG,envs) && throw(ArgumentError("use an explicit RNG for checkpoints"))
    rng isa Random.TaskLocalRNG && throw(ArgumentError("use an explicit RNG for checkpoints"))
    return deepcopy((;version=2,rng,worlds=map(_stream_state,envs)))
end

function _restore_stream(root,library,w,motions)
    t = w.stream
    w.clips == basename.(motions) || throw(ArgumentError("motion archive differs from checkpoint"))
    setup = WorldSetup(abspath(root),library,w.difficulty,w.terrain_rng,w.dynamics_rng)
    terrain = isnothing(t.course) ? _training_tile(w.kind;difficulty=w.difficulty,rng=copy(w.terrain_rng)) :
                                  _course_tile(w.kind,t.course)
    w.terrain_sha256 == SHA.sha256(reinterpret(UInt8,vec(terrain.heights))) ||
        throw(ArgumentError("regenerated terrain differs from checkpoint"))
    sim = Simulator(root;terrain,library,preset=t.commands.preset,randomize=t.randomize,
                    rng=copy(w.dynamics_rng))
    try
        _mjversion(sim)==w.mujoco || throw(ArgumentError("MuJoCo version differs from checkpoint"))
        _set_state!(sim,w.integration,_INTEGRATION_STATE)
        _forward!(sim)
        # Restore all integration inputs in case forward dynamics changed a warm start.
        _set_state!(sim,w.integration,_INTEGRATION_STATE)
        sim.ticks = w.ticks
        sim.controls .= w.controls
        sim.forces .= w.loads
        return TrainingEnv(sim,setup,t.course,t.rng,t.commands,Vector{String}(motions),t.forces,
                           t.curriculum,t.rewards,t.history,t.delay,t.rig,t.linear,t.loads,t.previous,
                           t.arm_delay,t.randomize,t.fast,t.max_steps,t.observation)
    catch
        close(sim)
        rethrow()
    end
end

"""Rebuild independent MuJoCo worlds and restore their joint rollout RNG."""
function restore_rollout(root,snapshot;motions=String[],library=get(ENV,"MUJOCO_LIBRARY","libmujoco"))
    snapshot.version in (1,2) || throw(ArgumentError(
        "unsupported rollout checkpoint version; use --fresh-episodes=true"))
    # Check the entire rollout before opening any simulator. Version 1 used
    # height fields on all routes, so only worlds with stones are incompatible.
    for w in snapshot.worlds
        saved = snapshot.version == 1 ? :heightfield_v1 : get(w,:terrain_contact,nothing)
        saved === _terrain_contact(w.kind) || throw(ArgumentError(
            "terrain contact model differs for $(w.kind); use --fresh-episodes=true"))
    end
    data = deepcopy(snapshot)
    envs = TrainingEnv[]
    try
        for w in data.worlds
            push!(envs,_restore_stream(root,library,w,motions))
        end
        return (;envs,rng=data.rng)
    catch
        foreach(close,envs)
        rethrow()
    end
end
