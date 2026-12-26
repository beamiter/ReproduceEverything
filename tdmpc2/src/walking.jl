"""
Controller for the walker-walk task using the official walker-run prior.
It selects a launch action by rolling the policy forward on a separate
MuJoCo model, then uses the policy directly with each fresh observation.
This transfer baseline uses a fast running gait. For walking use WalkPlanner.

Use one controller per episode. The random seed controls the proposed
launch actions, independently of the environment's initial state.
"""
mutable struct WalkController
    model::Model{5}
    task::ControlTask
    rng::Xoshiro
    candidates::Int
    proposals::Int
    launch_score::Float64

    function WalkController(;seed=21,model=load_model(Symbol("walker-run")),candidates=16)
        model.name==Symbol("walker-run") || throw(ArgumentError("Expected the walker-run policy"))
        candidates>=1 || throw(ArgumentError("At least one candidate is required"))
        new(model,ControlTask("walker-run"),Xoshiro(seed),candidates,0,-Inf)
    end
end

# The walker observation gives absolute body orientations. Recover relative
# hinge positions from adjacent links. Horizontal translation is unobservable
# and irrelevant on the flat plane. Never modify the real rollout world.
function walk_state!(w::World,obs)
    checkopen(w)
    w.task.name=="walker-walk" || throw(ArgumentError("Expected walker-walk physics"))
    length(obs)==24 && all(isfinite,obs) || throw(ArgumentError("Invalid walker observation"))
    angle(i) = atan(obs[2i],obs[2i-1])
    GC.@preserve w begin
        mj_resetData(w)
        w.q[1] = obs[15]-1.3
        w.q[3] = angle(1)
        for leg in (2,5), joint in 0:2
            child = leg+joint
            parent = joint==0 ? 1 : child-1
            w.q[child+2] = rem2pi(angle(parent)-angle(child),RoundNearest)
        end
        w.v .= view(obs,16:24)
        forward_reset(w)
        w.steps = 0
    end
end

run_action(c,obs) = vec(prior(c.model,c.task,encode(c.model,c.task,obs)))

function launch_action!(c::WalkController,w::World,obs)
    base = run_action(c,obs)
    best = base
    for i in 1:c.candidates
        walk_state!(w,obs)
        a = i==1 ? base : clamp.(base .+ (0.2+0.1i).*randn(c.rng,Float32,6),-1f0,1f0)
        x,score = step!(w,a)
        for j in 2:75
            x,r = step!(w,run_action(c,x))
            score += r
            if j>=45
                # Extra stability term for candidate ranking only. The actual
                # episode accumulates exactly the original Control Suite reward.
                score += x[15]>=1 && x[1]>=0.75 ? 1.0 : -1.0
            end
        end
        c.proposals = i
        if score>c.launch_score
            best,c.launch_score = a,score
        end
        c.launch_score>147 && break
    end
    best
end

"""Choose one bounded walker action from the current unpadded observation."""
function walk_action!(c::WalkController,obs::AbstractVector)
    c.proposals>0 && return run_action(c,obs)
    proxy = World(ControlTask("walker-walk"))
    try
        launch_action!(c,proxy,obs)
    finally
        close(proxy)
    end
end

"""Evaluate a transferred running policy with launch planning on walker-walk."""
function walk_rollout(;seed=1,steps=500,record=true,model=load_model(Symbol("walker-run")),
                      candidates=16,planner_seed=21)
    1<=steps<=500 || throw(ArgumentError("Expected 1 to 500 decisions"))
    c = WalkController(;seed=planner_seed,model,candidates)
    walk_episode(c,seed,steps,record) do
        (;candidates,planner_seed,horizon=75,proposals=c.proposals,launch_score=c.launch_score)
    end
end

"""
Observation-feedback planner using the walker-walk policy and a MuJoCo
replica. Each candidate varies one action and follows the policy
for the rest of the horizon. The prior may also be a learned .tdm. Only the first action is taken from the winning
branch. Re-evaluate the policy on real observations between replans.

For each episode construct a new planner and call close after the last step.
"""
mutable struct WalkPlanner{M<:Model}
    model::M
    task::ControlTask
    rng::Xoshiro
    proxy::World
    candidates::Int
    launch_candidates::Int
    wait::Int
    replans::Int
    simulated::Int

    function WalkPlanner(;model=load_model(Symbol("walker-walk")),seed=21,
                         candidates=12,launch_candidates=32)
        model.name==Symbol("walker-walk") || throw(ArgumentError("Expected the walker-walk policy"))
        min(candidates,launch_candidates)>=1 || throw(ArgumentError("Invalid candidate count"))
        t = ControlTask("walker-walk")
        new{typeof(model)}(model,t,Xoshiro(seed),World(t),candidates,launch_candidates,0,0,0)
    end
end
Base.close(p::WalkPlanner) = close(p.proxy)

function walk_action!(p::WalkPlanner,obs::AbstractVector)
    w = p.proxy
    checkopen(w)
    a = run_action(p,obs)
    if p.wait>0
        p.wait -= 1
        return a
    end
    launch = p.replans==0
    horizon = launch ? 48 : 28
    best,top = a,-Inf
    for i in 1:(launch ? p.launch_candidates : p.candidates)
        walk_state!(w,obs)
        # Always evaluate the unmodified policy before trying perturbations.
        sigma = launch ? 1.0 : 0.05+0.1*(i-2)
        b = i==1 ? a : clamp.(a .+ sigma.*randn(p.rng,Float32,6),-1f0,1f0)
        x,_ = step!(w,b)
        score = 0.0
        for j in 2:horizon
            x,r = step!(w,run_action(p,x))
            # Startup must permit get-up maneuvers. Assess subsequent states
            # using the original reward plus soft gait/speed penalties.
            launch && j<=20 && continue
            score += r - 2.0*max(0.0,1.1-x[15]) - 1.5*(1-x[1]) -
                     0.5*abs(w.sensor[1]-1.45) - 0.04*abs(x[18])
            if !launch && (x[15]<0.93 || x[1]<0.7)
                score -= 3
                break
            end
        end
        p.simulated += w.steps
        if score>top
            best,top = b,score
        end
        top>(launch ? 35 : 42) && break
    end
    # A smaller score means a shorter interval before revisiting the plan.
    p.wait = (launch ? 30 : top>39 ? 14 : top>25 ? 7 : 3) - 1
    p.replans += 1
    best
end

"""Run walker-walk with intermittent short-horizon simulator lookahead."""
function walk_mpc_rollout(;seed=1,steps=500,record=true,model=load_model(Symbol("walker-walk")),
                          candidates=12,launch_candidates=32,planner_seed=21)
    1<=steps<=500 || throw(ArgumentError("Expected 1 to 500 decisions"))
    p = WalkPlanner(;model,seed=planner_seed,candidates,launch_candidates)
    try
        walk_episode(p,seed,steps,record) do
            (;planner_seed,candidates,launch_candidates,launch_horizon=48,horizon=28,
              replans=p.replans,simulated=p.simulated)
        end
    finally
        close(p)
    end
end

function walk_episode(settings,c,seed,steps,record)
    w = World(ControlTask("walker-walk");seed)
    try
        obs = observe(w)
        observations = [obs]
        poses = record ? [pose(w)] : Vector{Float64}[]
        actions = Vector{Float64}[]
        rewards = Float64[]
        for step in 1:steps
            a = walk_action!(c,obs)
            obs,r = step!(w,a)
            all(isfinite,obs) && isfinite(r) || error("Nonfinite step $step")
            push!(rewards,r)
            if record
                push!(actions,Float64.(a))
                push!(observations,obs)
                push!(poses,pose(w))
            end
        end
        mode = c isa WalkPlanner ? "walk_mpc" : "launch"
        result = (;model=string(c.model.name),task=w.task.name,seed,steps,
                   mode,config=settings(),score=sum(rewards))
        record ? (;result...,observations,actions,rewards,poses) : result
    finally
        close(w)
    end
end
