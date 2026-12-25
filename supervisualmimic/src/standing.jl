"""
An ankle and hip feedback controller for flat-ground standing. Fitting uses
the first standing reference pose from a training clip. At deployment only
the current proprioceptive measurements are needed. No reference playback,
root position, joint targets from the simulator or camera input is required.
"""
struct StandingPolicy
    base_action::Vector{Float64}
    reference::Vector{Float64}
    scale::Vector{Float64}
    gains::Vector{Float64}
end

"""
    standing_action(policy, observation)

Return the 29 raw actuator commands, given a single 93-element G1 reading.
Feedback uses the pitch and roll of projected gravity, angular rates, and
the mean of the two legs' joint positions and speeds.
"""
function standing_action(p::StandingPolicy,obs::AbstractVector)
    length(obs) == 93 || throw(DimensionMismatch("expected a 93-element reading"))
    err(i) = obs[i] - p.reference[i]
    # Near upright, the pelvis tilt plus the mean hip angle and half the
    # knee angle approximates the inclination from ankle to pelvis. The
    # analogous frontal-plane approximation omits the sagittal knee.
    pitch = err(1) + 0.5*(err(7)+err(13)) + 0.25*(err(10)+err(16))
    pitch_rate = err(5) + 0.5*(err(36)+err(42)) + 0.25*(err(39)+err(45))
    roll = -err(2) + 0.5*(err(8)+err(14))
    roll_rate = err(4) + 0.5*(err(37)+err(43))
    kp,kd,hp,hd,rp,rd,bias = p.gains
    ankle = clamp(bias + kp*pitch + kd*pitch_rate,-0.60,0.60)
    hip = clamp(hp*err(1) + hd*err(5),-0.30,0.30)
    lateral = clamp(rp*roll + rd*roll_rate,-0.45,0.45)
    a = copy(p.base_action)
    for offset in (0,6)
        a[offset+1] += hip / p.scale[offset+1]
        a[offset+5] += ankle / p.scale[offset+5]
        a[offset+6] += lateral / p.scale[offset+6]
    end
    a
end

function policy_action(p::StandingPolicy,history::AbstractMatrix,depth::AbstractVector,command::Integer)
    command == 0 || throw(ArgumentError("StandingPolicy handles only the stand command"))
    size(history) == (93,10) || throw(DimensionMismatch("expected a 93 × 10 history"))
    standing_action(p,view(history,:,10))
end

function _standing_trial!(s,p,q0,v0,anchor,horizon)
    reset!(s,q0,v0)
    loss = 0.0
    for t in 1:horizon
        apply!(s,standing_action(p,proprioception(s)))
        q,v = sim_state(s)
        drift = (q[1]-anchor[1])^2 + (q[2]-anchor[2])^2
        tilt = 2*(q[5]^2 + q[6]^2)
        z = q[3]-anchor[3]
        if abs(z) > 0.18 || tilt > 0.25 || drift > 0.25
            return (cost=(loss + 100*(horizon+1-t))/horizon,steps=t)
        end
        loss += 100drift + 100z^2 + 10tilt + 0.05sum(abs2,view(v,1:6)) +
                0.001sum(abs2,view(v,7:35))
    end
    (;cost=loss/horizon,steps=horizon)
end

"""
    fit_standing(sim,clip; seed=1, iterations=3, population=16, horizon=150, record=nothing)

Learn seven bounded feedback parameters with the cross-entropy method and
real MuJoCo rollouts. The nominal action is the clip's initial joint pose
converted to PD targets. A zero-feedback trial supplies the baseline.
Every candidate sees the same nominal reset and two perturbed training
resets on flat ground. The simulator is used as scratch space. The optional
callback receives the incumbent cost, gains and cumulative control steps
after the baseline (iteration 0) and each generation.
"""
function fit_standing(s::Simulator,clip;seed=1,iterations=3,population=16,horizon=150,record=nothing)
    iterations >= 1 && population >= 4 && horizon >= 1 ||
        throw(ArgumentError("expected positive iterations and horizon, population ≥ 4"))
    clip.variant in 0:7 || throw(ArgumentError("use training terrain variants 0–7"))
    first(commands_of(clip)) == 0 || throw(ArgumentError("clip must start standing"))
    rng = Xoshiro(seed)
    q0 = Vector{Float64}(clip.qpos)
    v0 = zeros(35)
    reset!(s,q0,v0)
    scale = Vector{Float64}(s.meta.action_scale)
    base = (q0[8:36] .- s.meta.default_joint_pos) ./ scale
    ref = proprioception(s)
    model(gains) = StandingPolicy(base,ref,scale,gains)
    resets = [(q0,v0)]
    for _ in 1:2
        q,v = copy(q0),copy(v0)
        q[8:end] .+= 0.005 .* (2rand(rng,29) .- 1)
        v[[1,2,4,5,6]] .= 0.08 .* (2rand(rng,5) .- 1)
        push!(resets,(q,v))
    end
    total = 0
    function score(gains)
        p = model(gains)
        trials = [_standing_trial!(s,p,q,v,q0,horizon) for (q,v) in resets]
        total += sum(t.steps for t in trials)
        maximum(t.cost for t in trials)
    end
    winner = zeros(7)
    best = score(winner)
    function report(iteration)
        isnothing(record) || record((;iteration,cost=best,steps=total,gains=copy(winner)))
    end
    report(0)
    # Positive gains oppose tipping. Only the shared ankle offset is signed.
    lo = [0.,0.,0.,0.,0.,0.,-0.15]
    hi = [22.,1.4,7.,0.2,9.,0.8,0.15]
    μ = (lo + hi)/2
    σ = (hi - lo)/2
    for iteration in 1:iterations
        candidates = if iteration == 1
            lo .+ (hi .- lo).*rand(rng,7,population)
        else
            clamp.(μ .+ σ.*randn(rng,7,population),lo,hi)
        end
        costs = [score(candidates[:,j]) for j in axes(candidates,2)]
        order = sortperm(costs)
        if costs[first(order)] < best
            winner = candidates[:,first(order)]
            best = costs[first(order)]
        end
        elite = candidates[:,order[1:cld(population,4)]]
        μ = vec(mean(elite;dims=2))
        σ = max.(sqrt.(vec(mean(abs2,elite .- μ;dims=2))),0.02 .* (hi .- lo))
        report(iteration)
    end
    model(winner)
end
