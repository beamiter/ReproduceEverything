# Cross-entropy policy search in real MuJoCo episodes. Start with a small
# symmetric step template. These scales are in radians except the frequency
# multiplier (23) and the six walking feedback gain adjustments (24:29).
const _GAIT_SCALES = [0.075,0.15,0.15,0.2,0.2,0.08,0.08,0.025,0.14,0.14,
    0.12,0.12,0.09,0.12,0.12,0.15,0.15,0.18,0.18,0.045,0.045,0.08,0.1,2,0.12,1,0.08,0.8,0.05]
const _GAIT_CENTER = [-1.,0.,0.6,0.,0.2,0.,0.,0.,0.5,-0.3,0.2,0.8,1.,
                      -0.1,-1.,-0.2,-1.,0.2,1.,zeros(10)...]
const _REFINE_SCALES = [0.05 .* _GAIT_SCALES; 0.5;0.4;0.4;0.04;0.03;0.03;0.25;0.02;1.5;0.08]

function _gait_initial(rng,clip)
    q,v = copy(clip.qpos),copy(clip.qvel)
    q[8:36] .+= 0.006*(2rand(rng,29).-1)
    v[1:2] .+= 0.095*(2rand(rng,2).-1)
    v[4:6] .+= 0.095*(2rand(rng,3).-1)
    q,v
end

function _gait_rollout!(s,policy,initial,stand,walk,stop;refine)
    reset!(s,initial...)
    reset!(policy)
    score = 0.
    target = refine ? 0.28 : 0.32
    for t in 1:stand+walk+stop
        k = t-stand
        raw = proprioception(s)
        # Fit the generator in joint angle space. During refinement use the
        # same Float32 history precision and action conversion as Player.
        obs = refine ? Float32.(raw) : raw
        angles,w = _gait_step!(policy,obs,Int(0<k<=walk))
        action = (angles .- policy.neutral) ./ policy.standing.scale
        if refine
            apply!(s,action)
        else
            _apply_targets!(s,action,angles)
        end
        q,v = sim_state(s)
        if q[3]<0.645 || abs(q[5])>0.2 || abs(q[6])>0.22 ||
           abs(q[2])>0.45 || abs(v[1])>1.3
            return (;score,steps=t,finished=false)
        end
        k<=0 && continue
        # Privileged signals only affect the training return. Ankle link
        # origins are 9 and 15 in the pinned G1 body array (one-based).
        lift = GC.@preserve s begin
            feet = _buffer(s.data,_DATA.xpos,(3,48))
            clamp((max(feet[3,9],feet[3,15])-0.046)*36,0.,1.)
        end
        tilt = q[5]^2+q[6]^2+q[7]^2
        lateral = refine ? 30 : 9
        posture = refine ? 8 : 4
        score += 0.15 + exp(-6*(v[1]-target*w)^2 - 3*v[2]^2 - lateral*q[2]^2 -
                            posture*tilt - 6*(q[3]-0.768)^2) + 0.27*w*lift
        score += 0.8*w*clamp(v[1],-0.1,target)
    end
    (;score,steps=stand+walk+stop,finished=true)
end

# Same resets for every candidate in a generation. The nominal curriculum
# increases forward time first. Then perturb the launch state and vary the
# time of start and stop, penalizing the worse of the two perturbed returns.
function _gait_trials(rng,clip,g,refine)
    if !refine
        walk = g<=16 ? 80 : g<=33 ? 115 : 155
        return [((clip.qpos,clip.qvel),50,walk,35)]
    end
    walk = g<=12 ? 150 : g<=30 ? 205 : g<=47 ? 250 : 320
    a,b = _gait_initial(rng,clip),_gait_initial(rng,clip)
    short = walk-rand(rng,1:21)
    [(a,50,walk,50),(b,rand(rng,45:65),short,50)]
end

function _search_gait!(sims,clip,base,iterations,seed,refine,record)
    rng = Xoshiro(seed)
    n,elite = refine ? (18,4) : (24,5)
    center = refine ? zeros(39) : copy(_GAIT_CENTER)
    best = copy(center)
    d = length(center)
    cov = Matrix{Float64}(I,d,d)
    steps = 0
    function policy(x)
        params = refine ? base.weights .+ x.*_REFINE_SCALES : [_GAIT_SCALES.*x; zeros(10)]
        GaitPolicy(base.standing,base.neutral,base.pose,params)
    end
    for generation in 1:iterations
        σ = refine ? 0.17+0.8*exp(-(generation-1)/24) : 0.84*(0.15+0.85*exp(-(generation-1)/29))
        draws = randn(rng,d,n)
        pop = center .+ σ*(cholesky(Symmetric(cov)).L*draws)
        pop[:,1] .= best
        pop[:,2] .= center
        trials = _gait_trials(rng,clip,generation,refine)
        scores = zeros(n)
        counts = zeros(Int,n)
        # Assign one simulator to each task. Reduction and RNG use a stable
        # order, independent of thread count and task migration.
        @sync for (index,s) in enumerate(sims)
            Threads.@spawn for i in index:length(sims):n
                model = policy(pop[:,i])
                rows = [_gait_rollout!(s,model,trial...;refine) for trial in trials]
                scores[i] = if refine
                    0.5*minimum(r.score for r in rows)+0.5*mean(r.score for r in rows)
                else
                    only(rows).score - 0.04*sum(abs2,pop[:,i])
                end
                counts[i] = sum(r.steps for r in rows)
            end
        end
        steps += sum(counts)
        ids = sortperm(scores;rev=true)[1:elite]
        best = pop[:,first(ids)]
        winners = pop[:,ids]
        dx = (winners .- center)./σ
        cov = 0.86cov + 0.14*(dx*dx'/elite) + 0.004I
        center = vec(mean(winners;dims=2))*0.8+0.2*best
        if !isnothing(record)
            stats = (;stage=refine ? :robust : :gait,generation,steps,walk=first(trials)[3],
                    score=maximum(scores),population_mean=mean(scores))
            record(stats,policy(best))
        end
    end
    policy(best)
end

"""
    fit_gait(sims,clip,standing; generations=34, refinement=25, seed=47, record=nothing)

Train a forward gait and disturbance feedback for the standing policy on a
PHP5 training reset. Pass a vector of independent simulators. No pretrained
weights, recorded controls or test frames are used. The optional callback
receives (metrics, policy) after each generation.
"""
function fit_gait(sims,clip,standing::StandingPolicy;generations=34,refinement=25,seed=47,record=nothing)
    generations>=1 && refinement>=0 || throw(ArgumentError("invalid generation counts"))
    clip.variant in 0:7 && first(commands_of(clip))==0 ||
        throw(ArgumentError("use a training clip that starts standing"))
    !isempty(sims) && allunique(sims) && all(isopen,sims) ||
        throw(ArgumentError("expected independent, open simulators"))
    neutral = Vector{Float64}(first(sims).meta.default_joint_pos)
    base = GaitPolicy(standing,neutral,clip.qpos[8:36],zeros(39))
    gait = _search_gait!(sims,clip,base,generations,seed,false,record)
    refinement==0 ? gait : _search_gait!(sims,clip,gait,refinement,seed+50,true,record)
end
