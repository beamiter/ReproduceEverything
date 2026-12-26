# Training code for ScratchWalk. A sample is a joint draw of six Gaussian
# controls, not two independent transitions. Paired feature columns always
# travel together through the minibatch shuffle.
function back(p,x,a,b,g)
    db = p.w[3]'*g
    db .*= (1f0 .- b .* b)
    da = p.w[2]'*db
    da .*= (1f0 .- a .* a)
    Net((da*x',db*a',g*b'),map(z->vec(sum(z,dims=2)),(da,db,g)))
end

mutable struct Adam
    m::Net
    v::Net
    t::Int
end

function Adam(p::Net)
    m = deepcopy(p)
    for x in arrays(m)
        fill!(x,0)
    end
    Adam(m,deepcopy(m),0)
end

function apply!(p,opt,g,lr)
    opt.t += 1
    rate = F(lr*sqrt(1-0.999^opt.t)/(1-0.9^opt.t))
    scale = min(1f0,0.8f0/sqrt(sum(x->sum(abs2,x),arrays(g))))
    for (x,m,v,d) in zip(arrays(p),arrays(opt.m),arrays(opt.v),arrays(g))
        @. m = 0.9f0*m+0.1f0*scale*d
        @. v = 0.999f0*v+0.001f0*(scale*d)^2
        @. x = x-rate*m/(sqrt(v)+1f-7)
    end
end

# Dense training reward after the action. Compute foot separation analytically
# from observed rotations and link lengths. The target changes sign twice
# per cycle. No target motor commands, reference trajectories or demonstrations.
function shape(o,t,r)
    x(i) = -0.45o[i+1]-0.5o[i+3]+0.06o[i+4]
    gap = x(3)-x(9)
    _,cs = sincospi(2t/PERIOD)
    track = exp(-12*(gap-0.46cs)^2)
    near = exp(-20*max(0,1.24-o[15])^2-3*(1-o[1]))
    speed = exp(-2*(o[17]-1.20)^2)
    0.04*(near*(0.7+1.4track+0.65speed)+0.85r-0.05*abs(o[18])-0.3*max(0,o[17]-1.7)-0.45)
end

# Gait-only training starts around a moving, slightly bent pose. The get-up
# controller is trained separately and evaluation always uses ordinary reset!.
function init!(rng,w)
    reset!(w;seed=rand(rng,1000:10000000))
    w.q[3] = 0.1+0.11randn(rng)
    for j in (4,7)
        w.q[j] = 0.24+0.13randn(rng)
        w.q[j+1] = -0.34+0.14randn(rng)
        w.q[j+2] = 0.14+0.13randn(rng)
    end
    w.v[2] = 0.35+0.8rand(rng)
    w.v[1] = 0.3randn(rng)
    w.v[3] = 0.5randn(rng)
    TDMPC2.forward_reset(w)
    observe(w)
end

function collect_batch!(batch,p,worlds,obs,turns,streams,noise,sigma)
    (;x,z,mu,reward,done) = batch
    N,H = size(reward)
    # Each column stream has its own world, reset RNG and clock. done is
    # a Matrix{Bool}, so concurrent writers never share a packed bit word.
    Threads.@threads :dynamic for j in 1:N
        w = worlds[j]
        for t in 1:H
            k = (t-1)*N+j
            features!(x,k,obs[j],turns[j])
            means = first(forward(p,view(x,:,2k-1:2k)))
            for i in 1:6
                mu[i,k] = means[i]
                z[i,k] = means[i]+sigma*noise[i,k]
            end
            o,r = step!(w,control(obs[j],view(z,:,k),turns[j]))
            turns[j] += 1
            reward[j,t] = shape(o,turns[j],r)
            obs[j] = o
            done[j,t] = w.steps>=500 || o[15]<0.94 || o[1]<0.63
            if done[j,t]
                obs[j] = init!(streams[j],w)
                turns[j] = rand(streams[j],0:PERIOD-1)
            end
        end
    end
    for j in 1:N
        features!(batch.lastx,j,obs[j],turns[j])
    end
end

function advantages(reward,done,values)
    # Both training cutoffs end the local return. A rollout buffer boundary
    # alone does not end the return and bootstraps from the last observation.
    N,H = size(reward)
    adv = similar(reward)
    for j in 1:N
        gae = 0f0
        for t in H:-1:1
            cont = done[j,t] ? 0f0 : 0.98f0
            gae = reward[j,t]-values[j,t]+cont*(values[j,t+1]+0.95f0*gae)
            adv[j,t] = gae
        end
    end
    target = vec(adv .+ view(values,:,1:H))
    adv .-= sum(adv)/length(adv)
    adv ./= sqrt(sum(abs2,adv)/length(adv)+1f-8)
    adv,target
end

# Destructively replace the new mean with the gradient of the negative
# clipped objective. Likelihoods are for the Gaussian sample z before the
# deterministic PD feedback and actuator clamp, including at saturation.
function policy_gradient!(g,z,mu,ids,sigma,adv)
    mb = length(ids)
    g .-= z[:,ids]
    for (j,id) in enumerate(ids)
        lograt = 0f0
        for i in 1:6
            lograt += (mu[i,id]-z[i,id])^2-g[i,j]^2
        end
        ratio = exp(clamp(lograt/(2sigma^2),-10f0,10f0))
        A = adv[id]
        clipped = A>0 && ratio>1.2 || A<0 && ratio<0.8
        s = clipped ? 0f0 : ratio*A/(mb*sigma^2)
        for i in 1:6
            g[i,j] *= s
        end
    end
end

function optimize!(p,v,po,vo,batch,lr,sigma,rng,mb)
    (;x,z,mu,reward,done,lastx) = batch
    N,H = size(reward)
    B = N*H
    predictions = first(forward(v,hcat(x,lastx)))
    values = reshape(sum(reshape(predictions,2,:),dims=1),N,H+1).*0.5f0
    adv,target = advantages(reward,done,values)
    kl = 0f0
    stop = false
    for _ in 1:4
        idx = randperm(rng,B)
        for u in 1:mb:B
            ids = idx[u:u+mb-1]
            cols = vec([2id-i for i in 1:-1:0,id in ids])
            xx = x[:,cols]
            y,a,b = forward(v,xx)
            reshape(y,2,mb) .-= transpose(target[ids])
            apply!(v,vo,back(v,xx,a,b,y./(2mb)),0.001f0)
            stop && continue
            y,a,b = forward(p,xx)
            g = reshape(y,6,mb)
            kl = sum(abs2,g.-mu[:,ids])/(2mb*sigma^2)
            if kl>0.045f0
                stop = true
                continue
            end
            policy_gradient!(g,z,mu,ids,sigma,adv)
            apply!(p,po,back(p,xx,a,b,y),lr)
        end
    end
    rate = clamp(lr*(kl>0.032 ? 0.88f0 : kl<0.016 ? 1.10f0 : 1f0),0.000015f0,0.003f0)
    rate,kl
end

"""
    train(; seed=42, iterations=420, envs=16, horizon=64, minibatch=256, callback)

Train a fresh actor and critic. Each iteration consumes envs*horizon actual
decisions. callback(actor, stats) receives the live actor initially and after
each update. Save or copy it within the callback to retain a checkpoint.
"""
function train(;seed::Int=42,iterations::Int=420,envs::Int=16,horizon::Int=64,
               minibatch::Int=256,callback=(p,s)->nothing)
    N,H = envs,horizon
    B = N*H
    seed>=0 && min(iterations,N,H,minibatch)>0 && B%minibatch==0 ||
        throw(ArgumentError("Expected positive counts, divisible minibatch and nonnegative seed"))
    rng = Xoshiro(seed)
    streams = [Xoshiro(1000+seed+j) for j in 1:N]
    p,v = Net(rng,3),Net(rng,1)
    po,vo = Adam(p),Adam(v)
    callback(p,(;iteration=0,decisions=0))
    worlds = World[]
    try
        for _ in 1:N
            push!(worlds,World(ControlTask("walker-walk");seed=1000))
        end
        obs = [init!(rng,w) for w in worlds]
        turns = rand(rng,0:PERIOD-1,N)
        batch = (x=zeros(F,32,2B),z=zeros(F,6,B),mu=zeros(F,6,B),reward=zeros(F,N,H),
                 done=fill(false,N,H),lastx=zeros(F,32,2N))
        lr = 0.001f0
        for it in 1:iterations
            progress = (it-1)/iterations
            sigma = F(0.06+0.155*max(0,1-1.15*progress)^1.4)
            noise = randn(rng,F,6,B)
            collect_batch!(batch,p,worlds,obs,turns,streams,noise,sigma)
            lr,kl = optimize!(p,v,po,vo,batch,lr,sigma,rng,minibatch)
            mean_reward = sum(batch.reward)/B
            all(isfinite,(mean_reward,lr,kl)) || error("Nonfinite batch at iteration $it")
            callback(p,(;iteration=it,decisions=it*B,mean_reward,lr,kl,sigma))
        end
    finally
        foreach(close,worlds)
    end
    p
end
