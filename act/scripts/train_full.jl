# Full-size network. Keep epochs small for CPU smoke tests.
using BimanualACT,LinearAlgebra,Random
import JSON3,Serialization,SHA

demo_actions(i) = expert_actions(cube_pose(5999+i)[1:2]...)

function demonstration_sha(demos)
    digest = SHA.SHA2_256_CTX()
    for i in 1:demos
        SHA.update!(digest,reinterpret(UInt8,vec(demo_actions(i))))
    end
    bytes2hex(SHA.digest!(digest))
end

function examples(env,i)
    q = reset!(env,5999+i)
    actions = demo_actions(i)
    samples = NamedTuple[]
    for i in (1,101,201)
        rgb = camera(env)
        chunk = actions[:,i:i+99]
        push!(samples,(;q,rgb,chunk))
        foreach(a->step!(env,a),eachcol(chunk))
        q = state(env)
    end
    samples
end

# Estimate the scaling only from the training demonstrations. Some joint
# channels are constant across phase boundaries and need a variance floor.
function fit_statistics(samples)
    function stats(x)
        μ = vec(sum(Float64,x,dims=2) ./ size(x,2))
        σ = sqrt.(vec(sum(abs2,x .- μ,dims=2)) ./ size(x,2))
        Float32.(μ), Float32.(max.(σ,0.02))
    end
    action_mean,action_std = stats(reduce(hcat,[s.chunk for s in samples]))
    state_mean,state_std = stats(reduce(hcat,[s.q for s in samples]))
    (;action_mean,action_std,state_mean,state_std)
end

function validation_error(policy,samples,epoch)
    errors = map(samples) do r
        diff = plan(policy,r.rgb,r.q) .- r.chunk
        sum(abs,diff)/length(diff)
    end
    row = (;epoch,mae=sum(errors)/length(errors),phase_mae=[
        sum(errors[i:3:end])/(length(errors)÷3) for i in 1:3])
    println(row)
    flush(stdout)
    row
end

function train_full(dir;epochs=1,demos=1,seed=17,lr=3f-6,beta=0.01f0,resume=false,
                    normalized=false,validation=3)
    epochs>0 && demos>0 || throw(ArgumentError("Expected positive epochs and demo count"))
    normalized && !(1<=demos<=1000 && 1<=validation<=1000) && error("Split size out of range")
    mkpath(dir)
    mujoco = BimanualACT.library()==BimanualACT.LIB ? "3.3.7" : "2.3.7"
    config = (;seed,demos,lr,beta,mujoco,data_sha=demonstration_sha(demos))
    train = heldout = nothing
    metrics = NamedTuple[]
    if normalized
        train,heldout = World() do env
            reduce(vcat,[examples(env,i) for i in 1:demos]),
            reduce(vcat,[examples(env,1000+i) for i in 1:validation])
        end
        config = (;config...,normalized,validation)
    end
    path = joinpath(dir,"full.jls")
    if resume
        ckpt = Serialization.deserialize(path)
        ckpt.config == config || error("Full-size training configuration changed")
        (;policy,opt,rng,history) = ckpt
        normalized && (metrics=ckpt.metrics)
        policy.name == :random && opt.step == length(history) && opt.step > 0 &&
            opt.step % (3demos) == 0 && history[end].epoch == opt.step ÷ (3demos) ||
            error("Invalid or incomplete full-size epoch checkpoint")
    else
        policy = normalized ? random_policy(seed;fit_statistics(train)...) : random_policy(seed)
        normalized && push!(metrics,validation_error(policy,heldout,0))
        opt = ACTOptimizer()
        rng = Xoshiro(seed+1)
        history = NamedTuple[]
    end
    from = opt.step ÷ (3demos)
    from < epochs || error("Checkpoint already reached epoch $epochs")
    World() do env
        for epoch in from+1:epochs
            # The original smoke test keeps each demonstration in order.
            # In the normalized run independently shuffle all three phases.
            order = normalized ? randperm(rng,3demos) :
                [3(i-1)+j for i in randperm(rng,demos) for j in 1:3]
            for k in order
                i,j = cld(k,3), mod1(k,3)
                if normalized
                    r = train[k]
                else
                    j==1 && (train=examples(env,i))
                    r = train[j]
                end
                noise = randn(rng,Float32,32)
                grad = full_gradient(policy,r.rgb,r.q,r.chunk;noise,beta)
                norm = apply_gradient!(policy,opt,grad.grad;lr)
                row = (;epoch,demo=i,chunk=j,step=opt.step,l1=grad.l1,kl=grad.kl,
                        before=grad.total,gradient_norm=norm)
                if !normalized
                    after = objective(policy,r.rgb,r.q,r.chunk;noise)
                    row = (;row...,after=after.l1+beta*after.kl)
                end
                push!(history,row)
                println(row)
                flush(stdout)
            end
            normalized && push!(metrics,validation_error(policy,heldout,epoch))
            mktempdir(dir) do tmp
                file = joinpath(tmp,"state.jls")
                Serialization.serialize(file,(;config,policy,opt,rng,history,metrics))
                mv(file,path;force=true)
            end
            open(joinpath(dir,"full.json"),"w") do io
                JSON3.pretty(io,(;config...,epoch,steps=opt.step,
                    parameters=sum(length,values(opt.m)),tensors=length(opt.m),history,metrics))
                println(io)
            end
        end
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    args = filter(x->x ∉ ("--resume","--normalized"),ARGS)
    dir = isempty(args) ? joinpath(@__DIR__,"..","runs","full") : args[1]
    epochs = length(args)>1 ? parse(Int,args[2]) : 1
    demos = length(args)>2 ? parse(Int,args[3]) : 1
    normalized = "--normalized" in ARGS
    train_full(dir;epochs,demos,resume="--resume" in ARGS,normalized,
               lr=normalized ? 1f-5 : 3f-6, beta=normalized ? 0.001f0 : 0.01f0)
end
