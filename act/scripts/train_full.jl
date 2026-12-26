# Full-size network. Keep epochs small for CPU smoke tests.
using BimanualACT,LinearAlgebra,Random
import JSON3,Serialization,SHA

demo_actions(i) = expert_actions(cube_pose(5999+i)[1:2]...)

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

function train_full(dir;epochs=1,demos=1,seed=17,lr=3f-6,beta=0.01f0,resume=false)
    epochs>0 && demos>0 || throw(ArgumentError("Expected positive epochs and demo count"))
    mkpath(dir)
    digest = SHA.SHA2_256_CTX()
    for i in 1:demos
        SHA.update!(digest,reinterpret(UInt8,vec(demo_actions(i))))
    end
    mujoco = BimanualACT.library()==BimanualACT.LIB ? "3.3.7" : "2.3.7"
    config = (;seed,demos,lr,beta,mujoco,data_sha=bytes2hex(SHA.digest!(digest)))
    path = joinpath(dir,"full.jls")
    if resume
        ckpt = Serialization.deserialize(path)
        ckpt.config == config || error("Full-size training configuration changed")
        (;policy,opt,rng,history) = ckpt
        policy.name == :random && opt.step == length(history) && opt.step > 0 &&
            opt.step % (3demos) == 0 && history[end].epoch == opt.step ÷ (3demos) ||
            error("Invalid or incomplete full-size epoch checkpoint")
    else
        policy = random_policy(seed)
        opt = ACTOptimizer()
        rng = Xoshiro(seed+1)
        history = NamedTuple[]
    end
    from = opt.step ÷ (3demos)
    from < epochs || error("Checkpoint already reached epoch $epochs")
    World() do env
        for epoch in from+1:epochs
            for i in randperm(rng,demos)
                for (j,r) in enumerate(examples(env,i))
                    noise = randn(rng,Float32,32)
                    grad = full_gradient(policy,r.rgb,r.q,r.chunk;noise,beta)
                    norm = apply_gradient!(policy,opt,grad.grad;lr)
                    # Re-evaluate the identical observation, sequence and noise draw.
                    after = objective(policy,r.rgb,r.q,r.chunk;noise)
                    row = (;epoch,demo=i,chunk=j,step=opt.step,l1=grad.l1,kl=grad.kl,
                            before=grad.total,after=after.l1+beta*after.kl,gradient_norm=norm)
                    push!(history,row)
                    println(row)
                    flush(stdout)
                end
            end
            mktempdir(dir) do tmp
                file = joinpath(tmp,"state.jls")
                Serialization.serialize(file,(;config,policy,opt,rng,history))
                mv(file,path;force=true)
            end
            open(joinpath(dir,"full.json"),"w") do io
                JSON3.pretty(io,(;config...,epoch,steps=opt.step,
                    parameters=sum(length,values(opt.m)),tensors=length(opt.m),history))
                println(io)
            end
        end
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    args = filter(!=("--resume"),ARGS)
    dir = isempty(args) ? joinpath(@__DIR__,"..","runs","full") : args[1]
    epochs = length(args)>1 ? parse(Int,args[2]) : 1
    demos = length(args)>2 ? parse(Int,args[3]) : 1
    train_full(dir;epochs,demos,resume="--resume" in ARGS)
end
