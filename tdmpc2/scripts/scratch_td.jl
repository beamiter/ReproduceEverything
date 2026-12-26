# Self-generated replay for the compact TD-MPC2 learner. All trajectories
# come from this project's scratch controller and execute one control at a time.
using TDMPC2, Random, LinearAlgebra, JSON3, SHA
include("scratch_walk.jl")
const WALK_TASK = ControlTask("walker-walk")

# Replace the two foot cosines by the clock and scale velocities. A gait .tdm
# predicts residuals, so its inference must also apply these transformations.
function gait_input(o,t)
    x = Float32.(o)
    x[7],x[13] = sincospi(2t/SW.PERIOD)
    for k in (1,3,5,9,11)
        x[k] -= 0.9f0
    end
    x[15] = 3*(o[15]-1.2)
    x[16] *= 0.5f0
    x[17] = 0.5*(o[17]-1)
    x[18] *= 0.25f0
    x[19:24] .*= 0.12f0
    x
end

function collect_gait!(s,p)
    w = World(WALK_TASK;seed=1000)
    rng = Xoshiro(123)
    try
        for i in 1:144
            # Cover both sustained motion and the critical first strides.
            if i%3==0
                o = SW.init!(rng,w)
                t = rand(rng,0:13)
                n = 64
            else
                o = reset!(w;seed=2400+i)
                st = SW.State()
                while true
                    u = SW.Rise.action!(st,p.rise,o,w.steps,(_,j)->nothing)
                    isnothing(u) && break
                    o,_ = step!(w,u)
                end
                t = SW.Rise.PHASE[st.pose]
                n = 22
            end
            x = zeros(Float32,24,n+1)
            a = zeros(Float32,6,n)
            r = zeros(n)
            x[:,1] .= gait_input(o,t)
            for j in 1:n
                f = zeros(Float32,32,2)
                SW.features!(f,1,o,t)
                z = vec(first(SW.forward(p.gait,f)))
                a[:,j] .= clamp.(z .+ 0.036f0.*randn(rng,Float32,6),-1,1)
                o,r[j] = step!(w,SW.control(o,view(a,:,j),t))
                t += 1
                x[:,j+1] .= gait_input(o,t)
                if o[15]<0.95 || o[1]<0.63 || j==n
                    j>=3 && record!(s.replay,x[:,1:j+1],a[:,1:j],r[1:j];terminal=j<n)
                    break
                end
            end
        end
    finally
        close(w)
    end
end

function train_gait(source,dir)
    p = SW.load_policy(source)
    s = Trainer(WALK_TASK;seed=875,capacity=144,bc=100,lr=0.0008,discount=0.95)
    collect_gait!(s,p)
    mkpath(dir)
    JSON3.write(joinpath(dir,"rise.json"),p.rise.params)
    println("replay transitions=",length(s.replay))
    for i in 1:1000
        stats = TDMPC2.replay_update!(s,32,3)
        if i%500==0
            save_policy(joinpath(dir,"$i.tdm"),s.learner)
            println("updates=",i," bc=",stats.bc)
        end
    end
end

function td_action(m,o,t)
    z = encode(m,WALK_TASK,gait_input(o,t))
    SW.control(o,vec(prior(m,WALK_TASK,z)),t)
end

# No PPO policy is loaded at deployment. Only the fitted launch sequence
# and the encoder and actor in the .tdm are used.
function td_trial(rise,m,seed)
    w = World(WALK_TASK;seed)
    try
        observations,poses = [observe(w)],[pose(w)]
        actions = Vector{Float64}[]
        rewards = Float64[]
        state = SW.State()
        for t in 0:499
            a = SW.Rise.action!(state,rise,observations[end],t,(o,j)->td_action(m,o,j))
            o,r = step!(w,a)
            push!(actions,a)
            push!(observations,o)
            push!(rewards,r)
            push!(poses,pose(w))
        end
        (;model="scratch_td",task=w.task.name,seed,steps=w.steps,mode="residual_prior",
          score=sum(rewards),observations,poses,actions,rewards)
    finally
        close(w)
    end
end

getrise(dir) = SW.Rise.Policy(JSON3.read(read(joinpath(dir,"rise.json"))))

function select_gait(dir)
    rise = getrise(dir)
    rows = map(500:500:1000) do updates
        file = joinpath(dir,"$updates.tdm")
        m = load_policy(file)
        trials = map(DEV) do seed
            ep = td_trial(rise,m,seed)
            (;seed,score=ep.score,success=walking(ep))
        end
        score = sum(t->t.score,trials)/length(trials)
        success = count(t->t.success,trials)
        println(updates," dev ",success,"/",length(trials)," score=",score)
        flush(stdout)
        (;updates,success,score,trials,sha256=bytes2hex(open(SHA.sha256,file)))
    end
    best = argmax(row->(row.success,row.score),rows)
    cp(joinpath(dir,"$(best.updates).tdm"),joinpath(dir,"gait.tdm");force=true)
    JSON3.write(joinpath(dir,"selection.json"),(;selected=best.updates,rows))
end

function assess_gait(dir,out,split="primary")
    seeds = split=="primary" ? PRIMARY : split=="fresh" ? FRESH : error("Expected primary or fresh")
    rise = getrise(dir)
    m = load_policy(joinpath(dir,"gait.tdm"))
    mkpath(out)
    results = map(seeds) do seed
        ep = td_trial(rise,m,seed)
        JSON3.write(joinpath(out,"$seed.json"),ep)
        (;seed,score=ep.score,success=walking(ep))
    end
    println(split," ",count(t->t.success,results),"/",length(results)," mean=",
            sum(t->t.score,results)/length(results))
end

function td_main(args)
    if length(args)==3 && args[1]=="train"
        train_gait(args[2],args[3])
        select_gait(args[3])
    elseif length(args) in (3,4) && args[1]=="eval"
        assess_gait(args[2],args[3],get(args,4,"primary"))
    else
        error("Use train <scratch .walk> <dir> or eval <dir> <output> [primary|fresh]")
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && td_main(ARGS)
