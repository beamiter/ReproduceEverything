# Run from tdmpc2/ after scripts/setup.jl --sim-only.
using TDMPC2, LinearAlgebra, JSON3
BLAS.set_num_threads(1)
const SW = ScratchWalk
const DEV = 101:116
const PRIMARY = [1:5;501:515]
const FRESH = 601:700

# Use the same stability, distance and lead-change thresholds as the independent
# Python evaluation. Steps t refer to samples at t+1, including reset at index 1.
function gait_window(ep,start)
    stable = changes = previous = 0
    for t in start+1:500
        o,p = ep.observations[t+1],ep.poses[t+1]
        if o[15]<1 || o[1]<0.75
            previous = 0
            continue
        end
        stable += 1
        gap = (p[16]+p[18]-p[31]-p[33])/2
        if abs(gap)>=0.10
            front = gap>0 ? 1 : -1
            changes += front == -previous
            previous = front
        end
    end
    x(p) = (p[1]+p[3])/2
    seconds = 0.05*(500-start)
    speed = (x(ep.poses[end])-x(ep.poses[start+1]))/seconds
    stable>=0.95*(500-start) && changes>=seconds && speed>=0.5
end

function walking(ep)
    down = 0
    for t in 61:500
        o = ep.observations[t+1]
        down = o[15]<0.8 || o[1]<0.5 ? down+1 : 0
        down>=5 && return false
    end
    last = ep.observations[end]
    last[15]>=1 && last[1]>=0.75 && gait_window(ep,60) && gait_window(ep,400)
end

function develop(p,iteration)
    trials = map(DEV) do seed
        ep = SW.rollout(p;seed)
        (;seed,score=ep.score,success=walking(ep))
    end
    (;iteration,success=count(t->t.success,trials),score=sum(t->t.score,trials)/length(DEV),trials)
end

function train(dir,iterations,seed)
    iterations>0 && seed>=0 || error("Invalid training length or seed")
    mkpath(dir)
    rise = SW.Rise.train()
    best = (-1,-Inf)
    open(joinpath(dir,"history.jsonl"),"w") do log
        function save(net,s)
            p = SW.Policy(net,rise)
            i = s.iteration
            if i==0
                SW.save_policy(joinpath(dir,"initial.walk"),SW.Policy(net))
                return
            end
            i%10==0 || i==iterations || return
            dev = nothing
            if i%50==0 || i==iterations
                SW.save_policy(joinpath(dir,"checkpoints","$i.walk"),p)
                dev = develop(p,i)
                key = (dev.success,dev.score)
                if key>best
                    best = key
                    SW.save_policy(joinpath(dir,"trained.walk"),p)
                end
                println("dev ",dev.success,"/",length(DEV)," mean=",round(dev.score;digits=2))
            end
            println(log,JSON3.write((;seed,iterations,s...,dev)))
            flush(log)
            println(s)
            flush(stdout)
        end
        SW.train(;seed,iterations,callback=save)
    end
end

function evaluate(models,dir,split)
    seeds = split=="primary" ? PRIMARY : split=="fresh" ? FRESH : error("Expected primary or fresh")
    for name in ("initial","trained")
        p = SW.load_policy(joinpath(models,"$name.walk"))
        output = mkpath(joinpath(dir,name))
        results = map(seeds) do seed
            ep = SW.rollout(p;seed,model=name)
            write(joinpath(output,"$seed.json"),JSON3.write(ep))
            (;score=ep.score,success=walking(ep))
        end
        println(name," ",split," success=",count(t->t.success,results),"/",length(results),
                " mean=",sum(t->t.score,results)/length(results))
    end
end

# Keep launch, clock, PD reference and initial pose identical to the final
# policy. Check the common trajectory prefix through the last get-up action.
function ablate(models,dir)
    trained = SW.load_policy(joinpath(models,"trained.walk"))
    initial = SW.load_policy(joinpath(models,"initial.walk"))
    pd = deepcopy(initial.gait)
    foreach(x->fill!(x,0),SW.arrays(pd))
    for (name,net) in (("pd",pd),("random",initial.gait))
        output = mkpath(joinpath(dir,name))
        p = SW.Policy(net,trained.rise)
        SW.save_policy(joinpath(dir,"$name.walk"),p)
        for seed in PRIMARY
            ref = JSON3.read(read(joinpath(dir,"trained","$seed.json")))
            ep = SW.rollout(p;seed,model=name)
            state = SW.State()
            for i in 1:500
                o = ep.observations[i]
                a = SW.Rise.action!(state,p.rise,o,i-1,(_,j)->nothing)
                isnothing(a) && break
                o==ref.observations[i] && ep.actions[i]==ref.actions[i] &&
                    ep.observations[i+1]==ref.observations[i+1] ||
                    error("Get-up mismatch at step $i in seed $seed")
            end
            write(joinpath(output,"$seed.json"),JSON3.write(ep))
        end
    end
end

function main(args)
    if get(args,1,"")=="train"
        train(get(args,2,"runs/scratch"),parse(Int,get(args,3,"420")),parse(Int,get(args,4,"42")))
    elseif get(args,1,"")=="eval"
        split = get(args,4,"primary")
        evaluate(get(args,2,"results/scratch"),get(args,3,"runs/scratch-$split"),split)
    elseif get(args,1,"")=="ablate"
        ablate(get(args,2,"results/scratch"),get(args,3,"runs/scratch-primary"))
    else
        error("Use train [output iterations seed], eval [models output primary|fresh] or ablate [models output]")
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && main(ARGS)
