"""CPU training entry point for PPO-MA and DAgger-MA."""
module RPLTrain
using RPL, JSON3, LinearAlgebra, Random, Serialization, Statistics

const USAGE = """
julia --project=. scripts/train.jl TASK RPL_ROOT NEW_OUT [--name=value ...]
TASK is stones, stairs, slopes or distill.
Options: --iterations=1 --steps=24 --epochs=5 --minibatches=4 --seed=1
         --init=random|official --difficulty=0.2|auto --fast=false --randomize=true
         --resume=TRAINER.jls --teachers=DIR --save-every=100 --copies=1
         --fresh-episodes=false
Only load trusted Julia checkpoints. --resume continues simulation episodes
and RNG streams when present. --fresh-episodes=true starts new episodes.
--teachers expects stones/stairs/slopes subfolders.
"""

function arguments(args)
    length(args) >= 3 || error(USAGE)
    task,root,out = args[1:3]
    task in ("stones","stairs","slopes","distill") || error(USAGE)
    opts = Dict{String,String}()
    for opt in args[4:end]
        pair = split(opt,'=';limit=2)
        length(pair)==2 && startswith(opt,"--") && !isempty(pair[2]) || error(USAGE)
        key = pair[1][3:end]
        haskey(opts,key) && error("duplicate option $key")
        opts[key]=pair[2]
    end
    provided = Tuple(Symbol(replace(k,"-"=>"_")) for k in sort(collect(keys(opts))))
    take(key,x) = parse(typeof(x),pop!(opts,key,string(x)))
    value = pop!(opts,"difficulty","0.2")
    difficulty = value=="auto" ? :auto : parse(Float64,value)
    positive(key,x) = (v=take(key,x); v>0 || error("$key must be positive"); v)
    cfg = (;task,root,out,iterations=positive("iterations",1),epochs=positive("epochs",5),
           steps=positive("steps",24),minibatches=positive("minibatches",4),seed=take("seed",1),
           init=pop!(opts,"init","random"),resume=pop!(opts,"resume",""),teachers=pop!(opts,"teachers",""),
           difficulty,provided,fast=take("fast",false),randomize=take("randomize",true),
           fresh_episodes=take("fresh-episodes",false),
           save_every=positive("save-every",100),copies=positive("copies",1))
    isempty(opts) || error("unknown options $(keys(opts))")
    cfg.init in ("random","official") && (difficulty===:auto || 0 <= difficulty <= 1) || error(USAGE)
    cfg.fresh_episodes && isempty(cfg.resume) && error("--fresh-episodes requires --resume")
    isempty(cfg.resume) || cfg.init=="random" || error("choose resume or initial weights")
    isempty(cfg.teachers) || task=="distill" || error("--teachers requires distill")
    (ispath(out) || islink(out)) && error("choose a new output directory")
    return cfg
end

function restore(path,task)
    checkpoint = deserialize(path)
    checkpoint.task == task || error("checkpoint is for $(checkpoint.task)")
    return checkpoint
end

function teachers(c)
    isempty(c.teachers) && return RPL.load_teachers(c.root)
    get_model(task) = restore(joinpath(c.teachers,task,"trainer.jls"),task).trainer.expert
    stairs = get_model("stairs")
    return (get_model("stones"),get_model("slopes"),stairs,stairs)
end

function setup(c,rng)
    !isempty(c.resume) && return restore(c.resume,c.task)
    files = RPL.checkpoint_paths(c.root)
    trainer = if c.task=="distill"
        RPL.DAgger(c.init=="official" ? RPL.load_student(files.holosoma) : RPL.random_student(rng))
    else
        id = Dict("stones"=>1,"stairs"=>3,"slopes"=>2)[c.task]
        RPL.ExpertPPO(c.init=="official" ? RPL.load_expert(files.teachers[id]) : RPL.random_expert(rng))
    end
    return (;task=c.task,iteration=0,trainer)
end

function update!(d::RPL.DAgger,models,envs,c,rng)
    b = RPL.dagger_rollout!(d.student,models,envs;steps=c.steps)
    stats = RPL.dagger_update!(d,b; epochs=c.epochs,minibatches=c.minibatches,rng)
    post = RPL.student_action(d.student,b.state,b.depth,b.velocity)
    return (;dones=count(b.dones),before=RPL._imitation(b.actions,b.labels),
            after=RPL._imitation(post,b.labels),stats)
end
function update!(p::RPL.ExpertPPO,models,envs,c,rng)
    b = RPL.expert_rollout!(p.expert,envs;steps=c.steps,rng)
    stats = RPL.expert_update!(p,b;epochs=c.epochs,minibatches=c.minibatches,rng)
    return (;dones=count(b.dones),mean_return_target=mean(b.returns),stats)
end

# One copy is a smoke batch with one tile per route. At five copies
# the student uses the upstream 7:3:5:5 split exactly.
function tiles(c)
    if c.task=="distill"
        n = 4c.copies
        stones = round(Int,0.35n)
        return [fill(:stepping_stones_columns,stones);fill(:slopes,2c.copies-stones);
                fill(:stairs_up,c.copies);fill(:stairs_down,c.copies)]
    end
    kinds = c.task=="stairs" ? [:stairs_up,:stairs_down] :
            c.task=="stones" ? [:stepping_stones_columns] : [:slope_up,:slope_down]
    return repeat(kinds,c.copies)
end

# These values determine the environment and random streams. A change
# requires a new episode. Update hyperparameters may change at any iteration.
const WORLD_OPTIONS = (:difficulty,:randomize,:fast,:copies,:seed)
const SAVED_OPTIONS = (WORLD_OPTIONS...,:steps,:epochs,:minibatches,:teachers)

function resumed_options(c,saved)
    opts = map(SAVED_OPTIONS) do k
        if k in c.provided
            k in WORLD_OPTIONS && c[k]!=saved[k] &&
                error("changing $k requires --fresh-episodes=true")
            return c[k]
        end
        return saved[k]
    end
    return merge(c,NamedTuple{SAVED_OPTIONS}(opts))
end

function checkpoint(c,iteration,trainer,envs,rng,path)
    settings = NamedTuple{SAVED_OPTIONS}(c)
    rollout = RPL.rollout_snapshot(envs,rng)
    mktempdir(c.out) do dir
        tmp = joinpath(dir,"checkpoint.jls")
        serialize(tmp,(;task=c.task,iteration,trainer,settings,rollout))
        mv(tmp,joinpath(c.out,path))
    end
end

function train(c)
    distill = c.task=="distill"
    rng = MersenneTwister(c.seed)
    start = setup(c,rng)
    continuing = hasproperty(start,:rollout) && !c.fresh_episodes
    if continuing
        c = resumed_options(c,start.settings)
    elseif !isempty(c.resume) && !c.fresh_episodes
        @warn "Legacy checkpoint has no simulator state. Starting new episodes."
    end
    kinds = tiles(c)
    c.minibatches <= c.steps*length(kinds) || error("more minibatches than samples")
    trainer = start.trainer
    models = distill ? teachers(c) : nothing
    folder = joinpath(c.root,"rpl_training","data","motions","g1","falcon_accad_all")
    archive = filter(p -> endswith(p,".npz"),readdir(folder;join=true))
    isempty(archive) && error("no ACCAD motions")
    envs = RPL.TrainingEnv[]
    try
        if continuing
            (;envs,rng) = RPL.restore_rollout(c.root,start.rollout;motions=archive)
            [e.sim.terrain.kind for e in envs]==kinds || error("unexpected terrain layout")
        else
            for kind in kinds
                push!(envs,RPL.TrainingEnv(c.root,kind; preset=distill ? :distill : :expert,
                      difficulty=c.difficulty,rng,fast=c.fast,randomize=c.randomize,
                      motions=archive))
            end
        end
        if isnothing(RPL.foot_forces(first(envs).sim))
            @warn "Foot forces unavailable on this MuJoCo build. Contact-dependent rewards are disabled."
        end
        mkpath(c.out)
        write(joinpath(c.out,"config.json"),JSON3.write((;c...,continued_rollout=continuing)))
        open(joinpath(c.out,"history.jsonl"),"w") do io
            for i in 1:c.iterations
                iteration = start.iteration+i
                stats = update!(trainer,models,envs,c,rng)
                terrain = c.difficulty === :auto ?
                    (;levels=[e.course.level for e in envs],highest=[e.course.highest for e in envs],
                     promotions=sum(e.course.promotions for e in envs),demotions=sum(e.course.demotions for e in envs)) : (;)
                line = JSON3.write((;iteration,stats...,terrain...))
                println(io,line)
                flush(io)
                println(line)
                if i==c.iterations || iteration%c.save_every==0
                    path = i==c.iterations ? "trainer.jls" : "trainer-$iteration.jls"
                    checkpoint(c,iteration,trainer,envs,rng,path)
                end
            end
        end
        if distill
            template = RPL.checkpoint_paths(c.root).holosoma
            RPL.export_student(joinpath(c.out,"student.onnx"),trainer.student,template)
        end
    finally
        foreach(close,envs)
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    BLAS.set_num_threads(1)
    ARGS==["--help"] ? print(USAGE) : train(arguments(ARGS))
end
end
