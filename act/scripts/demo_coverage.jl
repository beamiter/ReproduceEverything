# Compare demonstration grids on the same validation coordinates and live RGB resets.
module DemoCoverage
using BimanualACT, LinearAlgebra
import JSON3, SHA, ZipArchives
include("learning_curve.jl")

const GRIDS = [3,4,5,6,8,14]
const SEED = 7
const UPDATES = 120
const VALIDATION = 64

function settings(grids,start,n)
    LearningCurve.check_settings(grids,start,n)
    all(g -> 2 <= g <= 16,grids) || throw(ArgumentError("Expected grid widths from 2 to 16"))
    n >= 2 || throw(ArgumentError("Need at least two resets to compare coverage"))
    nothing
end

# The demonstration grid includes both ends of each axis. Distance is measured
# from the true reset position only after planning; it is never an input.
function nearest_m(x,y,grid)
    0 <= x <= 0.2 && 0.4 <= y <= 0.6 && grid >= 2 || throw(ArgumentError("Invalid grid point"))
    pitch = 0.2/(grid-1)
    hypot(rem(x,pitch,RoundNearest),rem(y-0.4,pitch,RoundNearest))
end

function policies(data; updates=UPDATES)
    updates > 0 || throw(ArgumentError("Expected positive number of Adam updates"))
    m = ScratchACT(5,300;width=32,heads=2,latent=4,patch=30,seed=SEED,skip=false,residual_scale=1)
    random_readout = LearningCurve.variants(m,data).readout
    # One full batch per update, regardless of grid size. Preserve the schedule
    # shape and zero-latent deployment of train.jl, not its mini-batch count.
    for t in 1:updates
        lr = 0.002 * (0.05 + 0.95*cospi(t/(2updates))^2)
        latent_scale = max(0,1-t/(0.55updates))
        train_epoch!(m,data.X,data.Y;batch_size=size(data.X,2),lr,beta=0.001,latent_scale,loss=:mse)
    end
    m.step == updates || error("Inconsistent update budget")
    trained = LearningCurve.variants(m,data)
    (;random_readout,adam_raw=trained.raw,adam_readout=trained.readout)
end

function summarize(rows)
    # Split by rank, not by outcome. The seed breaks any distance tie.
    length(rows) >= 2 && allunique(r.seed for r in rows) || error("Missing or repeated resets")
    all(r -> isfinite(r.nearest_m) && r.nearest_m >= 0, rows) || error("Invalid distance")
    ranked = sort(rows; by=r -> (r.nearest_m,r.seed))
    k = length(rows)÷2
    holds(rs) = count(r -> r.left_hold,rs)
    (;success=count(r -> r.success,rows),left_hold=holds(rows),
      near_hold=holds(ranked[1:k]),far_hold=holds(ranked[k+1:end]))
end

function assess(env,dir,p,grid,seeds)
    mkdir(dir)
    rows = NamedTuple[]
    ZipArchives.ZipWriter(joinpath(dir,"trajectories.zip")) do zip
        for seed in seeds
            r = rollout(env,p,seed)
            q = first(r.poses)
            q[17:23] == cube_pose(seed) && r.summary.steps == length(r.rewards) == 300 ||
                error("Incomplete or mismatched trial at $seed")
            x,y = q[17],q[18]
            push!(rows,(;r.summary...,x,y,nearest_m=nearest_m(x,y,grid),end_reward=last(r.rewards)))
            mat = LearningCurve.trace(r)
            all(isfinite,mat) || error("Nonfinite trajectory at $seed")
            ZipArchives.zip_newfile(zip,LearningCurve.entry("scratch",seed);compress=true)
            write(zip,mat)
        end
    end
    open(joinpath(dir,"evaluation.json"),"w") do io
        JSON3.pretty(io,rows)
    end
    rows
end

function check_split(data,seeds,validation)
    data.validX == validation.validX && data.validY == validation.validY ||
        error("Unexpected validation split")
    # Compare the five Float32 features actually presented to the decoder.
    seen = Set(Tuple(x) for x in eachcol(data.X))
    for x in eachcol(data.validX)
        Tuple(x) in seen && error("Training/validation overlap")
        push!(seen,Tuple(x))
    end
    for seed in seeds
        x,y = cube_pose(seed)
        key = Tuple(BimanualACT.handoff_features(x,y))
        key in seen && error("Evaluation position reused at seed $seed")
        push!(seen,key)
    end
    nothing
end

function compare_grid(env,dir,grid,seeds,validation)
    data = demonstrations(grid,VALIDATION;seed=SEED)
    check_split(data,seeds,validation)
    models = policies(data)
    base = mkdir(joinpath(dir,"grid-$grid"))
    results = map(keys(models)) do key
        p = models[key]
        metrics = prediction_mae(p,data.validX,data.validY)
        rows = assess(env,joinpath(base,String(key)),p,grid,seeds)
        (;rows,metrics=(;valid_mae=metrics,summarize(rows)...))
    end
    scores = NamedTuple{keys(models)}(map(x -> x.metrics,results))
    random,raw,trained = map(x -> x.rows,results)
    distances = [r.nearest_m for r in random]
    # LearningCurve reports the comparator in its "raw" field. The common
    # destination ("readout") is the calibrated Adam model in both contrasts.
    paired = (;readout=LearningCurve.transitions(raw,trained,:left_hold),
              adam=LearningCurve.transitions(random,trained,:left_hold))
    (;grid,examples=grid^2,mean_nearest_m=sum(distances)/length(distances),
      max_nearest_m=maximum(distances),scores,paired)
end

function experiment(dir;grids=GRIDS,start=14000,n=16)
    settings(grids,start,n)
    LearningCurve.new_directory(dir)
    validation = demonstrations(2,VALIDATION;seed=SEED)
    validation_sha256 = bytes2hex(SHA.sha256(reinterpret(UInt8,vec(validation.validY))))
    runs = World() do env
        map(grids) do grid
            r = compare_grid(env,dir,grid,start:start+n-1,validation)
            println(r)
            flush(stdout)
            r
        end
    end
    report = (;start,n,seed=SEED,validation=VALIDATION,validation_sha256,
              full_batch_updates=UPDATES,ridge=1e-5,runs)
    open(joinpath(dir,"coverage.json"),"w") do io
        JSON3.pretty(io,report)
        println(io)
    end
    report
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    1 <= length(ARGS) <= 4 || error("Usage: demo_coverage.jl NEW_OUTPUT [GRIDS [START [COUNT]]]")
    grids = length(ARGS)>1 ? parse.(Int,split(ARGS[2],',')) : GRIDS
    start = length(ARGS)>2 ? parse(Int,ARGS[3]) : 14000
    n = length(ARGS)>3 ? parse(Int,ARGS[4]) : 16
    experiment(first(ARGS);grids,start,n)
end
end
