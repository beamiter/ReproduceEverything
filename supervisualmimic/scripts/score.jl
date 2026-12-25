# julia -t 2 --project=. scripts/score.jl php5 official runs/php5-score 8
# Or replace official with a trusted vision.jls or a run containing snapshots/N/vision.jls.
using SuperVisualMimic, JSON3, SHA, Serialization, LinearAlgebra
using Statistics: mean

function score_inputs(source)
    # Iteration zero denotes a standalone export with no training step metadata.
    source == "official" && return [(0,joinpath(SuperVisualMimic.asset_root(),"policy.f32.onnx"))]
    isfile(source) && return [(0,source)]
    folder = joinpath(source,"snapshots")
    isdir(folder) || throw(ArgumentError("expected official, vision.jls or a run with snapshots"))
    paths = Tuple{Int,String}[]
    for name in readdir(folder)
        occursin(r"^[1-9][0-9]*$",name) || continue
        path = joinpath(folder,name,"vision.jls")
        isfile(path) || throw(ArgumentError("missing policy $path"))
        push!(paths,(parse(Int,name),path))
    end
    isempty(paths) && throw(ArgumentError("no numbered snapshots in $folder"))
    sort!(paths)
end

function score_stats(results)
    isempty(results) && throw(ArgumentError("no clips to score"))
    # torch.median uses the lower of the two central elements for even length.
    middle(key) = sort([getproperty(r,key) for r in results])[cld(length(results),2)]
    stats = (; clips=length(results), steps=sum(r.steps for r in results),
       clips_with_obstacles=count(r->r.obstacles>0,results),
       crossed_all=count(r->r.crossed_all,results),
       crossed_all_on_feet=count(r->r.crossed_all_on_feet,results),
       failed=count(r->r.failed,results), unfinished=count(r->!r.finished,results),
       strayed=count(r->r.strayed,results), lost=count(r->r.lost,results),
       recovered=count(r->r.recovered,results), mean_on_course=mean(r.on_course for r in results),
       median_distance=middle(:reference_distance), median_heading_error=middle(:heading_error),
       median_velocity_error=middle(:velocity_error))
    hasproperty(first(results),:joint_error) || return stats
    (;stats..., mean_body_global_error=mean(r.body_global_error for r in results),
      mean_body_local_error=mean(r.body_local_error for r in results),
      mean_joint_error=mean(r.joint_error for r in results))
end

function summarize_scores(pairs)
    isempty(pairs) && throw(ArgumentError("no paired scores"))
    rows = sort(collect(pairs);by=r->r.iteration)
    allunique(r.iteration for r in rows) || throw(ArgumentError("duplicate snapshots"))
    snapshots = [(;r.iteration,r.clock,r.commander,mean=(r.clock+r.commander)/2) for r in rows]
    final = snapshots[max(1,end-3):end]
    (; score="crossed_all_on_feet", snapshots, final=mean(r.mean for r in final),
       final_over=[r.iteration for r in final])
end

function score_mode(policy,tables,paths,variant,mode,seed,tracking)
    jobs = Channel{Int}(length(paths))
    foreach(i->put!(jobs,i),eachindex(paths))
    close(jobs)
    results = Vector{NamedTuple}(undef,length(paths))
    # One mutable simulator and one sensor history per worker. Preserve the
    # lexical input order on disk, independent of the completion order.
    @sync for _ in 1:min(Threads.nthreads(),length(paths))
        Threads.@spawn begin
            p = Player(;policy)
            try
                for i in jobs
                    clip = load_clip(paths[i],p.sim.meta;variant)
                    results[i] = diagnose!(p,tables,clip;mode,seed,tracking)
                end
            finally
                close(p)
            end
        end
    end
    results
end

function _write_score(path,data)
    mktemp(dirname(abspath(path))) do file,io
        println(io,JSON3.write(data))
        close(io)
        Base.Filesystem.rename(file,path)
    end
end

function score_run(set, source, output; variant=8, prefix="", seed=1, tracking=false)
    variant in (8,9) || throw(ArgumentError("scoring requires held-out variant 8 or 9"))
    folder = Dict("php5"=>"php_g1_npz_split","parkour16"=>"php_stage6_split")[set]
    dir = joinpath(SuperVisualMimic.asset_root(),folder,"test")
    isdir(dir) || error("run scripts/download.jl $set first")
    paths = filter(p->endswith(p,".npz") && startswith(basename(p),prefix),readdir(dir;join=true))
    isempty(paths) && throw(ArgumentError("empty test selection"))
    tables = load_tables()
    runs = score_inputs(source)
    mkpath(output)
    manifest = training_manifest(paths)
    dataset = bytes2hex(sha256(JSON3.write(manifest)))
    settings = (;set,variant,seed,prefix,dataset,clips=length(paths))
    rows = NamedTuple[]
    obstacles = nothing
    for (iteration,file) in runs
        policy, policy_sha256 = if source == "official"
            load_policy(file), SuperVisualMimic._POLICY_DIGEST
        else
            # The trainer can atomically replace vision.jls between open calls.
            open(file) do io
                model = deserialize(io)
                model, bytes2hex(sha256(seekstart(io)))
            end
        end
        policy isa SuperVisualMimic.VisionPolicy || error("expected a vision policy at $file")
        scores = map((:clock,:commander)) do mode
            results = score_mode(policy,tables,paths,variant,mode,seed,tracking)
            stats = score_stats(results)
            if isnothing(obstacles)
                obstacles = stats.clips_with_obstacles
            elseif obstacles != stats.clips_with_obstacles
                error("obstacle set changed between trials")
            end
            meta = (;settings...,iteration,policy_sha256,mode,tracking)
            report = (;meta...,stats...,per_clip=Dict(r.name=>r for r in results))
            _write_score(joinpath(output,"it$(iteration)_$(mode).json"),report)
            println(JSON3.write((;iteration,mode,stats...)))
            flush(stdout)
            stats.crossed_all_on_feet
        end
        push!(rows,(;iteration,clock=scores[1],commander=scores[2]))
    end
    summary = (;settings...,tracking,clips_with_obstacles=obstacles,summarize_scores(rows)...)
    _write_score(joinpath(output,"summary.json"),summary)
    println(JSON3.write(summary))
    summary
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 6 || error("usage: score.jl [set source output variant prefix seed]")
    BLAS.set_num_threads(1)
    tracking = get(ENV,"SVM_TRACKING","0")
    tracking in ("0","1") || error("SVM_TRACKING must be 0 or 1")
    score_run(get(ARGS,1,"php5"),get(ARGS,2,"official"),get(ARGS,3,"runs/scores");
              tracking=tracking=="1",variant=parse(Int,get(ARGS,4,"8")),prefix=get(ARGS,5,""),seed=parse(Int,get(ARGS,6,"1")))
end
