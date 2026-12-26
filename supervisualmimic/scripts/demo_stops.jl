# Replay just the six falls in the published baseline. The deployment
# controller sees the current command and sensors, never the trial record.
include("balance_stops.jl")

function demo_stops(file,clips=joinpath(BalanceSVM.asset_root(),"php_g1_npz_split","test"))
    path = joinpath(@__DIR__,"..","results","balance","stops","previous-known.json")
    baseline = JSON3.read(read(path))
    failures = filter(r->!isnothing(r.fall),baseline.rows)
    names = sort!(unique(r.name for r in baseline.rows))
    length(failures)==length(names)==6 || error("expected six published falls and six starts")
    player = Player(;policy=deserialize(file))
    try
        rows = map(failures) do r
            i = findfirst(==(r.name),names)
            clip = load_clip(joinpath(clips,r.name*".npz"),player.sim.meta;variant=8)
            start = balance_start(clip,i,r.seed)
            result = stop_trial!(player,start,:timing,r.seed,i)
            collect(result.walks)==r.walks || error("different command durations")
            (;r.name,result...)
        end
        (;stats=stop_stats(rows),rows)
    finally
        close(player)
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in 1:2 || error("usage: demo_stops.jl trusted-gait.jls [test-clip-dir]")
    BLAS.set_num_threads(1)
    report = demo_stops(ARGS...)
    println(JSON3.write(report))
    report.stats.extended_passed==6 || error("one or more previously failing stops did not pass")
end
