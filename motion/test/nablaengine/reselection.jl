import JSON3
include("../../scripts/nabla_select.jl")

@testset "Mean and worst-clip ranking use the same completion priority" begin
    prefer = Mimic._prefer_candidate
    function score(x,y; completed=2,completion=1.0)
        evaluations = [(; clip,start=1,requested=100) for clip in 1:2]
        return (; completed,mean_return=(x+y)/2,worst_return=min(x,y),
                mean_completion=completion,evaluations)
    end
    high = score(0.625,0.875)
    steady = score(0.6875,0.75)
    @test prefer(high,steady) && prefer(high,steady; rank=:mean)
    @test prefer(steady,high; rank=:worst) && !prefer(high,steady; rank=:worst)
    @test prefer(score(0.75,0.75),high; rank=:mean)
    @test prefer(high,score(0.625,0.75); rank=:worst)
    late = score(0.75,0.875; completed=1)
    early = score(0.75,0.875; completed=1,completion=0.95)
    for mode in (:mean,:worst)
        @test prefer(high,late; rank=mode)
        @test prefer(late,early; rank=mode)
        @test !prefer(high,high; rank=mode)
        short = deepcopy(high)
        short.evaluations[1] = (; clip=1,start=1,requested=10)
        @test_throws ArgumentError prefer(high,short; rank=mode)
    end
    @test_throws ArgumentError prefer(high,steady; rank=:unknown)
end

@testset "Training and offline selection options" begin
    parse_training = NativeCLI.tracking_options
    args = ["nablamimic","g1.xml","60","30","out","train.npz"]
    @test parse_training(args).rank === :mean
    opts = parse_training(["--select-every","3","--select-rank","worst",args...])
    @test opts.rank === :worst && opts.every == 3 && opts.argv == args
    @test_throws ErrorException parse_training(["--select-rank","worst",args...])
    for bad in (["--select-rank"],["--select-rank","median"],
                ["--select-rank","mean","--select-rank","worst"])
        @test_throws ErrorException parse_training([args;"--select-every";"3";bad])
    end

    mktempdir() do dir
        xml = touch(joinpath(dir,"g1.xml"))
        run = mkdir(joinpath(dir,"run"))
        write(joinpath(run,"report.json"),"{}")
        out = joinpath(dir,"selected")
        clips = [joinpath(dir,name*".npz") for name in ("left","right")]
        write.(clips,["A","B"])
        files = [xml,run,out,clips...]
        parse_offline = NablaSelect.options
        defaults = parse_offline(files)
        @test isnothing(defaults.every) && defaults.weights === :policy && defaults.rank === :mean
        parsed = parse_offline(["--every","6","--weights","both","--rank","worst",files...])
        @test parsed.every == 6 && parsed.weights === :both && parsed.rank === :worst
        @test (parsed.xml,parsed.run,parsed.out,parsed.clips) == (xml,run,out,clips)
        for (flag,value) in (("--every","3"),("--rank","mean"),("--weights","online"))
            @test_throws ErrorException parse_offline([files;flag])
            @test_throws ErrorException parse_offline([flag;value;flag;value;files])
        end
        for bad in (["--every","0"],["--every","-1"],["--weights","best"],
                    ["--rank","median"],["--unknown"])
            @test_throws ErrorException parse_offline([bad;files])
        end
        @test_throws ErrorException parse_offline(files[1:3])
        @test_throws ErrorException parse_offline([files;joinpath(dir,"missing.npz")])
        # Distinct file paths must not let one clip vote twice.
        alias = cp(first(clips),joinpath(dir,"copy.npz"))
        @test_throws ErrorException parse_offline([files;alias])
        @test !ispath(out)
        mkdir(out)
        @test_throws ErrorException parse_offline(files)
    end
end

@testset "Offline selection respects the recorded snapshot schedule" begin
    function report(; updates=13,interval=3,paired=true,selected=true)
        r = (; name="nablamimic",updates,history=[(; i) for i in 1:updates],
             selection=selected ? (; every=3) : nothing,nabla_update=(; objective="window"))
        if paired
            r = (; r...,nabla_update=(; r.nabla_update...,policy_ema=0.95f0),
                 online=(; reload_matches=true))
        end
        if !isnothing(interval)
            r = (; r...,snapshots=(; every=interval,iterations=collect(interval:interval:updates-1)))
        end
        return JSON3.read(JSON3.write(r))
    end
    plan = NablaSelect.plan
    entry(iteration,weights) = (; iteration,weights)
    initial = entry(0,:initial)
    r = report()
    @test plan(r,6,:both) == [initial,entry(6,:policy),entry(6,:online),
                             entry(12,:policy),entry(12,:online),entry(13,:policy),entry(13,:online)]
    @test plan(r,6,:online) == [initial,entry(6,:online),entry(12,:online),entry(13,:online)]
    @test plan(r,nothing,:policy) == [initial;entry.([3,6,9,12,13],:policy)]
    @test plan(report(; updates=12,selected=false),6,:policy) == entry.([6,12],:policy)
    @test_throws ErrorException plan(r,4,:policy)
    final = report(; interval=nothing,paired=false)
    @test plan(final,30,:policy) == [initial,entry(13,:policy)]
    @test_throws ErrorException plan(final,6,:policy)
    for weights in (:online,:both)
        @test_throws ErrorException plan(final,30,weights)
    end
end
