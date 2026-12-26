module RecoveryCLI
include("../scripts/fit_recovery.jl")
include("../scripts/compare_recovery.jl")
end

@testset "Paired recovery reports" begin
    b = RecoveryCLI
    dir = joinpath(@__DIR__,"..","results","balance")
    readreport(name) = JSON3.read(read(joinpath(dir,name)))
    timing = readreport("restart-timing.json")
    paired = b.compare_recovery(timing,(;timing...,rows=reverse(timing.rows));seeds=2:11)
    @test paired.timing.episodes==60
    @test paired.timing.old==paired.timing.new
    @test paired.timing.old.falls_after_restart==20
    @test paired.timing.both==35
    @test paired.timing.improved==paired.timing.regressed==0
    @test_throws ArgumentError b.compare_recovery(timing,timing;seeds=1:11)
    @test_throws ArgumentError b.compare_recovery(timing,(;timing...,rows=timing.rows[2:end]))
    @test_throws ArgumentError b.compare_recovery(timing,(;timing...,rows=[timing.rows;timing.rows[1:1]]))
    @test_throws ArgumentError b.compare_recovery(timing,(;timing...,schedule=(;stop=80)))
    wrong = (;first(timing.rows)...,walks=[500,400])
    @test_throws ArgumentError b.compare_recovery(timing,(;timing...,rows=Any[wrong;timing.rows[2:end]]))
    fixed = readreport("stress.json")
    @test b.compare_recovery(fixed,fixed).long.old.upright_over_limit==17
    @test b.compare_recovery(fixed,fixed).restart.both==52
end

@testset "Recovery fit and parameter reload" begin
    b = RecoveryCLI
    @test_throws ArgumentError b.search_restart([],nothing,[])
    @test_throws ArgumentError b.search_restart([],nothing,[1,2,3])
    @test_throws ArgumentError b.restart_samples!(nothing,nothing,(variant=8,))
    standing = StandingPolicy(zeros(29),zeros(93),ones(29),zeros(7))
    base = GaitPolicy(standing,zeros(29),zeros(29),zeros(39))
    tracker = GaitLQRPolicy(base,25,100,zeros(Float32,63,135),zeros(Float32,29,135),
        zeros(Float32,16,68,135),zeros(Float32,4,68,4),zeros(4),zeros(4),zeros(12),0)
    mktempdir() do dir
        input = joinpath(dir,"base.jls")
        offsets = joinpath(dir,"restart.json")
        out = joinpath(dir,"run")
        serialize(input,tracker)
        hash = bytes2hex(open(b.sha256,input))
        write(offsets,JSON3.write((;base_sha256="other",weights=zeros(36))))
        @test_throws ArgumentError b.fit_recovery(input,out,offsets)
        write(offsets,JSON3.write((;base_sha256=hash,weights=zeros(35))))
        @test_throws ArgumentError b.fit_recovery(input,out,offsets)
        weights = randn(Xoshiro(1444),36)*0.03
        write(offsets,JSON3.write((;base_sha256=hash,weights)))
        fitted = b.fit_recovery(input,out,offsets)
        @test fitted.restart == weights
        @test deserialize(joinpath(out,"gait.jls")).restart == weights
        @test_throws ErrorException b.fit_recovery(input,out,offsets)
    end
end
