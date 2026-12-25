include("../scripts/assess.jl")
include("../scripts/eval_teacher.jl")
import JSON3
@testset "Matched terrain assessment" begin
    row = (;kind=:stairs_up,seed=3,terrain_sha256="tile",clip_sha256="clip",clip_start=2.5,
           vx=0.5,yaw_rate=0.2,stand=1,reason=:gravity,step=40)
    finished = merge(row,(;reason=:motion_end,step=376))
    report(rows) = (;difficulty=0.2,rows,total=RPLAssess.summarize(rows))
    before = report([row,merge(row,(;seed=4))])
    after = report([finished,merge(row,(;seed=4))])
    result = RPLAssess.compare(before,after)
    @test result.matched == 2
    @test result.before.early_falls == 2 && result.after.early_falls == 1
    @test result.prevented == 1 && result.regressed == 0
    @test RPLAssess.compare(after,before).regressed == 1
    serialized = JSON3.read(JSON3.write(before))
    @test RPLAssess.summarize(serialized.rows) == before.total
    @test RPLAssess.compare(serialized,after).prevented == 1
    duplicate = report([row,row])
    @test_throws ArgumentError RPLAssess.compare(duplicate,duplicate)
    @test_throws ArgumentError RPLAssess.compare(before,merge(after,(;total=before.total)))
    @test_throws ArgumentError RPLAssess.summarize([merge(row,(;reason="running"))])
    @test_throws ArgumentError RPLAssess.summarize([merge(row,(;step=0))])
    @test_throws ArgumentError RPLAssess.compare(before,report([row]))
    @test_throws ArgumentError RPLAssess.compare(before,merge(after,(;difficulty=0.3)))
    @test_throws ArgumentError RPLAssess.compare(before,report([row,merge(row,(;seed=4,vx=0.7))]))
    @test_throws ArgumentError RPLAssess.compare(before,report([row,merge(row,(;seed=4,clip_sha256="other"))]))
    @test_throws ArgumentError RPLEvalTeacher.evaluate("";difficulty=2)
    @test RPLEvalTeacher.summarize([2,5],[:motion_end,:gravity],10).timeout_fraction == 0.5
    @test isnothing(RPLEvalTeacher.summarize(Int[],Symbol[],9).mean_episode_length)
end

@testset "Fixed-length stepping-stone crossing" begin
    motion = R.UpperMotion(zeros(14,2),zeros(14,2))
    sampler = R.CommandSampler(:stepping_stones_columns;motion,rng=MersenneTwister(44))
    ordinary = deepcopy(sampler)
    R.reset_commands!(ordinary)
    R.reset_commands!(sampler;crossing_vx=-0.8)
    @test iszero(sampler.start_time)
    @test rand(sampler.rng) == rand(ordinary.rng)
    @test all(1:500) do _
        cmd = R.command_step!(sampler,0.3)
        cmd.vx == -0.8f0 && cmd.stand == 1 && cmd.yaw_rate == 0 && cmd.height == 0.75
    end
    @test_throws ArgumentError R.reset_commands!(sampler;crossing_vx=0)
    @test_throws ArgumentError R.reset_commands!(sampler;crossing_vx=1.1)
    @test_throws ArgumentError R.reset_commands!(sampler;start_time=1,crossing_vx=1)
    @test_throws ArgumentError R.reset_commands!(R.CommandSampler(:slopes);crossing_vx=1)
    @test_throws ArgumentError RPLAssess.assess("";crossing_vx=1)

    trace = RPLAssess.StoneTrace(0,0,0,0,false,true)
    foot!(i,x,z=0.05,fz=31) = RPLAssess.record_foot!(trace,i,-0.8,(x,0,z),fz)
    foot!(1,-5.2)           # margin at the end of the flat strip
    foot!(1,6)              # wrong direction
    foot!(1,-6,-0.1)        # too low
    foot!(2,-6,0.05,30)     # insufficient force
    @test trace.supported_outside && trace.neighbor_samples == [0,0]
    foot!(1,-5.3)
    foot!(2,-5.7)
    @test trace.neighbor_samples == [1,1]
    row = (;kind=:stepping_stones_columns,seed=1,terrain_sha256="a",clip_sha256="b",state_sha256="c",
           clip_start=0,vx=-0.8f0,yaw_rate=0,stand=1,step=500,reason=:timeout,
           crossing=(;end_x=-6.0,neighbor_samples=trace.neighbor_samples))
    report(r) = (;difficulty=0.2,rows=[r],total=RPLAssess.summarize([r]))
    @test report(row).total.crossed == 1
    @test report(merge(row,(;vx=0.8))).total.crossed == 0
    @test report(merge(row,(;reason=:low_height))).total.crossed == 0
    one_foot = report(merge(row,(;crossing=(;end_x=-6.0,neighbor_samples=[0,4]))))
    @test one_foot.total.survived == 1 && one_foot.total.crossed == 0
    paired = RPLAssess.compare(one_foot,JSON3.read(JSON3.write(report(row))))
    @test paired.gained_crossings == 1 && paired.lost_crossings == paired.prevented == 0
    @test RPLAssess.compare(report(row),one_foot).lost_crossings == 1
    @test_throws ArgumentError report(merge(row,(;step=499)))
    @test_throws ArgumentError report(merge(row,(;reason=:motion_end)))
    @test_throws ArgumentError report(merge(row,(;crossing=(;end_x=-6,neighbor_samples=[1]))))
    @test_throws ArgumentError RPLAssess.compare(report(row),report(Base.structdiff(row,(;crossing=nothing))))
end

@testset "Initial state pairing and unavailable contact telemetry" begin
    row = (;kind=:stepping_stones_columns,seed=1,terrain_sha256="a",clip_sha256="b",
           clip_start=1.25,vx=0.5,yaw_rate=0,stand=1,step=70,reason=:gravity)
    report(r) = (;difficulty=0.2,rows=[r],total=RPLAssess.summarize([r]))
    a = report(merge(row,(;state_sha256="x")))
    b = report(merge(row,(;state_sha256="y")))
    @test_throws ArgumentError RPLAssess.compare(a,b)
    @test RPLAssess.compare(a,a).state_verified
    expanded = report(merge(only(a.rows),(;terrain_sha256="extended",center_sha256="a")))
    @test_throws ArgumentError RPLAssess.compare(a,expanded)
    @test RPLAssess.compare(a,expanded;center_only=true).changed_maps == 1
    @test_throws ArgumentError RPLAssess.compare(b,expanded;center_only=true)
    wrong = report(merge(only(expanded.rows),(;center_sha256="other")))
    @test_throws ArgumentError RPLAssess.compare(a,wrong;center_only=true)
    @test !RPLAssess.compare(report(row),a).state_verified
    mixed_rows = [merge(row,(;seed=2)),only(a.rows)]
    mixed = merge(a,(;rows=mixed_rows,total=RPLAssess.summarize(mixed_rows)))
    @test_throws ArgumentError RPLAssess.compare(mixed,mixed)
    invalid = report(merge(row,(;state_sha256=nothing)))
    @test_throws ArgumentError RPLAssess.compare(invalid,invalid)
    @test_throws ArgumentError RPLAssess.assess("";terrain=:unknown)
    trace = RPLAssess.StoneTrace(0.5f0,0.7f0,3,1,true,false)
    d = RPLAssess.diagnostics(trace)
    @test d.last_x == 0.7f0
    @test isnothing(d.supported_outside) && isnothing(d.platform_samples) && isnothing(d.downward_samples)
end

if haskey(ENV,"RPL_ROOT") && haskey(ENV,"MUJOCO_LIBRARY")
    @testset "Released G1 stone teacher on four previous falls" begin
        report = RPLAssess.assess(ENV["RPL_ROOT"];terrain=:stepping_stones_columns,
                                  trials=4,seed=33,difficulty=0.2)
        @test [r.seed for r in report.rows] == [33,37,41,45]
        @test only(report.by_terrain).kind === :stepping_stones_columns
        @test report.total.falls == 0
        @test all(r -> r.reason === :motion_end,report.rows)
        for r in report.rows
            if iszero(r.vx)
                @test abs(r.last_x-r.start_x) < 0.3
            else
                @test sign(r.vx)*(r.last_x-r.start_x) > 1.5
                isnothing(r.supported_outside) || @test r.supported_outside
            end
            isnothing(r.downward_samples) || @test r.downward_samples == 0
        end
        if !isnothing(first(report.rows).supported_outside)
            controlled = RPLAssess.assess(ENV["RPL_ROOT"];terrain=:stepping_stones_columns,
                                           trials=1,seed=33,difficulty=0.2,crossing_vx=-0.8)
            r = only(controlled.rows)
            @test r.vx == -0.8f0 && iszero(r.clip_start)
            @test r.terrain_sha256 == first(report.rows).terrain_sha256
            @test r.start_x == first(report.rows).start_x
            @test r.clip_sha256 == first(report.rows).clip_sha256
            # Different clip phases can flip signed zeros in the scaled
            # arm pose. Compare raw state bytes at the same phase.
            forward = only(RPLAssess.assess(ENV["RPL_ROOT"];terrain=:stepping_stones_columns,
                                            trials=1,seed=33,difficulty=0.2,crossing_vx=0.8).rows)
            @test forward.vx == 0.8f0 && forward.clip_start == r.clip_start
            @test forward.state_sha256 == r.state_sha256
            @test r.step == 500 || RPLAssess.fell(r)
            @test RPLAssess.compare(controlled,controlled).state_verified
        end
    end
end
