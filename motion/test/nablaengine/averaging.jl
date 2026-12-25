module NablaAverageTests

using MotionControl, Test, JSON3, Random
const SM = SuperMimic
include("../../scripts/nabla_average.jl")

function policy(step, value; width=8, stride=2)
    task = SM.GenCoordTask(2; action_scale=[0.5,0.25])
    data = zeros(Float32,17,8)
    data[3:4,:] .= 1
    cfg = SM.TrainingConfig(actor_hidden=(width,), wm_hidden=(8,), critic_hidden=(8,),
        latent_dim=3, goal_frames=2, goal_stride=stride, replay_capacity=16)
    base = SM.Trainer(task,SM.MotionLibrary([data]); config=cfg,rng=MersenneTwister(77)).policy
    Mimic.leaves!(base.parameters,base.parameters) do p,_
        fill!(p,value)
    end
    for moments in (base.sensor_moments,base.goal_moments)
        moments.count = 4step
        moments.average .= step
        moments.variance .= step + 1
    end
    return Mimic.Policy(base,Mimic.Residual(task.neutral_position,task.action_scale),:nablamimic)
end

@testset "Offline NablaMimic policy averaging" begin
    mktempdir() do dir
        file(i,name) = joinpath(i == 3 ? dir : joinpath(dir,"snapshots",string(i)),name*".jls")
        function report(; paired=true, every=1)
            data = (; name="nablamimic",updates=3,history=[(; i) for i in 1:3],
                snapshots=(; every,iterations=collect(every:every:2)),nabla_update=(;))
            if paired
                data = (; data...,nabla_update=(; policy_ema=0.75f0),online=(; reload_matches=true))
            end
            write(joinpath(dir,"report.json"),JSON3.write(data))
        end
        report()
        # Hand-computed averages at decay 3/4, initialized from update one.
        for (i,(live,avg)) in enumerate(((2,2),(6,3),(11,5)))
            Mimic.save_policy(file(i,"online"),policy(i,live))
            Mimic.save_policy(file(i,"policy"),policy(i,avg))
        end
        function check(decay,step,expected,verified)
            out = tempname(dir)
            args = [dir,decay,out]
            step == 3 || push!(args,string(step))
            info = NablaAverage.main(args)
            @test info.iteration == step && info.verified == verified
            base = Mimic.load_policy(out).base
            @test base.parameters == policy(step,expected).base.parameters
            for m in (base.sensor_moments,base.goal_moments)
                @test m.count == 4step && all(==(step),m.average) && all(==(step+1),m.variance)
            end
            @test_throws "fresh output" NablaAverage.main(args)
        end
        check("0.75",3,5,3)
        check("0.75",2,3,2)
        check("0.5",3,7.5,0)
        check("0",3,11,0)

        invalid = joinpath(dir,"invalid.jls")
        rebuild(d="0.75") = NablaAverage.main([dir,d,invalid])
        for decay in ("-1","1","NaN","Inf")
            @test_throws "decay" rebuild(decay)
        end
        @test_throws "outside" NablaAverage.main([dir,"0.75",invalid,"4"])
        Mimic.save_policy(file(2,"policy"),policy(2,99))
        @test_throws "weights differ at update 2" rebuild()
        rm(file(2,"online"))
        @test_throws "missing online" rebuild("0.5")

        report(; paired=false)
        Mimic.save_policy(file(2,"policy"),policy(2,6))
        Mimic.save_policy(file(3,"policy"),policy(3,11))
        check("0.75",3,5,0)
        report(; paired=false,every=2)
        @test_throws "snapshots" rebuild()
        report(; paired=false)
        scaled,shape = policy(2,6),policy(2,6)
        h = scaled.head
        balance = Mimic.G1Balance(h.neutral,copy(h.scale),zeros(Float32,2),zeros(Float32,2,14),zeros(Float32,2,4))
        switched = Mimic.Policy(scaled.base,balance,:nablamimic)
        scaled.head.scale[1] += 1
        shape.base.goal_moments.average = zeros(Float32,1,1)
        for bad in (scaled,switched,shape,policy(2,NaN),policy(2,6; width=10),policy(2,6; stride=3))
            Mimic.save_policy(file(2,"policy"),bad)
            @test_throws ErrorException rebuild()
        end
        @test !ispath(invalid)
    end
end

end
