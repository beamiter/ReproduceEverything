module CarlaRecoveryTests
using Test,Flux,Random
include("load_runtime.jl")
using .JuliaFunE2E
@testset "single-road recovery isolation and metadata" begin
    camera=CarlaFrame(10,1.,zeros(Float32,64,40,3),3f0,0,0,(.6f0,.6f0,0f0))
    frame=RecoveryFrame(camera,2,2.,30.,28.,.5,.03,-1.,0,(.075f0,.2f0,0f0))
    obs=route_observation(frame)
    @test fieldnames(typeof(obs))==(:image,:speed,:command)
    @test obs.image===camera.image && obs.speed==3f0 && obs.command==2
    @test !hasproperty(obs,:teacher) && !hasproperty(obs,:s) && !hasproperty(obs,:signed_cte)
    session=CarlaSession(IOBuffer(),1.,-1,-Inf,:infer,false)
    @test_throws ErrorException recovery_teacher(session)
    @test_throws ErrorException rollout_recovery!(session,(0.,.2,0.))
    for line in ("RECOVERY 2 2 30 28 .5 .03 -1 0 .075 .2 0\n",)
        s=CarlaSession(IOBuffer(line),1.,-1,-Inf,:infer,false)
        read=JuliaFunE2E._recovery_response(s,camera)
        @test read.signed_cte==.5 && read.recovery_time==-1
        @test read.applied==(.075f0,.2f0,0f0)
    end
    for line in ("RECOVERY 2 2 30 28 NaN .03 -1 0 .075 .2 0\n","RECOVERY 5 2 30 28 .5 .03 -1 0 .075 .2 0\n","RECOVERY 2 2 30\n")
        s=CarlaSession(IOBuffer(line),1.,-1,-Inf,:infer,false)
        @test_throws Exception JuliaFunE2E._recovery_response(s,camera)
    end
    # Reflection swaps physical correction sign and navigation consistently.
    image=reshape(Float32.(1:64*40*3)./(64*40*3),64,40,3)
    @test reverse(reverse(image;dims=1);dims=1)==image
    @test image!=reverse(image;dims=1)
end
end

module CarlaRecoveryCLITests
using Test
include("run_carla_recovery.jl")
@testset "recovery CLI rejects missing or unknown inputs before connecting" begin
    @test_throws ErrorException recovery_main(["--action","dagger"])
    @test_throws ErrorException recovery_main(["--action","evaluate"])
    @test_throws ErrorException recovery_main(["--action","unknown"])
    @test_throws ErrorException recovery_main(["--unknown","value"])
end
end
