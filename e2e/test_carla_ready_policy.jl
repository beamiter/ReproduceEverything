module ReadyPolicyTests
using Test
include("run_carla_ready_policy.jl")
@testset "actual policy controls and inference-only observation" begin
    @test ready_policy_control((;steer=1f0,drive=.8f0))==(.7f0,.6f0,0f0)
    @test ready_policy_control((;steer=-1f0,drive=-2f0))==(-.7f0,0f0,1f0)
    @test ready_governor_control((;steer=.2f0,drive=-.9f0),2f0)==(.2f0,.6f0,0f0)
    @test ready_governor_control((;steer=-.2f0,drive=.9f0),4f0)==(-.2f0,0f0,.7f0)
    @test ready_governor_control((;steer=2f0,drive=.9f0),3f0)==(.7f0,0f0,0f0)
    @test_throws ErrorException ready_governor_control((;steer=0f0,drive=0f0),NaN)
    @test_throws ErrorException ready_governor_control((;steer=0f0,drive=0f0),-1)
    @test fieldnames(RouteObservation)==(:image,:speed,:command)
    @test_throws ErrorException ready_policy_status((;mode=:collect,closed=false))
    @test_throws ErrorException ready_policy_main(String[])
    Random.seed!(956001);model=VisualDrivingPolicy(navigation=true);image=rand(Float32,64,40,3);shadow=probe_shadow(model,image,3f0,2)
    @test collect(ready_policy_control(shadow))≈collect(route_policy_control(model,route_observation(image,3f0,2)))
    @test carla_toml(JuliaFunE2E._offline_latency([1.,2.]))["median_ms"]==1.5
end
end
