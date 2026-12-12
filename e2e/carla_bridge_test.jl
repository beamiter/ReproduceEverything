module CarlaBridgeTests
using Test,Flux,Random,TOML
include("load_runtime.jl")
using .JuliaFunE2E

function frame_buffer(;header="FRAME 100 5.0 2 1 3.0 0 0 0.1 0.2 0.0 6",payload=UInt8[255,0,0,0,255,0])
    io=IOBuffer();write(io,header*"\n");write(io,payload);seekstart(io);io
end

@testset "CARLA transport contracts (not simulator execution)" begin
    f=read_carla_frame(frame_buffer())
    @test f.id==100 && f.speed==3f0
    @test size(f.image)==(2,1,3)
    @test vec(f.image[1,1,:])==Float32[1,0,0]
    @test vec(f.image[2,1,:])==Float32[0,1,0]
    obs=carla_observation(f)
    @test !hasproperty(obs,:teacher) && !hasproperty(obs,:id) && !hasproperty(obs,:collisions)
    @test_throws ArgumentError read_carla_frame(frame_buffer();previous_frame=98)
    @test_throws ArgumentError read_carla_frame(frame_buffer();previous_time=5.0)
    @test_throws ArgumentError read_carla_frame(frame_buffer(header="FRAME 100 5.0 2 1 3.0 0 0 0.1 0.2 0.0 6000000"))
    @test_throws ArgumentError read_carla_frame(frame_buffer(header="FRAME 100 NaN 2 1 3.0 0 0 0.1 0.2 0.0 6"))
    @test_throws EOFError read_carla_frame(frame_buffer(payload=UInt8[255]))
    @test_throws ErrorException read_carla_frame(IOBuffer("ERROR TimeoutError camera timed out\n"))
    @test_throws ArgumentError start_carla()
    io=open(`python3 $(joinpath(@__DIR__,"carla","protocol_fixture.py"))`,"r+")
    @test readline(io)=="READY JFCARLA1 0.9.16"
    session=CarlaSession(io,2.,-1,-Inf,:infer,false)
    try
        initial=reset_carla!(session;seed=1,spawn_index=0)
        @test initial.id==100
        stepped=step_carla!(session,(.1,.2,0.))
        @test stepped.id==101 && stepped.timestamp>initial.timestamp
        @test_throws ArgumentError step_carla!(session,(NaN,0.,0.))
        reset_carla!(session;mode=:collect)
        @test_throws ArgumentError step_carla!(session,(0.,0.,0.))
        @test step_carla!(session).teacher==(0.1f0,0.2f0,0f0)
    finally
        close_carla!(session)
    end
    @test session.closed
    @test_throws ArgumentError step_carla!(session,(0.,0.,0.))
    Random.seed!(14821)
    policy=VisualDrivingPolicy()
    obs=visual_observation(fill(0.3f0,64,40,3),4f0)
    steer,throttle,brake=carla_policy_control(policy,obs)
    @test -.7f0<=steer<=.7f0 && 0<=throttle<=.6f0 && 0<=brake<=1
    @test throttle==0 || brake==0
    mktempdir() do path
        metadata=Dict("backend"=>"carla","format"=>1,"version"=>"0.9.16","split"=>"train",
                      "width"=>64,"height"=>40,"samples"=>1,"spawns"=>[0])
        write(joinpath(path,"sample.rgb"),fill(UInt8(64),64*40*3))
        write(joinpath(path,"frames.csv"),"file,speed,steer,throttle,brake,source_frame,target_frame,episode\nsample.rgb,4,0.1,0.2,0,100,101,1\n")
        open(joinpath(path,"dataset.toml"),"w") do io;TOML.print(io,metadata);end
        data=load_carla_dataset(path)
        @test size(data.images)==(64,40,3,1)
        @test data.labels[:,1]==Float32[0.1,0.2]
        @test data.speeds==Float32[4]
        metadata["split"]="test"
        open(joinpath(path,"dataset.toml"),"w") do io;TOML.print(io,metadata);end
        @test_throws ArgumentError load_carla_dataset(path)
        metadata["split"]="train"
        open(joinpath(path,"dataset.toml"),"w") do io;TOML.print(io,metadata);end
        write(joinpath(path,"frames.csv"),"header\nsample.rgb,4,0.1,0.2,0,100,102,1\n")
        @test_throws ArgumentError load_carla_dataset(path)
    end
end
end
