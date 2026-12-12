module ControlContractTests
using Test,TOML
include("load_runtime.jl")
using .JuliaFunE2E
@testset "desired supervision and actuator responsibilities" begin
    @test static_contract_control((.4,.8,0.))==(.4,.6,0.)
    @test collect(limited_contract_control((.4,.8,0.),0.))≈[.075,.6,0.]
    @test limited_contract_control((.4,.8,0.),-.3)[1]≈-.225
    @test static_contract_control((.1,.3,.2))==(.1,0.,.2)
    @test_throws ErrorException limited_contract_control((.1,.2,0.),NaN)
    @test_throws ErrorException load_control_dataset(String[];target=:unknown)
    fake=(mode=:infer,closed=false)
    @test_throws ErrorException teacher_information(fake)
    @test fieldnames(RouteObservation)==(:image,:speed,:command)
end
@testset "dual target data links raw desired, recommendation and actual rollout" begin
    # Synthetic schema fixture only; never a simulated driving result.
    mktempdir() do dir
        metadata=Dict("format"=>1,"backend"=>"carla","version"=>"0.9.16","split"=>"train","map"=>"Town01","width"=>64,"height"=>40,
            "samples"=>5,"scenario_ids"=>["fixture"],"episode_commands"=>[2],"control_contract"=>"dual-target-v1")
        image=fill(Float32(64)/255f0,64,40,3);hash=JuliaFunE2E._image_hash(image)
        function fixture(;bad_prior=false,bad_target=false,bad_episode=false,frame_gap=false)
            frames=["file,speed,steer,throttle,brake,source_frame,target_frame,episode"]
            controls=["file,source_frame,target_frame,episode,raw_steer,raw_throttle,raw_brake,desired_steer,desired_throttle,desired_brake,recommended_steer,recommended_throttle,recommended_brake,previous_actual,requested_steer,requested_throttle,requested_brake,executed_steer,executed_throttle,executed_brake,driver,source_sha256"]
            previous=0.
            for i in 1:5
                prior=bad_prior && i==5 ? -.2 : previous
                raw=(.4,.2,0.);requested=(-.5,.2,0.)
                recommended=limited_contract_control(raw,prior);executed=limited_contract_control(requested,prior)
                desired=bad_target && i==5 ? (.3,.2,0.) : raw
                source=6+i+(frame_gap && i==5 ? 1 : 0);file="pixel$i.rgb"
                write(joinpath(dir,file),fill(UInt8(64),64*40*3))
                push!(frames,join((file,2.,recommended...,source,source+1,1),","))
                push!(controls,join((file,source,source+1,bad_episode && i==5 ? 2 : 1,raw...,desired...,recommended...,prior,requested...,executed...,:learner,hash),","))
                previous=executed[1]
            end
            write(joinpath(dir,"frames.csv"),join(frames,"\n")*"\n")
            write(joinpath(dir,"control.csv"),join(controls,"\n")*"\n")
            open(joinpath(dir,"dataset.toml"),"w") do io;TOML.print(io,metadata);end
        end
        fixture()
        control=load_control_dataset([dir];target=:rate_limited);desired=load_control_dataset([dir];target=:desired)
        @test control.images==desired.images && control.speeds==desired.speeds && control.commands==desired.commands
        @test control.labels[:,end]≈Float32[-.225,.2]
        @test desired.labels[:,end]≈Float32[.4,.2]
        fixture(;frame_gap=true)
        @test_throws ErrorException load_control_dataset([dir];target=:desired)
        fixture(;bad_target=true)
        @test_throws ErrorException load_control_dataset([dir];target=:desired)
        fixture(;bad_prior=true) # Each row is locally valid, but the ledger chain is false.
        @test_throws ErrorException load_control_dataset([dir];target=:desired)
        fixture(;bad_episode=true)
        @test_throws ErrorException load_control_dataset([dir];target=:desired)
        metadata["split"]="diagnostic";fixture()
        @test_throws ErrorException load_control_dataset([dir];target=:desired)
    end
end
end
module ControlContractCLITests
using Test
include("run_carla_control_contract.jl")
@testset "control CLI rejects bad options before connecting" begin
    @test control_contract_main(["--help"])===nothing
    @test_throws ErrorException control_contract_main(["--unknown","x"])
    @test_throws ErrorException control_contract_main(["--action","other"])
end
end

module WarmedControlContractTests
using Test,TOML
include("load_runtime.jl")
using .JuliaFunE2E
@testset "declared warm controller history preserves label and action contracts" begin
    mktempdir() do dir
        raw=(.4,.2,0.);previous=.2;bounded=limited_contract_control(raw,previous)
        image=fill(Float32(64)/255f0,64,40,3);hash=JuliaFunE2E._image_hash(image)
        write(joinpath(dir,"one.rgb"),fill(UInt8(64),64*40*3))
        write(joinpath(dir,"frames.csv"),"file,speed,steer,throttle,brake,source_frame,target_frame,episode\none.rgb,3.0,$(bounded[1]),.2,0,10,11,1\n")
        names="file,source_frame,target_frame,episode,raw_steer,raw_throttle,raw_brake,desired_steer,desired_throttle,desired_brake,recommended_steer,recommended_throttle,recommended_brake,previous_actual,requested_steer,requested_throttle,requested_brake,executed_steer,executed_throttle,executed_brake,driver,source_sha256"
        row=("one.rgb",10,11,1,raw...,raw...,bounded...,previous,raw...,bounded...,"teacher",hash)
        write(joinpath(dir,"control.csv"),names*"\n"*join(row,",")*"\n")
        meta=Dict{String,Any}("format"=>1,"backend"=>"carla","version"=>"0.9.16","split"=>"train","map"=>"Town01","width"=>64,"height"=>40,"samples"=>1,"scenario_ids"=>["fixture"],"episode_commands"=>[2],"control_contract"=>"dual-target-v1","episode_initial_steering"=>[previous])
        save()=open(joinpath(dir,"dataset.toml"),"w") do io;TOML.print(io,meta);end
        save();data=load_control_dataset([dir];target=:desired)
        @test data.labels≈reshape(Float32[.4,.2],2,1)
        @test data.speeds==Float32[3]
        meta["episode_initial_steering"]=[0.];save();@test_throws ErrorException load_control_dataset([dir];target=:desired)
        delete!(meta,"episode_initial_steering");save();@test_throws ErrorException load_control_dataset([dir];target=:desired)
        meta["episode_initial_steering"]=Float64[];save();@test_throws ErrorException load_control_dataset([dir];target=:desired)
    end
end
end
