module RatioTests
using Test
include("run_carla_ratio.jl")
@testset "explicit sampling ratios and default trainer parity" begin
    a=MersenneTwister(77002);b=MersenneTwister(77002);control_counts=zeros(Int,128);treatment_counts=zeros(Int,128);bad_epochs=Int[]
    for epoch in 1:400
        x=ratio_order(epoch,a,128,:control);y=ratio_order(epoch,b,128,:recovery3x)
        valid=length(x)==length(y)==128 && count(i->i in 57:64 || i in 121:128,x)==16 && count(i->i in 57:64 || i in 121:128,y)==48
        valid || push!(bad_epochs,epoch)
        for i in x;control_counts[i]+=1;end
        for i in y;treatment_counts[i]+=1;end
    end
    @test isempty(bad_epochs)
    @test all(==(400),control_counts)
    @test all(==(1200),treatment_counts[[57:64;121:128]])
    @test extrema(treatment_counts[[1:56;65:120]])==(285,286)
    @test rand(a)==rand(b)
    @test_throws ArgumentError ratio_order(1,a,16,:control)
    @test ratio_main(["--help"])===nothing
    @test_throws ErrorException ratio_main(String[])
    Random.seed!(88401);model=VisualDrivingPolicy(navigation=true)
    data=(;images=rand(Float32,64,40,3,128),speeds=fill(2f0,128),labels=fill(.1f0,2,128),commands=repeat(reshape(Float32[0,1,0],3,1),1,128),split=:train)
    x=deepcopy(model);y=deepcopy(model)
    fit_visual_policy!(x,data;epochs=2,batchsize=64,lr=.0003,seed=77002)
    fit_visual_policy!(y,data;epochs=2,batchsize=64,lr=.0003,seed=77002,epoch_order=(e,r,n)->ratio_order(e,r,n,:control))
    @test fit_parameter_hash(x)==fit_parameter_hash(y)
    @test_throws ArgumentError fit_visual_policy!(deepcopy(model),data;epochs=1,epoch_order=(e,r,n)->zeros(Int,n))
    sides=[fill("left",64);fill("right",64)];drivers=[fill("teacher",56);fill("learner",8);fill("teacher",56);fill("learner",8)]
    train=merge(data,(;sides,drivers,high_error=falses(128),ids=collect(1:128)))
    development=merge(train,(;split=:validation))
    rows=[Dict("index"=>string(i),"side"=>sides[i],"driver"=>drivers[i],"episode"=>"synthetic_unit","cte"=>"0","heading"=>"0") for i in 1:128]
    mktempdir() do folder
        result=scale_fit(model,train,development,rows,rows,folder;maxupdates=2,epoch_order=(e,r,n)->ratio_order(e,r,n,:recovery3x),stop_on_train_success=false)
        @test result["updates"]==2
        @test result["images_exposed"]==128
        exposures=_minimal_csv(joinpath(folder,"exposure.csv"))
        @test all(parse(Int,exposures[i]["exposures"])==3 for i in [57:64;121:128])
        @test length(result["sampled_epoch_losses"])==1
    end
end
end
