module MatchedTests
using Test
include("run_carla_matched.jl")
@testset "four-source matched input and isolation boundary" begin
    @test matched_main(["--help"])===nothing
    @test_throws ErrorException matched_main(String[])
    @test_throws ErrorException matched_main(["--unknown","x"])
    rng=MersenneTwister(6141)
    data=(;images=rand(rng,Float32,64,40,3,224),speeds=fill(2f0,224),labels=fill(.1f0,2,224),commands=repeat(reshape(Float32[0,1,0],3,1),1,224))
    rows=[Dict("index"=>string(i),"side"=>i<=64 ? "left" : "right","driver"=>i in 57:64 || i in 121:128 ? "learner" : "teacher","role"=>"train","episode"=>"train-fixture","cte"=>"0","heading"=>"0","tensor_sha256"=>JuliaFunE2E._image_hash(data.images[:,:,:,i]),"speed"=>"2","desired_steer"=>".1","desired_drive"=>".1") for i in 1:128]
    train=matched_subset(data,rows)
    for i in 1:128;rows[i]["policy_input_hash"]=scale_input_hash(train,i);end
    @test matched_subset(data,rows).images==train.images
    bad=deepcopy(rows);bad[1]["policy_input_hash"]="wrong"
    @test_throws ErrorException matched_subset(data,bad)
    devrows=[merge(rows[mod1(i,128)],Dict("index"=>string(i),"role"=>"development","episode"=>"dev-fixture","tensor_sha256"=>JuliaFunE2E._image_hash(data.images[:,:,:,i]))) for i in 129:224]
    for row in devrows;delete!(row,"policy_input_hash");end
    dev=matched_subset(data,devrows;split=:validation)
    @test matched_isolation(train,rows,dev,devrows)["cross_input"]==0
    bad=deepcopy(rows);bad[1]["episode"]="dev-fixture"
    @test_throws ErrorException matched_isolation(train,bad,dev,devrows)
    bad=deepcopy(rows);bad[1]["driver"]="learner"
    @test_throws ErrorException matched_isolation(train,bad,dev,devrows)
    @test_throws ErrorException matched_isolation(train,rows,train,rows[1:96])
end
end
