# Standalone tests for the grid protocol. No assets, weights or simulator required.
module DemoCoverageTests
using Test, BimanualACT
include(joinpath(@__DIR__,"..","scripts","demo_coverage.jl"))
const DC = DemoCoverage

@testset "Demonstration coverage and paired splits" begin
    for bad in (Int[],[1],[17],[3,3],[5,4])
        @test_throws ArgumentError DC.settings(bad,0,2)
    end
    @test_throws ArgumentError DC.settings([3],0,1)
    @test_throws ArgumentError DC.settings([3],Int(typemax(UInt32)),2)
    @test_throws ArgumentError DC.nearest_m(0.1,0.61,3)
    validation = demonstrations(2,DC.VALIDATION;seed=DC.SEED)
    for g in DC.GRIDS
        data = demonstrations(g,DC.VALIDATION;seed=DC.SEED)
        @test isnothing(DC.check_split(data,14000:14015,validation))
        @test size(data.Y,3) == g^2
        for (x,y) in ((0.0,0.4),(0.2,0.6),(0.05,0.45),(0.143,0.511))
            # Check the analytic nearest-grid formula by exhaustive enumeration.
            d = minimum(hypot(x-i*0.2/(g-1),y-(0.4+j*0.2/(g-1))) for i in 0:g-1, j in 0:g-1)
            @test isapprox(DC.nearest_m(x,y,g),d;atol=1e-15)
        end
    end
    data = demonstrations(3,DC.VALIDATION;seed=DC.SEED)
    @test_throws ErrorException DC.check_split(data,[3,3],validation)
    data.X[:,1] .= data.validX[:,1]
    @test_throws ErrorException DC.check_split(data,1:4,validation)
    data.validY[1,1,1] += 1
    @test_throws ErrorException DC.check_split(data,1:4,validation)
end

@testset "Fixed update count and separate readout fits" begin
    for g in (3,6) # on opposite sides of the usual mini-batch size of 32
        data = demonstrations(g,4;seed=DC.SEED)
        p = DC.policies(data;updates=2)
        @test p.random_readout.model.step == 0
        @test p.adam_raw.model.step == p.adam_readout.model.step == 2
        @test p.adam_raw.model.params[:queries] != p.random_readout.model.params[:queries]
        @test !haskey(p.adam_raw.model.params,:calibration)
        @test haskey(p.adam_readout.model.params,:calibration)
        @test haskey(p.random_readout.model.params,:calibration)
        @test all(p.adam_readout.model.params[k]==v for (k,v) in p.adam_raw.model.params)
        @test all(m.mean == data.mean && m.scale == data.scale for m in p)
        @test all(isfinite(prediction_mae(m,data.validX,data.validY)) for m in p)
    end
end

@testset "Distance ranks use the seed to break ties" begin
    rows = [(;seed=i,nearest_m=d,success=i!=3,left_hold=i==2)
            for (i,d) in enumerate([0.2,0.1,0.1,0.12,0.0])]
    expected = (;success=4,left_hold=1,near_hold=1,far_hold=0)
    @test DC.summarize(rows) == expected
    @test DC.summarize(reverse(rows)) == expected
    @test_throws ErrorException DC.summarize([rows;rows])
    @test_throws ErrorException DC.summarize([rows[1],(;rows[2]...,nearest_m=NaN)])
end
end
