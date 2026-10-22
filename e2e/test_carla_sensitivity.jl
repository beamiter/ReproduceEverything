module SensitivityTests
using Test
include("run_carla_sensitivity.jl")
@testset "fixed-frame interventions preserve source, donor and boundary" begin
    source=reshape(Float32.(1:64*40*3),64,40,3);donor=-source;before=copy(source)
    @test sensitivity_image(source,source,:middle)==source
    @test sensitivity_image(source,donor,:all)==donor
    @test source==before
    top=sensitivity_image(source,donor,:top)
    @test top[:,1:12,:]==donor[:,1:12,:]
    @test top[:,13:40,:]==source[:,13:40,:]
    middle=sensitivity_image(source,donor,:middle)
    @test middle[:,13:32,:]==donor[:,13:32,:]
    @test middle[:,[1:12;33:40],:]==source[:,[1:12;33:40],:]
    bottom=sensitivity_image(source,donor,:bottom)
    @test bottom[:,33:40,:]==donor[:,33:40,:]
    @test bottom[:,1:32,:]==source[:,1:32,:]
    @test donor==-before
    @test_throws ArgumentError sensitivity_image(source,donor,:sky)
    @test_throws ArgumentError sensitivity_image(zeros(1,1,3),donor,:top)
    @test sensitivity_main(["--help"])===nothing
    @test_throws ErrorException sensitivity_main(["--unknown","x"])
    @test_throws ErrorException sensitivity_main(String[])
    @test fieldnames(RouteObservation)==(:image,:speed,:command)
end
end
