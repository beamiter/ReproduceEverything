module ReflectionGaugeTests
using Test
include("run_carla_reflection_audit.jl")
@testset "branch decomposition is not a unique learning cause" begin
    a=Float32[-.25 .375;.25 -.125];b=Float32[.5 -.125;.125 .375]
    baseline=reference_projection(a,b)
    common=zeros(Float32,2,2);common[1,:].=.125f0
    @test reference_projection(a.+common,b.+common)==baseline
    @test abs((a.+common)[1,1])!=abs(a[1,1]) # individual branch changed, policy did not
    @test reference_projection(a.+common,b.-common)[1,:]==baseline[1,:].+.125f0
    drive=zeros(Float32,2,2);drive[2,:].=.125f0
    @test reference_projection(a.+drive,b.+drive)[2,:]==baseline[2,:].+.125f0
end
end
