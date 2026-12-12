# Entire neural/offline suite plus the standalone CARLA contracts.
# No simulator, saved dataset or driving checkpoint is required.
include("all_tests.jl")
_e2e_test_group(file for file in sort(readdir(@__DIR__)) if
                startswith(file,"test_carla_") && endswith(file,".jl") &&
                file != "test_carla_route.jl")

@testset "CLI tests use the scoped runtime" begin
    for suite in (CarlaTransferTests,CarlaTransferCLITests,ControlContractTests,
                  WarmedControlContractTests,ControlContractCLITests,FeedbackCLITests)
        @test (suite.JuliaFunE2E === JuliaFunE2E) == _e2e_share_runtime()
    end
end
