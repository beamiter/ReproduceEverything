# Keep each test module's fixtures separate while reusing compiled model
# definitions. The visual test extends its private runtime with a renderer.
using Test

function _e2e_test_file(file)
    println("JULIAFUN_E2E_START file=",file)
    flush(stdout)
    stats = @timed include(file)
    println("JULIAFUN_E2E_FINISH file=",file," seconds=",stats.time,
            " bytes=",stats.bytes," compile_seconds=",stats.compile_time)
    flush(stdout)
    return nothing
end

_e2e_share_runtime() = get(ENV,"JULIAFUN_E2E_ISOLATED","0") != "1"

function _e2e_test_group(files)
    key = :juliafun_e2e_test_runtime
    before = get(task_local_storage(),key,nothing)
    runtime = _e2e_share_runtime() ? JuliaFunE2E : nothing
    task_local_storage(key,runtime) do
        for file in files
            _e2e_test_file(file)
        end
    end
    @test get(task_local_storage(),key,nothing) === before
end

_e2e_test_file("e2e_final_test.jl")
_e2e_test_group(("e2e_mask_test.jl", "e2e_contract_test.jl", "offline_driving_test.jl",
                 "offline_policy_test.jl", "visual_interface_test.jl",
                 "carla_bridge_test.jl", "test_carla_route.jl"))

@testset "Test runtime ownership" begin
    for suite in (E2EMaskTests,E2EContractTests,OfflinePolicyTests,CarlaBridgeTests,CarlaRouteTests)
        @test (suite.JuliaFunE2E === JuliaFunE2E) == _e2e_share_runtime()
    end
    @test VisualInterfaceTests.JuliaFunE2E !== JuliaFunE2E
    @test isdefined(VisualInterfaceTests.JuliaFunE2E,:render_road)
    @test !isdefined(JuliaFunE2E,:render_road)
end
