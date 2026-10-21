# Keep the original network regression suite and independently runnable contracts.
for file in ("e2e_final_test.jl", "e2e_mask_test.jl", "e2e_contract_test.jl",
             "offline_driving_test.jl", "offline_policy_test.jl",
             "visual_interface_test.jl", "carla_bridge_test.jl", "test_carla_route.jl")
    include(file)
end
