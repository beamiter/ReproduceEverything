# Entire original neural/offline suite plus every standalone CARLA contract.
# No simulator, saved dataset or driving checkpoint is required by this entry.
include("all_tests.jl")
for file in sort(filter(f->startswith(f,"test_carla_")&&endswith(f,".jl")&&f!="test_carla_route.jl",readdir(@__DIR__)))
    @info "CARLA contract" file
    include(file)
end
