using Test
using Random
using TOML
using JuliaFun

@testset "JuliaFun" begin
    include("test_geometry.jl")
    include("test_trajectory.jl")
    include("test_vehicle.jl")
    include("test_bicycle_rollout.jl")
    include("test_bicycle_jacobian.jl")
    include("test_bicycle_pullback.jl")
    include("test_learning.jl")
    include("test_repository.jl")
    include("test_environments.jl")
end
