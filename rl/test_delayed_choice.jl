include(joinpath(@__DIR__,"..","examples","rl_delayed_choice.jl"))

@testset "Online collection to offline and risk-sensitive control" begin
    result = delayed_choice()
    @test result == delayed_choice()
    @test result.steps == result.visits
    @test result.termination == :stable
    @test result.rmax == result.lspi == 2
    @test result.lspi_value ≈ result.choices[2].reference atol=1e-10
    @test map(c->c.action,result.choices) == (1,2,2)
    @test all(abs(c.continue_value-c.reference)<0.04 for c in result.choices)
end
