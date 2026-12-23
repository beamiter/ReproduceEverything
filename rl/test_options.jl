@testset "SMDP option boundaries" begin
    a = TabularAgent(Int;n_actions=2,learning_rate=0.5,discount=0.5)
    a.q[2] = Float32[8,4]
    @test smdp_q_update!(a,1,1,[1,2],2,false) == 4
    @test a.q[1] == [2,0]
    @test smdp_q_update!(a,1,1,[1,2],nothing,true) == 0
    @test smdp_q_update!(a,1,2,[2],1,false) == 3
    @test a.q[1][2] == 1.5
    @test_throws ArgumentError smdp_q_update!(a,3,1,Int[],2,false)
    @test_throws BoundsError smdp_q_update!(a,3,3,[1],1,false)
    @test_throws ArgumentError smdp_q_update!(a,3,1,[2,NaN],nothing,true)
    @test_throws ArgumentError smdp_q_update!(a,3,1,[1],nothing,false)
    @test !haskey(a.q,3)
    b = TabularAgent(Int;discount=1,learning_rate=1)
    @test smdp_q_update!(b,1,1,[1f30,1f0,-1f30],nothing,true) == 1
    @test_throws ArgumentError smdp_q_update!(b,1,1,fill(floatmax(Float32),2),1,true)
    @test b.q[1][1] == 1
end

@testset "Intra-option Q-learning" begin
    a = TabularAgent(Int;n_actions=3,learning_rate=1,discount=0.5)
    a.q[1] = Float32[8,2,5]
    # A self-loop must use the original 8 when bootstrapping option 2.
    result = intra_option_update!(a,1,4,-1,1,false,[4,4,1],[0,0.5,1])
    @test result.options == [1,2]
    @test result.td_errors == [-5,-0.5]
    @test a.q[1] == [3,1.5,5]
    intra_option_update!(a,1,4,3,nothing,true,[4,4,1],nothing)
    @test a.q[1] == [3,3,5]
    @test isempty(intra_option_update!(a,2,2,0,1,false,[1,1,1],[1,0,0]).options)
    @test_throws ArgumentError intra_option_update!(a,2,1,0,1,false,[1,1,1],[1,0,1.1])
    @test_throws DimensionMismatch intra_option_update!(a,2,1,0,1,false,[1,1,1],[1,0])
    @test_throws ArgumentError intra_option_update!(a,2,1,0,1,false,[1,0,1],[0,0,0])
    @test !haskey(a.q,2)
    a.q[3] = Float32[0,floatmax(Float32),0]
    @test_throws ArgumentError intra_option_update!(a,1,1,floatmax(Float32),3,false,[1,1,2],[0,0,0])
    @test a.q[1] == [3,3,5]
end
