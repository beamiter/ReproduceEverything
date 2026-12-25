@testset "Alternating-player search and legal action masks" begin
    game = (legal=n -> Bool[true,n>=2,false],play=(n,a)->n-a,
            outcome=n -> n==0 ? -1 : nothing)
    calls = Int[]
    function evaluate(n)
        push!(calls,n)
        return (logits=[0.,0.,1e6],value=0.25)
    end
    immediate = puct_search(game,1,evaluate;simulations=8)
    @test immediate.q == [1.,0.,0.]
    @test immediate.visits == [8,0,0]
    @test immediate.value == 1
    @test immediate.prior == [1.,0.,0.]
    @test calls == [1]
    empty!(calls)
    single = puct_search(game,2,evaluate;simulations=1)
    @test single.q == [-0.25,0.,0.]
    @test calls == [2,1]
    winning = puct_search(game,2,evaluate;simulations=64)
    @test winning.q[1] < 0 && winning.q[2] == 1
    @test winning.action == 2
    @test winning.visits[3] == 0
    @test sum(winning.visits)==64 && sum(winning.policy)≈1
    @test winning.value ≈ sum(winning.policy .* winning.q)
    for n in 1:5
        test = uct_search(game,n;simulations=512,rng=MersenneTwister(40))
        @test (n%3==0 ? test.value<0 : test.action==n%3)
        @test sum(test.visits)==512 && test.visits[3]==0
    end
    noisy() = puct_search(game,2,evaluate;root_noise=0.5,rng=MersenneTwister(905))
    a,b = noisy(),noisy()
    @test a == b
    @test a.prior[3] == 0 && sum(a.prior) ≈ 1
    @test 0.25 < a.prior[1] < 0.75
    cycle = (legal=s->[true],play=(s,a)->s,outcome=s->nothing)
    @test uct_search(cycle,0;max_depth=4).q == [0.]
    @test puct_search(game,2,evaluate;max_depth=1,simulations=1).value==0
    @test_throws ArgumentError uct_search(game,0)
    @test_throws ArgumentError uct_search(game,1;simulations=true)
    @test_throws ArgumentError uct_search(game,1;max_depth=0)
    @test_throws ArgumentError uct_search(game,1;exploration=Inf)
    @test_throws ArgumentError puct_search(game,1,evaluate;root_noise=1.1)
    @test_throws ArgumentError puct_search(game,1,nothing)
    @test_throws ArgumentError puct_search(game,1,n->(logits=zeros(3),value=NaN))
    @test_throws DimensionMismatch puct_search(game,1,n->(logits=zeros(1),value=0))
    @test_throws ArgumentError puct_search(game,1,n->(logits=[Inf,0.,0.],value=0))
    @test_throws ArgumentError uct_search((;game...,legal=n->falses(3)),2)
    @test_throws ArgumentError uct_search((;game...,outcome=n->2),2)
    @test_throws DimensionMismatch uct_search((;game...,legal=n->trues(n)),2;simulations=10)
end
