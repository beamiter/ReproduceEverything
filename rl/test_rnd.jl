@testset "RND intrinsic rewards and frozen features" begin
    x = Float32[1 0; 0 1]
    predictor = Flux.Dense(zeros(Float32,2,2),false)
    target = Flux.Dense(Float32[1 -2; 1 0],false)
    saved = copy(target.weight)
    @test rnd_bonus(predictor,target,x) == [1.,2.]
    opt = Flux.setup(Flux.Descent(0.5f0),predictor)
    step = rnd_update!(predictor,target,opt,x[:,1:1])
    @test step.loss == 1. && step.bonus == [1.]
    @test predictor.weight == Float32[0.5 0;0.5 0]
    @test rnd_bonus(predictor,target,x) == [0.25,2.]
    step = rnd_update!(predictor,target,opt,x)
    @test step.loss == 1.125 && step.bonus == [0.25,2.]
    @test predictor.weight == Float32[0.625 -0.5;0.625 0]
    @test target.weight == saved
    before = copy(predictor.weight)
    @test_throws ArgumentError rnd_update!(predictor,predictor,opt,x)
    @test_throws ArgumentError rnd_update!(predictor,target,opt,fill(Inf32,2,1))
    @test_throws DimensionMismatch rnd_update!(predictor,Flux.Dense(2=>1),opt,x)
    @test_throws DimensionMismatch rnd_bonus(predictor,target,zeros(Float32,2,0))
    @test_throws DimensionMismatch rnd_bonus(predictor,u -> zeros(2,1),x)
    @test_throws ArgumentError rnd_bonus(u -> fill(NaN,2,2),target,x)
    @test predictor.weight == before && target.weight == saved
end
