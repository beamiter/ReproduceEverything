@testset "Curiosity, frozen successor and inverse gradients" begin
    fixture() = (encoder=Flux.Dense(ones(Float32,1,1),false),
                 inverse=Flux.Dense(zeros(Float32,2,2),false),
                 forward=Flux.Dense(Float32[0.5 0 0],false))
    model = fixture()
    opt = Flux.setup(Flux.Descent(0.1f0),model)
    x,y = Float32[1 2],Float32[2 -1]
    a = [1,2]
    old = icm_bonus(model,x,a,y;eta=2)
    @test old == [2.25,4]
    stats = icm_update!(model,opt,x,a,y;beta=0.5,eta=2)
    @test stats.bonus == old
    @test stats.forward_loss == 1.5625
    @test stats.inverse_loss ≈ log(2)
    @test stats.loss ≈ (log(2)+1.5625)/2
    # Encoder sees only the gradient via the current input of the forward
    # model, since inverse weights are zero and successor features detached.
    @test model.encoder.weight[1] ≈ 1 - 0.1*0.5*0.5*(-1.5+4)/2
    @test model.forward.weight ≈ Float32[0.4375 0.0375 -0.05]
    @test model.inverse.weight ≈ Float32[-0.0125 0.0375;0.0125 -0.0375]
    same = fixture()
    icm_update!(same,Flux.setup(Flux.Descent(0.1f0),same),x,permutedims(a),y;beta=0.5,eta=1)
    @test Flux.trainables(model) == Flux.trainables(same)
    saved = copy.(Flux.trainables(model))
    for bad in ((;beta=1.1),(;beta=-1),(;beta=NaN),(;eta=0))
        @test_throws ArgumentError icm_update!(model,opt,x,a,y;bad...)
    end
    @test_throws ArgumentError icm_update!(model,opt,x,a,fill(NaN32,1,2))
    @test_throws BoundsError icm_update!(model,opt,x,[1,3],y)
    @test_throws ArgumentError icm_update!(model,opt,x,[true,false],y)
    @test_throws DimensionMismatch icm_update!(model,opt,x,[1],y)
    @test_throws DimensionMismatch icm_bonus(model,x,a,zeros(2,2))
    @test Flux.trainables(model) == saved
end
