@testset "Analytic command trajectory and position feedback" begin
    origin = (0.,0.,0.)
    pose = (4.,-2.,π/2)
    @test collect(U.reference_step(pose,(1.,.5,0.),2.)) ≈ [3.,0.,π/2]
    @test U.reference_step(pose,(1.,.5,0.),0.) == pose
    @test U.reference_step(origin,(0.,0.,2.),4.) == (0.,0.,8.)
    @test U.reference_step(origin,(0.5,0.,1e-14),2.)[1] ≈ 1.
    # Quarter circle with simultaneous sideways motion, both turn directions.
    @test collect(U.reference_step(origin,[1.,.5,1.],π/2)) ≈ [.5,1.5,π/2]
    @test collect(U.reference_step(origin,(1.,.5,-1.),π/2)) ≈ [1.5,-.5,-π/2]
    @test_throws ArgumentError U.reference_step(origin,(1.,0.,0.),-0.1)
    @test_throws ArgumentError U.reference_step(origin,(1.,0.,NaN),0.1)
    @test_throws DimensionMismatch U.reference_step((0.,0.),(1.,0.,0.),0.1)
    @test U._position_feedback(0.,0.,0.,1.) == (0.,0.)
    @test collect(U._position_feedback(.03,.04,π/2,2.)) ≈ [.08,-.06]
    @test collect(U._position_feedback(-3.,4.,0.,1.)) ≈ [-.15,.2]

    segments = JSON3.read(read(joinpath(@__DIR__,"..","examples","turns.json"),String))
    plan = UnitreePlay.schedule(segments)
    @test plan.ticks == 2000
    @test plan.command(1000)[3] ≈ π/10
    @test plan.command(1001)[3] ≈ -π/10
    reference = origin
    for t in 1:plan.ticks
        reference = U.reference_step(reference,plan.command(t),.02)
        if t == 500
            @test collect(reference) ≈ [0.,10/π,π]
        elseif t == 1000
            @test collect(reference) ≈ [0.,0.,2π]
        elseif t == 1500
            @test collect(reference) ≈ [0.,-10/π,π]
        end
    end
    @test norm(collect(reference)) < 1e-10
end
