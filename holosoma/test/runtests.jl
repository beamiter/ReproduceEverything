using Test, Holosoma, LinearAlgebra, JSON3, Random, SHA, Serialization
const H = Holosoma
BLAS.set_num_threads(1)

@testset verbose=true "Holosoma" begin
    @testset "Immutable ONNX actors and time-indexed references" begin
        data = JSON3.read(read(joinpath(@__DIR__,"golden.json")))
        @test Set(Symbol(g.policy) for g in data.results) == Set(POLICIES)
        for g in data.results
            p = load_policy(Symbol(g.policy))
            @testset "$(p.name)" begin
                @test p.sha256 == g.sha256
                @test length(unique(p.names)) == length(p.kp) == length(p.kd) == 29
                @test all(>(0),p.kp) && all(>(0),p.kd)
                batch = reduce(hcat,[Float32.(r.obs) for r in g.rows])
                acts = predict(p,batch)
                @test size(acts) == (29,8)
                for (i,r) in enumerate(g.rows)
                    a = predict(p,batch[:,i])
                    @test maximum(abs,a-Float32.(r.action)) < 5e-5
                    @test maximum(abs,a-acts[:,i]) < 5e-5
                    if !isnothing(r.motion)
                        @test vcat(values(reference(p,r.t))...) == Float32.(r.motion)
                    end
                end
                @test_throws ArgumentError reference(p,-1)
                @test_throws DimensionMismatch predict(p,zeros(99))
                @test_throws ArgumentError predict(p,fill(NaN,size(batch,1)))
                @test H.tracking(p) == startswith(string(p.name),"dance")
                mktempdir() do dir
                    dest = joinpath(dir,"policy.onnx")
                    @test export_onnx(p,dest) == p.sha256
                    @test_throws ArgumentError export_onnx(p,dest)
                    trained = Trainer(p)
                    trained.policy.layers[4].b[1] += 1
                    @test export_onnx(trained.policy,joinpath(dir,"changed.onnx")) != p.sha256
                    @test trained.policy.layers[4].b != p.layers[4].b
                end
            end
        end
        mktempdir() do dir
            mkpath(joinpath(dir,"wbt"))
            write(joinpath(dir,"wbt/ppo_g1_29dof_dancing.onnx"),"invalid")
            @test_throws ArgumentError load_policy(:dance_ppo;models=dir)
        end
        @test_throws ArgumentError load_policy(:typo)
    end

    @testset "Sensors, two-leg phase, previous action, reset and dance clock" begin
        for name in POLICIES
            p = load_policy(name)
            c = Controller(p)
            x = [0.;0;.75;1;0;0;0;H.home(p);zeros(35)]
            x[40:42] .= [1,2,3]
            x[43:71] .= 4
            obs = observe(c,x)
            @test c.tick == 0
            @test all(iszero,obs[1:29])
            y = control!(c,x)
            @test obs == y.obs
            @test y.action == predict(p,obs)
            @test observe(c,x)[1:29] == y.action
            @test c.tick == 1
            if H.tracking(p)
                @test obs[91:148] == p.clip[1:58,1]
                @test observe(c,x)[91:148] == p.clip[1:58,1]
                control!(c,x)
                @test observe(c,x)[91:148] == p.clip[1:58,2]
                @test H._action_scale(p) == (p.sac ? 1f0 : H.WBT_SCALE)
                @test y.target ≈ H.home(p) + y.action .* H._action_scale(p)
                rotated = copy(x)
                rotated[4:7] .= [cos(.3),0,0,sin(.3)]
                @test observe(Controller(p),rotated) ≈ obs
                @test_throws ArgumentError observe(c,x,[1,0,0])
            else
                @test obs[30:32] == Float32[1,2,3] .* (p.robot == :t1 ? 1 : .25)
                @test obs[36:37] == [-1,-1]
                @test obs[67:95] == fill(p.robot == :t1 ? .4f0 : .2f0,29)
                @test obs[96:98] == [0,0,-1]
                start = control!(c,x,(.3,-.2,.1))
                @test start.obs[33:37] == Float32[.1,.3,-.2,1,-1]
                @test observe(c,x,(.3,0.,0.))[99:100] ≈ Float32[sinpi(.04),-sinpi(.04)]
                @test y.target ≈ H.home(p) + y.action .* .25f0
                @test_throws ArgumentError reference(p,0)
            end
            reset!(c)
            @test observe(c,x) == obs
            @test_throws ArgumentError control!(c,zeros(71))
            @test_throws DimensionMismatch observe(c,zeros(70))
            @test_throws ArgumentError observe(c,x,(NaN,0,0))
            @test c.tick == 0
        end
    end
    include("motion.jl")
    include("terrain.jl")
    include("learning.jl")
    if haskey(ENV,"HOLOSOMA_ROOT") && haskey(ENV,"MUJOCO_LIBRARY")
        include("simulation.jl")
    end
end
