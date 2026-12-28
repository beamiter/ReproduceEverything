using BimanualACT, Test, LinearAlgebra
import JSON3, ZipArchives
const ACT = BimanualACT
BLAS.set_num_threads(1)
const TRAIN = JSON3.read(read(joinpath(@__DIR__,"training.json"), String))

@testset "Cube, rewards and temporal ensemble" begin
    @test cube_pose(1001) == [0.06124643590976109,0.45301271312150115,0.05,1,0,0,0]
    @test_throws ArgumentError cube_pose(-1)
    @test_throws ArgumentError cube_pose(2^32)
    @test_throws ArgumentError load_policy(:other)
    @test reward((left=false,right=false,table=true)) == 0
    @test reward((left=false,right=true,table=true)) == 1
    @test reward((left=false,right=true,table=false)) == 2
    @test reward((left=true,right=true,table=true)) == 3
    @test reward((left=true,right=true,table=false)) == 4
    @test reward((left=true,right=false,table=false)) == 4
    @test_throws DimensionMismatch update!(Ensemble(),zeros(100,14))
    avg = Ensemble(0.01)
    flat = Ensemble(0)
    for i in 0:124
        pred = repeat(reshape(Float32.(0:99),1,:),14,1) .+ 3i
        a = update!(avg,pred)
        @test maximum(abs.(a .- TRAIN.ensemble[i+1])) < 0.001
        @test all(update!(flat,pred) .== 3i-min(99,i))
    end
end

@testset "Convolution padding and position encoding" begin
    x = reshape(Float32.(1:126), 3,7,6)
    for k in (1,3,7), stride in (1,2)
        kernel = reshape(sin.(Float32.(1:3k*k*2)), 3k*k,2)
        out = ACT.conv(x,kernel,stride)
        expected = zeros(Float32,2,cld(7,stride),cld(6,stride))
        for idx in CartesianIndices(expected)
            d,u,v = Tuple(idx)
            for j in 1:k, i in 1:k, c in 1:3
                a,b = (u-1)*stride+i-k÷2, (v-1)*stride+j-k÷2
                if 1<=a<=7 && 1<=b<=6
                    expected[idx] += x[c,a,b]*kernel[c+3*(i-1+k*(j-1)),d]
                end
            end
        end
        @test out ≈ expected rtol=1f-5
    end
    pe = ACT.spatial_positions()
    @test size(pe) == (512,300)
    @test pe[1:256,1] == pe[1:256,20]
    @test pe[257:end,1] == pe[257:end,21]
    @test maximum(abs.(pe[1:2:end,:].^2 .+ pe[2:2:end,:].^2 .- 1)) < 2e-7
end

function check_policy(name)
    z = ZipArchives.ZipReader(read(joinpath(@__DIR__,"$name.zip")))
    ref = JSON3.read(String(ZipArchives.zip_readentry(z,"trace.json")))
    p = load_policy(name)
    @test size(p.positions) == (512,302)
    @test_throws ArgumentError plan(p,zeros(UInt8,3,640,480),fill(NaN,14))
    @test_throws DimensionMismatch plan(p,zeros(UInt8,3,480,640),zeros(14))
    World() do env
        reset!(env,1001)
        @test_throws ArgumentError step!(env,zeros(13))
        @test_throws ArgumentError step!(env,fill(Inf,14))
        @test_throws ArgumentError camera(env,"missing")
        @test pose(env) == ref.poses[1]
        t = 0
        for (i,ch) in enumerate(ref.chunks)
            rgb = reshape(ZipArchives.zip_readentry(z,"$(i-1).rgb"),3,640,480)
            @test state(env) ≈ ch.state atol=1e-9
            # Fixed bytes isolate inference from platform-dependent rasterization.
            actual = camera(env)
            @test sum(abs,Int16.(actual) .- rgb)/length(rgb) < 1
            target = Float32.(reduce(hcat,ch.actions))
            pred = plan(p,rgb,Float64.(ch.state))
            err = maximum(abs,pred-target)
            @info "Prediction" name i err
            @test size(pred) == (14,100)
            @test err < 1f-5
            if i == 1
                y = ch.objective
                obj = objective(p,rgb,state(env),target;valid_steps=83,noise=Float32.(y.eps))
                @test maximum(abs,obj.mu-y.mu) < 2e-5
                @test maximum(abs,obj.logvar-y.logvar) < 2e-5
                @test abs(obj.total-y.total) < 1e-4
                next = Float32.(reduce(hcat,ref.chunks[2].actions))
                r = TRAIN[name]
                train = objective(p,rgb,state(env),next;valid_steps=83,noise=Float32.(r.noise))
                grad_err = maximum(abs,train.weight_grad - reduce(hcat,r.grad))
                @info "L1 + 10 KL and head gradient" name loss_err=abs(train.total-r.total) grad_err
                @test abs(train.l1-r.l1) < 1e-5
                @test abs(train.kl-r.kl) < 1e-5
                @test abs(train.total-r.total) < 1e-4
                @test grad_err < 1e-5
                @test maximum(abs,train.bias_grad - r.bias) < 1e-6
                next[:,84:end] .= 1
                masked = objective(p,rgb,state(env),next;valid_steps=83,noise=Float32.(r.noise))
                @test masked.total == train.total
                @test masked.weight_grad == train.weight_grad
                @test_throws ArgumentError objective(p,rgb,state(env),target;valid_steps=101)
                @test_throws ArgumentError rollout(env,p,1001;horizon=0)
            end
            for a in eachcol(target)
                t += 1
                @test step!(env,a) == ref.rewards[t]
                @test maximum(abs,pose(env)-ref.poses[t+1]) < 1e-8
                t == length(ref.rewards) && break
            end
        end
        @test t == length(ref.rewards)
        @test reward(contacts(env)) == 4
        close(env)
        @test !isopen(env)
        @test_throws ErrorException pose(env)
    end
end

include("localize.jl")
include("expert.jl")
include("learner.jl")
include("readout.jl")
include("handoff.jl")
include("reacquire.jl")
include("learning_curve.jl")
include("demo_coverage.jl")
include("phase_readout.jl")
include("gradient_comparison.jl")
include("optimizer.jl")

has_models = get(ENV,"REPRODUCE_OFFLINE","0") != "1" &&
             all(name->isfile(joinpath(ACT.ASSETS,"$name.safetensors")),("lerobot","original","stats"))
if get(ENV,"ACT_REQUIRE_FULL","0") == "1" || (has_models && isfile(ACT.library()))
    ACT.library() == ACT.LIB || error("Fixtures require the default MuJoCo 3.3.7 backend")
    include("full_gradient.jl")
    include("full_io.jl")
    for name in (:lerobot,:original)
        @testset "Upstream policy and physics / $name" begin
            check_policy(name)
        end
    end
else
    @info "Run scripts/setup.jl to enable upstream policy and full gradient tests"
end
