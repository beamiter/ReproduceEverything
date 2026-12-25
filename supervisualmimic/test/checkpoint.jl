module CheckpointCLI
include("../scripts/train.jl")
import Serialization
struct InterruptedSave end
function Serialization.serialize(io::IO, ::InterruptedSave)
    write(io,"incomplete")
    error("interrupted")
end
end

@testset "Training checkpoint" begin
    # Tiny CPU fixture independent of downloaded models and MuJoCo.
    rng = Xoshiro(19)
    cfg = TrainingConfig(horizon=8, actor_hidden=(4,4), feature_dim=4)
    actor = init_actor(rng,670;hidden=cfg.actor_hidden,feature_dim=cfg.feature_dim)
    net() = SVM._network(SVM._actor_mlp(rng,2,(4,4),1),cfg.lr)
    probe = TerrainProbe(SVM._ProbePoint[],1,0.25,0,0)
    camera = (body=0,pos=[0,0,0],pitch=0.0,width=1,height=1,focal=(1,1),
              center=(0.5,0.5),near=0.25,far=3.25)
    tr = Trainer(cfg,SVM.GenCoordTask(29),probe,DepthCamera((;camera,capsules=nothing)),
                 SVM._network(actor,cfg.lr;actor=true),net(),net(),SVM._Moments(93),
                 SVM._Moments(670),SVM._Moments(68),SVM._Moments(29),NamedTuple[],rng)
    SVM._observe!(tr.obs,randn(rng,Float32,93,3))
    push!(tr.replay,(states=randn(rng,Float32,71,2),actions=zeros(Float32,29,1),
                     sensors=zeros(Float32,93,1),boxes=Vector{Float64}[],
                     ref=zeros(Float32,71,9),commands=zeros(Float32,15,9)))
    sampler = ReturnSampler([20,30];horizon=2)
    record_return!(sampler,1,10,0.4)
    record_step!(sampler,2,2,0.25)
    function step!(net)
        g = (hidden=(nothing,(affine=(w=ones(Float32,4,4),),)),output=(b=Float32[0.5],))
        SVM._optimize!(net.optimizer,net.params,g)
    end
    step!(tr.world)
    mktempdir() do out
        paths = joinpath.(out,["a.npz","b.npz"])
        write(paths[1],"left")
        write(paths[2],"right")
        manifest = training_manifest(paths)
        @test_throws ArgumentError training_manifest(String[])
        path = joinpath(out,"checkpoint.jls")
        @test_throws ArgumentError load_checkpoint(path)
        args = (;set="php5",batch=2,manifest)
        firstline = "{\"iteration\":1}\n"
        line = "{\"iteration\":2}\n"
        metrics = (;prefix=CheckpointCLI._row_digest("",firstline), line)
        save_checkpoint(path,tr,sampler;iteration=2,metrics,args...)
        cp = load_checkpoint(path;config=cfg,args...)
        @test cp.iteration == 2
        @test_throws ArgumentError load_checkpoint(path;joint_residual=true)
        @test cp.trainer.replay == tr.replay
        @test cp.trainer.actor.params == tr.actor.params
        @test cp.trainer.critic.params == tr.critic.params
        @test cp.trainer.obs.mu == tr.obs.mu && cp.trainer.obs.count == 3
        @test cp.trainer.obs.variance == tr.obs.variance
        @test cp.sampler.probabilities == sampler.probabilities
        @test record_step!(cp.sampler,2,3,0.5) == record_step!(sampler,2,3,0.5)
        draw(t,s) = [sample_start(t.rng,s) for _ in 1:16]
        @test draw(cp.trainer,cp.sampler) == draw(tr,sampler)
        # Both Adam and Muon must continue from their accumulated state.
        step!(tr.world)
        step!(cp.trainer.world)
        @test cp.trainer.world.params == tr.world.params
        @test cp.trainer.world.optimizer.state.output.b.step == 2

        @test_throws ArgumentError load_checkpoint(path;set="parkour16")
        @test_throws ArgumentError load_checkpoint(path;batch=4)
        @test_throws ArgumentError load_checkpoint(path;config=TrainingConfig())
        @test_throws ArgumentError load_checkpoint(path;manifest=training_manifest(reverse(paths)))
        write(paths[2],"changed")
        @test_throws ArgumentError load_checkpoint(path;manifest=training_manifest(paths))
        @test_throws ArgumentError save_checkpoint(path,tr,sampler;iteration=-1,args...)
        files = readdir(out)
        @test_throws ErrorException SVM._atomic_serialize(path,CheckpointCLI.InterruptedSave())
        @test files == readdir(out)
        @test load_checkpoint(path).iteration == 2

        log = joinpath(out,"metrics.jsonl")
        for text in ("",line,firstline*"wrong",firstline*line*line)
            write(log,text)
            @test_throws ArgumentError CheckpointCLI._resume_log(log,cp)
            @test read(log,String) == text
        end
        for tail in ("",line[1:6],line)
            write(log,firstline*tail)
            @test CheckpointCLI._resume_log(log,cp) == CheckpointCLI._row_digest(metrics.prefix,line)
            @test read(log,String) == firstline*line
        end
        CheckpointCLI._export_vision(out,tr,1,false)
        @test !isdir(joinpath(out,"snapshots"))
        CheckpointCLI._export_vision(out,tr,2,true)
        vision = joinpath(out,"vision.jls")
        @test_throws ErrorException CheckpointCLI._check_snapshots(out,0)
        @test_throws ErrorException CheckpointCLI._check_snapshots(out,1)
        @test isnothing(CheckpointCLI._check_snapshots(out,2))
        @test read(vision) == read(joinpath(out,"snapshots","2","vision.jls"))
        @test_throws ArgumentError load_checkpoint(vision)
    end
end
