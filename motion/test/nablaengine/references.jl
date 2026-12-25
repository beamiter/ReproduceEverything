include("../../scripts/nabla_references.jl")

@testset "Nabla reference options, sustained and endurance arm motions" begin
    R = NablaReferences
    for slow in (false,true), sustained in (false,true), endurance in (false,true)
        args = ["g1"]
        sustained && push!(args,"--sustained")
        endurance && push!(args,"--endurance")
        push!(args,"out")
        slow && push!(args,"--long-tests")
        @test R.options(args) == ("g1","out",slow,sustained,endurance)
    end
    mktempdir() do dir
        out = joinpath(dir,"out")
        for flags in (["--unknown"],["--sustained","--sustained"],["--endurance","--endurance"],
                      ["--long-tests","--long-tests"],["--sustained","extra"])
            @test_throws "Usage:" R.main(["g1",out,flags...])
        end
        @test !ispath(out)
    end

    # Interleave the joints to catch assumptions about model order.
    names = ["left_shoulder_pitch_joint","right_elbow_joint",
             "right_shoulder_pitch_joint","left_elbow_joint"]
    tree = SM.DifferentiableSkeleton(parents=[0,1,1,1,1],joint_bodies=2:5,
        body_positions=zeros(3,5),body_quaternions=repeat([1,0,0,0],1,5),
        joint_positions=zeros(3,4),joint_axes=repeat([0,1,0],1,4))
    task = SM.GenCoordTask(4;dt=1f0/60,neutral_position=[0.2,0.6,0.2,0.6],skeleton=tree)
    env = NE.Env(NE.Model(task;mass=ones(5),inertia=repeat(Matrix{Float64}(I,3,3),1,1,5),
        joint_names=names))
    clips = map(pulses -> R.sustained_reference(env,pulses),R.SUSTAINED)
    @test keys(clips) == (:stand,:alternating,:repeated,:staggered)
    @test all(==(clips.stand[:,1]),eachcol(clips.stand))
    @test clips.stand[8:11,1] == task.neutral_position
    function check_clip(clip,steps,tol)
        @test size(clip) == (SM.state_dim(task),steps+1)
        @test all(==(clips.stand[1:7,1]),eachcol(clip[1:7,:]))
        q, v = clip[8:11,:], clip[18:21,:]
        @test q[:,1] == q[:,end] == task.neutral_position
        @test maximum(abs,v[:,[1,end]]) < 1e-6
        # Check velocity consistency on every interval, including seams.
        @test maximum(abs,diff(q;dims=2).*60 .- (v[:,1:end-1] .+ v[:,2:end])./2) < tol
    end
    for clip in clips
        check_clip(clip,360,0.00055)
    end
    long = map(t -> R.sustained_reference(env,t.pulses; steps=t.steps),R.ENDURANCE)
    @test keys(long) == (:relay,:wave,:offset)
    mktempdir() do dir
        for (name,steps,tol) in ((:relay,480,0.00076),(:wave,480,0.00055),(:offset,720,0.00012))
            clip = long[name]
            check_clip(clip,steps,tol)
            path = NE.save_motion(joinpath(dir,string(name,".npz")),env,clip)
            @test SM.load_motion(path,env) == clip
        end
    end
    for (clip,left,right) in ((clips.alternating,[45,225],[135,315]),
                              (clips.repeated,[60,180,300],[60,180,300]),
                              (clips.staggered,[90,270],[105,255]),
                              (long.relay,[120,280,440],[40,200,360]),
                              (long.wave,[45,165,315,435],[45,165,315,435]),
                              (long.offset,[75,255,435,615],[105,285,465,645]))
        for (shoulder,elbow,peaks) in ((8,11,left),(10,9,right))
            @test findall(==(-0.42f0),clip[shoulder,:]) == peaks .+ 1
            @test findall(==(0.25f0),clip[elbow,:]) == peaks .+ 1
        end
    end
end
