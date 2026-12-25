include("../../scripts/nabla_references.jl")

@testset "Nabla reference options and sustained arm motions" begin
    R = NablaReferences
    @test R.options(["g1","out"]) == ("g1","out",false,false)
    @test R.options(["g1","out","--long-tests"]) == ("g1","out",true,false)
    @test R.options(["--sustained","g1","out"]) == ("g1","out",false,true)
    @test R.options(["g1","--sustained","out","--long-tests"]) == ("g1","out",true,true)
    mktempdir() do dir
        out = joinpath(dir,"out")
        for flags in (["--unknown"],["--sustained","--sustained"],
                      ["--long-tests","--long-tests"],["--sustained","extra"])
            @test_throws "Usage:" R.main(["g1",out,flags...])
        end
        @test !ispath(out)
    end

    # Interleave the joints to catch assumptions about model order.
    names = ["left_shoulder_pitch_joint","right_elbow_joint",
             "right_shoulder_pitch_joint","left_elbow_joint"]
    task = SM.GenCoordTask(4;dt=1f0/60,neutral_position=[0.2,0.6,0.2,0.6])
    env = (; task,joint_names=names)
    clips = map(pulses -> R.sustained_reference(env,pulses),R.SUSTAINED)
    @test keys(clips) == (:stand,:alternating,:repeated,:staggered)
    @test all(==(clips.stand[:,1]),eachcol(clips.stand))
    @test clips.stand[8:11,1] == task.neutral_position
    for clip in clips
        @test size(clip) == (SM.state_dim(task),361)
        @test clip[1:7,:] == clips.stand[1:7,:]
        q, v = clip[8:11,:], clip[18:21,:]
        @test q[:,1] == q[:,end] == task.neutral_position
        @test maximum(abs,v[:,[1,end]]) < 1e-6
        # Check velocity consistency on every interval, including seams.
        @test maximum(abs,diff(q;dims=2).*60 .- (v[:,1:end-1] .+ v[:,2:end])./2) < 0.00055
    end
    for (clip,left,right) in ((clips.alternating,[45,225],[135,315]),
                              (clips.repeated,[60,180,300],[60,180,300]),
                              (clips.staggered,[90,270],[105,255]))
        for (shoulder,elbow,peaks) in ((8,11,left),(10,9,right))
            @test findall(==(-0.42f0),clip[shoulder,:]) == peaks .+ 1
            @test findall(==(0.25f0),clip[elbow,:]) == peaks .+ 1
        end
    end
end
