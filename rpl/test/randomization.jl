@testset "FALCON training-only G1 dynamics" begin
    # Reverse joint order, supersede both inherited and explicit armature,
    # and retain the camera/comment layout of the released G1.
    defaults = """<default><joint armature="0.01"/></default>"""
    free = """<joint name="floating_base_joint" type="free"/>"""
    comment = """<!-- <joint name="waist_yaw_joint"/> <body name="unused"> -->"""
    joints = join("""<joint name="$name" armature="0.01" frictionloss="0.2" actuatorfrcrange="-88 88"/>"""
                  for name in reverse(R.G1_JOINT_NAMES))
    motors = join("""<motor joint="$name" ctrlrange="-50 50"/>""" for name in R.G1_JOINT_NAMES)
    base = """<motor joint="floating_base_joint" gear="1 0 0 0 0 0"/>"""
    links = ["pelvis"; ["$(side)_$(joint)_link" for side in ("left","right")
                       for joint in ("hip_pitch","hip_yaw","hip_roll","knee")]; "torso_link"; "right_ankle_roll_link"]
    inertial = """<inertial pos="1 2 3" mass="4" diaginertia="2 3 4"/>"""
    bodies = join("""<body name="$link">$comment<camera/>$inertial</body>""" for link in links)
    robot = "<mujoco>$defaults<worldbody>$free$joints$bodies</worldbody><actuator>$base$motors</actuator></mujoco>"
    scene = """<mujoco><include file="g1_29dof_freebase.xml"/><worldbody>
        <geom type="box"/><geom type="hfield" group="2" friction="1 0.005 0.0001"/>
        </worldbody></mujoco>"""
    seed = 825
    rng = Xoshiro(seed)
    fixed,same = R.training_xml(robot,scene,:slopes;randomize=false,rng)
    @test same == scene && rand(rng) == rand(Xoshiro(seed))
    @test occursin(defaults,fixed) && occursin(free,fixed) && occursin(bodies,fixed)
    @test count("armature=",fixed) == 30
    @test occursin(base,fixed) && count("frictionloss=\"0.01\"",fixed) == 29
    for (i,name) in pairs(R.G1_JOINT_NAMES)
        limit = Int(R.MOTOR_EFFORT[i])
        @test occursin("""name="$name" armature="$(R.MOTOR_ARMATURE[i])" frictionloss="0.01" actuatorfrcrange="$(-limit) $limit"/>""",fixed)
        @test occursin("""joint="$name" ctrlrange="$(-limit) $limit"/>""",fixed)
    end
    @test R.training_xml(robot,scene,:stairs_down;preset=:distill,randomize=false) == (fixed,scene)

    model,ground = R.training_xml(robot,scene,:stairs_up;rng=Xoshiro(seed))
    @test (model,ground) == R.training_xml(robot,scene,:stairs_up;rng=Xoshiro(seed))
    @test model != fixed && occursin(comment,model)
    @test count("friction=",ground) == count("priority=\"1\"",ground) == 1
    @test occursin("""<geom type="box"/>""",ground)
    # Exactly the pelvis and eight leg links scale. Addition on pelvis is
    # applied after the scale. All moments follow the net mass ratio.
    inertials = [m.match for m in eachmatch(r"<inertial[^>]*>",model)]
    draws = Xoshiro(seed)
    for i in 1:9
        mass = 4 * (0.9 + 0.3rand(draws))
        i == 1 && (mass += 4rand(draws)-1)
        @test parse(Float64,R._mjattr(inertials[i],"mass")) ≈ mass
        @test parse.(Float64,split(R._mjattr(inertials[i],"diaginertia"))) ≈ [2,3,4] .* (mass/4)
        @test R._mjattr(inertials[i],"pos") == "1 2 3"
    end
    offset = parse.(Float64,split(R._mjattr(inertials[10],"pos"))) - [1,2,3]
    @test all(0 .< abs.(offset) .<= [0.025,0.05,0.05])
    @test occursin("""mass="4" diaginertia="2 3 4"/>""",inertials[10])
    @test inertials[11] == inertial
    plane = """<geom type="plane" size="0 0 0.05"/>"""
    for (kind,preset,low) in ((:stairs_up,:expert,-0.6),(:stepping_stones_columns,:expert,-0.6),
                              (:stairs_up,:distill,-0.1),(:slopes,:expert,-0.1))
        _,xml = R.training_xml(robot,plane,kind;preset,rng=Xoshiro(seed))
        mu = parse(Float64,first(split(R._mjattr(xml,"friction"))))
        @test (1+low)/2 < mu < 1
        bucket = 64 * (2mu - 1 - low) / (1-low) - 0.5
        @test isapprox(bucket,round(bucket);atol=1e-12)
    end
    @test_throws ArgumentError R.training_xml(robot,scene,:unknown)
    @test_throws ArgumentError R.training_xml(robot,scene,:slopes;preset=:invalid)
    @test_throws ArgumentError R.training_xml(robot,"<mujoco/>",:slopes)
    @test_throws ArgumentError R.training_xml(replace(robot,joints=>""),scene,:slopes)
    @test_throws ArgumentError R.training_xml(replace(robot,motors=>""),scene,:slopes)
    @test_throws ArgumentError R.training_xml(replace(robot,bodies=>""),scene,:slopes)
end
