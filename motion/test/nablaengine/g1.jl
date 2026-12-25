@testset "G1 MJCF import without MuJoCo or mesh assets" begin
    # A synthetic branched 29-hinge model exercises frame transforms and class
    # inheritance without requiring a checkout of the upstream robot assets.
    leg = ("hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll")
    arm = ("shoulder_pitch","shoulder_roll","shoulder_yaw","elbow","wrist_roll","wrist_pitch","wrist_yaw")
    function chain(prefix, links, children="")
        io = IOBuffer()
        for link in links
            name = prefix * link
            body = name == "waist_pitch" ? "torso_link" : name * "_link"
            println(io, """
                <body name="$body" pos="0 0 -0.1">
                  <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
                  <joint name="$(name)_joint" pos="0.2 0 0" axis="0 2 0" range="-2 1"/>
                """)
            link == "ankle_roll" && println(io,
                """<geom class="sole" fromto="-0.05 0 -0.02 0.10 0 -0.02"/>""")
        end
        print(io,children,"</body>"^length(links))
        return String(take!(io))
    end
    arms = chain("left_",arm) * chain("right_",arm)
    upper = chain("waist_",("yaw","roll","pitch"),arms)
    fixture = """
        <mujoco>
          <compiler angle="radian"/>
          <default>
            <default class="robot">
              <geom type="sphere" size="0.07"/>
              <default class="visual">
                <geom type="mesh" contype="0" conaffinity="0"/>
              </default>
              <default class="collision">
                <geom type="capsule" size="0.03"/>
                <default class="sole"><geom size="0.01"/></default>
              </default>
            </default>
          </default>
          <worldbody>
            <body name="pelvis" pos="0 0 0.8" quat="1 0 0 1" childclass="robot">
              <freejoint/>
              <inertial mass="2" pos="1 0 0" quat="2 0 0 1" diaginertia="2 3 4"/>
              <geom class="visual" mesh="unused"/>
              <geom pos="0.1 0 0"/>
              $(chain("left_",leg))
              $(chain("right_",leg))
              $upper
            </body>
          </worldbody>
        </mujoco>
        """
    mktempdir() do dir
        path = joinpath(dir,"g1.xml")
        write(path,fixture)
        contact = NE.ContactConfig(friction=0.35)
        model = NE.load_g1(path;dt=0.01,decimation=2,contact)
        task = model.task
        tree = task.skeleton
        @test (task.dt, task.decimation, model.contact) == (0.01f0, 2, contact)
        @test task.joints == 29
        initial = SM.state(NE.Env(model))
        @test initial[1:3] == [0,0,0.8f0]
        @test initial[4:7] ≈ normalize(Float32[1,0,0,1])
        @test initial[8:36] == task.neutral_position && iszero(initial[37:end])
        @test model.mass == [2; ones(29)]
        @test model.com[:,1] == [1,0,0]
        @test model.inertia[:,:,1] ≈ [2.64 -0.48 0; -0.48 2.36 0; 0 0 4]
        @test model.inertia[:,:,2] == I
        @test tree.parents[[1,2,7,8,14,17,24]] == [0,1,6,1,1,16,16]
        @test tree.tracked_bodies == [1,3,5,7,9,11,13,16,18,20,23,25,27,30]
        @test tree.joint_bodies == 2:30
        @test tree.joint_axes[:,1] == [0,1,0]
        @test tree.joint_positions[:,1] == [0.2f0,0,0]
        @test model.joint_names[[1,15,29]] == ["left_hip_pitch_joint","waist_pitch_joint","right_wrist_yaw_joint"]
        @test all(==(-2),model.lower) && all(==(1),model.upper)
        @test all(==(-1.85f0),task.joint_lower) && all(==(0.85f0),task.joint_upper)
        @test task.neutral_position[[1,4,5,17,24]] == [-0.312f0,0.669f0,-0.363f0,0.2f0,-0.2f0]
        motors = SM._g1_motor.(model.joint_names)
        @test model.armature == getproperty.(motors,:armature)
        @test model.stiffness == getproperty.(motors,:stiffness)
        @test model.damping == getproperty.(motors,:damping)
        @test model.effort_limit == getproperty.(motors,:effort)
        @test task.action_scale == Float32.(0.25 .* model.effort_limit ./ model.stiffness)
        @test [c.body for c in model.contacts] == [1,7,7,13,13]
        @test [c.radius for c in model.contacts] == [0.07,0.01,0.01,0.01,0.01]
        @test model.contacts[1].point == [0.1,0,0]
        @test model.contacts[2].point == [-0.05,0,-0.02]
        @test model.contacts[3].point == [0.1,0,-0.02]
        @test_throws ArgumentError NE.load_g1(path;dt=Inf)
        @test_throws ArgumentError NE.load_g1(path;decimation=0)
        for edit in ("radian"=>"degree", "mass=\"2\""=>"mass=\"-2\"",
                     "2 0 0 1"=>"0 0 0 0", "2 3 4"=>"2 3 9", "0 2 0"=>"0 0 0",
                     "-2 1"=>"2 1", "capsule"=>"box", "0.01"=>"0",
                     "left_elbow_link"=>"missing", "left_hip_roll_joint"=>"left_hip_pitch_joint",
                     "right_knee_joint"=>"unknown_joint", "<freejoint/>"=>"",
                     "<freejoint/>"=>"<freejoint/><include file=\"part.xml\"/>",
                     "<worldbody>"=>"<include file=\"extra.xml\"/><worldbody>")
            write(path,replace(fixture,edit;count=1))
            @test_throws ArgumentError NE.load_g1(path)
        end
    end
end
