@testset "FALCON decoupled rewards and terminations" begin
    t = R.Terrain(:slopes;difficulty=0,roughness=false,rng=MersenneTwister(15))
    stairs = R.Terrain(:stairs_up;difficulty=0.5,rng=MersenneTwister(15))
    stones = R.Terrain(:stepping_stones_columns;difficulty=0.5,rng=MersenneTwister(15))
    x = [0f0;0;0.75f0;1;0;0;0;R.DEFAULT_ANGLES;zeros(Float32,35)]
    a = zeros(Float32,29)
    idle = R.Command()
    walk = R.Command(;vx=1,stand=1)
    reward(;tile=t,state=x,cmd=idle,action=a,h=R.RewardHistory(),kw...) =
        R.reward_step!(h,tile,state,cmd,action;kw...)

    @testset "Time limits, motion end and falls" begin
        @test R.termination(t,x,999).reason === :running
        @test R.termination(t,x,1000).reason === :timeout
        @test !R.termination(t,x,25;motion_length=1,motion_start=0.5).done
        @test R.termination(t,x,26;motion_length=1,motion_start=0.5).reason === :motion_end
        low = copy(x)
        low[3] = 0.3f0
        @test !R.termination(t,low,1).done
        low[3] = 0.29f0
        r = reward(state=low)
        @test r.reason === :low_height && r.done && !r.timeout && r.terminated
        @test r.terms.termination == -5f0
        last = reward(state=low,max_steps=1)
        @test last.timeout && last.done && !last.terminated
        @test last.terms.termination == 0
        for index in (5,6)
            tilted = copy(x)
            tilted[index] = 1
            @test R.termination(t,tilted,1).reason === :gravity
        end
        onstep = copy(x)
        onstep[1] = 1.37f0
        onstep[3] = R.ground_height(stairs,onstep[1],0)+0.26f0
        @test onstep[3] > 0.3
        @test R.termination(stairs,onstep,1).reason === :low_height
        # Rz(0) Ry(2 atan(1/3)) Rx(2 atan(1/3)) has zero yaw despite
        # nonzero quaternion z. Exactly one row of the 3×5 grid is high.
        onstep[1] = 0.955f0
        rise = R.ground_height(stairs,1.005,0)
        @test rise > 0
        onstep[3] = 0.3f0 + 0.26f0*rise
        tilted = copy(onstep)
        tilted[4:7] .= (0.9f0,0.3f0,0.3f0,-0.1f0)
        status = R.termination(stairs,tilted,1)
        @test status.base_height ≈ onstep[3]-rise/3
        @test status.base_height == R.termination(stairs,onstep,1).base_height
        @test status.reason === :low_height
        low[1:2] .= 2 # a deep pit, where raw pelvis z is used
        @test R.termination(stones,low,1).base_height == low[3]
    end

    @testset "Groups, commands, masks and coordinates" begin
        r = reward()
        @test length(r.terms)==50
        @test r.total ≈ 0.51f0
        @test r.upper_body ≈ 0.08f0
        @test r.lower_body+r.upper_body == r.total
        @test sum(values(r.terms)) ≈ r.total
        @test r.terms.tracking_heading ≈ 0.04f0
        @test r.terms.tracking_torso_orientation_stance ≈ 0.08f0
        @test r.terms.tracking_walk_base_height == 0
        @test reward(preset=:multiterrain).terms.tracking_lin_vel_x ≈ 0.08f0
        distill = reward(preset=:distill)
        @test distill.total ≈ 0.47f0
        @test distill.upper_body ≈ 0.16f0
        @test distill.lower_body+distill.upper_body ≈ distill.total+0.08f0
        @test reward(mean_difficulty=0.75).terms.terrain_progress ≈ 0.06f0
        rotated = copy(x)
        rotated[7] = 1 # 90° yaw after normalizing wxyz
        rotated[38] = 1
        rotated[39] = 0.5
        rw = reward(cmd=walk,state=rotated,tile=stones,heading=pi/2+2pi)
        @test rw.terms.tracking_lin_vel_x ≈ 0.1f0
        @test rw.terms.tracking_lin_vel_y ≈ 0.03f0
        @test rw.terms.tracking_heading ≈ 0.04f0
        @test rw.terms.penalty_lin_vel_z == 0
        @test rw.terms.tracking_stance_base_height == 0
        @test rw.terms.tracking_walk_base_height ≈ 0.02f0
        @test rw.terms.tracking_torso_orientation_tapping ≈ 0.02f0
        @test reward(cmd=walk,state=rotated).terms.penalty_lin_vel_z ≈ -0.01f0
        @test reward(tile=stones,heading=0.5).terms.tracking_heading ≈ 0.04/exp(1)
        crouch = R.Command(;height=0.65)
        @test reward(cmd=crouch,tile=stairs).terms.base_height ≈ -0.00125f0
        @test reward(cmd=crouch).terms.base_height ≈ -0.005f0
        torso = [0 0 1;0 1 0;-1 0 0]
        twist = R.Command(;waist=(0,0,pi/2))
        rt = reward(cmd=twist,torso_rotation=torso,torso_angular_velocity=[1,0,0])
        @test rt.terms.tracking_torso_orientation_stance ≈ 0.08f0
        @test rt.terms.penalty_ang_vel_xy_torso == 0
    end

    @testset "Action, joint and end-effector histories" begin
        h = R.RewardHistory()
        action = copy(a)
        action[[15,16]] .= [2,3]
        state = copy(x)
        state[42+1] = 2
        state[42+29] = 25
        state[7+1] = 3
        state[7+4] = 0.01
        state[7+16] = 0.2
        torques = copy(a)
        torques[[1,4,29]] .= [10,20,5]
        vel = Float32[3 0;4 0;0 1]
        first = reward(;h,state,action,torques,hand_velocities=vel,hand_angular_velocities=vel)
        @test h.step==1
        @test first.terms.penalty_lower_body_action_rate ≈ -0.04f0
        @test first.terms.penalty_upper_body_action_rate ≈ -0.09f0
        @test first.terms.penalty_lower_body_dof_acc ≈ -5f-5
        @test first.terms.penalty_upper_body_dof_acc ≈ -2.5f-7*(25/0.02)^2*0.02
        @test first.terms.penalty_lower_body_torques ≈ -4f-4
        @test first.terms.limits_upper_body_torque ≈ -0.001f0
        @test first.terms.limits_upper_body_dof_vel ≈ -0.1f0
        @test first.terms.limits_lower_body_dof_pos < 0
        @test first.terms.penalty_negative_knee_joint ≈ -0.02f0
        @test first.terms.tracking_upper_body_dofs ≈ 0.08f0*exp(-0.4f0)
        @test first.terms.penalty_ee_lin_acc == 0
        fill!(vel,0)
        second = reward(;h,state,action,torques,hand_velocities=vel,hand_angular_velocities=vel)
        @test second.terms.penalty_lower_body_dof_acc == 0
        @test second.terms.penalty_upper_body_dof_acc == 0
        @test second.terms.penalty_lower_body_action_rate == 0
        @test second.terms.penalty_ee_lin_acc ≈ -0.012f0
        @test second.terms.penalty_ee_ang_acc ≈ -0.0012f0
        R.reset_rewards!(h)
        @test h.step==0 && all(iszero,h.action) && all(iszero,h.velocity)
        unscaled = reward(;state,action,torques,penalty_scale=0)
        @test unscaled.terms.limits_upper_body_dof_vel == 0
        @test unscaled.terms.penalty_negative_knee_joint ≈ -0.02f0
        hm = reward(;state,torques,preset=:distill,joint_accelerations=ones(29))
        @test hm.terms.penalty_lower_body_torques ≈ -8f-5
        @test hm.terms.penalty_lower_body_dof_acc ≈ -4f-8
    end

    @testset "Contact filtering, slip, forces and footprint sampling" begin
        h = R.RewardHistory()
        foot_forces = Float32[0 0;0 0;0 120]
        reward(;h,cmd=walk,tile=stairs,foot_forces)
        foot_forces[3,1] = 420
        second = reward(;h,cmd=walk,tile=stairs,foot_forces,hand_force_z=-20)
        @test second.terms.feet_air_time ≈ (0.04f0-0.5f0)*0.02f0
        @test second.terms.penalty_diff_feet_air_time ≈ -0.002f0
        @test second.terms.penalty_feet_contact_forces ≈ -0.01f0
        @test second.terms.penalty_contact ≈ -0.08f0
        foot_forces[3,1] = 0
        reward(;h,cmd=walk,tile=stairs,foot_forces)
        @test h.air_time[1]==0 # one extra filtered-contact tick
        reward(;h,cmd=walk,tile=stairs,foot_forces)
        @test h.air_time[1]==0.02f0
        foot_forces[:,1] .= [120,0,200]
        foot_velocities = [0 0;0 0;1 0]
        @test reward(;tile=stairs,foot_forces).terms.penalty_stumble ≈ -1f0
        @test reward(;foot_forces).terms.penalty_stumble == 0
        @test reward(;foot_forces,foot_velocities).terms.penalty_contact_no_vel ≈ -0.2f0
        foot_positions = [0 0;0.06 -0.06;0.04 0.09]
        mat = Matrix{Float32}(I,3,3)
        for preset in (:expert,:distill)
            z = reward(;foot_positions,foot_rotations=(mat,mat),foot_forces,
                         knee_positions=foot_positions,preset)
            @test z.terms.penalty_foothold ≈ -0.2f0 # one unsupported sole
            @test z.terms.penalty_close_feet_xy ≈ -0.2f0
            @test z.terms.penalty_close_knees_xy ≈ -0.2f0
            @test z.terms.penalty_feet_ori == 0
            @test z.terms.penalty_contact == 0
        end
        foot_positions[1:2,1] .= 2
        edge = reward(;tile=stones,cmd=walk,foot_positions,foot_forces)
        @test edge.terms.penalty_feet_edge ≈ -0.1f0
        @test reward(;tile=stones,foot_positions,foot_forces).terms.penalty_feet_edge == 0
    end

    @testset "Reject invalid measurements before advancing history" begin
        h = R.RewardHistory()
        @test_throws ArgumentError reward(;h,preset=:unknown)
        @test_throws ArgumentError reward(;h,state=zeros(71))
        @test_throws ArgumentError reward(;h,dt=0)
        @test_throws ArgumentError reward(;h,penalty_scale=-0.2)
        @test_throws ArgumentError reward(;h,torso_rotation=zeros(3,3))
        @test_throws ArgumentError reward(;h,foot_forces=fill(NaN,3,2))
        @test_throws DimensionMismatch reward(;h,hand_velocities=zeros(2,3))
        @test_throws DimensionMismatch reward(;h,torques=zeros(28))
        @test h.step == 0
    end
end
