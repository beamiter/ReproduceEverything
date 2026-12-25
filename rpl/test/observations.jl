@testset "G1 motor order and exported depth student inputs" begin
    names = R.G1_JOINT_NAMES
    @test names[[1,7,13,16,23,29]] == ["left_hip_pitch_joint","right_hip_pitch_joint",
        "waist_yaw_joint","left_shoulder_pitch_joint","right_shoulder_pitch_joint","right_wrist_yaw_joint"]
    @test R.DEFAULT_ANGLES == [repeat(Float32[-0.1,0,0,0.3,-0.2,0],2);zeros(Float32,17)]
    @test R.MOTOR_KP[[4,11,13,14,26]] == [150,40,200,40,40]
    @test R.MOTOR_KD[[4,11,13,14,26]] == [4,2,5,5,1]
    @test_throws ArgumentError R.joint_order([names[1:28];names[1]])

    # A non-involutory permutation exposes swapping the gather and scatter directions.
    perm = circshift(collect(1:29),5)
    h = R.ObservationHistory(names[perm])
    @test h.order == invperm(perm)
    raw = Float32.(1:29)
    raw[1],raw[end] = -120,120
    action = clamp.(raw,-100f0,100f0)
    @test R.joint_targets(h,raw) == (R.DEFAULT_ANGLES .+ 0.25f0 .* action)[perm]
    @test_throws DimensionMismatch R.joint_targets(h,zeros(28))
    @test_throws ArgumentError R.joint_targets(h,fill(NaN,29))
    upper = Float32.(1:14) ./ 20
    cmd = R.Command(; vx=0.75,vy=-0.25,yaw_rate=0.5,height=0.6,stand=1,waist=(1,2,3),upper)
    x = zeros(Float32,71)
    x[4:7] .= 0.5f0 # body x → world y, y → z, z → x
    angles = Float32.(1:29) ./ 32
    rates = Float32.(-29:-1)
    x[8:36] .= angles[perm]
    x[37:42] .= (4,5,6,1,2,3)
    x[43:71] .= rates[perm]
    depth = reshape(collect(range(0.1f0,2f0; length=2592)),48,27,2)
    o = R.observe!(h,x,cmd,raw,depth)
    frame = [action;Float32[0.5,0.75,0.25,0.5,1.2,0.75,-0.25,1,1,2,3];
             angles .- R.DEFAULT_ANGLES;0.05f0 .* rates;Float32[0,-1,0];upper]
    @test o.actor_state_obs == o.actor_teacher_state_obs == [zeros(Float32,460);frame]
    @test o.command_lin_vel_obs == Float32[0.75,-0.25]
    expected = [(depth[i,j,k]-0.1f0)/1.9f0-0.5f0 for k in 1:2 for j in 1:27 for i in 1:48]
    @test o.perception_obs == [zeros(Float32,2592);expected]
    packed = R.student_inputs(o)
    @test size(packed.actor_obs_lower_body) == (5761,)
    @test size(packed.actor_obs_upper_body) == (575,)
    @test packed.actor_obs_upper_body == o.actor_state_obs
    @test packed.actor_obs_lower_body == [o.actor_state_obs;o.perception_obs;o.command_lin_vel_obs]
    @test all(v -> eltype(v) === Float32,packed)
    x[40:42] .= (2,3,1)
    @test R.observe!(R.ObservationHistory(names[perm]),x,cmd,raw,depth; local_angular=true) == o
end

@testset "Time-major histories and depth cadence" begin
    h = R.ObservationHistory()
    x = zeros(Float32,71)
    x[4] = 1
    x[8:36] .= R.DEFAULT_ANGLES
    c = R.Command()
    observe(t) = R.observe!(h,x,c,fill(t+1,29),fill(0.1f0+t*0.19f0,48,27,2))
    readings = observe.(0:10)
    @test readings[1].actor_state_obs[1:115:end] == [0,0,0,0,1]
    @test readings[11].actor_state_obs[1:115:end] == [7,8,9,10,11]
    @test readings[1].perception_obs == readings[5].perception_obs
    @test readings[6].perception_obs == readings[10].perception_obs
    @test readings[1].perception_obs[[1,end]] == [0,-0.5]
    @test readings[6].perception_obs[[1,end]] ≈ [-0.5,0]
    @test readings[11].perception_obs[[1,end]] ≈ [0,0.5]
    R.reset_history!(h)
    warm = observe(0)
    @test warm.perception_obs[[1,end]] ≈ [0.5,-0.5]
    @test warm.actor_state_obs[1:115:end] == [8,9,10,11,1]
    R.reset_history!(h; clear=true)
    @test observe(0) == first(readings)

    # Camera manager clips before bicubic resizing, so overshoot can be intentional.
    d = fill(2.1f0,48,27,2)
    d[1] = 0
    @test R.normalize_depth(d)[[1,end]] == [-0.5,0.5]
    raw = R.normalize_depth(d; preclipped=true)
    @test raw[1] < -0.5 && raw[end] > 0.5
end

@testset "Distillation measurement noise and validation" begin
    h = R.ObservationHistory()
    x = zeros(Float32,71)
    c, a, d = R.Command(), zeros(Float32,29), fill(1f0,48,27,2)
    @test_throws ArgumentError R.observe!(h,x,c,a,d)
    x[4] = 1
    x[8:36] .= R.DEFAULT_ANGLES
    @test_throws DimensionMismatch R.observe!(h,x[1:70],c,a,d)
    @test_throws DimensionMismatch R.observe!(h,x,c,a,zeros(2,27,48))
    @test_throws ArgumentError R.observe!(h,x,c,a,fill(NaN,48,27,2))
    @test_throws ArgumentError R.Command(;stand=2)
    @test_throws ArgumentError R.Command(;vx=Inf)
    @test_throws DimensionMismatch R.Command(;upper=zeros(15))
    @test h.tick == 0
    o = R.observe!(h,x,c,a,d;noise=true,rng=MersenneTwister(1234))
    clean = R.observe!(R.ObservationHistory(),x,c,a,d)
    @test o.actor_teacher_state_obs == clean.actor_state_obs
    @test o.perception_obs == clean.perception_obs
    delta = o.actor_state_obs .- o.actor_teacher_state_obs
    @test iszero(delta[1:500]) && iszero(delta[559:end])
    @test 0 < maximum(abs,delta[501:529]) <= 0.01f0
    @test 0 < maximum(abs,delta[530:558]) <= 0.005001f0
    @test R.observe!(R.ObservationHistory(),x,c,a,d;noise=true,rng=MersenneTwister(1234)) == o
end
