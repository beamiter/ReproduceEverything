import ZipArchives

@testset "FALCON ACCAD upper-body references" begin
    # Write a three-frame C-order NPZ. Each motor and frame has a distinct
    # marker so a root offset or axis-order error is visible.
    function npy(data,shape,descr)
        io = IOBuffer()
        write(io,UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59,1,0])
        header = rpad("{'descr': '$descr', 'fortran_order': False, 'shape': $shape, }",117)*"\n"
        write(io,htol(UInt16(sizeof(header))),header)
        write(io,htol.(data))
        return take!(io)
    end
    positions = reshape(Float32.(1:108),36,3)
    velocities = reshape(Float32.(-105:-1),35,3)
    mktempdir() do dir
        file = joinpath(dir,"reference.npz")
        function archive(; rate=30,partial=false,columns=36)
            ZipArchives.ZipWriter(file) do w
                ZipArchives.zip_writefile(w,"fps.npy",npy(Int64[rate],"(1,)","<i8"))
                ZipArchives.zip_writefile(w,"joint_pos.npy",npy(positions,"(3, $columns)","<f4"))
                partial || ZipArchives.zip_writefile(w,"joint_vel.npy",npy(velocities,"(3, 35)","<f4"))
            end
        end
        archive()
        m = R.load_upper_motion(file)
        @test m.position == positions[23:36,:] && m.velocity == velocities[22:35,:]
        @test m.fps == 30 && m.duration == 10
        @test R.load_upper_motion(file;duration=nothing).duration ≈ 2/30
        @test R.upper_pose(m,-1) == positions[23:36,1]
        @test R.upper_pose(m,5) == positions[23:36,2]
        @test R.upper_pose(m,7.5) == (positions[23:36,2]+positions[23:36,3])/2
        @test R.upper_pose(m,15) == positions[23:36,3]
        @test_throws ArgumentError R.upper_pose(m,NaN)
        archive(;partial=true)
        @test_throws ArgumentError R.load_upper_motion(file)
        archive(;rate=0)
        @test_throws ArgumentError R.load_upper_motion(file)
        archive(;columns=29)
        @test_throws ArgumentError R.load_upper_motion(file)
    end
end

@testset "Motion reset, lookahead, frozen pose and command timing" begin
    t = repeat(Float32[0 5 10],14,1)
    motion = R.UpperMotion(t,2t)
    s = R.CommandSampler(:stairs_up; motion,rng=MersenneTwister(37),scale=0.5)
    R.reset_commands!(s;start_time=1)
    reset = R.upper_reset(s;previous_steps=25)
    @test reset.position ≈ fill(0.75,14)
    @test reset.velocity ≈ fill(1.5,14)
    s.frozen = false
    @test collect(R.command_step!(s,0).upper) ≈ fill(0.51,14)
    s.frozen = true
    s.frozen_time = 4
    @test R.command_step!(s,0).upper == R.command_step!(s,0).upper == ntuple(_ -> 2f0,14)
    s.step = 499
    s.heading = 0
    s.command = R.Command(;stand=1)
    @test R.command_step!(s,Float32(pi)).yaw_rate == 1
    @test s.step == 500 && s.heading == 0
    R.command_step!(s,0)
    @test s.step == 501 && !iszero(s.heading)
    s.command = R.Command(;stand=1)
    s.heading = -3.1f0
    @test R.command_step!(s,3.1).yaw_rate ≈ pi-3.1 atol=1e-6
    @test_throws ArgumentError R.reset_commands!(s;start_time=11)
    @test_throws ArgumentError R.upper_reset(s;previous_steps=-1)
    @test_throws ArgumentError R.CommandSampler(:unsupported)
    @test_throws ArgumentError R.CommandSampler(:slopes;preset=:unknown)
    @test_throws ArgumentError R.CommandSampler(:slopes;waist_scale=1.1)
    empty = R.CommandSampler(:slopes;rng=MersenneTwister(9),waist_scale=0,height_scale=0)
    @test all(iszero,R.upper_reset(empty))
    for _ in 1:10
        c = R.command_step!(R.reset_commands!(empty),0.0)
        @test c.height == 0.75 && all(iszero,c.waist) && all(iszero,c.upper)
    end
end

@testset "Terrain-dependent stance and independent tapping draws" begin
    for (preset,kind,p) in ((:distill,:slopes,0.4),(:distill,:stairs_up,0.2),
                            (:distill,:stepping_stones_columns,0.2),(:expert,:slope_down,0.4),
                            (:expert,:stairs_down,0.3),(:expert,:stepping_stones_columns,0.3))
        s = R.CommandSampler(kind; preset,rng=MersenneTwister(92))
        standing = tapping = yaw = pitch = 0
        valid = true
        n = 10000
        for _ in 1:n
            c = R.command_step!(R.reset_commands!(s),0f0)
            valid &= c.vy == 0 && abs(c.vx) <= 1 && abs(c.yaw_rate) <= 1
            if iszero(c.stand)
                standing += 1
                yaw += !iszero(c.waist[1])
                pitch += !iszero(c.waist[3])
                valid &= c.vx == c.yaw_rate == c.waist[2] == 0 && 0.45f0 <= c.height <= 0.75f0
            else
                tapping += iszero(c.vx)
                expected = kind === :stepping_stones_columns ? 0 : clamp(0.5s.heading,-1,1)
                valid &= all(iszero,c.waist) && c.height == 0.75 && abs(c.yaw_rate-expected) < 1e-6
            end
        end
        @test valid
        @test standing/n ≈ p atol=0.02
        @test yaw/standing ≈ (preset === :distill ? 0.9 : 0.75) atol=0.04
        @test pitch/standing ≈ 0.75 atol=0.04
        # The radius-0.2 deadband removes π·0.2²/4 of the unmasked square.
        @test tapping/n ≈ (1-p)*(p + (1-p)*pi*0.01) atol=0.02
    end
end
