import ZipArchives
# Reversed joint order, a non-first torso and mixed f32/f64 arrays exercise
# the interchange contract independently of optional Python utilities.
function motion_fixture(path,p; n=4,fps=50,duplicate=false,torso="torso_link",
                        quaternion=1.,bad_rate=false,nonfinite=false,missing_vel=false)
    function npy(a,shape,descr)
        io = IOBuffer()
        write(io,UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59,1,0])
        header = rpad("{'descr': '$descr', 'fortran_order': False, 'shape': $shape, }",117)*"\n"
        write(io,UInt16(sizeof(header)),header,a)
        take!(io)
    end
    function labels(names)
        data = zeros(UInt32,32,length(names))
        for (i,name) in enumerate(names)
            data[1:length(name),i] .= UInt32.(collect(name))
        end
        npy(data,"($(length(names)),)","<U32")
    end
    names = reverse(p.names)
    duplicate && (names[1] = names[2])
    pos = reshape(Float32.(1:36n),36,n)
    nonfinite && (pos[1] = NaN)
    xyz = reshape(Float64.(1:6n),3,2,n)
    quat = zeros(4,2,n)
    quat[1,2,:] .= .8quaternion
    quat[3,2,:] .= .6quaternion
    ZipArchives.ZipWriter(path) do w
        put(k,v) = ZipArchives.zip_writefile(w,"$k.npy",v)
        put("joint_names",labels(names))
        put("body_names",labels(["world",torso]))
        put("fps",npy(Int64[fps],"(1,)","<i8"))
        put("joint_pos",npy(pos,"($n, 36)","<f4"))
        m = bad_rate ? n-1 : n
        missing_vel || put("joint_vel",npy(Float64.(-(1:35m)),"($m, 35)","<f8"))
        put("body_pos_w",npy(xyz,"($n, 2, 3)","<f8"))
        put("body_quat_w",npy(quat,"($n, 2, 4)","<f8"))
    end
end

@testset "Custom G1 motion import, clocks and ONNX constants" begin
    mktempdir() do dir
        base = load_policy(:dance_ppo)
        file = joinpath(dir,"clip.npz")
        motion_fixture(file,base)
        p = load_policy(:dance_ppo;motion=file)
        @test size(p.clip) == (65,4)
        @test p.clip[1:29,1] == 36:-1:8
        @test p.clip[30:58,2] == -70:-42
        @test p.clip[59:61,2] == [10,11,12]
        @test p.clip[62:65,1] == Float32[0,.6,0,.8]
        @test motion_sha256(p) != motion_sha256(base)
        @test motion_sha256(p) == motion_sha256(load_policy(:dance_fastsac;motion=file))
        @test_throws ArgumentError load_policy(:g1_ppo;motion=file)
        @test reference(p,400) == reference(p,3)
        @test_throws ArgumentError Controller(p;start_frame=4)
        c = Controller(p;start_frame=2)
        x = [0.;0;.75;1;0;0;0;H.home(p);zeros(35)]
        @test observe(c,x)[91:148] == p.clip[1:58,3]
        H._apply!(c,x,H.ZERO_CMD,ones(29))
        @test observe(c,x)[91:148] == p.clip[1:58,3]
        H._apply!(c,x,H.ZERO_CMD,ones(29))
        @test observe(c,x)[91:148] == p.clip[1:58,4]
        reset!(c)
        @test observe(c,x)[91:148] == p.clip[1:58,1]
        @test all(iszero,c.last)
        for (i,n) in enumerate((4,129))
            motion_fixture(file,base;n)
            for name in (:dance_ppo,:dance_fastsac)
                actor = load_policy(name;motion=file)
                out = joinpath(dir,"$(name)_$i.onnx")
                @test export_onnx(actor,out) != actor.sha256
                graph = H._field(read(out),7)
                @test H._motion(graph,n) == actor.clip
                clampnode = only(node for node in H._fields(graph,1)
                    if String(H._field(node,2)) == "/Constant_1_output_0")
                raw = H._field(H._field(H._field(clampnode,5),5),9)
                @test only(reinterpret(Int64,raw)) == n-1
            end
        end
        for opt in ((fps=30,),(duplicate=true,),(torso="head",),(quaternion=0.,),
                    (missing_vel=true,),(nonfinite=true,))
            motion_fixture(file,base;opt...)
            @test_throws ArgumentError load_policy(:dance_ppo;motion=file)
        end
        motion_fixture(file,base;bad_rate=true)
        @test_throws DimensionMismatch load_policy(:dance_ppo;motion=file)
        @test_throws ArgumentError H._npy(zeros(UInt8,10))
    end
end

@testset "Decimation, shortest rotation and NPZ arrays" begin
    poses = zeros(36,9)
    poses[4,:] .= 1
    poses[1,:] = 0:8
    poses[4:7,5] = [-cospi(.25),0.,0.,-sinpi(.25)]
    poses[4:7,9] = [0.,0.,0.,1.]
    q = H._resample_climb(poses,25)
    @test size(q) == (36,5)
    @test q[1,:] ≈ [0,2,4,6,8]
    @test q[4,:] ≈ cospi.(0:1/8:1/2)
    @test q[7,:] ≈ sinpi.(0:1/8:1/2)
    @test_throws ArgumentError H._resample_climb(poses,0.)
    @test_throws ArgumentError H._resample_climb(poses,1e-9)
    @test_throws ArgumentError H._resample_climb(zeros(36,13),30)
    @test_throws DimensionMismatch H._resample_climb(zeros(36,4),30)
    mktempdir() do dir
        file = joinpath(dir,"arrays.npz")
        names = ["world","pelvis","torso_link"]
        ZipArchives.ZipWriter(file) do w
            H._write_array(w,"poses",q)
            H._write_array(w,"names",names)
        end
        z = ZipArchives.ZipReader(read(file))
        @test H._npy(ZipArchives.zip_readentry(z,"poses.npy")) == q
        @test H._npy(ZipArchives.zip_readentry(z,"names.npy")) == names
    end
end
