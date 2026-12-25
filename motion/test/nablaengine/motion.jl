@testset "Julia motion archive round trips and metadata" begin
    tree = SM.DifferentiableSkeleton(parents=[0,1,1],joint_bodies=[2,3],
        body_positions=zeros(3,3),body_quaternions=[1 1 1;0 0 0;0 0 0;0 0 0],
        joint_positions=zeros(3,2),joint_axes=[1 0;0 1;0 0])
    task = SM.GenCoordTask(2;dt=1f0/60,skeleton=tree)
    function stream(names)
        NE.Env(NE.Model(task;mass=ones(3),inertia=repeat(Matrix{Float64}(I,3,3),1,1,3),
            joint_names=names))
    end
    names = ["肩","elbow"]
    env = stream(names)
    clip = reshape(Float32.(1:68),17,4)
    clip[4:7,:] .= [1,0,0,0]
    mktempdir() do dir
        file = joinpath(dir,"sub","test.npz")
        original = copy(clip)
        @test NE.save_motion(file,env,clip) == file
        @test clip == original
        @test_throws ArgumentError NE.save_motion(file,env,clip)
        withenv("PYTHON"=>"/missing","MUJOCO_LIBRARY"=>"/missing") do
            @test SM.load_motion(file,env) == clip
        end
        @test SM.load_motion(file,stream(reverse(names))) == clip[[1:7;9;8;10:15;17;16],:]
        @test_throws ArgumentError SM.load_motion(file,stream(["left","right"]))
        @test_throws ArgumentError SM.load_motion(joinpath(dir,"missing.npz"),env)
        @test_throws DimensionMismatch NE.save_motion(file,env,clip[:,1:1])
        @test_throws DimensionMismatch NE.save_motion(file,env,clip[1:16,:])
        clip[4,1] = 0
        @test_throws ArgumentError NE.save_motion(joinpath(dir,"bad.npz"),env,clip)
        clip[4,1] = Inf
        @test_throws ArgumentError NE.save_motion(joinpath(dir,"bad.npz"),env,clip)
        @test !ispath(joinpath(dir,"bad.npz"))
        archive = NE.ZA.ZipReader(read(file))
        @test only(NE._read_array(NE.ZA.zip_readentry(archive,"fps.npy"))) == 60
        @test NE._read_array(NE.ZA.zip_readentry(archive,"joint_names.npy")) == names
    end
end

@testset "NPY versions, layout, endian conversion and invalid data" begin
    function fixture(dtype,shape,payload;version=1,column_major=false)
        order = column_major ? "True" : "False"
        head = "{'descr': '$dtype', 'fortran_order': $order, 'shape': $shape, }\n"
        io = IOBuffer()
        write(io,"\x93NUMPY",UInt8(version),UInt8(0))
        write(io,htol((version==1 ? UInt16 : UInt32)(ncodeunits(head))),head,payload)
        take!(io)
    end
    @test NE._read_array(fixture(">i2",(2,3),hton.(Int16.(1:6)))) == [1 2 3;4 5 6]
    @test NE._read_array(fixture("<f4",(2,3),htol.(Float32.(1:6));version=2,column_major=true)) ==
        [1 3 5;2 4 6]
    @test NE._read_array(fixture(">U2",(2,),hton.(UInt32['肩',0,'肘',0]);version=3)) == ["肩","肘"]
    @test NE._read_array(fixture("|S3",(2,),UInt8['a','b',0,'c',0,0])) == ["ab","c"]
    @test_throws ArgumentError NE._read_array(fixture("|O8",(1,),zeros(UInt8,8)))
    @test_throws ArgumentError NE._read_array(fixture("<f4",(2,2),zeros(Float32,3)))
    @test_throws ArgumentError NE._read_array(fixture("<f4",(2,),zeros(Float32,2);version=4))
    @test_throws ArgumentError NE._read_array(fixture("|S2",(1,),zeros(UInt8,2)))
    @test_throws ArgumentError NE._read_array(UInt8[1,2,3])
end
