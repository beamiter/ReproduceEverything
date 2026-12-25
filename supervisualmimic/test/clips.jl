@testset "G1 NPZ recordings" begin
    names = ["joint_$i" for i in 1:29]
    meta = (joint_names=names,control_dt=0.02)
    # Exercise the official fixed-width UTF-32 names with reversed joint order.
    header = "{'descr': '<U12', 'fortran_order': False, 'shape': (29,), }"
    header = rpad(header,117)*"\n"
    labels = IOBuffer()
    write(labels,UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59,1,0],htol(UInt16(length(header))),header)
    for name in reverse(names)
        write(labels,htol.(transcode(UInt32,name*"\0"^(12-length(name)))))
    end
    data = take!(labels)
    frames = 35
    directions = zeros(Float32,frames,15)
    directions[1:5,1] .= 1
    directions[6:end,7] .= 1
    terrain = zeros(Float32,3,10,10)
    for i in 1:3, v in 1:10
        # At 50 Hz, exactly 25 frames off a box are still part of the same visit.
        terrain[i,v,:] .= (Float32[1,27,34][i], v==9 ? 0 : 5, 0.4, 1,0,0,0,0.4,1,0.8)
    end
    s = Float32(sqrt(0.5))
    arrays = (fps=[50.0],root_pos_w=hcat(Float32.(0:frames-1),zeros(Float32,frames,2)),
              root_quat_w=repeat([s 0 0 s],frames,1),root_lin_vel_w=zeros(Float32,frames,3),
              root_ang_vel_w=repeat(Float32[1 0 0],frames,1),
              joint_pos=repeat(transpose(Float32.(1:29)),frames,1),
              joint_vel=repeat(transpose(Float32.(31:59)),frames,1),
              terrain_boxes=terrain,vel_cmd=directions)
    mktempdir() do dir
        path = joinpath(dir,"synthetic.npz")
        function save(fields)
            SVM.ZipArchives.ZipWriter(path) do writer
                SVM.ZipArchives.zip_writefile(writer,"joint_names.npy",data)
                for (key,a) in pairs(fields)
                    f = IOBuffer()
                    SVM.NPZ.npzwritearray(f,a)
                    SVM.ZipArchives.zip_writefile(writer,string(key,".npy"),take!(f))
                end
            end
        end
        save(arrays)
        clip = load_clip(path,meta)
        @test clip.name == "synthetic" && clip.frames == 35
        @test size(clip.positions)==(36,35) && size(clip.velocities)==(35,35)
        @test clip.qpos[8:end] == 29:-1:1
        @test clip.qvel[7:end] == 59:-1:31
        @test clip.qvel[4:6] ≈ [0,-1,0]
        @test clip.directions == transpose(directions)
        @test clip.commands == [(0,5),(6,30)]
        @test clip.path_mm[1:6] == [0,0,1000,0,1000,0]
        @test clip.heading_e4[1:2] == [15708,0]
        @test clip.end == [34,0,0]
        obstacle = only(clip.obstacles)
        @test obstacle.first == 1 && obstacle.last == 34 && obstacle.boxes == [0,1,2]
        @test obstacle.exit == [34,0] && obstacle.heading == [1,0]
        @test isempty(load_clip(path,meta;variant=0).obstacles)
        @test_throws ArgumentError load_clip(path,meta;variant=10)
        @test_throws ArgumentError load_clip(path,merge(meta,(joint_names=fill("x",29),)))
        save(merge(arrays,(vel_cmd=zeros(frames,15),)))
        @test_throws ArgumentError load_clip(path,meta)
        save(merge(arrays,(fps=[60.0],)))
        @test_throws ArgumentError load_clip(path,meta)
    end
end
