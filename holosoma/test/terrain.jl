@testset "Terrain and WBT input validation" begin
    @test H._obstacles("",:g1,:flat) == ""
    @test_throws ArgumentError H._obstacles("",:g1,:unknown)
    @test_throws ArgumentError H._obstacles("",:t1,:climb)
    mktempdir() do dir
        meshes = joinpath(dir,"src/holosoma_retargeting/holosoma_retargeting",
                         "demo_data/climb/mocap_climb_seq_0/box_models")
        mkpath(meshes)
        write(joinpath(meshes,"box1.obj"),"wrong revision")
        @test_throws ErrorException climb_boxes(dir)
        path = joinpath(dir,"bad.npz")
        @test_throws ArgumentError export_wbt(zeros(36,4),path;root=dir)
        @test_throws DimensionMismatch export_wbt(zeros(35,2),path;root=dir)
        @test_throws DimensionMismatch export_wbt(zeros(36,1),path;root=dir)
        @test !ispath(path)
    end
end

if haskey(ENV,"HOLOSOMA_ROOT") && haskey(ENV,"MUJOCO_LIBRARY")
    @testset "Oriented boxes, common reset and terrain correction" begin
        boxes = climb_boxes()
        @test [b.name for b in boxes] == ["box1","box2","box3"]
        @test [b.center[3]+b.half[3] for b in boxes] ≈ [.95,.47,.18] .* H.CLIMB_SCALE
        @test [b.yaw for b in boxes] ≈ [.0776341671,.0726892654,0.]
        @test all(b->b.center[3]≈b.half[3],boxes)
        spawn = climb_start()
        @test collect(spawn) ≈ [-.87582144,.118277928,.03371459]
        p = load_policy(:dance_ppo)
        @test_throws DimensionMismatch Simulator(p;spawn=[0.,0.])
        @test_throws ArgumentError Simulator(p;spawn=(0.,0.,Inf))
        s = Simulator(p;terrain=:climb)
        flat = Simulator(p;spawn)
        try
            x = state(s)
            @test x == state(flat)
            @test x[1:2] == collect(spawn[1:2])
            @test H._yaw(H._rotation(x[4:7])) ≈ spawn[3]
            @test rollout(s;steps=2).steps == 2
            @test reset!(s) == x
            ids = H._collision_ids(s)
            @test sum(length(last(group)) for group in ids.groups)==29
            floor_gaps = H._distances!(s,ids,x[1:36])
            @test all(abs.(floor_gaps[1:2]) .< .001)
            for (j,b) in enumerate(boxes)
                q = copy(x[1:36])
                q[1:2] = b.center[1:2]
                q[3] += b.center[3]+b.half[3]
                H._distances!(s,ids,q)
                @test ids.gaps[j+1,1:2] ≈ collect(floor_gaps[1:2]) atol=1e-7
                @test all(argmin.(eachcol(ids.gaps[:,1:2])) .== j+1)
            end
            # Two clear poses straddle the leading edge of the middle box.
            # Their linear midpoint alone puts a toe inside the box.
            b = boxes[2]
            function edge_pose(t)
                q = copy(x[1:36])
                u = -b.half[1]-.15+.055t
                q[1:3] = b.center+[u*cos(b.yaw),u*sin(b.yaw),.757+b.half[3]-.04+.046t]
                q[4:7] = [cos(b.yaw/2),0,0,sin(b.yaw/2)]
                q
            end
            edge = hcat(edge_pose(0.),edge_pose(1.))
            toe(q) = minimum(H._distances!(s,ids,q)[1:2])
            @test all(toe(q)>0 for q in eachcol(edge))
            @test toe(edge_pose(.5)) < -.01
            fixed = copy(edge)
            H._substeps!(s,ids,fixed,edge,16)
            @test all(toe(fixed*[1-t,t]) >= -.001 for t in 0:.25:1)
            # Use the first measured poses, which intersect the floor and a box.
            raw = H._resample_climb(retarget(flat,load_climb()[:,:,1:25]).poses,30.)
            original = copy(raw)
            result = correct_contacts(s,raw)
            @test original == raw
            @test minimum(result.before[1:2,:]) < -.02
            @test minimum(result.before[3,:]) < -.02
            @test minimum(result.after) >= -.001
            @test all(H.G1_LO .<= result.poses[8:end,:] .<= H.G1_HI)
            @test result.poses[4:7,:] == raw[4:7,:]
            @test maximum(abs,result.poses[1:3,:]-raw[1:3,:]) <= .12 + 1e-10
            @test result == correct_contacts(s,raw)
            @test_throws ArgumentError correct_contacts(flat,raw)
            @test_throws ArgumentError correct_contacts(s,raw;iterations=0)
            @test_throws DimensionMismatch correct_contacts(s,raw[1:32,:])
            @test_throws ArgumentError correct_contacts(s,fill(NaN,size(raw)))
            @test_throws ArgumentError correct_contacts(s,fill(100.,size(raw)))
            mktempdir() do dir
                path = joinpath(dir,"corrected.npz")
                @test export_wbt(result.poses,path).frames == size(raw,2)
                for name in (:dance_ppo,:dance_fastsac)
                    custom = load_policy(name;motion=path)
                    @test custom.clip[1:29,:] == Float32.(result.poses[8:end,:])
                end
            end
        finally
            close(s)
            close(flat)
        end
    end
end
