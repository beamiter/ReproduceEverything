@testset "Recorded route steering" begin
    tables = (commander=(window=0.5,reach=2,slow=0.25,moving=0.5,stride=0.1,
        turned=0.17,gain=1.0,approach=0.52,engage=0.26,release=0.08,smooth=0.0,
        lead=0.0,trail=0.0),left_of=[0,2,3,3,1,4,7,8,8,6,9,11],
        right_of=[0,4,1,2,5,5,9,6,7,10,10,11])
    meta = (control_dt=0.1,command_turn_rate=[0,0,45,90,-45,-90,0,45,90,-45,-90,0])
    straight = (name="straight",frames=10,path_mm=[0,0,repeat([100,0],9)...],
        heading_e4=zeros(Int,10),commands=[[0,1],[1,9]],
        obstacles=[(first=4,last=5,)])
    @test commands_of(straight) == [0; ones(Int,9)]
    @test_throws ArgumentError commands_of(merge(straight,(commands=[[1,11]],)))
    @test_throws ArgumentError commands_of(merge(straight,(commands=[[1,9]],)))
    @test_throws DimensionMismatch Commander(tables,meta,merge(straight,(path_mm=[0,0],)))
    c = Commander(tables,meta,straight)
    @test steer!(c,0,0,-0.5) == 2
    @test c.frame == 1 && !c.done
    @test steer!(c,0,0,-0.16) == 2  # hysteresis
    @test steer!(c,0,0,-0.07) == 1
    @test steer!(c,1,0,0.5) == 4
    @test c.frame == 3               # at most two frames per step
    @test steer!(c,0.4,0,0.5) == 1   # suppress corrections near the obstacle
    @test c.swap == 0 && c.error == 0
    @test steer!(c,0.2,0,0) == 1 && c.frame == 4
    for _ in 1:4
        steer!(c,0.9,0,0)
    end
    @test c.done && c.frame == 9
    turn = merge(straight,(commands=[[2,1],[1,9]],heading_e4=[5000; zeros(Int,9)]))
    c = Commander(tables,meta,turn)
    @test steer!(c,0.2,0,0) == 2 && c.frame == 0
    @test steer!(c,0.2,0,0.5-2π) == 1 && c.frame == 2

    # The long axis of the first box points along +y. The third is below ground.
    s = sqrt(0.5)
    boxes = [[0,0,0.4,s,0,0,s,2,0.4,0.8], [2,0,0.3,1,0,0,0,1,1,0.6],
             [3,0,-0.5,1,0,0,0,1,1,1]]
    obstacles = [(first=3,last=4,boxes=[0],exit=[0,1],heading=[0,1]),
                 (first=5,last=6,boxes=[1,2],exit=[2.5,0],heading=[1,0])]
    course = merge(straight,(name="course__269_lowroll90-highclimb-lowclimb58",
        commands=[[1,5],[11,3],[1,2]],boxes=boxes,obstacles=obstacles,var"end"=[3,0,0.8]))
    cr = Crossings(course)
    update!(cr,2,0;ordered=true)
    @test !any(cr.entered)
    update!(cr,0,2)
    @test cr.count == 0
    update!(cr,0,0.8)
    @test cr.on == [true,false]
    update!(cr,0,1.49)
    @test !any(cr.on) && cr.count == 0
    update!(cr,0,1.5)
    @test cr.count == 1
    update!(cr,2,0)
    update!(cr,3,0)
    update!(cr,3,0)
    @test cr.count == 2 && all(cr.crossed) && !any(cr.on)

    # A roll starts only once the pelvis is upright and near the edge.
    c, cr = Commander(tables,meta,course), Crossings(course)
    pose = [0,0.8,1.5,1,0,0,0]
    @test route_command!(c,cr,pose) != 11
    update!(cr,0,0.8)
    @test route_command!(c,cr,pose) == 11
    @test route_command!(c,cr,[0,1.2,0.5,0,1,0,0]) == 11
    update!(cr,0,1.6)
    @test route_command!(c,cr,[0,1.6,0.8,1,0,0,0]) != 11
    update!(cr,2,0)
    update!(cr,3,0)
    @test route_command!(c,cr,[3,0,0.8,1,0,0,0]) == 0
end
