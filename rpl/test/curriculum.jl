@testset "Terrain progression by distance, time and clip phase" begin
    rng = Xoshiro(321)
    @test all(R.TerrainCourse(rng).level in 0:2 for _ in 1:100)
    @test_throws ArgumentError R.TerrainCourse(rng;level=10)
    c = R.TerrainCourse(rng;level=2)
    @test R.next_terrain(c,2.5,0.0,10.0,true,rng) == c
    @test R.next_terrain(c,3.0,0.0,10.0,false,rng) == c
    @test R.next_terrain(c,1.5,1.0,3.0,false,rng) == c
    @test R.next_terrain(c,1.5,1.0,4.0,false,rng).level == 1
    promoted = R.next_terrain(c,3.0,1.0,9.0,true,rng)
    @test (promoted.level,promoted.highest,promoted.promotions) == (3,3,1)
    back = R.next_terrain(promoted,0.0,0.8,9.0,true,rng)
    @test back.level==2 && back.highest==3 && back.demotions==1
    @test R._course_tile(:slopes,c).heights == R._course_tile(:slopes,back).heights
    floor = R.TerrainCourse(rng;level=0)
    @test R.next_terrain(floor,0.1,0.5,10.0,false,rng) == floor
    top = R.TerrainCourse(rng;level=9)
    @test R.next_terrain(top,2.6,0.0,0.0,true,copy(rng)).level == rand(rng,0:9)
    @test_throws ArgumentError R.next_terrain(c,Inf,0.5,10.0,true,rng)
end
