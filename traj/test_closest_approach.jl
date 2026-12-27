using Test
using .JuliaFunTraj

function distance_axis(p,v=0.,a=0.;times=[1.],jerks=zeros(length(times)))
    pr = Profile(times,jerks)
    s = PVA(p,v,a)
    return TrajectoryResult(pr,integrate_profile(s,pr),0,1,true)
end

@testset "Continuous distance and first closed-ball contact" begin
    x = distance_axis(-1.,3.)
    y = distance_axis(1.)
    sr = SyncResult([x,y],1.)
    for depth in (0,4,56), r in (prevfloat(1.),1.,nextfloat(1.))
        a = closest_approach(sr,[0,0];radius=r,depth)
        @test a.lower_bound == a.distance == 1.
        @test a.time ≈ 1/3 && a.segment == 1
        @test a.intersects == (r>=1)
        @test (a.first_contact === nothing) == (r<1)
        if r==1
            @test a.first_contact.lower <= 1//3 <= a.first_contact.upper
            @test a.first_contact.segment == 1
        end
    end
    @test closest_approach(sr,[0,0];radius=2).first_contact == (lower=0.,upper=0.,segment=1)
    # With a coarse endpoint grid both endpoints are outside the ball.
    one_d = distance_axis(0.,1.)
    r = closest_approach(one_d,.5;radius=.125)
    @test r.lower_bound == r.distance == 0 && r.time == .5
    @test r.first_contact == (lower=.375,upper=.375,segment=1)
    @test closest_approach(distance_axis(0.),1.;velocity=-3).first_contact.lower <= 1//3
    @test closest_approach(distance_axis(0.),1.;velocity=-3).time ≈ 1/3
    # The moving center has initial position 1 and acceleration -8.
    r = closest_approach(distance_axis(0.),1.;acceleration=-8)
    @test r.intersects && r.distance == 0 && r.time == .5
    @test r.first_contact.lower <= .5 <= r.first_contact.upper
end

@testset "Multiple and repeated roots between phase boundaries" begin
    # x=(3t-1)(5t-2)(7t-6) and x=(3t-1)^3. The former touches y=1
    # at three isolated instants. The latter has a sixth-order contact.
    for (p,v,a,j) in ((-12.,80.,-334.,630.),(-1.,9.,-54.,162.))
        x = distance_axis(p,v,a;jerks=[j])
        y = distance_axis(1.)
        sr = SyncResult([x,y],1.)
        for depth in (0,1,12,56,96)
            results = [closest_approach(sr,[0,0];radius=r,depth) for r in
                       (prevfloat(1.),1.,nextfloat(1.))]
            @test all(r->r.distance==1 && r.lower_bound<=1<=nextfloat(r.lower_bound),results)
            @test all(r->r.time==results[1].time,results)
            @test getproperty.(results,:intersects) == [false,true,true]
            hit = results[2].first_contact
            @test hit.lower<=1//3<=hit.upper
            @test hit.upper-hit.lower <= 2.0^(-depth)+2eps(1.)
        end
        r = closest_approach(x,0)
        @test r.distance == r.lower_bound == 0
        @test r.intersects && r.time ≈ 1/3
    end
    # A nonnegative polynomial with its only root exactly at the right endpoint.
    x = distance_axis(1.,-2.,2.)
    a = closest_approach(x,0.)
    @test a.time == 1 && a.first_contact == (lower=1.,upper=1.,segment=1)
end

@testset "Segment offsets, asynchronous switches and continuations" begin
    first = SyncResult([distance_axis(-3.,1.),distance_axis(1.)],1.)
    x = distance_axis(-2.,1.;times=[.2,0.,2.8],jerks=[0.,1e20,0.])
    y = distance_axis(1.;times=[.7,2.3])
    second = SyncResult([x,y],3.)
    r = closest_approach([first,second],[0.,0.];radius=1.)
    @test r.time == 3 && r.distance==1 && r.segment==2
    @test r.first_contact == (lower=3.,upper=3.,segment=2)
    moving = closest_approach([first,second],[0.,0.];velocity=[-.5,0.],radius=1.)
    @test moving.time==2 && moving.first_contact.segment==2
    @test moving.first_contact.lower<=2<=moving.first_contact.upper
    # A shorter axis keeps its final acceleration until the shared horizon.
    short = distance_axis(0.,2.,-1.;times=[.25])
    continuation = SyncResult([short],4.)
    @test closest_approach(continuation,[2.]).time == 2.
    @test closest_approach(continuation,[3.]).distance == 1.
    @test closest_approach(continuation,[3.]).time == 2.
    fixed = distance_axis(2.;times=Float64[],jerks=Float64[])
    @test closest_approach(fixed,2.) == (distance=0.,lower_bound=0.,time=0.,
        segment=1,intersects=true,first_contact=(lower=0.,upper=0.,segment=1))
    @test closest_approach(SyncResult([fixed],4.),[5.];velocity=[-1.]).time==3.
    # The pulse train has eight positive phases with one rounded timestamp.
    h = 1e-17
    pulses = distance_axis(0.;times=vcat(1.,fill(h,8)),
        jerks=vcat(0.,[1.,-1.,-1.,1.,-1.,1.,1.,-1.] / h^3))
    @test profile_duration(pulses.profile)==1
    @test closest_approach(pulses,1.).intersects
    @test closest_approach(pulses,1.).time==1.
end

@testset "Distance scale and input contracts" begin
    for z in (1e-200,1e200,nextfloat(0.),floatmin(Float64),floatmax(Float64))
        x = distance_axis(z)
        r = closest_approach(x,0.;radius=z)
        @test r.distance == r.lower_bound == z && r.intersects
        @test !closest_approach(x,0.;radius=prevfloat(z)).intersects
    end
    # The stored position at t=1 rounds away the half-unit change.
    x = distance_axis(1e16,.5)
    r = closest_approach(x,10^16+1;radius=.5)
    @test r.distance == .5 && r.time==1 && r.intersects
    for z in (1e-200,1e200)
        changing = distance_axis(-z,3z,2z;jerks=[-3z])
        y = distance_axis(z)
        p = SyncResult([changing,y],1.)
        @test closest_approach(p,[0.,0.];radius=z).intersects
        @test !closest_approach(p,[0.,0.];radius=prevfloat(z)).intersects
        @test closest_approach(p,[0.,0.]).distance==z
    end
    x = distance_axis(0.,1.)
    p = SyncResult([x],1.)
    @test_throws ArgumentError closest_approach([p][1:0],[0.])
    @test_throws ArgumentError closest_approach(SyncResult([x],Inf),[0.])
    @test_throws ArgumentError closest_approach(TrajectoryResult(x.profile,x.knots,0,1,false),0.)
    @test_throws ArgumentError closest_approach(TrajectoryResult(x.profile,x.knots[1:1],0,1,true),0.)
    @test_throws DimensionMismatch closest_approach(p,[0.,0.])
    @test_throws DimensionMismatch closest_approach(p,[0.];velocity=[1.,2.])
    @test_throws DimensionMismatch closest_approach(p,[0.];acceleration=Float64[])
    for v in (NaN,Inf,-Inf,true)
        @test_throws ArgumentError closest_approach(p,[v])
        @test_throws ArgumentError closest_approach(x,v)
        @test_throws ArgumentError closest_approach(x,0.;radius=v)
    end
    @test_throws ArgumentError closest_approach(x,0.;radius=-1)
    for d in (-1,1025,true)
        @test_throws ArgumentError closest_approach(x,0.;depth=d)
    end
end

@testset "Rounded pads do not move a contact across a waypoint" begin
    x = distance_axis(0.,2.; times=[.1])
    coast = SyncResult([x],1.)
    # A synthetic 0.9 s pad would add precisely enough displacement to
    # report a contact with this point just beyond the terminal position.
    delta = 1 // (big(1) << 54)
    result = closest_approach(coast,[2+delta])
    @test !result.intersects
    @test result.distance == result.lower_bound == delta
    @test result.time == 1
    # The stationary second segment meets the moving center only at t=1.
    fixed = distance_axis(3.; times=Float64[], jerks=Float64[])
    plan = [coast, SyncResult([fixed], 1.)]
    contact = closest_approach(plan, [4.]; velocity=[-1.])
    @test contact.intersects && contact.distance == 0
    @test contact.first_contact == (lower=1., upper=1., segment=2)
end

@testset "Exact endpoint of a padded coast at the origin" begin
    tr = distance_axis(-1., 1.; times=[.1])
    gap = 2.0^(-56)
    result = closest_approach([SyncResult([tr],1.)], [gap])
    @test !result.intersects && isnothing(result.first_contact)
    @test result.lower_bound == result.distance == gap
end

@testset "Continuous contact duration and sampling phase" begin
    line = distance_axis(-1.,2.)
    w = contact_windows(line,0.;radius=1//4)
    @test w.duration == 1
    @test w.inner == w.outer == [(3//8,5//8)]
    @test w.lower == w.upper == 1//4
    @test sampling_coverage(w,1//4).lower == 1
    @test sampling_coverage(w,2).upper == 1//8
    split = sampling_coverage(w,1//2)
    @test split.lower == split.upper == 1//2
    @test split.inner == split.outer == [(0,1//8),(3//8,1//2)]
    endpoint = sampling_coverage(w,5//8)
    @test endpoint.inner == [(0,0),(3//8,5//8)]

    tangent = SyncResult([distance_axis(-1.,3.),distance_axis(1.)],1.)
    point = contact_windows(tangent,[0,0];radius=1,depth=0)
    @test point.inner == point.outer == [(1//3,1//3)]
    @test point.upper == sampling_coverage(point,1).upper == 0
    @test isempty(contact_windows(tangent,[0,0];radius=prevfloat(1.)).outer)
    @test contact_windows(distance_axis(1.),0.;radius=1).lower == 1
    @test contact_windows(distance_axis(1.;times=[0.]),1.).inner == [(0,0)]

    # Position resets at a waypoint. Both segments have exactly the same
    # phases of contact, so adding their durations would double the answer.
    repeat = SyncResult([line],1.)
    twice = contact_windows([repeat,repeat],[0];radius=.25)
    @test twice.duration == 2 && twice.lower == twice.upper == 1//2
    @test twice.inner == [(3//8,5//8),(11//8,13//8)]
    @test sampling_coverage(twice,1).lower == sampling_coverage(twice,1).upper == 1//4
    @test contact_windows([repeat,repeat],[0];radius=1).inner == [(0,2)]

    # The relative position (t-1)(t-3) gives two intervals. Their images
    # under phase reduction overlap at both ends of a one-second clock.
    x = distance_axis(3.,-4.,2.;times=[4.])
    previous = (0,4)
    for depth in (0,1,4,20,56)
        hits = contact_windows(x,0.;radius=.25,depth)
        phase = sampling_coverage(hits,1)
        @test previous[1] <= hits.lower <= sqrt(big(5))-sqrt(big(3)) <= hits.upper <= previous[2]
        @test phase.lower <= 2-sqrt(big(3)) <= phase.upper
        @test hits.upper-hits.lower <= 16//(big(1)<<depth)
        previous = (hits.lower,hits.upper)
    end
    @test contact_windows(x,0.).outer == [(1,1),(3,3)]
    @test contact_windows(x,0.;velocity=-4,acceleration=2,radius=3).lower == 4

    # Three repeated, non-dyadic zeros. Their boxes must survive even when
    # the endpoints at every subdivision are outside.
    cubic = distance_axis(-12.,80.,-334.;jerks=[630.])
    boxes = contact_windows(cubic,0.;depth=36)
    @test isempty(boxes.inner) && length(boxes.outer)==3
    @test all(lo<=root<=hi for ((lo,hi),root) in zip(boxes.outer,(1//3,2//5,6//7)))
    @test boxes.upper <= 3//(1<<36)
    for invalid in (true,-1,NaN,Inf)
        @test_throws ArgumentError sampling_coverage(w,invalid)
        @test_throws ArgumentError contact_windows(x,0.;radius=invalid)
    end
    @test_throws ArgumentError sampling_coverage(w,0)
    @test_throws ArgumentError contact_windows(x,0.;depth=true)
    @test_throws DimensionMismatch contact_windows(tangent,[0])
end
