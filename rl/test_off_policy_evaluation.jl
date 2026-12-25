@testset "IS and DR with early absorption" begin
    r = [2 1; NaN 4]
    p = [0.25 0.75; NaN 0.75]
    b = [0.5 0.5; NaN 0.5]
    score(method;kw...) = off_policy_estimate(r,p,b;method,lengths=[1,2],discount=0.9,kw...)
    # Prefix ratios are (1/2,3/2) then (1/2,9/4), even after absorption.
    @test score(:is).estimate ≈ (1+2.25*4.6)/2
    @test score(:wis).estimate ≈ (1+2.25*4.6)/2.75
    @test score(:pdis).estimate ≈ 1.25+0.9*4*2.25/2
    @test score(:wpdis).estimate ≈ 1.25+0.9*4*2.25/2.75
    @test score(:wis).ess ≈ [4/2.5,2.75^2/(0.25+2.25^2)]
    q,v = [0 0;NaN 1],[1 1;NaN 0.5]
    @test score(:dr;q,values=v).estimate ≈ 1+1.25+0.9*(0.75*0.5+3*2.25/2)
    @test score(:wdr;q,values=v).estimate ≈ 1+1.25+0.9*(0.75*0.5+3*2.25/2.75)
    for method in (:dr,:wdr)
        @test off_policy_estimate([2.],[1.],[1.];method,q=[1e200],values=[1e200]).estimate==2
        @test score(method;q=[2 3.7;NaN 4],values=[3.275 3.275;NaN 3]).estimate ≈ 3.275
        @test score(method;q=zeros(2,2),values=zeros(2,2)).estimate ≈
              score(method==:dr ? :pdis : :wpdis).estimate
    end
    # A zero target probability kills only this and subsequent rewards.
    for method in (:is,:pdis,:wis,:wpdis)
        @test off_policy_estimate([2 2; 5 0],[1 1;0 1],ones(2,2);method).estimate ≈
              (method==:is ? 1 : 2)
    end
    @test off_policy_estimate([2,3],[1,0],[1,1];method=:pdis).estimate==2
    @test off_policy_estimate([2,3],[1,0],[1,1];method=:is).estimate==0
    @test off_policy_estimate([2,3],[1,0],[1,1];method=:wpdis,discount=0).estimate==2
    @test off_policy_estimate([2,3],[0,1],[1,1];method=:is).ess==[0,0]
    @test off_policy_estimate([1 3],[0.1 0.5],[0.1 0.5]).estimate ≈ 2
end

@testset "Importance-weight scale and support" begin
    # Discounting first would erase the only nonzero reward before the
    # matching likelihood ratio can restore it.
    for (n,gamma) in ((3,1e-200),(1080,0.5))
        r,b = zeros(n),fill(gamma,n)
        r[end],b[1] = 1.,1.
        @test off_policy_estimate(r,ones(n),b;method=:is,discount=gamma).estimate ≈ 1
        @test off_policy_estimate(r,ones(n),b;method=:pdis,discount=gamma).estimate ≈ 1
    end
    @test off_policy_estimate([4,9],[1,1],[1,0.5];method=:is,discount=0).estimate==8
    for (p,b) in ((1e-150,1.),(1.,1e-150))
        for method in (:wis,:wpdis)
            result = off_policy_estimate([1 3; 2 4; 3 5],fill(p,3,2),fill(b,3,2);
                                         method,discount=1)
            @test result.estimate ≈ 9
            @test result.ess ≈ [2,2,2]
        end
    end
    @test off_policy_estimate([0.,0.],[1.,1.],[1e-250,1e-250];method=:is).estimate==0
    @test off_policy_estimate([1e-320],[1.],[1e-320];method=:is).estimate ≈ 1
    @test_throws ArgumentError off_policy_estimate([1.],[1.],[1e-320];method=:is)
    for method in (:wis,:wpdis,:wdr)
        extra = method==:wdr ? (;q=[0.],values=[1.]) : (;)
        @test_throws ArgumentError off_policy_estimate([1.],[0.],[1.];method,extra...)
    end
    for (r,p,b) in ((Inf,1,1),(1,NaN,1),(1,-0.1,1),(1,1.1,1),(1,1,0),(1,1,1.1))
        @test_throws ArgumentError off_policy_estimate([r],[p],[b])
    end
    @test_throws ArgumentError off_policy_estimate([1],[1],[1];method=:unknown)
    @test_throws ArgumentError off_policy_estimate([1],[1],[1];discount=Inf)
    @test_throws ArgumentError off_policy_estimate([1],[1],[1];q=[0])
    @test_throws ArgumentError off_policy_estimate([1],[1],[1];lengths=[0])
    @test_throws ArgumentError off_policy_estimate([1],[1],[1];lengths=[2])
    @test_throws DimensionMismatch off_policy_estimate([1],[1],[1];lengths=[1,1])
    @test_throws DimensionMismatch off_policy_estimate([1],[1,2],[1])
    @test_throws DimensionMismatch off_policy_estimate(Int[],Int[],Int[])
    @test_throws DimensionMismatch off_policy_estimate([1],[1],[1];method=:dr)
    @test_throws ArgumentError off_policy_estimate([1],[1],[1];method=:dr,q=[NaN],values=[0])
end
