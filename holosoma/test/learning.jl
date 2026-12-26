@testset "Advantage boundaries and probability projection" begin
    a = H._gae(Float32[1,2,3,4],zeros(Float32,4),ones(Float32,4),
               [false,true,false,false],[false,true,true,true];γ=.5f0,λ=1f0)
    @test a == [2.5,2,3.5,4.5]
    prob = fill(1f0/101,101,5)
    d = H._project(prob,Float32[-30,0,.2,30,1],zeros(Float32,5))
    @test vec(sum(d;dims=1)) ≈ ones(5)
    @test vec(H.SUPPORT'*d) ≈ [-20.,0,.2,20.,1] atol=3e-5
    @test d[51:52,3] ≈ [.5,.5] atol=1e-5
    @test H._project(prob,zeros(Float32,5),ones(Float32,5)) ≈ prob atol=1e-6
end

@testset "Network adjoints match directional finite differences" begin
    rng = Xoshiro(413)
    for sac in (false,true)
        net = H._critic(rng,9,sac)
        x = randn(rng,Float32,9,8)
        y,cache = H._forward(net,x)
        adj = randn(rng,Float32,size(y))
        gradients,dx = H._backward(net,cache,adj)
        params = H._arrays(net)
        objective() = sum(Float64,adj .* first(H._forward(net,x)))
        for (v,g) in zip([params;[x]],[gradients;[dx]])
            dir = normalize(randn(rng,Float32,size(v)))
            saved = copy(v)
            ε = .003f0
            v .= saved .+ ε .* dir
            plus = objective()
            v .= saved .- ε .* dir
            minus = objective()
            v .= saved
            @test dot(dir,g) ≈ (plus-minus)/(2ε) rtol=.02 atol=.003
        end
    end
end

@testset "Both optimizers change actor weights and survive resume" begin
    for name in (:g1_ppo,:g1_fastsac)
        p = load_policy(name)
        tr = Trainer(p)
        rng = Xoshiro(8)
        rows = H.Transition[]
        for i in 1:32
            x = randn(rng,Float32,100)
            push!(rows,H.Transition(x,predict(p,x)+.05f0*randn(rng,Float32,29),
                                    .1f0*i/32,x*.5f0,i == 16,i%16==0))
        end
        append!(tr.replay,rows)
        update(t) = t.policy.sac ? H._sac!(t) : H._ppo!(t,rows)
        @test all(isfinite,values(update(tr)))
        @test tr.policy.layers[1].w != p.layers[1].w
        io = IOBuffer()
        serialize(io,tr)
        copytr = deserialize(seekstart(io))
        @test update(tr) == update(copytr)
        @test H._arrays(H.Net(tr.policy)) == H._arrays(H.Net(copytr.policy))
        @test tr.logstd == copytr.logstd
    end
end

@testset "Random starts discard all learned parameters" begin
    for name in (:g1_ppo,:g1_fastsac,:dance_ppo)
        p = load_policy(name)
        a = Trainer(p;seed=3,random_start=true)
        b = Trainer(p;seed=3,random_start=true)
        @test H._arrays(H.Net(a.policy)) == H._arrays(H.Net(b.policy))
        @test all(d.w != orig.w && all(iszero,d.b) for (d,orig) in zip(a.policy.layers,p.layers))
        @test all(iszero,a.policy.center) && all(isone,a.policy.divisor)
        @test all(all(isone,γ) && all(iszero,β) for (γ,β) in a.policy.norms)
        @test a.policy.clip == p.clip
        @test all(iszero,predict(a.policy,zeros(length(p.center))))
    end
end
