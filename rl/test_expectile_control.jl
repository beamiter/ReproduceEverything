@testset "Expectile TD and risk-sensitive control" begin
    @testset "Asymmetric slopes and bootstrap choices" begin
        v = TabularAgent(Int; n_actions=1, discount=0.5, learning_rate=0.5)
        @test expectile_td_update!(v, 1, 6, nothing, true; expectile=0.75) == 6
        @test only(v.q[1]) == 3
        @test expectile_td_update!(v, 1, -3, nothing, true; expectile=0.75) == -6
        @test only(v.q[1]) == 2
        @test expectile_td_update!(v, 1, 3, 1, false; expectile=0.25) == 2
        @test only(v.q[1]) ≈ 7/3 atol=1e-6

        q = TabularAgent(Int; n_actions=2, discount=0.5, learning_rate=1)
        q_values!(q, 2) .= [8, -4]
        @test expectile_q_update!(q, 1, 1, 1, 2, false; expectile=0.75) == 5
        @test expectile_sarsa_update!(q, 1, 2, 1, 2, 2, false; expectile=0.75) == -1
        @test q.q[1] ≈ Float32[5, -1/3]
        @test expectile_sarsa_update!(q, 2, 2, 2, nothing, nothing, true) == 6
        @test q.q[2] == [8, 2]
        q.discount = 0
        @test expectile_sarsa_update!(q, 3, 1, 5, nothing, nothing, false) == 5
        @test q.q[3] == [5, 0]
    end

    @testset "Neutral level agrees with Q-learning and SARSA including self-loops" begin
        rng = MersenneTwister(153)
        q = TabularAgent(Int; n_actions=3, learning_rate=0.37, discount=0.8)
        ref = deepcopy(q)
        for i in 1:80
            s, a = rand(rng, 1:4), rand(rng, 1:3)
            y, b = rand(rng, 1:4), rand(rng, 1:3)
            r, done = randn(rng), i % 5 == 0
            if isodd(i)
                @test expectile_q_update!(q, s, a, r, y, done) ==
                      q_learning_update!(ref, s, a, r, y, done)
            else
                @test expectile_sarsa_update!(q, s, a, r, y, b, done) ==
                      sarsa_update!(ref, s, a, r, y, b, done)
            end
            @test q.q == ref.q
        end
    end

    @testset "Analytic two-point reward with a safe alternative" begin
        # Each pair visits both outcomes once in random order. The empirical
        # lottery has exactly equal masses, independently of the chosen seed.
        function train(τ, seed)
            rng = MersenneTwister(seed)
            q = TabularAgent(Symbol; n_actions=2, discount=0.5, rng)
            v = TabularAgent(Symbol; n_actions=1, discount=1)
            for i in 1:4096
                v.learning_rate = q.learning_rate = 4f0 / (i + 4)
                for r in (rand(rng, Bool) ? (-2, 4) : (4, -2))
                    expectile_td_update!(v, :lottery, r, nothing, true; expectile=τ)
                    expectile_q_update!(q, :choice, 2, r, nothing, true; expectile=τ)
                end
                # At the first stage, a fair coin enters the lottery or pays 1.5.
                for enter in (rand(rng, Bool) ? (false, true) : (true, false))
                    expectile_td_update!(v, :first, enter ? 0 : 1.5, :lottery, !enter; expectile=τ)
                end
                expectile_q_update!(q, :choice, 1, 1.5, nothing, true; expectile=τ)
                expectile_q_update!(q, :root, 1, 0, :choice, false; expectile=τ)
            end
            return (; lottery=only(v.q[:lottery]), first=only(v.q[:first]),
                    action=select_action(q, :choice; explore=false),
                    choice=q.q[:choice], root=q.q[:root][1])
        end
        for τ in (0.25, 0.5, 0.75), seed in (187, 2026)
            learned = train(τ, seed)
            exact = (1-τ)*(-2) + τ*4
            @test learned == train(τ, seed)
            @test learned.lottery ≈ exact atol=0.002
            nested = (1-τ)*min(1.5, exact) + τ*max(1.5, exact)
            @test learned.first ≈ nested atol=0.002
            @test learned.choice ≈ [1.5, exact] atol=0.002
            @test learned.root ≈ 0.5*max(1.5, exact) atol=0.002
            @test learned.action == (exact > 1.5 ? 2 : 1)
        end
    end

    @testset "No partial writes or RNG consumption on rejection" begin
        q = TabularAgent(Int; n_actions=2, discount=1, learning_rate=1, rng=MersenneTwister(7))
        m = floatmax(Float32)
        q_values!(q, 1) .= [m, -m]
        saved = deepcopy(q)
        for bad in (0, 1, -0.1, 1.1, NaN, Inf, true, big"1e-400")
            @test_throws ArgumentError expectile_q_update!(q, 2, 1, 0, 3, false; expectile=bad)
        end
        @test_throws ArgumentError expectile_td_update!(q, 2, 1, 3, false)
        @test_throws ArgumentError expectile_sarsa_update!(q, 2, 1, 0, 3, nothing, false)
        @test_throws ArgumentError expectile_sarsa_update!(q, 2, 1, 0, 3, false, false)
        @test_throws BoundsError expectile_sarsa_update!(q, 2, 1, 0, 3, 3, false)
        @test_throws ArgumentError expectile_q_update!(q, 2, 1, m, 1, false)
        @test_throws ArgumentError expectile_q_update!(q, 2, 1, NaN, nothing, true)
        @test_throws ArgumentError expectile_q_update!(q, 2, true, 1, nothing, true)
        @test_throws BoundsError expectile_q_update!(q, 2, 0, 1, nothing, true)
        @test_throws ArgumentError expectile_q_update!(q, 2, 1, 1, nothing, false)
        @test q.q == saved.q
        @test rand(q.rng) == rand(saved.rng)
        @test expectile_q_update!(q, 1, 2, m, nothing, true; expectile=0.75) == 2Float64(m)
        @test q.q[1] == [m, m]
    end
end
