using Random, Test
using .JuliaFunRL

@testset "True online prediction and control" begin
    @testset "All prefixes agree with the online forward view" begin
        # Independent quadratic-time oracle. Rebuild each prefix from the
        # initial weights, using only past prefix predictions to bootstrap.
        rng = Xoshiro(410)
        xs = [randn(rng,4) for _ in 1:11]
        rs = randn(rng,10)
        for k in (1,3), λ in (0.0,0.65,1.0), terminal in (true,false)
            α,γ = 0.07,0.91
            actions = rand(rng,1:k,11)
            c = TrueOnlineTrace(4,k; learning_rate=α,discount=γ,lambda=λ)
            initial = randn(rng,4,k)
            c.weights .= initial
            w = copy(initial)
            predictions = Float64[]
            for h in 1:10
                done = h == 10 && terminal
                truncated = h == 10 && !terminal
                successor = done ? nothing : xs[h+1]
                push!(predictions, done ? 0.0 : sum(w[:,actions[h+1]] .* xs[h+1]))
                err = rs[h] + γ*predictions[h] - sum(w[:,actions[h]] .* xs[h])
                delta = if k == 1
                    true_online_td!(c,xs[h],rs[h],successor,done;truncated)
                else
                    true_online_sarsa!(c,xs[h],actions[h],rs[h],successor,
                                       done ? nothing : actions[h+1],done;truncated)
                end
                g = zeros(h)
                g[h] = rs[h] + γ*predictions[h]
                for i in h-1:-1:1
                    g[i] = rs[i] + γ*((1-λ)*predictions[i]+λ*g[i+1])
                end
                w .= initial
                for i in 1:h
                    col = view(w,:,actions[i])
                    col .+= α*(g[i]-sum(col .* xs[i])) .* xs[i]
                end
                @test delta ≈ err atol=1e-12
                @test c.weights ≈ w atol=1e-12
                @test trace_values(c,xs[h]) ≈ w' * xs[h]
            end
            @test iszero(c.eligibility) && c.previous == 0
        end
    end
    @testset "Training and time limits" begin
        c = TrueOnlineTrace(2,2;learning_rate=0.15,lambda=0.75,discount=0.9)
        rng = Xoshiro(711)
        start, goal = [1,0], [0,1]
        for _ in 1:400
            a = select_action(c,start;epsilon=0.25,rng)
            if a == 1
                true_online_sarsa!(c,start,a,0.3,nothing,nothing,true)
            else
                b = select_action(c,goal;epsilon=0.25,rng)
                true_online_sarsa!(c,start,a,0,goal,b,false)
                true_online_sarsa!(c,goal,b,b == 1 ? 1 : -1,nothing,nothing,true)
            end
        end
        @test select_action(c,start) == 2
        @test select_action(c,goal) == 1
        @test trace_values(c,goal) ≈ [1,-1] atol=0.1
        v = TrueOnlineTrace(1;learning_rate=0.5,discount=0.75)
        v.weights[1] = 4
        @test true_online_td!(v,[1],1,[2],false;truncated=true) == 3
        @test v.weights[1] == 5.5 && iszero(v.eligibility) && iszero(v.previous)
        @test true_online_td!(v,[1],1,nothing,true) == -4.5
    end
    @testset "Zero decay never reads a stale overlap" begin
        for options in ((;lambda=0.0), (;discount=0.0))
            c = TrueOnlineTrace(1;options...)
            true_online_td!(c,[floatmax(Float64)],0,[2.0],false)
            @test true_online_td!(c,[2.0],1,nothing,true) == 1
            @test c.weights[1] == 0.2
        end
    end
    @testset "Validation is atomic" begin
        @test_throws ArgumentError TrueOnlineTrace(0)
        @test_throws ArgumentError TrueOnlineTrace(1;learning_rate=NaN)
        @test_throws ArgumentError TrueOnlineTrace(1;lambda=1.1)
        c = TrueOnlineTrace(2,2;learning_rate=1)
        true_online_sarsa!(c,[1,0],1,1,[0,1],1,false)
        snapshot = deepcopy(c)
        @test_throws ArgumentError true_online_td!(c,[1,1],0,nothing,true)
        @test_throws DimensionMismatch true_online_sarsa!(c,[1],1,0,nothing,nothing,true)
        @test_throws ArgumentError true_online_sarsa!(c,[1,0],true,1,nothing,nothing,true)
        @test_throws ArgumentError true_online_sarsa!(c,[0,1],1,1,[0,NaN],1,false)
        @test_throws ArgumentError true_online_sarsa!(c,[0,1],1,0,[0,1],3,false)
        @test_throws ArgumentError true_online_sarsa!(c,view(c.weights,:,1),2,0,nothing,nothing,true)
        @test_throws ArgumentError true_online_sarsa!(c,[1,2],2,floatmax(Float64),nothing,nothing,true)
        @test c.weights == snapshot.weights && c.eligibility == snapshot.eligibility && c.previous == snapshot.previous
        @test reset!(c) === c && iszero(c.eligibility) && c.weights == snapshot.weights
    end
end
