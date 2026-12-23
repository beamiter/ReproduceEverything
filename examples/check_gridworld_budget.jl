# Compare the Julia streaming picker with Python's exhaustive prefix search.
include("gridworld_picker.jl")
include("gridworld_archive.jl")
using .GridWorldPicker

function check_budgets(archive, report)
    open(report) do file
        # The generated CSV contains only numeric fields and fixed identifiers.
        names = split(readline(file), ',')
        budgets = [parse(Int, m[1]) for name in names
                   for m in eachmatch(r"^bounded_(0|[1-9][0-9]*)_pick$", name)]
        isempty(budgets) && error("no detour budgets in report")
        methods = ["graph"; "bounded_" .* string.(budgets)]
        expected = split("layout seed alpha schedule updates trace_sha256 actions residual successes " *
                         "shortest traps cutoff max_extra_steps worst_row worst_col evaluation")
        for method in ["latest"; methods]
            push!(expected, method*"_pick", method*"_fallback")
        end
        names == expected || error("unexpected budget report columns")
        fields = Dict(name => i for (i,name) in enumerate(names))
        length(fields) == length(names) || error("duplicate report columns")
        trial = nothing
        pickers = Picker[]
        past = Dict{Int,NamedTuple}()
        count = foreach_checkpoint(archive) do key, q, original, dims, trap, goal
            row = split(readline(file), ',')
            length(row) == length(names) || error("incomplete budget report at $key")
            field(name) = row[fields[name]]
            number(name) = parse(Int, field(name))
            function check(name, actual, expected)
                actual == expected || error("$name at $key: got $actual, expected $expected")
            end
            check("identity", (field("layout"),number("seed"),field("alpha"),field("schedule"),
                               number("updates")), key)
            if trial != key[1:4]
                trial = key[1:4]
                empty!(past)
                empty!(pickers)
                push!(pickers, Picker(dims, trap, goal))
                for budget in budgets
                    push!(pickers, Picker(dims, trap, goal; rule=:bounded, max_extra_steps=budget))
                end
            end
            k = last(key)
            for name in ("trace_sha256", "actions", "residual", "successes", "shortest",
                         "traps", "cutoff", "graph_pick")
                check(name, field(name), original(name))
            end
            factor = div(size(q, 2), 14)
            check("evaluation", number("evaluation"), Int(9700 <= key[2] <= 9711 && k >= 1200*factor))
            check("latest pick", number("latest_pick"), k)
            check("latest fallback", number("latest_fallback"), 0)
            extra = isempty(field("max_extra_steps")) ? nothing : number("max_extra_steps")
            routes = GridWorldPicker.Routes(number("successes"), number("shortest"), extra,
                                            (number("worst_row"), number("worst_col")))
            past[k] = (;routes, q, residual=parse(Float64, field("residual")))
            for (method,picker) in zip(methods, pickers)
                result = update!(picker, k, q; payload=k)
                eligible = !isnothing(extra) && (method == "graph" || extra <= picker.max_extra_steps)
                check("$method eligibility", result.eligible, eligible)
                check("$method routes", result.routes, routes)
                check("$method fallback", Int(result.fallback), number(method*"_fallback"))
                picked = result.picked
                update = number(method*"_pick")
                check("$method update", picked.update, update)
                check("$method payload", picked.payload, update)
                selected = past[update]
                check("$method selected routes", picked.routes, selected.routes)
                check("$method selected Q table", picked.q, selected.q)
                check("$method selected actions", picked.actions, argmax.(eachcol(selected.q)))
                isapprox(picked.residual, selected.residual; rtol=2e-14, atol=1e-15) ||
                    error("$method selected residual differs at $key")
            end
        end
        count == 5510 || error("incomplete transfer archive")
        eof(file) || error("unexpected trailing rows in budget report")
        println("Verified $count checkpoints for ", join(methods, ", "))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: check_gridworld_budget.jl TRANSFER_ARCHIVE checkpoints.csv")
    check_budgets(ARGS...)
end
