using Test

length(ARGS) == 1 || error("one test entry required")
result = @testset "JuliaFun full regression entry" begin
    include(abspath(ARGS[1]))
end
counts = Test.get_test_counts(result)
println("JULIAFUN_TEST_COUNTS ", counts)

# Julia 1.10 returns four direct and four descendant counts followed by
# duration. Later Test versions expose the same counts as named fields.
totals = if counts isa Tuple
    ntuple(i -> counts[i] + counts[i+4], 4)
else
    (counts.passes + counts.cumulative_passes,
     counts.fails + counts.cumulative_fails,
     counts.errors + counts.cumulative_errors,
     counts.broken + counts.cumulative_broken)
end
println("JULIAFUN_TEST_TOTALS passed=", totals[1], " failed=", totals[2],
        " errors=", totals[3], " broken=", totals[4])
