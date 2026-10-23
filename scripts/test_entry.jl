using Test
length(ARGS)==1||error("one test entry required")
result=@testset "JuliaFun full regression entry" begin
    include(abspath(ARGS[1]))
end
counts=Test.get_test_counts(result)
println("JULIAFUN_TEST_COUNTS ",counts)

println("JULIAFUN_TEST_TOTALS passed=",counts.passes+counts.cumulative_passes," failed=",counts.fails+counts.cumulative_fails," errors=",counts.errors+counts.cumulative_errors," broken=",counts.broken+counts.cumulative_broken)
