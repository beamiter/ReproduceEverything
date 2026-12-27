include(joinpath(@__DIR__,"..","validation","compare_gradient.jl"))

@testset "Exhaustive ACT gradient comparison" begin
    g = Dict("a"=>Float32[4 2;1 0], "b"=>zeros(Float32,2))
    specs = [(name="a",shape=[2,2]), (name="b",shape=[2])]
    data = reinterpret(UInt8,htol.(Float32[4,1,2,0,0,0]))
    rows = compare_tensors(IOBuffer(data),specs,g)
    @test all(r->r.passed && iszero(r.error_l2),rows)
    @test last(rows).reference_l2 == 0
    # Exchanging the off-diagonals preserves both norm and signed extremum.
    g["a"] = permutedims(g["a"])
    row = first(compare_tensors(IOBuffer(data),specs,g))
    @test !row.passed
    @test row.error_l2 == sqrt(2) && row.max_abs == 1
    @test row.index == 2 && row.julia == 2 && row.pytorch == 1
    @test_throws EOFError compare_tensors(IOBuffer(data[1:end-1]),specs,g)
    @test_throws ErrorException compare_tensors(IOBuffer([data;0x00]),specs,g)
    @test_throws ErrorException compare_tensors(IOBuffer(data),[specs[1],specs[1]],g)
    @test_throws ErrorException compare_tensors(IOBuffer(data),specs[1:1],g)
    specs[1].shape .= [1,4]
    @test_throws DimensionMismatch compare_tensors(IOBuffer(data),specs,g)
    @test_throws ErrorException compare_tensor("x",[NaN],[0.0])
    @test_throws ErrorException compare_tensor("x",[1.0],[Inf])
end
