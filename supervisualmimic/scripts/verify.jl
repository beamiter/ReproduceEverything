using SuperVisualMimic, JSON3, LinearAlgebra
BLAS.set_num_threads(1)
p = Player()
try
    oracle = JSON3.read(read(joinpath(@__DIR__,"..","test","onnx_oracle.json")))
    r = verify(p,load_tables(); oracle)
    println(JSON3.write(r))
    @assert r.cases == 5 && r.proprio < 1e-6 && r.depth < 1e-6
    @assert r.action < 0.002 && r.onnx < 1e-5 && r.physics < 1e-10
    @assert r.matched == r.total == 2062
finally
    close(p)
end
