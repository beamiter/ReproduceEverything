# Reproduce historical defects and the original upgrade from immutable Git objects.
# Current master uses consolidated modules; this is a historical numeric comparison.
# This never includes a full training/solver notebook or downloads dependencies.
# Run: julia --startup-file=no --project=core benchmarks/regressions.jl
using Test
using JuliaFun

const BASELINE = "16404ed96283379f67693bb27411867f05fcdb49"
const UPGRADE = "39e798bcd722b78681e5fe000ebebba87f3e4aa6"
const ROOT = normpath(joinpath(@__DIR__, ".."))
upgrade_source(path) = read(Cmd(["git", "-C", ROOT, "show", "$UPGRADE:$path"]), String)
baseline_source(path) = read(Cmd(["git", "-C", ROOT, "show", "$BASELINE:$path"]), String)
function probe(label, f)
    try
        println(label, " => ", f())
    catch error
        println(label, " => ", typeof(error), ": ", sprint(showerror, error))
    end
end
function load_definition(sandbox, source, pattern)
    Core.eval(sandbox, Meta.parse(match(pattern, source).match))
end

println("baseline_sha=$BASELINE julia_version=$VERSION")
source = baseline_source("topico.jl")
legacy = Module(:LegacyTrajectory)
for expression in Meta.parseall(source).args
    expression isa Expr && expression.head === :function || continue
    signature = expression.args[1]
    signature isa Expr && signature.head === :call || continue
    signature.args[1] in (:compensate_global, :evolve_waypoints, :rotate_state,
                         :simplify_setp, :construct_setp_struct) || continue
    Core.eval(legacy, expression)
end
probe("baseline rotation", () -> legacy.rotate_state(pi/2, [1., 2.]))
probe("repaired rotation", () -> rotate_state(pi/2, [1., 2.]))
probe("baseline compensation mutates input", () -> begin
    state = zeros(2, 3)
    legacy.compensate_global(state, [1., 2.], ones(2, 2), -ones(2, 2))
    state != zeros(2, 3)
end)
probe("repaired compensation mutates input", () -> begin
    state = zeros(2, 3)
    compensate_global(state, [1., 2.], ones(2, 2), -ones(2, 2))
    state != zeros(2, 3)
end)
probe("baseline 3D waypoints", () -> legacy.evolve_waypoints(zeros(2, 5, 2), 1))
probe("repaired 3D waypoint shape", () -> size(evolve_waypoints(zeros(2, 5, 2), 1)))
probe("baseline simplify_setp", () -> legacy.simplify_setp([1., 2.], [1., 1.]))
probe("repaired simplify_setp", () -> simplify_setp([1., 2.], [1., 1.]))

for (phase, source) in (("baseline", baseline_source("a_star_search.jl")),
                        ("original-upgrade", upgrade_source("a_star_search.jl")))
    sandbox = Module(gensym(:NodeIdentity))
    Core.eval(sandbox, :(const T_STEP=0.25; const S_STEP=0.25; const V_STEP=0.4))
    cell = match(r"# ╔═╡ d599725c-7884-4e5e-90b5-da4c063a7434\n(.*?)\n# ╔═╡"s, source).captures[1]
    Core.eval(sandbox, Meta.parse(cell))
    Core.eval(sandbox, :(Base.hash(::Node, ::UInt) = UInt(0)))
    result = Core.eval(sandbox, :(begin
        a, b = Node(0.,0.,1.,0.,0.), Node(0.5,0.,1.,0.,0.)
        (nodes_equal=(a == b), distinct_set_entries=length(Set([a, b])))
    end))
    println("$phase A* forced hash collision => $result")
end

source = baseline_source("diffusion/rectified_flow_cpu.jl")
embedding = Module(:LegacyEmbedding)
load_definition(embedding, source, r"function get_time_embedding\(.*?\nend"s)
probe("baseline embedding without CUDA", () -> embedding.get_time_embedding(zeros(Float32, 1, 2)))
Core.eval(embedding, :(abstract type CuArray end))
probe("baseline embedding dim=2 all finite", () -> all(isfinite, embedding.get_time_embedding(zeros(Float32, 1, 2), 2)))
probe("repaired embedding dim=2 all finite", () -> all(isfinite, sinusoidal_time_embedding(zeros(Float32, 1, 2), 2)))
loss = Module(:LegacyLoss)
Core.eval(loss, :(mean(x) = sum(x) / length(x)))
load_definition(loss, source, r"function rectified_flow_loss\(.*?\nend"s)
probe("baseline loss without CUDA", () -> loss.rectified_flow_loss((x,t,c0,c1)->zero(x), zeros(Float32, 4, 2), zeros(Float32, 1, 2), zeros(Float32, 1, 2)))

source = baseline_source("exp/qwen3.jl")
qwen = Module(:LegacyQwen)
Core.eval(qwen, :(struct Qwen3Config; context_length::Int; end))
load_definition(qwen, source, r"function get_padded_size\(.*?\nend"s)
load_definition(qwen, source, r"function padded_input_and_mask_len\(x::AbstractMatrix, v, cfg::Qwen3Config.*?\nend"s)
Core.eval(qwen, :(padded_input_and_mask_len(x, v, padded_sz::Int, pad_token_id) = padded_sz))
for value in (nothing, ones(Int, 1, 1))
    probe("baseline Qwen padding $(typeof(value))", () -> qwen.padded_input_and_mask_len(ones(Int, 512, 1), value, qwen.Qwen3Config(4096), 0))
end

# Execute actual production constraint methods against deliberately narrow
# storage/dispatch adapters. These checks are not a solver integration test.
# These adapters reproduce the original delivered implementation from a fixed
# Git object; master now uses bicycle/ and has its own native integration suite.
fixture = upgrade_source("test/test_vehicle.jl")
start = first(findfirst("module VehicleAdapterTests", fixture))
stop = last(findfirst("end # module VehicleAdapterTests", fixture))
fixture = fixture[start:stop]
fixture = replace(fixture,
    "source = Meta.parseall(read(path, String); filename=path)" =>
    "source = Meta.parseall(Main.upgrade_source(\"bicycle_constraints.jl\"))")
Base.include_string(Main, fixture, "historical_vehicle_adapter_fixture.jl")
adapters = VehicleAdapterTests
Core.eval(adapters, :(using LinearAlgebra))
Core.eval(adapters, :(Base.getindex(z::RD.KnotPoint, i::Int) = z.x[i]))
function load_constraint_methods(source)
    for expression in Meta.parseall(source).args
        expression isa Expr || continue
        if expression.head === :function && occursin(r"^RD\.(evaluate|evaluate!|jacobian!)\(", string(expression.args[1]))
            Core.eval(adapters, expression)
        end
    end
end
function compare_vehicle(phase)
    x = [0.4, -9., -0.3, 8., 0.6, 3.]
    for (name, constraint) in [
        ("ellipse", adapters.EllipseConstraint{2}([0.1, -0.2], [0.2, 0.1], [2., 0.6], [0.4, 3.], [0.7, -0.9], [1, 3])),
        ("offset_ellipse", adapters.OffsetEllipseConstraint{2}([0.1, -0.2], [0.2, 0.1], [2., 0.6], [0.4, 3.], [0.7, -0.9], 2., [1, 3, 5])),
        ("custom_inds_line", adapters.LineSegmentConstraint{2}([0. 0. 3. 4. 5.; 1. -2. 5. 1. 5.], 1.1, [1, 3], :lower)),
    ]
        jacobian = zeros(2, 6)
        adapters.RD.jacobian!(constraint, jacobian, zeros(2), adapters.RD.KnotPoint(x))
        error = maximum(abs, jacobian - adapters.central_jacobian(constraint, x))
        println("$phase $name maximum_abs_jacobian_error=$error")
    end
    constraint = adapters.OffsetLinearConstraint(6, 2, [1. 2.; -3. 4.], [0.4, 0.8], :inequality, 2., [1, 3, 5])
    output = fill(NaN, 2)
    adapters.RD.evaluate!(constraint, output, x)
    println("$phase offset_linear_buffer=$output")
end
load_constraint_methods(baseline_source("bicycle_constraints.jl"))
compare_vehicle("baseline")
load_constraint_methods(upgrade_source("bicycle_constraints.jl"))
compare_vehicle("original-upgrade")
