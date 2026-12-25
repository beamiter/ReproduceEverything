"""Compare both single-frame inference paths using the recorded sim2sim inputs."""
module RPLBenchmark
using RPL, JSON3, LinearAlgebra, Statistics, ZipArchives

function summary(t,bytes)
    return (;median_us=median(t),p95_us=quantile(t,0.95),mean_us=mean(t),
             bytes_per_frame=bytes/length(t))
end

function measure(student,rows,repeats)
    workspace = RPL.StudentWorkspace()
    dest = zeros(Float32,29)
    frames = size(rows,2)
    # Build the vector inputs ahead of time so timings do not include I/O,
    # observation history construction, camera rendering or slicing.
    inputs = [(r[1:575],r[576:5759],r[5760:5761]) for r in eachcol(rows)]
    reference(i) = RPL.student_action(student,inputs[i]...)
    reuse(i) = RPL.student_action!(dest,workspace,student,inputs[i]...)
    onnx_err = julia_err = 0f0
    for i in 1:frames
        y = reuse(i)
        julia_err = max(julia_err,maximum(abs,y .- reference(i)))
        onnx_err = max(onnx_err,maximum(abs,y .- rows[5762:end,i]))
    end
    max(julia_err,onnx_err) < 5f-5 || error("prediction mismatch")
    # Alternate the order for each pair. Separate the bytes from the
    # timers, and include garbage collection in wall-clock measurements.
    samples = frames*repeats
    baseline_times = zeros(samples)
    reuse_times = zeros(samples)
    for j in 1:samples
        i = mod1(j,frames)
        if isodd(j)
            baseline_times[j] = 1e6 * @elapsed reference(i)
            reuse_times[j] = 1e6 * @elapsed reuse(i)
        else
            reuse_times[j] = 1e6 * @elapsed reuse(i)
            baseline_times[j] = 1e6 * @elapsed reference(i)
        end
    end
    base_bytes = @allocated for i in 1:frames
        reference(i)
    end
    reuse_bytes = @allocated for i in 1:frames
        reuse(i)
    end
    baseline = summary(baseline_times,base_bytes*repeats)
    optimized = summary(reuse_times,reuse_bytes*repeats)
    return (;frames,samples,baseline,optimized,workspace_bytes=Base.summarysize(workspace),
            median_speedup=baseline.median_us/optimized.median_us,
            julia_max_abs=julia_err,onnx_max_abs=onnx_err)
end

function benchmark(root;repeats=1)
    repeats >= 1 || throw(ArgumentError("a positive repeat count is required"))
    archive = ZipArchives.ZipReader(read(joinpath(@__DIR__,"..","test","data","sim2sim.zip")))
    paths = RPL.checkpoint_paths(root)
    students = map((:holosoma,:original)) do model
        net = RPL.load_student(getproperty(paths,model))
        bytes = ZipArchives.zip_readentry(archive,string(model)*".f32")
        rows = reshape(reinterpret(Float32,bytes),5790,400)
        (;model,measure(net,rows,repeats)...)
    end
    return (;julia=string(VERSION),cpu=Sys.CPU_NAME,repeats,threads=Threads.nthreads(),
             blas_threads=BLAS.get_num_threads(),optimization=Base.JLOptions().opt_level,students)
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    1 <= length(ARGS) <= 2 || error("usage: benchmark.jl RPL_ROOT [REPEATS]")
    BLAS.set_num_threads(1)
    JSON3.pretty(benchmark(ARGS[1];repeats=parse(Int,get(ARGS,2,"1"))))
    println()
end
end
