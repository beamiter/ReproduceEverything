@testset "ONNX templates require a known release" begin
    mktempdir() do dir
        template = joinpath(dir,"unknown.onnx")
        write(template,UInt8[0x3a,0x00])
        @test_throws ArgumentError R.load_export(template,template)
        @test_throws ArgumentError R.export_student(joinpath(dir,"out.onnx"),R.random_student(),template)
        @test !isfile(joinpath(dir,"out.onnx"))
    end
end

if haskey(ENV,"RPL_ROOT")
    @testset "ONNX template round trip" begin
        rng = MersenneTwister(808)
        root = ENV["RPL_ROOT"]
        paths = R.checkpoint_paths(root)
        params = R.random_student(rng).params
        for template in (paths.holosoma,paths.original)
            mktempdir() do dir
                release = R.load_student(template)
                original = R.export_student(joinpath(dir,"original.onnx"),release,template)
                @test read(original) == read(template)

                student = R.Student(params,release.threshold)
                path = R.export_student(joinpath(dir,"export.onnx"),student,template)
                @test read(path) != read(template)
                restored = R.load_export(path,template)
                @test restored.threshold == student.threshold
                @test restored.params == student.params
                matched = R.load_export(path;root)
                @test matched.threshold == student.threshold && matched.params == student.params
                @test_throws ArgumentError R.load_export(path;root=dir)
                x = randn(rng,Float32,575,2)
                depth = rand(rng,Float32,5184,2) .- 0.5f0
                velocity = Float32[0.7 -0.7; 0 0]
                @test R.student_action(restored,x,depth,velocity) == R.student_action(student,x,depth,velocity)
                @test_throws ArgumentError R.load_student(path)
                @test_throws ArgumentError R.export_student(path,student,template)

                bad = joinpath(dir,"invalid.onnx")
                @test_throws ArgumentError R.export_student(bad,R.Student(params,0.4f0),template)
                wrong = R.Student((; params...,state_pos=params.state_pos[:,1:4]),release.threshold)
                @test_throws DimensionMismatch R.export_student(bad,wrong,template)
                broken = deepcopy(student)
                broken.params.lower[1].w[1] = Inf32
                @test_throws ArgumentError R.export_student(bad,broken,template)
                @test !ispath(bad)

                bytes = read(path)
                write(bad,bytes[1:end-1])
                @test_throws ArgumentError R.load_export(bad,template)
                @test_throws ArgumentError R.load_export(bad;root)
                bytes[1] ⊻= 0x01
                write(bad,bytes)
                @test_throws ArgumentError R.load_export(bad,template)
                @test_throws ArgumentError R.load_export(bad;root)
                bytes[1] ⊻= 0x01
                start = first(first(R._export_template(template).spans))
                bytes[start:start+3] .= reinterpret(UInt8,[NaN32])
                write(bad,bytes)
                @test_throws ArgumentError R.load_export(bad,template)
            end
        end
    end
end
