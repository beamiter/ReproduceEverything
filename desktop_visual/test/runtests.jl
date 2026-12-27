using Test
using Sockets
include(joinpath(@__DIR__, "..", "src", "DesktopVisual.jl"))
using .DesktopVisual

function hello(; width=640, height=480, dimension=4096, payload=33554432, alphas=7)
    io = IOBuffer()
    write(io, codeunits("DVRHELLO"))
    for value in (1, 64, width, height, dimension, payload, 1, alphas, 1, 0, 0, 0, 0, 0)
        write(io, htol(UInt32(value)))
    end
    take!(io)
end

function with_server(f, mode="happy")
    mktempdir() do directory
        log_path = joinpath(directory, "server.log")
        log = open(log_path, "w")
        process = run(pipeline(`$(Base.julia_cmd()) --startup-file=no $(joinpath(@__DIR__, "server.jl")) $directory $mode`;
                               stdout=log, stderr=log); wait=false)
        try
            status = timedwait(() -> isfile(joinpath(directory, "ready")) || process_exited(process), 30; pollint=0.02)
            status == :ok && isfile(joinpath(directory, "ready")) || error(read(log_path, String))
            f(directory, process)
        finally
            if process_running(process)
                kill(process)
                # Julia may still be compiling when TERM arrives. Bound cleanup
                # and escalate only this fixture's owned child.
                if timedwait(() -> process_exited(process), 2; pollint=0.02) != :ok
                    kill(process, Base.SIGKILL)
                end
            end
            wait(process)
            close(log)
        end
    end
end

function captured(directory, name)
    path = joinpath(directory, name)
    @test timedwait(() -> isfile(path), 5; pollint=0.01) == :ok
    read(path)
end

@testset "canonical private endpoint and environment overrides" begin
    @test DesktopVisual.effective_uid() == ccall(:geteuid, UInt32, ())
    withenv("XDG_RUNTIME_DIR" => "/run/user/123", "JWM_DESKTOP_VISUAL_SOCKET" => nothing) do
        @test default_socket_path() == "/run/user/123/jwm-desktop-visual/visual.sock"
    end
    withenv("XDG_RUNTIME_DIR" => "", "JWM_DESKTOP_VISUAL_SOCKET" => "") do
        @test_throws ArgumentError default_socket_path()
    end
    withenv("XDG_RUNTIME_DIR" => nothing, "JWM_DESKTOP_VISUAL_SOCKET" => nothing) do
        @test_throws ArgumentError default_socket_path()
    end
    withenv("XDG_RUNTIME_DIR" => "relative/runtime", "JWM_DESKTOP_VISUAL_SOCKET" => nothing) do
        @test_throws ArgumentError default_socket_path()
    end
    withenv("XDG_RUNTIME_DIR" => "/unused", "JWM_DESKTOP_VISUAL_SOCKET" => "/private/custom.sock") do
        @test default_socket_path() == "/private/custom.sock"
    end
    withenv("XDG_RUNTIME_DIR" => nothing, "JWM_DESKTOP_VISUAL_SOCKET" => "/private/custom.sock") do
        @test default_socket_path() == "/private/custom.sock"
    end
    withenv("XDG_RUNTIME_DIR" => "/valid/runtime", "JWM_DESKTOP_VISUAL_SOCKET" => "relative.sock") do
        @test_throws ArgumentError default_socket_path()
    end
end

@testset "hello contract and bounded negotiation" begin
    info = DesktopVisual.parse_hello(hello())
    @test (info.width, info.height, info.max_dimension) == (640, 480, 4096)
    @test DesktopVisual.parse_hello(hello(width=8000)).width == 8000
    for bytes in [hello()[1:63], hello(width=0), hello(height=65536), hello(dimension=4097),
                  hello(payload=33554433), hello(alphas=8), hello(alphas=0)]
        @test_throws DesktopVisual.ConnectionError DesktopVisual.parse_hello(bytes)
    end
    for index in [1, 9, 13, 33, 41, 45, 64]
        bytes = hello()
        bytes[index] = 0xff
        @test_throws DesktopVisual.ConnectionError DesktopVisual.parse_hello(bytes)
    end
end

@testset "local input validation precedes I/O" begin
    @test_throws ArgumentError Client("relative.sock")
    @test_throws ArgumentError Client("/tmp/" * repeat("a", 108))
    @test_throws ArgumentError Client("/tmp/a\0b")
    @test_throws ArgumentError Client("/tmp/a"; timeout=0)
    @test_throws ArgumentError Client("/tmp/a"; timeout=Inf)
    client = Client("/tmp/unavailable-dvr-fixture.sock")
    @test_throws ArgumentError publish!(client, UInt8[], 0, 1)
    @test_throws ArgumentError publish!(client, UInt8[], 4097, 1)
    @test_throws ArgumentError publish!(client, UInt8[], 4096, 4096)
    @test_throws ArgumentError publish!(client, UInt8[], 2, 2; stride=4)
    @test_throws DimensionMismatch publish!(client, zeros(UInt8, 15), 2, 2)
    @test_throws ArgumentError publish!(client, zeros(UInt8, 16), 2, 2; alpha=:unknown)
    @test_throws ArgumentError publish!(client, zeros(UInt8, 16), 2, 2; timestamp_ns=-1)
    @test_throws ArgumentError publish!(client, UInt8[255, 0, 0, 128], 1, 1; alpha=:premultiplied)
    @test !publish!(client, zeros(UInt8, 16), 2, 2)
    @test !connected(client)
    close(client)
    @test !connect!(client)
end

@testset "frame layout and alpha semantics" begin
    bytes = DesktopVisual.frame_header(2, 3, 12, UInt32(2), UInt64(7), UInt64(99))
    @test length(bytes) == 64
    @test bytes[1:8] == codeunits("DVRFRAME")
    @test [DesktopVisual.read_u32(bytes, offset) for offset in 8:4:44] ==
          [1, 64, 2, 3, 12, 1, 1, 2, 1, 0]
    @test DesktopVisual.read_u64(bytes, 48) == 7
    @test DesktopVisual.read_u64(bytes, 56) == 99
    @test DesktopVisual.validate_frame(UInt8[255, 255, 255, 0], 1, 1, nothing, :opaque).alpha == 1
    @test DesktopVisual.validate_frame(UInt8[255, 255, 255, 0], 1, 1, nothing, :straight).alpha == 2
    @test DesktopVisual.validate_frame(UInt8[128, 0, 0, 128], 1, 1, nothing, :premultiplied).alpha == 3
    @test_throws ArgumentError DesktopVisual.validate_frame(UInt8[129, 0, 0, 128], 1, 1, nothing, :premultiplied)
    # Padding bytes do not participate in the premultiplied pixel contract.
    @test DesktopVisual.validate_frame(UInt8[0, 0, 0, 0, 255, 255, 255, 0], 1, 1, 8, :premultiplied).stride == 8
end

if get(ENV, "DVR_TEST_SKIP_SOCKETS", "0") == "1"
    @testset "Unix socket integration explicitly skipped by environment" begin
        @test_skip false
    end
else
@testset "wire bytes, alpha modes, padding, sequences and cleanup" begin
    with_server() do directory, _process
        client = Client(joinpath(directory, "visual.sock"))
        @test connect!(client)
        @test (client.width, client.height) == (640, 480)
        rgba = UInt8[repeat([1, 2, 3, 128], 4)...]
        @test publish!(client, rgba, 2, 2; timestamp_ns=123, alpha=:straight)
        bytes = captured(directory, "capture1")
        @test bytes[1:8] == codeunits("DVRFRAME")
        @test DesktopVisual.read_u32(bytes, 36) == 2
        @test DesktopVisual.read_u64(bytes, 48) == 1
        @test DesktopVisual.read_u64(bytes, 56) == 123
        @test bytes[65:end] == rgba
        # Padding bytes are opaque transport bytes and not treated as pixels.
        padded = zeros(UInt8, 24)
        @test publish!(client, padded, 2, 2; stride=12, alpha=:premultiplied)
        bytes = captured(directory, "capture2")
        @test DesktopVisual.read_u32(bytes, 24) == 12
        @test DesktopVisual.read_u64(bytes, 48) == 2
        @test bytes[65:end] == padded
        close(client)
        close(client)
        @test client.fd == -1
    end
end


@testset "negotiated frame limits differ from desktop size" begin
    with_server("limits") do directory, _process
        client = Client(joinpath(directory, "visual.sock"))
        @test connect!(client)
        @test client.width == 8000
        @test_throws ArgumentError publish!(client, zeros(UInt8, 24), 3, 2)
        @test client.sequence == 0
        @test publish!(client, zeros(UInt8, 16), 2, 2)
        @test DesktopVisual.read_u64(captured(directory, "capture1"), 48) == 1
        close(client)
    end
end

@testset "malformed peers and bounded failure" begin
    for mode in ["malformed", "short-hello", "hello-timeout"]
        with_server(mode) do directory, _process
            client = Client(joinpath(directory, "visual.sock"); timeout=0.1)
            elapsed = @elapsed @test !connect!(client)
            @test elapsed < 2
            @test client.fd == -1
            close(client)
        end
    end
    with_server("backpressure") do directory, _process
        # Readiness precedes accept and hello. Give negotiation its normal
        # deadline and apply the short timeout only to the stalled write.
        client = Client(joinpath(directory, "visual.sock"))
        @test connect!(client)
        client.timeout = 0.1
        payload = zeros(UInt8, 4096 * 2048 * 4)
        elapsed = @elapsed @test !publish!(client, payload, 4096, 2048)
        @test elapsed < 2
        @test client.fd == -1
        close(client)
    end
end

@testset "disconnect, reconnect and output resize reset sequence" begin
    with_server("reconnect") do directory, _process
        client = Client(joinpath(directory, "visual.sock"))
        rgba = zeros(UInt8, 16)
        @test publish!(client, rgba, 2, 2)
        @test timedwait(() -> isfile(joinpath(directory, "disconnected")), 5) == :ok
        # No ACKs: one already-buffered frame may be accepted before EPIPE.
        failed = false
        for _ in 1:3
            if !publish!(client, rgba, 2, 2)
                failed = true
                break
            end
            sleep(0.01)
        end
        @test failed
        @test publish!(client, rgba, 2, 2)
        @test (client.width, client.height) == (1280, 720)
        @test DesktopVisual.read_u64(captured(directory, "capture2"), 48) == 1
        close(client)
    end
end

@testset "insecure paths fail closed without unlinking" begin
    mktempdir() do directory
        path = joinpath(directory, "socket")
        listener = listen(path)
        try
            chmod(path, 0o666)
            client = Client(path)
            @test !connect!(client)
            @test ispath(path)
            close(client)
            @test ispath(path) # closing a client never removes the server endpoint
            chmod(path, 0o600)
            link = joinpath(directory, "link")
            symlink(path, link)
            client = Client(link)
            @test !connect!(client)
            @test islink(link)
            close(client)
            chmod(directory, 0o755)
            client = Client(path)
            @test !connect!(client)
            @test ispath(path)
            close(client)
        finally
            chmod(directory, 0o700)
            close(listener)
        end
    end
end

end # DVR_TEST_SKIP_SOCKETS
