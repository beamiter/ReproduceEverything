# Owned subprocess fixture. Keeping the fake consumer in another process also
# exercises the exact scheduling boundary of the production protocol.
using Sockets
include(joinpath(@__DIR__, "..", "src", "DesktopVisual.jl"))

directory, mode = ARGS
path = joinpath(directory, "visual.sock")
listener = listen(path)
chmod(path, 0o600)

function hello(width=640, height=480; dimension=4096, payload=33554432)
    io = IOBuffer()
    write(io, codeunits("DVRHELLO"))
    for value in (1, 64, width, height, dimension, payload, 1, 7, 1, 0, 0, 0, 0, 0)
        write(io, htol(UInt32(value)))
    end
    return take!(io)
end

function capture(stream, name)
    bytes = read(stream, 64)
    length(bytes) == 64 || error("truncated test frame")
    size = Int(DesktopVisual.read_u32(bytes, 24)) * Int(DesktopVisual.read_u32(bytes, 20))
    payload = read(stream, size)
    length(payload) == size || error("truncated test payload")
    write(joinpath(directory, name), vcat(bytes, payload))
end

# Compile the handler before publishing readiness. Otherwise the first
# accept and reply can spend the client's 100 ms handshake budget in JIT.
function serve(listener, directory, mode)
    write(joinpath(directory, "ready"), "ready")
    try
        stream = accept(listener)
        if mode == "hello-timeout"
            sleep(10)
        elseif mode == "malformed"
            bytes = hello()
            bytes[1] = 0xff
            write(stream, bytes)
        elseif mode == "short-hello"
            write(stream, hello()[1:20])
        elseif mode == "backpressure"
            write(stream, hello())
            sleep(10)
        elseif mode == "limits"
            write(stream, hello(8000, 2160; dimension=2, payload=16))
            capture(stream, "capture1")
        elseif mode == "reconnect"
            write(stream, hello())
            capture(stream, "capture1")
            close(stream)
            write(joinpath(directory, "disconnected"), "yes")
            stream = accept(listener)
            write(stream, hello(1280, 720))
            capture(stream, "capture2")
        else
            write(stream, hello())
            capture(stream, "capture1")
            capture(stream, "capture2")
        end
        close(stream)
    finally
        close(listener)
    end
end

serve(listener, directory, mode)
