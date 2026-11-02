module DesktopVisual

"""DVR v1: bounded, render-only desktop frames over a private Linux Unix socket."""
const HEADER_BYTES = 64
const MAX_DIMENSION = 4096
const MAX_PAYLOAD = 32 * 1024 * 1024
const HELLO_MAGIC = collect(codeunits("DVRHELLO"))
const FRAME_MAGIC = collect(codeunits("DVRFRAME"))
const ALPHA_MODES = Dict(:opaque => UInt32(1), :straight => UInt32(2), :premultiplied => UInt32(3))

# Match the consumer's effective-UID boundary, including real/effective-ID
# differences. Ordinary desktop sessions have equal IDs, but the contract
# must not silently become a real-UID check in another process context.
effective_uid() = ccall(:geteuid, UInt32, ())

"""JWM's opt-in private endpoint, honoring an explicit socket override."""
function default_socket_path()
    configured = get(ENV, "JWM_DESKTOP_VISUAL_SOCKET", "")
    if !isempty(configured)
        isabspath(configured) ||
            throw(ArgumentError("JWM_DESKTOP_VISUAL_SOCKET must be an absolute path"))
        return configured
    end
    runtime = get(ENV, "XDG_RUNTIME_DIR", "")
    !isempty(runtime) && isabspath(runtime) ||
        throw(ArgumentError("set an absolute XDG_RUNTIME_DIR or JWM_DESKTOP_VISUAL_SOCKET"))
    return joinpath(runtime, "jwm-desktop-visual", "visual.sock")
end

struct ConnectionError <: Exception
    message::String
end
Base.showerror(io::IO, error::ConnectionError) = print(io, error.message)

"""
    Client(path; timeout=1.0)

Create a lazy DVR client. Each connect/hello or frame write has an absolute
deadline of `timeout` seconds. This Linux-only SDK owns only its socket fd,
never the server pathname. Calls are synchronous and must be serialized by
the producer. There is no internal frame queue or background task.
"""
mutable struct Client
    path::String
    timeout::Float64
    fd::Cint
    width::Int
    height::Int
    max_dimension::Int
    max_payload::Int
    alpha_modes::UInt32
    sequence::UInt64
    closed::Bool
    last_error::Union{Nothing,String}
end

function Client(path::AbstractString; timeout::Real=1.0)
    Sys.islinux() || throw(ArgumentError("DesktopVisual currently supports Linux Unix sockets only"))
    p = String(path)
    isabspath(p) && !occursin('\0', p) && ncodeunits(p) <= 107 ||
        throw(ArgumentError("socket path must be absolute, NUL-free, and at most 107 bytes"))
    isfinite(timeout) && 0 < timeout <= 60 ||
        throw(ArgumentError("timeout must be finite and in (0, 60] seconds"))
    client = Client(p, Float64(timeout), Cint(-1), 0, 0, MAX_DIMENSION,
                    MAX_PAYLOAD, UInt32(0), UInt64(0), false, nothing)
    finalizer(close, client)
    return client
end

connected(client::Client) = !client.closed && client.fd >= 0

function disconnect!(client::Client)
    fd = client.fd
    client.fd = Cint(-1)
    client.width = client.height = 0
    client.alpha_modes = UInt32(0)
    client.sequence = UInt64(0)
    # close(2) must not be retried on EINTR: Linux has already released the fd.
    fd >= 0 && ccall(:close, Cint, (Cint,), fd)
    return nothing
end

function Base.close(client::Client)
    disconnect!(client)
    client.closed = true
    return nothing
end

read_u32(bytes, offset) = ltoh(reinterpret(UInt32, bytes[offset + 1:offset + 4])[1])
read_u64(bytes, offset) = ltoh(reinterpret(UInt64, bytes[offset + 1:offset + 8])[1])

function parse_hello(bytes::AbstractVector{UInt8})
    length(bytes) == HEADER_BYTES || throw(ConnectionError("truncated DVR hello"))
    bytes[1:8] == HELLO_MAGIC || throw(ConnectionError("invalid DVR hello magic"))
    read_u32(bytes, 8) == 1 && read_u32(bytes, 12) == HEADER_BYTES ||
        throw(ConnectionError("unsupported DVR hello version/header"))
    width, height = Int(read_u32(bytes, 16)), Int(read_u32(bytes, 20))
    dimension, payload = Int(read_u32(bytes, 24)), Int(read_u32(bytes, 28))
    formats, alphas = read_u32(bytes, 32), read_u32(bytes, 36)
    1 <= width <= 65535 && 1 <= height <= 65535 ||
        throw(ConnectionError("invalid DVR output geometry"))
    1 <= dimension <= MAX_DIMENSION && 4 <= payload <= MAX_PAYLOAD ||
        throw(ConnectionError("unsupported DVR allocation limits"))
    formats == 1 && alphas != 0 && (alphas & ~UInt32(7)) == 0 ||
        throw(ConnectionError("unsupported DVR formats/capabilities"))
    read_u32(bytes, 40) == 1 && all(iszero, @view(bytes[45:64])) ||
        throw(ConnectionError("unsupported DVR origin or reserved fields"))
    return (; width, height, max_dimension=dimension, max_payload=payload, alpha_modes=alphas)
end

struct PollFd
    fd::Cint
    events::Int16
    revents::Int16
end

deadline(client::Client) = time_ns() + UInt64(ceil(client.timeout * 1.0e9))
fail_syscall(name) = throw(ConnectionError("$name failed (errno $(Base.Libc.errno()))"))

function wait_ready(fd::Cint, event::Int16, until::UInt64)
    while true
        now = time_ns()
        now < until || throw(ConnectionError("DVR I/O deadline exceeded"))
        milliseconds = Cint(max(1, min(ceil(Int, (until - now) / 1.0e6), typemax(Cint))))
        pollfd = Ref(PollFd(fd, event, 0))
        result = ccall(:poll, Cint, (Ref{PollFd}, Culong, Cint), pollfd, 1, milliseconds)
        if result > 0
            pollfd[].revents & event != 0 && return nothing
            throw(ConnectionError("DVR peer closed or socket failed"))
        elseif result < 0
            Base.Libc.errno() == 4 || fail_syscall("poll") # EINTR
        end
    end
end

function read_exact(fd::Cint, count::Int, until::UInt64)
    bytes = Vector{UInt8}(undef, count)
    offset = 0
    while offset < count
        wait_ready(fd, Int16(1), until) # POLLIN
        result = GC.@preserve bytes ccall(:recv, Cssize_t,
            (Cint, Ptr{UInt8}, Csize_t, Cint), fd, pointer(bytes, offset + 1), count - offset, 0)
        result == 0 && throw(ConnectionError("DVR peer closed during hello"))
        if result < 0
            Base.Libc.errno() in (4, 11) || fail_syscall("recv") # EINTR/EAGAIN
        else
            offset += Int(result)
        end
    end
    return bytes
end

function write_all(fd::Cint, bytes::Vector{UInt8}, until::UInt64)
    offset = 0
    while offset < length(bytes)
        wait_ready(fd, Int16(4), until) # POLLOUT
        result = GC.@preserve bytes ccall(:send, Cssize_t,
            (Cint, Ptr{UInt8}, Csize_t, Cint), fd, pointer(bytes, offset + 1),
            length(bytes) - offset, 0x4000) # MSG_NOSIGNAL: never kill producer on EPIPE
        result == 0 && throw(ConnectionError("DVR zero-length send"))
        if result < 0
            Base.Libc.errno() in (4, 11) || fail_syscall("send")
        else
            offset += Int(result)
        end
    end
    return nothing
end

function validate_socket_path(path::String)
    parent = dirname(path)
    metadata = lstat(parent)
    isdir(metadata) && !islink(metadata) && metadata.uid == effective_uid() &&
        (metadata.mode & 0o077) == 0 && realpath(parent) == normpath(parent) ||
        throw(ConnectionError("DVR socket parent must be a private, owned, non-symlink directory"))
    socket = lstat(path)
    # Linux S_IFSOCK; never follow or unlink a peer-controlled symlink.
    (socket.mode & 0o170000) == 0o140000 && socket.uid == effective_uid() &&
        (socket.mode & 0o077) == 0 ||
        throw(ConnectionError("DVR endpoint must be a private same-user socket"))
    return (socket.device, socket.inode)
end

function check_peer(fd::Cint)
    # Linux ucred: pid_t, uid_t, gid_t (three native 32-bit words).
    credentials = zeros(UInt32, 3)
    size = Ref{UInt32}(12)
    result = ccall(:getsockopt, Cint, (Cint, Cint, Cint, Ptr{UInt32}, Ref{UInt32}),
                   fd, 1, 17, credentials, size) # SOL_SOCKET, SO_PEERCRED
    result == 0 && size[] == 12 && credentials[2] == effective_uid() ||
        throw(ConnectionError("DVR peer credential mismatch"))
end

"""Connect and negotiate; return false on unavailable, insecure, malformed or timed-out peers."""
function connect!(client::Client)
    client.closed && return false
    connected(client) && return true
    try
        identity = validate_socket_path(client.path)
        # Linux AF_UNIX / SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC.
        client.fd = ccall(:socket, Cint, (Cint, Cint, Cint), 1, 1 | 0x800 | 0x80000, 0)
        client.fd >= 0 || fail_syscall("socket")
        address = zeros(UInt8, 110)
        address[1:2] = reinterpret(UInt8, UInt16[1])
        name = codeunits(client.path)
        copyto!(address, 3, name, 1, length(name))
        until = deadline(client)
        result = ccall(:connect, Cint, (Cint, Ptr{UInt8}, UInt32),
                       client.fd, address, UInt32(3 + length(name)))
        if result != 0
            Base.Libc.errno() == 115 || fail_syscall("connect") # EINPROGRESS
            wait_ready(client.fd, Int16(4), until)
            error = Ref{Cint}(0)
            size = Ref{UInt32}(4)
            ccall(:getsockopt, Cint, (Cint, Cint, Cint, Ref{Cint}, Ref{UInt32}),
                  client.fd, 1, 4, error, size) == 0 && error[] == 0 ||
                throw(ConnectionError("DVR connect failed"))
        end
        check_peer(client.fd)
        validate_socket_path(client.path) == identity ||
            throw(ConnectionError("DVR endpoint changed while connecting"))
        hello = parse_hello(read_exact(client.fd, HEADER_BYTES, until))
        client.width, client.height = hello.width, hello.height
        client.max_dimension, client.max_payload = hello.max_dimension, hello.max_payload
        client.alpha_modes = hello.alpha_modes
        client.sequence = UInt64(0)
        client.last_error = nothing
        return true
    catch error
        disconnect!(client)
        error isa InterruptException && rethrow()
        client.last_error = sprint(showerror, error)
        return false
    end
end

function validate_frame(rgba, width::Integer, height::Integer, stride, alpha::Symbol)
    1 <= width <= MAX_DIMENSION && 1 <= height <= MAX_DIMENSION ||
        throw(ArgumentError("DVR frame dimensions must be in 1..$MAX_DIMENSION"))
    w, h = Int(width), Int(height)
    row = stride === nothing ? 4w : stride
    row isa Integer && 4w <= row <= MAX_PAYLOAD ||
        throw(ArgumentError("invalid DVR row stride"))
    bytes = Int64(row) * h # preserve the bound even on 32-bit Linux
    bytes <= MAX_PAYLOAD || throw(ArgumentError("DVR frame exceeds $MAX_PAYLOAD bytes"))
    length(rgba) == bytes || throw(DimensionMismatch("DVR payload length does not match stride * height"))
    mode = get(ALPHA_MODES, alpha, UInt32(0))
    mode != 0 || throw(ArgumentError("alpha must be :opaque, :straight, or :premultiplied"))
    Base.require_one_based_indexing(rgba)
    if mode == 3
        for y in 0:h-1, x in 0:w-1
            offset = y * Int(row) + 4x
            a = rgba[offset + 4]
            all(component -> rgba[offset + component] <= a, 1:3) ||
                throw(ArgumentError("premultiplied RGB must not exceed alpha"))
        end
    end
    return (; width=w, height=h, stride=Int(row), alpha=mode, bytes=Int(bytes))
end

function frame_header(width::Integer, height::Integer, stride::Integer, alpha::UInt32,
                      sequence::UInt64, timestamp::UInt64)
    buffer = IOBuffer(sizehint=HEADER_BYTES)
    write(buffer, FRAME_MAGIC)
    for value in (1, HEADER_BYTES, width, height, stride, 1, 1, alpha, 1, 0)
        write(buffer, htol(UInt32(value)))
    end
    write(buffer, htol(sequence), htol(timestamp))
    return take!(buffer)
end

"""
    publish!(client, rgba, width, height; timestamp_ns=time_ns(), alpha=:opaque, stride=nothing)

Send one top-left, sRGB RGBA8 frame. Invalid local data throws before I/O.
Unavailable/disconnected peers return false; the next call starts a fresh
connection and sequence. Partial writes always disconnect, never replay a
prefix. Backpressure is bounded by the frame's absolute deadline. Opaque
alpha ignores stored A bytes; straight/premultiplied alpha is as declared.
"""
function publish!(client::Client, rgba::AbstractVector{UInt8}, width::Integer, height::Integer;
                  timestamp_ns::Integer=time_ns(), alpha::Symbol=:opaque, stride=nothing)
    layout = validate_frame(rgba, width, height, stride, alpha)
    0 <= timestamp_ns <= typemax(UInt64) || throw(ArgumentError("invalid DVR timestamp"))
    client.closed && return false
    connect!(client) || return false
    layout.width <= client.max_dimension && layout.height <= client.max_dimension &&
        layout.bytes <= client.max_payload || throw(ArgumentError("frame exceeds negotiated DVR limits"))
    (client.alpha_modes & (UInt32(1) << (layout.alpha - 1))) != 0 ||
        throw(ArgumentError("peer does not support requested alpha mode"))
    try
        sequence = Base.checked_add(client.sequence, UInt64(1))
        header = frame_header(layout.width, layout.height, layout.stride,
                              layout.alpha, sequence, UInt64(timestamp_ns))
        payload = rgba isa Vector{UInt8} ? rgba : Vector{UInt8}(rgba)
        until = deadline(client)
        write_all(client.fd, header, until)
        write_all(client.fd, payload, until)
        client.sequence = sequence
        client.last_error = nothing
        return true
    catch error
        disconnect!(client)
        error isa InterruptException && rethrow()
        client.last_error = sprint(showerror, error)
        return false
    end
end

export Client, connect!, connected, default_socket_path, publish!

end
