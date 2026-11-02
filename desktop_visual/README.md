# DesktopVisual.jl

A small render-only SDK for any Julia program. It has **no WaterLily, GPU,
window-manager, or third-party package dependency**. The first consumer is
JWM's opt-in desktop visual extension layer on composited X11; the wire
protocol is not tied to Julia or any simulation.

```julia
include("desktop_visual/src/DesktopVisual.jl")
using .DesktopVisual

client = Client(default_socket_path())
pixels = repeat(UInt8[0x20, 0x70, 0xe0, 0xff], 320 * 180)
try
    publish!(client, pixels, 320, 180) # false if the consumer is unavailable
finally
    close(client)
end
```

The server sends its desktop canvas size on connection. `connect!(client)`
negotiates without sending a frame; `client.width` and `client.height` expose
that size. Source frames may have a different size and are scaled by the
consumer. Output changes close the connection; the next successful connection
receives the new canvas dimensions. A canvas may exceed the maximum texture
dimension (for example, multiple monitors).

## API and failure semantics

- `default_socket_path()` respects `JWM_DESKTOP_VISUAL_SOCKET`. Otherwise it
  selects `$XDG_RUNTIME_DIR/jwm-desktop-visual/visual.sock`. The explicit socket
  override or runtime directory must be absolute. An unset/empty runtime
  without an explicit override is an error: there is **no `/tmp` fallback**.
- `Client(path; timeout=1.0)` creates a lazy client. Paths must be absolute,
  NUL-free and at most 107 UTF-8 bytes. Linux Unix-domain sockets only.
- `connect!(client)::Bool` connects and reads exactly one bounded hello.
- `publish!(client, bytes, width, height; stride=nothing,
  alpha=:opaque, timestamp_ns=time_ns())::Bool` sends one frame. `stride`
  defaults to `width*4`. All rows, including padding, must be present.
- Alpha is `:opaque` (A ignored), `:straight` or `:premultiplied`. Premultiplied
  pixels must have RGB components no greater than A. Do not declare straight
  bytes as premultiplied. Colors are display-referred sRGB bytes; origin is
  top-left, rows left-to-right then top-to-bottom.
- Invalid caller data throws `ArgumentError`/`DimensionMismatch` before
  transmission. Negotiated limits are checked after hello. Unavailable,
  insecure, malformed or stalled peers return `false`. There are no automatic
  same-call retries: the next call negotiates again after disconnect.
  `client.last_error` retains the most recent I/O/negotiation diagnostic and
  is cleared on success. Premultiplied input is checked for RGB ≤ A.
- Connect+hello and a whole frame each have an absolute deadline. Nonblocking
  POSIX I/O and `poll` bound backpressure without leaked Julia async tasks.
  A successful write is **not** proof the frame was displayed: this protocol
  intentionally has no ACK and the consumer retains only the latest frame.
- Never call a client concurrently. The SDK queues nothing and copies only
  non-`Vector{UInt8}` inputs (bounded by the payload limit). Call it from the
  producer, not a UI/compositor render loop.
- `close(client)` is terminal and idempotent. Finalization is only a fallback.
  Client fds are close-on-exec; broken peers cannot deliver `SIGPIPE`.

The endpoint and its immediate parent must be owned by the current UID and
private (no group/other permissions); symlink endpoint/parent paths are
rejected. `SO_PEERCRED` verifies the connected peer UID. The client never
creates, removes, or changes the server's socket, runtime directory, or any
shared frame file.

## DVR v1 wire contract

All integers are little-endian. Hello and frame headers are exactly 64 bytes.
No length-prefixed strings, paths, code, pointer events, keyboard events or
screen content are transported.

| Offset | Server hello | Producer frame |
| --- | --- | --- |
| 0..7 | ASCII `DVRHELLO` | ASCII `DVRFRAME` |
| 8 | u32 version = 1 | u32 version = 1 |
| 12 | u32 header length = 64 | u32 header length = 64 |
| 16, 20 | u32 desktop width, height (1..65535) | u32 frame width, height |
| 24 | u32 maximum frame dimension (≤4096) | u32 stride in bytes (≥width×4) |
| 28 | u32 maximum payload (≤33554432) | u32 format = 1 (RGBA8) |
| 32 | u32 format bitmask = 1 | u32 color space = 1 (sRGB) |
| 36 | u32 alpha bitmask: bits 0/1/2 | u32 alpha: 1 opaque / 2 straight / 3 premultiplied |
| 40 | u32 origin = 1 (top-left) | u32 origin = 1 (top-left) |
| 44 | reserved zero | reserved zero |
| 48..55 | reserved zero | u64 sequence, >0 and increasing per connection |
| 56..63 | reserved zero | u64 producer monotonic timestamp in ns |

Each frame header is followed immediately by `stride * height` bytes. There
are no file paths or file descriptors in the protocol. Unknown versions,
formats, capability bits and nonzero reserved fields fail closed. Header
validation precedes any payload allocation. The sequence resets to 1 only
after a fresh successful handshake; incomplete writes disconnect permanently
before another frame can be attempted on that stream.

This extension grants only full-canvas rendering. It grants **no input,
screen capture, privileged compositor execution or arbitrary plugin loading**.
Legacy WaterLily material/volume/pose messages belong to a separate compatibility
transport and must not be sent to this socket.

## Example and tests

With JWM's desktop visual consumer explicitly enabled, the independent animated
gradient example needs only Julia:

```sh
julia --startup-file=no desktop_visual/examples/gradient.jl
# Optional explicit endpoint:
JWM_DESKTOP_VISUAL_SOCKET=/private/path/visual.sock julia desktop_visual/examples/gradient.jl
# Test framing, limits, failure/reconnect, output resize and cleanup without JWM/GPU:
julia --startup-file=no desktop_visual/test/runtests.jl
```

The tests start only owned, temporary local Julia subprocesses as fake Unix
socket consumers. No desktop session, package download or credentials are
required. Environments that explicitly forbid Unix socket binding can run
only the parser/input-validation stage with `DVR_TEST_SKIP_SOCKETS=1`; this
reports the transport integration group as **skipped**, not passed. Normal
CI must leave that flag unset. MIT license; see [LICENSE](LICENSE).
