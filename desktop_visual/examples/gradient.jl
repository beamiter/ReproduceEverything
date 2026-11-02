#!/usr/bin/env julia
# Independent producer: no WaterLily, desktop capture, or input integration.
include(joinpath(@__DIR__, "..", "src", "DesktopVisual.jl"))
using .DesktopVisual

function main(args=ARGS)
    length(args) <= 1 || error("usage: julia gradient.jl [SOCKET]")
    path = isempty(args) ? default_socket_path() : only(args)
    client = Client(path; timeout=0.25)
    width, height = 320, 180
    rgba = Vector{UInt8}(undef, width * height * 4)
    Base.exit_on_sigint(false)
    try
        frame = 0
        while true
            for y in 0:height-1, x in 0:width-1
                offset = 4 * (y * width + x)
                rgba[offset + 1] = UInt8(mod(x + frame, 256))
                rgba[offset + 2] = UInt8(mod(2y + frame, 256))
                rgba[offset + 3] = UInt8(192)
                rgba[offset + 4] = UInt8(160)
            end
            publish!(client, rgba, width, height; alpha=:straight) || sleep(0.2)
            frame += 1
            sleep(1 / 30)
        end
    catch error
        error isa InterruptException || rethrow()
    finally
        close(client)
    end
end

main()
