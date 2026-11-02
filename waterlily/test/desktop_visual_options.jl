@testset "DesktopVisual is explicit and input-free" begin
    @test parse_cli(String[]).transport == :legacy
    old = RunnerOptions("wander", :cpu, 30.0, "/tmp/legacy.sock", "/tmp/legacy.frame", (64, 64), (64, 64))
    @test old.transport == :legacy
    @test old.jelly_detail == 2
    old_detail = RunnerOptions("jelly", :cpu, 30.0, "/tmp/legacy.sock", "/tmp/legacy.frame", (64, 64), (64, 64), 1)
    @test old_detail.transport == :legacy
    @test old_detail.jelly_detail == 1
    withenv("XDG_RUNTIME_DIR" => "/tmp/dvr-runtime", "JWM_DESKTOP_VISUAL_SOCKET" => nothing) do
        @test parse_cli(["--transport", "desktop-visual"]).socket_path ==
            "/tmp/dvr-runtime/jwm-desktop-visual/visual.sock"
    end
    withenv("XDG_RUNTIME_DIR" => nothing, "JWM_DESKTOP_VISUAL_SOCKET" => nothing) do
        @test_throws ArgumentError parse_cli(["--transport", "desktop-visual"])
        @test parse_cli(["--transport", "desktop-visual", "--socket", "/tmp/explicit.sock"]).socket_path == "/tmp/explicit.sock"
        @test parse_cli(String[]).transport == :legacy
    end
    withenv("JWM_DESKTOP_VISUAL_SOCKET" => "/tmp/generic-test.sock",
            "JWM_WATERLILY_SOCKET" => "/tmp/legacy-test.sock") do
        @test parse_cli(String[]).socket_path == "/tmp/legacy-test.sock"
        for name in setdiff(available_cases(), ["rain", "puddle"])
            options = parse_cli(["--transport", "desktop-visual", "--case", name])
            @test options.transport == :desktop_visual
            @test options.socket_path == "/tmp/generic-test.sock"
        end
        @test parse_cli(["--transport", "desktop-visual", "--socket", "/tmp/custom.sock"]).socket_path == "/tmp/custom.sock"
    end
    for name in ("rain", "puddle")
        @test_throws ArgumentError parse_cli(["--transport", "desktop-visual", "--case", name])
        @test parse_cli(["--case", name]).transport == :legacy
    end
    @test_throws ArgumentError parse_cli(["--transport", "arbitrary-plugin"])
    # Construction is lazy: parsing/creating an ordinary publisher does not
    # open a legacy wake socket, request pointer events, or create a frame file.
    mktempdir() do directory
        client = JwmWaterLily.DesktopVisual.Client(joinpath(directory, "unavailable.sock"))
        @test isempty(readdir(directory))
        close(client)
        @test isempty(readdir(directory))
    end
end
