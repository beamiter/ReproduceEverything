include("run_carla_state_probe.jl")
abspath(PROGRAM_FILE)==abspath(@__FILE__) && state_probe_main(ARGS;prepared=true)
