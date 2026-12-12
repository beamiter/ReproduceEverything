# Standalone commands load their own module. The aggregate test driver
# can lend the already compiled runtime to nested test modules for the
# duration of their includes. Each file still owns its fixtures and RNGs.
if get(task_local_storage(), :juliafun_e2e_test_runtime, nothing) isa Module
    const JuliaFunE2E = task_local_storage(:juliafun_e2e_test_runtime)
else
    include("e2e_final.jl")
end
