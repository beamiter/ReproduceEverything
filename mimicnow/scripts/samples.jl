using MimicNow, NPZ

length(ARGS)==2 || error("samples.jl HOLOSOMA_JSONL_DIR NEW_DIR")
source,dest = ARGS
ispath(dest) && error("choose a new directory")
mkpath(dest)
for name in ("g1_ppo","g1_fastsac","dance_ppo","dance_fastsac")
    clip = load_motion(joinpath(source,"$name.jsonl"))
    start = startswith(name,"dance") ? 3301 : 1
    npzwrite(joinpath(dest,"$name.npy"),stack(state_row,clip[start:start+500];dims=1))
end
