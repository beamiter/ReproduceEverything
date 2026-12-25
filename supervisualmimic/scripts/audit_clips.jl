# Verify the complete upstream train/test split and the recordings used on the website.
using SuperVisualMimic, JSON3

signature(obstacles) = [(o.first,o.last,Tuple(o.boxes)) for o in obstacles]

function audit()
    root = SuperVisualMimic.asset_root()
    meta, tables = SuperVisualMimic._metadata(root), load_tables(root)
    courses = Dict(c.name => c for c in tables.courses)
    split_counts = NamedTuple[]
    raw_mismatches = String[]
    for (dataset,folder,ntrain,ntest) in (("parkour16","php_stage6_split",1322,296),
                                          ("php5","php_g1_npz_split",266,30))
        for (split,count) in (("train",ntrain), ("test",ntest))
            dir = joinpath(root,folder,split)
            paths = filter(p -> endswith(p,".npz"),readdir(dir;join=true))
            @assert length(paths) == count
            frames = 0
            for path in paths
                c = load_clip(path,meta;variant=split == "test" ? 8 : 0)
                frames += c.frames
                if split == "test" && dataset == "parkour16"
                    web = pop!(courses,c.name)
                    @assert web.frames == c.frames && commands_of(web) == commands_of(c)
                    @assert web.path_mm == c.path_mm && web.heading_e4 == c.heading_e4
                    @assert length(web.obstacles) == length(c.obstacles)
                    if signature(web.obstacles) != signature(c.obstacles)
                        push!(raw_mismatches,c.name)
                        mm = round.(c.positions .* 1000) ./ 1000
                        rounded = SuperVisualMimic._clip_obstacles(mm,c.boxes,25)
                        @assert signature(web.obstacles) == signature(rounded)
                    end
                end
            end
            push!(split_counts,(;dataset,split,count,frames))
        end
    end
    @assert isempty(courses)
    println(JSON3.write((;split_counts,web_matches=length(tables.courses),raw_mismatches)))
end
audit()
