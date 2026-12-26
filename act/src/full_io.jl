# Keep the fixed architecture in random_policy as the source of truth for
# tensor names and shapes. No dimensions from the archive drive allocations.
function _full_arrays(p)
    files = Pair{String,Array{Float32}}[]
    for (group,tensors) in (("stats",p.stats),("weights",p.w))
        for k in sort!(collect(keys(tensors)))
            push!(files,"$group/$k.f32"=>tensors[k])
        end
    end
    files
end

function _full_config(files)
    (;format="ACT-full-v1",policy="random",dtype="float32-le",order="column-major",
     width=512,heads=8,chunk=100,latent=32,
     tensors=[(;file,shape=collect(size(a))) for (file,a) in files])
end

function _check_full_array(file,a)
    all(isfinite,a) || throw(ArgumentError("Nonfinite values in $file"))
    if endswith(file,".std.f32")
        minimum(a)>0 || throw(ArgumentError("Invalid standard deviation in $file"))
    elseif endswith(file,".running_var.f32")
        minimum(a)>=0 || throw(ArgumentError("Negative running variance in $file"))
    end
end

"""
    save_full_policy(path, p::Policy)

Export a full-size ACT initialized with `random_policy`, including its learned
weights and normalization statistics. The ZIP contains no Julia serialization,
optimizer state or demonstrations. Use the training checkpoint for resuming.
"""
function save_full_policy(path::AbstractString,p::Policy)
    p.name === :random || throw(ArgumentError("Expected a policy initialized with random_policy"))
    files = _full_arrays(p)
    config = _full_config(files)
    config == _full_config(_full_arrays(random_policy())) ||
        throw(ArgumentError("Unexpected full ACT tensor names or shapes"))
    p.positions == hcat(p.w["encoder_1d_feature_pos_embed.weight"],spatial_positions()) ||
        throw(ArgumentError("Inconsistent ACT positional embeddings"))
    mktempdir(mkpath(dirname(abspath(path)))) do dir
        tmp = joinpath(dir,"policy.zip")
        ZipArchives.ZipWriter(tmp) do zip
            ZipArchives.zip_newfile(zip,"config.json")
            JSON3.write(zip,config)
            for (file,a) in files
                _check_full_array(file,a)
                ZipArchives.zip_newfile(zip,file)
                write(zip,ENDIAN_BOM == 0x04030201 ? a : htol.(a))
            end
        end
        mv(tmp,path;force=true)
    end
    path
end

"""Load a standalone full-size Julia ACT ZIP without pretrained assets or a simulator."""
function load_full_policy(path::AbstractString)::Policy
    filesize(path) <= 256*1024^2 || throw(ArgumentError("Oversized full ACT archive"))
    zip = ZipArchives.ZipReader(read(path))
    i = ZipArchives.zip_findlast_entry(zip,"config.json")
    !isnothing(i) && ZipArchives.zip_uncompressed_size(zip,i) <= 65536 ||
        throw(ArgumentError("Missing or oversized full ACT configuration"))
    p = random_policy()
    files = _full_arrays(p)
    expected = _full_config(files)
    ZipArchives.zip_nentries(zip) == length(files)+1 ||
        throw(ArgumentError("Unexpected full ACT entry count"))
    JSON3.read(ZipArchives.zip_readentry(zip,i),typeof(expected)) == expected ||
        throw(ArgumentError("Unsupported full ACT configuration"))
    for (file,a) in files
        idx = ZipArchives.zip_findlast_entry(zip,file)
        !isnothing(idx) && ZipArchives.zip_uncompressed_size(zip,idx) == sizeof(a) ||
            throw(ArgumentError("Missing or wrong-sized tensor $file"))
        # zip_readentry also checks the actual decompressed size and CRC32.
        read!(IOBuffer(ZipArchives.zip_readentry(zip,idx)),a)
        ENDIAN_BOM == 0x04030201 || map!(ltoh,a,a)
        _check_full_array(file,a)
    end
    p.positions[:,1:2] .= p.w["encoder_1d_feature_pos_embed.weight"]
    p
end
