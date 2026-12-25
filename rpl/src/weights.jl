# The released ONNX graphs share the same architecture, but different gates.
# Pin both graphs before decoding any protobuf. This is intentionally not a
# general ONNX interpreter: only raw, embedded Float32 initializers are read.
const _STUDENT_RELEASES = Dict(
    "9df006e21c0ceb3fb3d43f3ceeb9612c3f7b7e75d2f61aa5ad388d7ab6027ed5" => 0.2f0,
    "0aadbf2d3f5dbce9b2d82d7a9f51b1814b40b31a52de767709745bb7666bd545" => 0.05f0)

function _varint(io)
    value = 0
    for shift in 0:7:63
        b = read(io,UInt8)
        value |= Int(b & 0x7f) << shift
        b < 128 && return value
    end
    throw(ArgumentError("invalid protobuf integer"))
end

function _messages(data,field)
    io = IOBuffer(data)
    result = Vector{UInt8}[]
    while !eof(io)
        tag = _varint(io)
        wire = tag & 7
        if wire == 0
            _varint(io)
        elseif wire == 2
            n = _varint(io)
            tag >> 3 == field ? push!(result,read(io,n)) : skip(io,n)
        else
            throw(ArgumentError("unexpected ONNX field type $wire"))
        end
    end
    return result
end

function _student_params(bytes)
    graph = only(_messages(bytes,7)) # ModelProto.graph
    tensors = Dict{String,Vector{Float32}}()
    matmuls = String[]
    for t in _messages(graph,5)      # GraphProto.initializer
        name = String(only(_messages(t,8)))
        data = only(_messages(t,9)) # TensorProto.raw_data
        tensors[name] = copy(reinterpret(Float32,data))
        startswith(name,"onnx::MatMul_") && push!(matmuls,name)
    end
    # Both pinned graph exports place the transposed PyTorch matrices in
    # execution order: visual projection, state projection, then QKV/FFN per block.
    enc = "actors.lower_body.actor_module.encoder."
    getv(name) = pop!(tensors,name)
    projection(i,m,n,bias) = (w=reshape(getv(matmuls[i]),m,n), b=getv(enc*bias))
    dense(name,m,n) = (w=permutedims(reshape(getv(name*".weight"),n,m)), b=getv(name*".bias"))
    function camera(id)
        prefix = enc * (haskey(tensors,enc*"cnn_encoder.cnn_layers.$id.0.bias") ?
                       "cnn_encoder" : "vision_encoder") * ".cnn_layers.$id."
        channels = (2,16,32,32)
        return ntuple(3) do i
            label = prefix * string(2i-2)
            (w=reshape(getv(label*".weight"),4,4,channels[i],channels[i+1]), b=getv(label*".bias"))
        end
    end
    function block(i)
        key = "transformer_blocks.$(i-1)."
        norm(j) = (w=getv(enc*key*"norm$j.weight"), b=getv(enc*key*"norm$j.bias"))
        return (norm1=norm(1), qkv=projection(3i,192,64,key*"self_attention.in_proj_bias"),
                out=dense(enc*key*"self_attention.out_proj",64,64), norm2=norm(2),
                up=projection(3i+1,256,64,key*"ffn.0.bias"),
                down=projection(3i+2,64,256,key*"ffn.3.bias"))
    end
    function head(part,m,n)
        widths = (n,512,256,256,128,m)
        ntuple(i -> dense("actors.$(part)_body.actor_module.module.$(2i-2)",widths[i+1],widths[i]),5)
    end
    p = (front=camera(0), back=camera(1), vision=projection(1,64,36,"vision_proj.bias"),
         state=projection(2,64,115,"obs_proj.bias"),
         vision_pos=reshape(getv(enc*"vision_pos_encoding"),64,32),
         state_pos=reshape(getv(enc*"state_pos_encoding"),64,5),
         blocks=ntuple(block,4),lower=head("lower",15,639),upper=head("upper",14,575))
    isempty(tensors) || error("unused student tensors")
    return p
end

"""Load either official model_19999.onnx directly in Julia, without an ONNX runtime."""
function load_student(path::AbstractString)
    bytes = read(path)
    hash = bytes2hex(SHA.sha256(bytes))
    haskey(_STUDENT_RELEASES,hash) || throw(ArgumentError("unsupported RPL student SHA-256 $hash"))
    return Student(_student_params(bytes),_STUDENT_RELEASES[hash])
end

const TERRAINS = (:stepping_stones_columns, :slopes, :stairs_up, :stairs_down)
const _EXPERT_RELEASES = (
    "7d78faa7d6ae6a516223e0993d4dd9ce275ce2e969369d1d1bc91cfbf4ea00e0",
    "923fe1d09f755d1dce56cb1896ee394f40bb634b1d583f7abcd212511393c2b2",
    "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5",
    "e89febf95b6e35e7de1ee5cf82531b068db3a7d5603d0d8fb3eddb538cb1c7a5")

# PyTorch stores these 50 Float32 tensors contiguously, in state_dict order.
# The digest check is essential: the storage indices are specific to these
# releases. No pickle is executed, and optimizer state is never deserialized.
function read_expert_weights(path)
    bytes = read(path)
    bytes2hex(SHA.sha256(bytes)) in _EXPERT_RELEASES ||
        throw(ArgumentError("unsupported RPL teacher checkpoint"))
    zip = ZipArchives.ZipReader(bytes)
    weights = Dict{String,Array{Float32}}()
    function tensor!(key,shape...)
        storage = "model_74998/data/$(length(weights))"
        values = reinterpret(Float32, ZipArchives.zip_readentry(zip,storage))
        a = reshape(copy(values),shape)
        weights[key] = length(shape) == 2 ? permutedims(a) : a
    end
    for role in ("actor","critic"), part in ("lower","upper")
        key = "$part.$role"
        actions = part == "lower" ? 15 : 14
        input = role == "actor" ? 575 : 620
        role == "actor" && tensor!("$part.std",actions)
        if part == "lower"
            for (i,c) in ((0,1),(2,16))
                tensor!("$key.cnn.$i.weight",4,4,c,16)
                tensor!("$key.cnn.$i.bias",16)
            end
            input += 128
        end
        widths = (input,512,256,256,128,role == "actor" ? actions : 1)
        for i in 1:5
            tensor!("$key.mlp.$(2i-2).weight",widths[i],widths[i+1])
            tensor!("$key.mlp.$(2i-2).bias",widths[i+1])
        end
    end
    return weights
end

"""Paths under the official checkout, in the zero-based terrain routing order."""
function checkpoint_paths(root)
    stamps = ("20261016_223716","20261016_223747","20261016_222329","20261016_222329")
    teachers = ntuple(i -> joinpath(root,"rpl_training","data","models",string(TERRAINS[i]),
                                    stamps[i],"model_74998.pt"),4)
    student(name) = joinpath(root,"rpl_sim2sim","models","rpl_$(name)_model_19999.onnx")
    scene = joinpath(root,"rpl_sim2sim","assets","scene_g1_29dof_terrains_freebase_real.xml")
    return (;teachers,holosoma=student("holosoma"),original=student("original"),scene)
end
