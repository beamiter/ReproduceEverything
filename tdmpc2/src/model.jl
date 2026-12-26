struct ControlTask
    id::Int
    name::String
    obs::Int
    act::Int
    function ControlTask(name::AbstractString)
        i = findfirst(==(name),TASKS)
        isnothing(i) && throw(ArgumentError("Unsupported task $name"))
        dims = i<=3 ? (24,6) : i==4 ? (17,6) : i<=6 ? (6,2) :
               i==7 ? (6,1) : i==8 ? (3,1) : (5,1)
        new(i,name,dims...)
    end
end

struct Layer
    # Transposed vs. PyTorch. Each input sample occupies a column.
    weight::Matrix{Float32}
    bias::Vector{Float32}
    gain::Vector{Float32}
    offset::Vector{Float32}
end

struct Model{N}
    name::Symbol
    width::Int
    action_dim::Int
    embeddings::Matrix{Float32}
    encoder::NTuple{2,Layer}
    dynamics::NTuple{3,Layer}
    reward::NTuple{3,Layer}
    actor::NTuple{3,Layer}
    critics::NTuple{N,NTuple{3,Layer}}
end

"""Directly read the pinned PyTorch ZIP storages. No pickle code runs."""
function load_model(key::Symbol=:mt30; file=joinpath(ASSETS,modelname(key)))
    haskey(SHA_MODEL,key) || throw(ArgumentError("Unsupported model $key"))
    valid(file,SHA_MODEL[key]) || error("Missing or changed checkpoint. Run scripts/setup.jl")
    z = ZipArchives.ZipReader(read(file))
    multi = key in (:mt30,:mt80)
    nt,obs,d,h,latent,nq = if multi
        (key==:mt30 ? 30 : 80, key==:mt30 ? 24 : 39, 6,384,128,2)
    else
        t = ControlTask(String(key))
        (0,t.obs,t.act,512,512,5)
    end
    prefix = first(splitext(modelname(key)))
    function tensor(i,n,j=0)
        raw = ZipArchives.zip_readentry(z,"$prefix/data/$i")
        length(raw)==4n*(j==0 ? 1 : nq) || error("Invalid storage $i")
        start = max(j-1,0)*n+1
        a = reinterpret(Float32,raw)
        ENDIAN_BOM==0x04030201 ? a[start:start+n-1] : ltoh.(a[start:start+n-1])
    end
    function layer(i,d,h; norm=true,j=0)
        w = reshape(tensor(i,d*h,j),d,h)
        Layer(w,tensor(i+1,h,j),norm ? tensor(i+2,h,j) : Float32[],
              norm ? tensor(i+3,h,j) : Float32[])
    end
    function block(i,input,output; norm=false,j=0)
        (layer(i,input,h;j),layer(i+4,h,h;j),layer(i+8,h,output;norm,j))
    end
    # The single-task files omit the first embedding storage.
    i,edim = multi ? (1,96) : (0,0)
    emb = multi ? reshape(tensor(0,edim*nt),edim,nt) : zeros(Float32,0,0)
    for e in eachcol(emb)
        n = norm(e)
        n>1 && (e ./= n+1f-7)
    end
    input = latent+edim+d
    Model(key,obs,d,emb,(layer(i,obs+edim,256),layer(i+4,256,latent)),
          block(i+8,input,latent;norm=true),block(i+20,input,101),block(i+30,latent+edim,2d),
          ntuple(j->block(i+40,input,101;j),nq))
end

# tanh(softplus(x)) = 1 - 2 / (2 + exp(x)*(2+exp(x))).
@inline function mish(x)
    a = exp(x)
    x*(1f0-2f0/(2f0+a*(2f0+a)))
end

function simnorm!(x)
    size(x,1)%8==0 || throw(DimensionMismatch("SimNorm groups have eight elements"))
    @inbounds for base in 0:8:length(x)-1
        m = x[base+1]
        for k in base+2:base+8
            m = max(m,x[k])
        end
        s = 0f0
        for k in base+1:base+8
            x[k] = exp(x[k]-m)
            s += x[k]
        end
        for k in base+1:base+8
            x[k] /= s
        end
    end
    x
end

apply(l::Layer,x; simplex=false) = _activate!(l,l.weight' * x,simplex)

# Keep allocating batch inference and buffered single-step inference numerically identical.
function _activate!(l::Layer,y,simplex)
    y .+= l.bias
    isempty(l.gain) && return y
    for col in eachcol(y)
        μ = sum(col)/length(col)
        v = sum(u->abs2(u-μ),col)/length(col)
        s = inv(sqrt(v+1f-5))
        @. col = (col-μ)*s*l.gain+l.offset
        simplex || (col .= mish.(col))
    end
    simplex ? simnorm!(y) : y
end

mlp(l,x;simplex=false) = apply(l[3],apply(l[2],apply(l[1],x));simplex)

function conditioned(m,t,x,a=nothing)
    d,n = size(x)
    e = size(m.embeddings,1)
    if e==0
        String(m.name)==t.name || throw(ArgumentError("Checkpoint $(m.name) cannot control $(t.name)"))
        isnothing(a) && return x
    end
    y = Matrix{Float32}(undef,d+e+(isnothing(a) ? 0 : m.action_dim),n)
    @views y[1:d,:] .= x
    if e>0
        @views y[d+1:d+e,:] .= m.embeddings[:,t.id]
    end
    if !isnothing(a)
        size(a)==(t.act,n) || throw(DimensionMismatch("Wrong action shape for $(t.name)"))
        @views y[d+e+1:end,:] .= 0
        @views y[d+e+1:d+e+t.act,:] .= a
    end
    y
end

"""Encode an unpadded observation vector to one column of eight-way simplices."""
function encode(m::Model,t::ControlTask,obs::AbstractVector)
    length(obs)==t.obs || throw(DimensionMismatch("Expected $(t.obs) observations"))
    all(v->isfinite(Float32(v)),obs) || throw(ArgumentError("Nonfinite observation"))
    x = zeros(Float32,m.width,1)
    x[1:t.obs,1] .= obs
    apply(m.encoder[2],apply(m.encoder[1],conditioned(m,t,x));simplex=true)
end

# Public methods accept only active coordinates. The network predicts all
# means followed by all log-standard-deviation parameters.
function prior(m::Model,t::ControlTask,z::AbstractMatrix; noise=nothing)
    y = mlp(m.actor,conditioned(m,t,z))
    a = y[1:t.act,:]
    if !isnothing(noise)
        size(noise)==size(a) || throw(DimensionMismatch("Wrong prior noise shape"))
        s = view(y,m.action_dim+1:m.action_dim+t.act,:)
        @. a += exp(-10f0+6f0*(tanh(s)+1f0))*noise
    end
    tanh.(a)
end

transition(m::Model,t::ControlTask,z::AbstractMatrix,a::AbstractMatrix) =
    mlp(m.dynamics,conditioned(m,t,z,a);simplex=true)

function decode_logits(y)
    # E[symlog(value)] on the 101 equally spaced bins, followed by symexp.
    v = Vector{Float32}(undef,size(y,2))
    for (i,x) in enumerate(eachcol(y))
        peak = maximum(x)
        s = total = 0f0
        @inbounds for j in eachindex(x)
            w = exp(x[j]-peak)
            s += w
            total += w*((j-51)/5f0)
        end
        u = total/s
        v[i] = copysign(expm1(abs(u)),u)
    end
    v
end

predict_reward(m::Model,t::ControlTask,z::AbstractMatrix,a::AbstractMatrix) =
    decode_logits(mlp(m.reward,conditioned(m,t,z,a)))

function qvalues(m::Model,t::ControlTask,z::AbstractMatrix,a::AbstractMatrix)
    x = conditioned(m,t,z,a)
    map(l->decode_logits(mlp(l,x)),m.critics)
end
