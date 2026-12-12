# Reuse the non-trainable sine/cosine table at head width. A common
# position shift rotates both operands by the same orthogonal transform.
_rotary_table(config) = config.rotary ?
    SinusoidalPositionEncoding(config.d_model ÷ config.n_heads, config.max_len) : nothing

_rotary_heads(x, ::Nothing, offset) = x

function _rotary_heads(x, encoding::SinusoidalPositionEncoding, offset::Int)
    d,n,heads = size(x)
    table = encoding.table
    iseven(d) && d == size(table,1) ||
        throw(DimensionMismatch("rotary encoding requires an even matching head width"))
    0 <= offset <= size(table,2)-n ||
        throw(DimensionMismatch("rotary positions exceed table length $(size(table,2))"))
    positions = (offset+1):(offset+n)
    pairs = reshape(x,2,d÷2,n,heads)
    sine = reshape(@view(table[1:2:end,positions]),1,d÷2,n,1)
    cosine = reshape(@view(table[2:2:end,positions]),1,d÷2,n,1)
    a,b = @view(pairs[1:1,:,:,:]),@view(pairs[2:2,:,:,:])
    real = a .* cosine .- b .* sine
    imag = a .* sine .+ b .* cosine
    return reshape(vcat(real,imag),size(x))
end

function _key_heads(attention, key, offset=0)
    k = _split_heads(attention.key_projection(key), attention.n_heads, attention.head_dim)
    return _rotary_heads(k, attention.rotation, offset)
end
