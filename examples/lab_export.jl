# The data schema is limited to the generated numbers, strings and arrays.
function json(io,x)
    if x===nothing
        print(io,"null")
    elseif x isa Real
        isfinite(x) || error("nonfinite output")
        print(io,x)
    elseif x isa AbstractString
        print(io,'"',replace(x,'\\'=>"\\\\",'"'=>"\\\"",'<'=>"\\u003c",'\n'=>"\\n"),'"')
    elseif x isa NamedTuple
        print(io,'{')
        for (i,(k,v)) in enumerate(pairs(x))
            i>1 && print(io,',')
            json(io,String(k))
            print(io,':')
            json(io,v)
        end
        print(io,'}')
    elseif x isa AbstractVector
        print(io,'[')
        for (i,v) in enumerate(x)
            i>1 && print(io,',')
            json(io,v)
        end
        print(io,']')
    else
        error("unexpected data type")
    end
end

function export_html(path, template_path, placeholder, data)
    ispath(path) && error("choose a new output path")
    template = read(template_path,String)
    count(placeholder,template)==1 || error("missing or repeated data slot")
    html = replace(template,placeholder=>sprint(json,data))
    mktemp(dirname(abspath(path))) do tmp,io
        write(io,html)
        close(io)
        mv(tmp,path)
    end
    return path
end
