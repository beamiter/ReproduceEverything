# julia --project=. scripts/film.jl runs/dash-vault.mp4
# Linux, ffmpeg with libx264 and libcairo.so.2. All poses and depth frames
# come from one closed-loop episode. Rendering happens after simulation.
using SuperVisualMimic, LinearAlgebra, StaticArrays, CodecZlib
const SVM = SuperVisualMimic
const W, H = 1280, 720
const V = SVector{3,Float64}
const EYE = normalize(V(0.34,-1,0.28))
const RIGHT = normalize(cross(V(0,0,1),EYE))
const UP = cross(EYE,RIGHT)
const KEY = normalize(V(-0.55,-0.65,1))
const HALF = normalize(KEY+EYE)
const SCALE = 285.0
project(v) = V(SCALE*dot(RIGHT,v),-SCALE*dot(UP,v),dot(EYE,v))

# Decode the official robot.bin mesh stream (web_demo/src/robot-mesh.js,
# Apache-2.0). The low bytes of all words precede all the high bytes.
struct Mesh
    body::Int
    bright::Bool
    points::Vector{V}
    normals::Vector{V}
    faces::Vector{NTuple{3,Int}}
end
function meshes(meta)
    source = SVM._checked(joinpath(SVM.asset_root(),"robot.bin.gz"),
        "d43c776d89a8c6fa7b71ba64c7426c5575709e63a27ceecf97f1ae5711ad7a97")
    bytes = transcode(GzipDecompressor,read(source))
    count = length(bytes) ÷ 2
    at = 0
    function word()
        at += 1
        return Int(bytes[at]) + 256Int(bytes[count+at])
    end
    parts = Mesh[]
    for part in meta.robot_mesh
        lo = V(part.low)
        scale = (V(part.high) - lo)/65535
        grid = zeros(Int,3)
        points = Vector{V}(undef,part.vertices)
        for i in eachindex(points)
            for j in 1:3
                step = word()
                grid[j] = mod(grid[j]+xor(step>>1,-(step&1)),65536)
            end
            points[i] = lo + scale .* V(grid)
        end
        unused = 1
        function corner()
            back = word()
            index = unused - back
            unused += iszero(back)
            return index
        end
        faces = [(corner(),corner(),corner()) for _ in 1:part.faces]
        normals = fill(zero(V),length(points))
        for (a,b,c) in faces
            normal = cross(points[b]-points[a],points[c]-points[a])
            for k in (a,b,c)
                normals[k] += normal
            end
        end
        for i in eachindex(normals)
            normals[i] /= max(norm(normals[i]),1e-12)
        end
        push!(parts,Mesh(part.body+1,part.color[1]>0.4,points,normals,faces))
    end
    at == count || error("mesh size mismatch")
    return parts
end

# Orthographic software rasterizer. Depth increases toward the viewer.
channel(v) = unsafe_trunc(UInt32,clamp(v,0.0,255.0))
rgb(v) = channel(v[1])<<16 | channel(v[2])<<8 | channel(v[3])
function triangle!(image,z,a,b,c,ca,cb,cc)
    u,v = b-a,c-a
    area = u[1]*v[2]-u[2]*v[1]
    abs(area)<1e-8 && return
    x0,x1 = max(1,ceil(Int,min(a[1],b[1],c[1]))), min(W,floor(Int,max(a[1],b[1],c[1])))
    y0,y1 = max(1,ceil(Int,min(a[2],b[2],c[2]))), min(H,floor(Int,max(a[2],b[2],c[2])))
    x0>x1 && return
    factor = inv(area)
    @inbounds for y in y0:y1, x in x0:x1
        dx,dy = x-a[1], y-a[2]
        i = (dx*v[2]-dy*v[1])*factor
        j = (dy*u[1]-dx*u[2])*factor
        min(i,j,1-i-j) < -1e-8 && continue
        d = a[3]+i*u[3]+j*v[3]
        d > z[x,y] || continue
        image[x,y] = rgb(ca + i*(cb-ca) + j*(cc-ca))
        z[x,y] = d
    end
end

function shade(n,bright)
    diffuse = max(dot(n,KEY),0.)
    gloss = max(dot(n,HALF),0.)^36
    rim = (1-clamp(dot(n,EYE),0.,1.))^3
    if bright
        return V(103,123,144) + V(125,118,106)*diffuse + V(100,102,110)*gloss +
               V(38,43,48)*n[3] + V(30,42,55)*rim
    end
    return V(19,26,39) + V(31,35,41)*diffuse + V(50,55,64)*gloss + V(18,29,40)*rim
end
function draw_robot!(image,z,frame,parts,offset,verts,colors)
    for part in parts
        p,R = SVM._depth_pose(frame.xpos,frame.xmat,part.body)
        @inbounds for i in eachindex(part.points)
            verts[i] = project(p + R*part.points[i]) + offset
            colors[i] = shade(R*part.normals[i],part.bright)
        end
        @inbounds for (i,j,k) in part.faces
            triangle!(image,z,verts[i],verts[j],verts[k],colors[i],colors[j],colors[k])
        end
    end
end

function draw_box!(image,z,box,offset)
    x,y,h,w,_,_,q,sx,sy,sz = box
    c,s = w*w-q*q,2*w*q
    points = [project(V(x+c*i-s*j,y+s*i+c*j,h+k)) + offset
              for i in (-sx/2,sx/2), j in (-sy/2,sy/2), k in (-sz/2,sz/2)]
    for (indices,color) in (((1,2,4,3),V(103,45,32)),((5,6,8,7),V(255,160,92)),
                            ((1,2,6,5),V(185,68,27)),((3,4,8,7),V(201,72,32)),
                            ((1,3,7,5),V(223,82,36)),((2,4,8,6),V(239,96,44)))
        a,b,c,d = map(i->points[i],indices)
        triangle!(image,z,a,b,c,color,color,color)
        triangle!(image,z,c,d,a,color,color,color)
    end
end

# Cairo draws only the floor markings, contact shadows and typography.
const CAIRO = "libcairo.so.2"
function ink(ctx,c,alpha=1.)
    ccall((:cairo_set_source_rgba,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble,Cdouble,Cdouble),
          ctx,((c>>16)&255)/255,((c>>8)&255)/255,(c&255)/255,alpha)
end
function rect(ctx,x,y,w,h,c,alpha=1.)
    ink(ctx,c,alpha)
    ccall((:cairo_rectangle,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble,Cdouble,Cdouble),ctx,x,y,w,h)
    ccall((:cairo_fill,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
end
function label(ctx,x,y,size,text,c)
    ink(ctx,c)
    ccall((:cairo_select_font_face,CAIRO),Cvoid,(Ptr{Cvoid},Cstring,Cint,Cint),ctx,"DejaVu Sans",0,1)
    ccall((:cairo_set_font_size,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble),ctx,size)
    ccall((:cairo_move_to,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble),ctx,x,y)
    ccall((:cairo_show_text,CAIRO),Cvoid,(Ptr{Cvoid},Cstring),ctx,text)
end
function floor!(ctx,offset,frame,box)
    for y in 1:H
        tone = clamp((y-195)/460,0.,1.)
        rect(ctx,0,y-1,W,1,rgb(V(243,247,250)-tone*V(42,32,24)))
    end
    function line(a,b)
        p,q = project(a)+offset,project(b)+offset
        ink(ctx,0x617995,clamp((max(p[2],q[2])-160)/380,0.,1.)*0.18)
        ccall((:cairo_move_to,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble),ctx,p[1],p[2])
        ccall((:cairo_line_to,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble),ctx,q[1],q[2])
        ccall((:cairo_stroke,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
    end
    ccall((:cairo_set_line_width,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble),ctx,1.2)
    for x in -6:12
        line(V(x,-3,0),V(x,6,0))
    end
    for y in -3:6
        line(V(-6,y,0),V(12,y,0))
    end
    rect(ctx,0,0,W,105,0xf3f7fa)
    for y in 105:194
        rect(ctx,0,y,W,1,0xf3f7fa,(195-y)/90)
    end
    function shadow(x,y,r,strength)
        p = project(V(x,y,0))+offset
        ccall((:cairo_save,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
        ccall((:cairo_translate,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble),ctx,p[1],p[2])
        ccall((:cairo_scale,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble),ctx,r,0.28r)
        ink(ctx,0x0f243d,strength/12)
        for i in 1:20
            ccall((:cairo_arc,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble,Cdouble,Cdouble,Cdouble),
                  ctx,0,0,i/20,0,2π)
            ccall((:cairo_fill,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
        end
        ccall((:cairo_restore,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
    end
    isnothing(box) || shadow(box[1]+0.1,box[2],235,0.33)
    shadow(frame.x+0.15,frame.y,190,0.20)
    for j in (9,15)
        x,y,z = frame.xpos[:,j]
        shadow(x+0.04,y,62+90z,0.5*exp(-7z))
    end
end

function telemetry!(ctx,image,surface,f,i,n)
    navy = 0x10253a
    rect(ctx,43,42,6,66,0xf1632c)
    label(ctx,66,72,34,"SuperVisualMimic",navy)
    label(ctx,67,105,16,"UNITREE G1    /    DASH VAULT    /    0.76 m",0x476581)
    rect(ctx,965,35,277,218,navy)
    label(ctx,981,59,13,"DEPTH INPUT",0xf4faff)
    label(ctx,1165,59,13,string(f.lag*20," ms"),0x63e4d1)
    ccall((:cairo_surface_flush,CAIRO),Cvoid,(Ptr{Cvoid},),surface)
    for y in 1:58, x in 1:87
        d = clamp(0.5-Float64(f.depth[(y-1)*87+x]),0.,1.)
        color = V(26,53,85)+d*V(22,215,166)+d^3*V(201,-20,-101)
        image[974+3(x-1):976+3(x-1),72+3(y-1):74+3(y-1)] .= rgb(color)
    end
    ccall((:cairo_surface_mark_dirty,CAIRO),Cvoid,(Ptr{Cvoid},),surface)
    rect(ctx,0,633,W,87,navy)
    rect(ctx,0,629,W*i/n,4,0xf1632c)
    for (x,title,value) in ((44,"COMMAND",uppercase(f.command)),(360,"SPEED",string(f.speed," m/s")),
                           (588,"PELVIS HEIGHT",string(f.height," m")),
                           (835,"OBSTACLES",string(f.crossed," / 1")),(1066,"SIM TIME",string(i*20," ms")))
        label(ctx,x,664,13,title,0x98b6d2)
        label(ctx,x,696,22,value,x==835 && f.crossed==1 ? 0x63e4d1 : 0xffffff)
    end
end

function film(output,approach)
    approach in ("0.5","1.0","1.5") || error("choose a recorded approach duration of 0.5, 1.0 or 1.5")
    BLAS.set_num_threads(1)
    tables = load_tables()
    course = only(filter(c->c.name=="dash_vault__run_forward_$(approach)s",tables.courses))
    p = Player()
    try
        parts = meshes(p.sim.meta)
        frames = NamedTuple[]
        cr = Crossings(course)
        function record(i,id,action,q,v)
            update!(cr,q[1],q[2])
            sim = p.sim
            GC.@preserve sim begin
                xpos = copy(SVM._buffer(sim.data,SVM._DATA.xpos,(3,48)))
                xmat = copy(SVM._buffer(sim.data,SVM._DATA.xmat,(9,48)))
            end
            push!(frames,(;xpos,xmat,x=q[1],y=q[2],height=round(q[3],digits=2),
                speed=round(hypot(v[1],v[2]),digits=2),command=sim.meta.commands[id+1],
                lag=p.lag,depth=copy(p.images[end-p.lag]),crossed=cr.count))
        end
        stats = play!(p,tables,course;mode=:commander,seed=1,record)
        println(stats)
        encode(output,frames,parts,only(course.boxes))
    finally
        close(p)
    end
end

function encode(output,frames,parts,box)
    image = Matrix{UInt32}(undef,W,H)
    z = zeros(W,H)
    verts = Vector{V}(undef,maximum(length(m.points) for m in parts))
    colors = similar(verts)
    mkpath(dirname(abspath(output)))
    cmd = `ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr0 -s $(W)x$(H) -r 50 -i pipe:0
           -c:v libx264 -threads 1 -crf 16 -preset veryfast -pix_fmt yuv420p -movflags +faststart $output`
    GC.@preserve image begin
        surface = ccall((:cairo_image_surface_create_for_data,CAIRO),Ptr{Cvoid},
            (Ptr{UInt32},Cint,Cint,Cint,Cint),image,1,W,H,4W)
        ctx = ccall((:cairo_create,CAIRO),Ptr{Cvoid},(Ptr{Cvoid},),surface)
        try
            open(cmd,"w") do ffmpeg
                for (i,f) in enumerate(frames)
                    # Smooth only the camera pan. The character remains at its
                    # measured world-space pose throughout the vault.
                    range = max(1,i-10):min(length(frames),i+10)
                    x = sum(frames[j].x for j in range)/length(range)
                    offset = V(540,553,0)-project(V(x,-0.1,0))
                    floor!(ctx,offset,f,box)
                    ccall((:cairo_surface_flush,CAIRO),Cvoid,(Ptr{Cvoid},),surface)
                    fill!(z,-Inf)
                    draw_box!(image,z,box,offset)
                    draw_robot!(image,z,f,parts,offset,verts,colors)
                    ccall((:cairo_surface_mark_dirty,CAIRO),Cvoid,(Ptr{Cvoid},),surface)
                    telemetry!(ctx,image,surface,f,i,length(frames))
                    ccall((:cairo_surface_flush,CAIRO),Cvoid,(Ptr{Cvoid},),surface)
                    write(ffmpeg,image)
                end
            end
        finally
            ccall((:cairo_destroy,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
            ccall((:cairo_surface_destroy,CAIRO),Cvoid,(Ptr{Cvoid},),surface)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    film(get(ARGS,1,"runs/dash-vault.mp4"),get(ARGS,2,"1.0"))
end
