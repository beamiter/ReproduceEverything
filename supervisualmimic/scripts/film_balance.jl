# julia --project=. scripts/film_balance.jl runs/php5/vision.jls runs/balance/gait-lqr.jls runs/balance.mp4
# Requires the PHP5 clips and Noto Sans CJK SC for the Chinese labels.
include("film.jl")
using Serialization

function balance_frames(model,clip)
    p = Player(;policy=model)
    try
        reset!(p,(;clip.qpos,clip.qvel,boxes=empty(clip.boxes));seed=1)
        sim = p.sim
        frames = NamedTuple[]
        for i in 1:400
            step!(p,51<=i<=300 ? 1 : 0)
            q,v = sim_state(sim)
            GC.@preserve sim begin
                xpos = copy(SVM._buffer(sim.data,SVM._DATA.xpos,(3,48)))
                xmat = copy(SVM._buffer(sim.data,SVM._DATA.xmat,(9,48)))
            end
            # Keep simulating after a fall. Only the camera is filtered.
            push!(frames,(;xpos,xmat,x=q[1],y=q[2],height=q[3],speed=hypot(v[1],v[2]),
                          progress=q[1]-clip.qpos[1]))
        end
        frames
    finally
        close(p)
    end
end

function caption(ctx,x,y,size,text,c)
    ink(ctx,c)
    ccall((:cairo_select_font_face,CAIRO),Cvoid,(Ptr{Cvoid},Cstring,Cint,Cint),ctx,"Noto Sans CJK SC",0,1)
    ccall((:cairo_set_font_size,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble),ctx,size)
    ccall((:cairo_move_to,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble),ctx,x,y)
    ccall((:cairo_show_text,CAIRO),Cvoid,(Ptr{Cvoid},Cstring),ctx,text)
end

function decimal2(x)
    v = round(Int,100x)
    string(v<0 ? "−" : "",abs(v)÷100,".",lpad(abs(v)%100,2,'0'))
end

function balance_hud!(ctx,tracks,i)
    navy,grey = 0x10283c,0x455e71
    rect(ctx,0,0,W,72,navy)
    label(ctx,30,45,25,"SuperVisualMimic.jl",0xffffff)
    caption(ctx,325,44,19,"G1   /   平地闭环对照",0xabc9d9)
    for (k,(lo,hi,id,title)) in enumerate(((1,50,0,"站立"),(51,300,1,"前进"),(301,400,0,"停步")))
        x = 617+144(k-1)
        active = lo <= i <= hi
        rect(ctx,x,15,132,42,active ? 0x66e2d1 : 0x223e54)
        caption(ctx,x+23,43,18,"0$id   $title",active ? navy : 0xa8c3d4)
    end
    label(ctx,1092,45,21,decimal2(i/50)*" / 8 s",0xffffff)
    rect(ctx,W÷2-1,72,2,H-72,0xacc2d0)
    for (k,frames) in enumerate(tracks)
        f = frames[i]
        x = (k-1)*(W÷2)
        accent = k == 1 ? 0xc14c21 : 0x007e75
        light = k == 1 ? 0xff995d : 0x63e4d1
        title = k == 1 ? "旧版视觉策略" : "新训练的步态策略"
        note = k == 1 ? "30 轮训练   /   深度相机与本体感知" : "从零训练   /   周期步态与 LQR 本体反馈"
        rect(ctx,x+31,94,5,57,accent)
        caption(ctx,x+53,117,24,title,navy)
        caption(ctx,x+53,148,16,note,grey)
        rect(ctx,x,593,W÷2,127,navy)
        for (dx,key,value,unit) in ((34,"前向位移",f.progress,"m"),(239,"骨盆高度",f.height,"m"),
                                     (439,"水平速度",f.speed,"m/s"))
            caption(ctx,x+dx,643,16,key,0xb1cddd)
            label(ctx,x+dx,685,27,decimal2(value)*" "*unit,light)
        end
        rect(ctx,x,588,W÷2,5,0xb4c8d6)
        rect(ctx,x,588,W÷2*i/400,5,accent)
    end
    rect(ctx,W÷2-1,593,2,127,0x28455e)
end

function render_balance(output,tracks,parts;preview=0)
    image = Matrix{UInt32}(undef,W,H)
    z = zeros(W,H)
    verts = Vector{V}(undef,maximum(length(m.points) for m in parts))
    colors = similar(verts)
    mkpath(dirname(abspath(output)))
    cmd = `ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr0 -s $(W)x$(H) -r 50 -i pipe:0`
    cmd = preview > 0 ? `$cmd -frames:v 1 $output` :
          `$cmd -c:v libx264 -threads 1 -crf 16 -preset veryfast -pix_fmt yuv420p -movflags +faststart $output`
    GC.@preserve image begin
        surface = ccall((:cairo_image_surface_create_for_data,CAIRO),Ptr{Cvoid},
            (Ptr{UInt32},Cint,Cint,Cint,Cint),image,1,W,H,4W)
        ctx = ccall((:cairo_create,CAIRO),Ptr{Cvoid},(Ptr{Cvoid},),surface)
        try
            open(cmd,"w") do ffmpeg
                for i in (preview>0 ? (preview:preview) : eachindex(first(tracks)))
                    fill!(z,-Inf)
                    for (k,frames) in enumerate(tracks)
                        # Identical orthographic view and scale on both sides.
                        # Independently pan to keep both robots in frame.
                        x = (k-1)*(W÷2)
                        window = max(1,i-12):min(length(frames),i+12)
                        center = sum(V(frames[j].x,frames[j].y,0) for j in window)/length(window)
                        offset = V(x+W÷4,551,0)-project(center)
                        ccall((:cairo_save,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
                        ccall((:cairo_rectangle,CAIRO),Cvoid,(Ptr{Cvoid},Cdouble,Cdouble,Cdouble,Cdouble),ctx,x,0,W÷2,H)
                        ccall((:cairo_clip,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
                        floor!(ctx,offset,frames[i],nothing)
                        ccall((:cairo_restore,CAIRO),Cvoid,(Ptr{Cvoid},),ctx)
                        ccall((:cairo_surface_flush,CAIRO),Cvoid,(Ptr{Cvoid},),surface)
                        draw_robot!(image,z,frames[i],parts,offset,verts,colors)
                        ccall((:cairo_surface_mark_dirty,CAIRO),Cvoid,(Ptr{Cvoid},),surface)
                    end
                    balance_hud!(ctx,tracks,i)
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

function film_balance(previous,current,output)
    BLAS.set_num_threads(1)
    meta = SVM._metadata(SVM.asset_root())
    path = joinpath(SVM.asset_root(),"php_g1_npz_split","test","low_step__forward_walk0.8s_step0s.npz")
    clip = load_clip(path,meta;variant=8)
    old,new = deserialize(previous),deserialize(current)
    old isa SVM.VisionPolicy && new isa GaitLQRPolicy || error("expected a vision policy and a GaitLQRPolicy")
    tracks = (balance_frames(old,clip),balance_frames(new,clip))
    for frames in tracks
        println((walk=frames[300].x-frames[50].x,lowest=minimum(f.height for f in frames),last=last(frames).height))
    end
    render_balance(output,tracks,meshes(meta))
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==3 || error("usage: film_balance.jl old-vision.jls gait-lqr.jls output.mp4")
    film_balance(ARGS...)
end
