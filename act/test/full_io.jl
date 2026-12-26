@testset "Full ACT standalone policy" begin
    mktempdir() do dir
        q = Float32.(1:14) ./ 17
        rgb = reshape(repeat(UInt8[29,193,47],640*480),3,640,480)
        p = random_policy(73;action_mean=q,action_std=reverse(q),state_mean=-q,state_std=q)
        # The learned positions must be reconstituted from the saved weights.
        p.w["encoder_1d_feature_pos_embed.weight"][2,1] += 0.25f0
        p.positions[2,1] = p.w["encoder_1d_feature_pos_embed.weight"][2,1]
        p.w["action_head.bias"] .= q
        path = joinpath(dir,"deploy.zip")
        @test save_full_policy(path,p) == path
        restored = load_full_policy(path)
        @test restored.name == p.name == :random
        @test restored.stats == p.stats
        @test restored.positions == p.positions
        @test restored.w == p.w
        a = plan(p,rgb,q)
        @test all(isfinite,a) && size(a) == (14,100)
        @test plan(restored,rgb,q) == a

        # A failed export must leave the previous file intact.
        p.stats["action.std"][1] = 0f0
        @test_throws ArgumentError save_full_policy(path,p)
        zip = ZipArchives.ZipReader(read(path))
        @test length(ZipArchives.zip_names(zip)) == length(p.w)+length(p.stats)+1
        # Keep the correct manifest and entry names. The first tensor has an
        # invalid size or nonfinite contents, with a valid ZIP checksum.
        bad = joinpath(dir,"damaged.zip")
        for (data,message) in ((zeros(Float32,13),"wrong-sized tensor stats/action.mean.f32"),
                               (fill(Float32(NaN),14),"Nonfinite values in stats/action.mean.f32"))
            ZipArchives.ZipWriter(bad) do writer
                for file in ZipArchives.zip_names(zip)
                    ZipArchives.zip_newfile(writer,file)
                    file == "config.json" && write(writer,ZipArchives.zip_readentry(zip,file))
                    file == "stats/action.mean.f32" && write(writer,htol.(data))
                end
            end
            @test_throws message load_full_policy(bad)
        end
    end
end
