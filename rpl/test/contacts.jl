if haskey(ENV,"RPL_ROOT") && haskey(ENV,"MUJOCO_LIBRARY")
    @testset "MuJoCo G1 foot contact forces" begin
        flat = R.Terrain(:slopes;difficulty=0,roughness=false,rng=Xoshiro(4))
        s = R.Simulator(ENV["RPL_ROOT"];terrain=flat)
        try
            version = ccall(R._mj(s,:mj_version),Cint,())
            if Sys.islinux() && Sys.ARCH === :x86_64 && Sys.WORD_SIZE == 64 && version == 337
                @test R._mj_is_double(s)
                @test R._contact_abi(s)
                @test sizeof(R._MJData337Header) == 161640
                # Synthetic addresses only. The range checker must never
                # dereference these, including the overflowing case.
                p = (buffer=UInt(64), qpos=UInt(64), qvel=UInt(384), cacc=UInt(512),
                     cfrc_int=UInt(640), cfrc_ext=UInt(768))
                @test R._contact_layout_ok(p,UInt(800),36,2)
                @test !R._contact_layout_ok(p,UInt(799),36,2)
                @test !R._contact_layout_ok(p,typemax(UInt),36,2)
                @test !R._contact_layout_ok(merge(p,(cfrc_ext=UInt(776),)),UInt(800),36,2)
                @test !R._contact_layout_ok(p,UInt(800),36,3)

                # Starting in the air, external ankle forces must not be
                # counted as contacts. Reset removes the artificial load.
                R.reset_sim!(s;position=(0,0,1.2))
                s.forces[3,s.ids.feet[1]+1] = 20
                R._set_state!(s,s.forces,128)
                R._forward!(s)
                free = R.foot_forces(s)
                @test size(free)==(3,2) && all(iszero,free)
                R.reset_sim!(s)
                weight = 9.81ccall(R._mj(s,:mj_getTotalmass),Cdouble,(Ptr{Cvoid},),s.model)
                vertical = Float64[]
                for tick in 1:10
                    x = R.sim_step!(s,zeros(29))
                    f = R.foot_forces(s)
                    @test size(f)==(3,2) && all(isfinite,f)
                    @test R.sim_state(s) == x
                    # Independent Newton-Euler inverse dynamics. With only
                    # foot contacts, the free-root translation entries must
                    # equal the sum of both sole forces throughout impact.
                    rhs = zeros(35)
                    ccall(R._mj(s,:mj_rne),Cvoid,
                          (Ptr{Cvoid},Ptr{Cvoid},Cint,Ptr{Cdouble}),s.model,s.data,1,rhs)
                    @test vec(sum(f;dims=2)) ≈ rhs[1:3] atol=1e-7
                    if tick >= 5
                        @test all(f[3,:] .> 0.3weight)
                        push!(vertical,sum(f[3,:]))
                    end
                end
                @test sum(vertical)/length(vertical) ≈ weight rtol=0.04
                @test all(iszero,free)
                f = R.foot_forces(s)
                fill!(f,0)
                @test sum(R.foot_forces(s)[3,:]) > 0.9weight
            else
                @test R.foot_forces(s) === nothing
            end
        finally
            close(s)
        end
    end
end
