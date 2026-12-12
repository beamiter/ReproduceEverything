using Test, Random

@testset "Trajectory differences and thresholds retain input precision" begin
    left,right = typemin(Int),typemax(Int)
    d = Float64(BigInt(right)-left)
    x = [left right;0 0]
    y = [right left;0 0]
    @test trajectory_path_length(x)==[d]
    @test trajectory_metrics(x).displacement==[d]
    @test trajectory_metrics(x[:,1:1]).peak_abs_x==[abs(Float64(left))]
    @test average_displacement_error(x,y)==[d]
    @test final_displacement_error(x,y)==[d]
    @test along_track_error(x,y)==[d]
    @test cross_track_error(x,y)==[0.]
    @test trajectory_path_length([right-1 right;0 0])==[1.]
    @test trajectory_path_length(UInt64[typemax(UInt64) 0;0 0])==[Float64(typemax(UInt64))]
    @test trajectory_path_length(reshape(Int128[0,0,typemin(Int128),0],2,2))==[2.0^127]
    @test trajectory_path_length([0. 1e80;0. 0.]) == [1e80]
    @test trajectory_metrics([0. 1e80;0. 0.]).peak_abs_x == [1e80]
    for (T,value) in ((Float32,2f38), (Float64,1.4e308))
        pred = T[value value;0 0]
        target = zero(pred)
        @test average_displacement_error(pred,target) == T[value]
        @test along_track_error(pred,target) == T[value]
        @test eltype(average_displacement_error(pred,target)) == T
        # An individual difference overflows, but its mean is representable.
        pred[1,1] = 0
        target[1,2] = -value
        @test average_displacement_error(pred,target) == T[value]
        @test isinf(only(final_displacement_error(pred,target)))
        @test along_track_error(pred,target) == T[value]
    end
    giant = [0. 1.6e308;0. 1.6e308]
    offset = copy(giant)
    offset[1,1] = 1
    @test only(along_track_error(offset,giant)) ≈ sqrt(0.5)/2
    @test only(cross_track_error(offset,giant)) ≈ sqrt(0.5)/2
    @test miss_rate([0. nextfloat(2.);0. 0.],zeros(2,2);threshold=2)==1
    @test miss_rate([0. 2.;0. 0.],zeros(2,2);threshold=prevfloat(2.))==1
    @test miss_rate([0. 2.;0. 0.],zeros(2,2);threshold=2.)==0
    @test miss_rate([0. 1e80;0. 0.],zeros(2,2);threshold=1e80)==0
end

@testset "Variable-length masks omit gaps, leading stops and tail padding" begin
    target = cat([NaN 0 0 NaN 0 0;NaN 0 0 NaN 2 2],
                 [0. 1 2 NaN NaN NaN;0. 0 0 NaN NaN NaN];dims=3)
    pred = copy(target)
    pred[1,2,1]=3.
    pred[2,6,1]=6.
    pred[1,3,2]=3.
    pred[2,3,2]=1.
    valid = Bool[0 1;1 1;1 1;0 0;1 0;1 0]
    saved=deepcopy((pred,target,valid))
    scores=trajectory_errors(pred,target;valid)
    @test scores.ade ≈ [7/4,sqrt(2)/3]
    @test scores.fde ≈ [4.,sqrt(2)]
    @test scores.along ≈ [1.,1/3]
    @test scores.cross ≈ [0.75,1/3]
    @test trajectory_path_length(target;valid)==[2.,2.]
    @test trajectory_metrics(target;valid).displacement==[2.,2.]
    @test trajectory_metrics(target;valid).peak_abs_x==[0.,2.]
    @test trajectory_metrics(target;valid).peak_abs_y==[2.,0.]
    @test average_displacement_error(pred,target;valid)==scores.ade
    @test final_displacement_error(pred,target;valid)==scores.fde
    @test along_track_error(pred,target;valid)==scores.along
    @test cross_track_error(pred,target;valid)==scores.cross
    @test miss_rate(pred,target;valid,threshold=2)==0.5f0
    @test miss_rate(pred,target;valid,threshold=2,metric=:ade)==0
    @test isequal((pred,target,valid),saved)
    for b in 1:2
        dense = trajectory_errors(pred[:,valid[:,b],b],target[:,valid[:,b],b])
        one = trajectory_errors(pred[:,:,b],target[:,:,b];valid=Int.(valid[:,b]))
        @test dense==one
        @test only(dense.fde)==scores.fde[b]
    end
    @test_throws ArgumentError trajectory_errors(pred,target;valid=falses(6,2))
    @test_throws ArgumentError trajectory_errors(pred,target;valid=fill(2,6,2))
    @test_throws ArgumentError trajectory_errors(pred,target;valid=fill(NaN,6,2))
    @test_throws DimensionMismatch trajectory_errors(pred,target;valid=trues(2,6))
    @test_throws DimensionMismatch trajectory_path_length(pred;valid=trues(6))
end

@testset "Whole-trajectory mode selection" begin
    y=zeros(2,3)
    # Picking the closest candidate independently at each time would give
    # zero ADE. No whole trajectory has that score.
    x=cat([0. 0. 3.;0. 0. 0.],[4. 4. 0.;0. 0. 0.],[NaN 0. 0.;0. 0. 0.];dims=3)
    m=multimodal_trajectory_metrics(x,y;threshold=0.5)
    @test vec(m.ade)==[1.,8/3,Inf]
    @test vec(m.fde)==[3.,0.,Inf]
    @test m.min_ade==[1.] && m.ade_mode==[1]
    @test m.min_fde==[0.] && m.fde_mode==[2]
    @test m.ade_at_min_fde==[8/3]
    @test m.miss_rate==0.
    @test multimodal_trajectory_metrics(x,y;threshold=0.5,metric=:ade).miss_rate==1.
    batch=cat(x,fill(NaN,size(x)),zeros(size(x));dims=4)
    target=zeros(2,3,3)
    m=multimodal_trajectory_metrics(batch,target)
    @test m.ade_mode==[1,0,1] && m.fde_mode==[2,0,1]
    @test isinf(m.min_ade[2]) && isinf(m.min_fde[2]) && isinf(m.ade_at_min_fde[2])
    @test m.misses==[false,true,false]
    @test m.miss_rate==1/3
    @test_throws DimensionMismatch multimodal_trajectory_metrics(batch,y)
    @test_throws ArgumentError multimodal_trajectory_metrics(zeros(2,3,0,1),y)
    @test_throws ArgumentError multimodal_trajectory_metrics(x,y;threshold=NaN)
    @test_throws ArgumentError multimodal_trajectory_metrics(x,y;metric=:other)

    rng=MersenneTwister(1865)
    for trial in 1:50
        modes=rand(rng,1:6)
        predictions=randn(rng,2,9,modes,3)
        truths=randn(rng,2,9,3)
        valid=rand(rng,Bool,9,3)
        valid[2,:].=true
        result=multimodal_trajectory_metrics(predictions,truths;valid)
        for b in 1:3
            dist=[hypot((predictions[:,t,k,b]-truths[:,t,b])...) for t in findall(valid[:,b]), k in 1:modes]
            ade=vec(sum(dist;dims=1))/size(dist,1)
            fde=dist[end,:]
            @test result.ade[:,b] ≈ ade
            @test result.fde[:,b] ≈ fde
            @test result.ade_mode[b]==argmin(ade)
            @test result.fde_mode[b]==argmin(fde)
            @test result.ade_at_min_fde[b] ≈ ade[argmin(fde)]
        end
    end
end
