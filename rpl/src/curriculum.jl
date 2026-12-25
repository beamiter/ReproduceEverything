"""Independent episode-level command scales, plus penalty and DR scales."""
mutable struct Curriculum
    preset::Symbol
    height::Float32
    waist::Float32
    upper::Float32
    penalty::Float32
    randomization::Float32
    function Curriculum(preset=:expert)
        preset in (:expert,:distill) || throw(ArgumentError("expected :expert or :distill"))
        initial = preset == :distill ? 1f0 : 0.1f0
        new(preset,0.1f0,0.1f0,0f0,initial,initial)
    end
end

function advance!(c::Curriculum,n::Integer; mean_steps=n)
    n >= 0 && isfinite(mean_steps) && mean_steps >= 0 || throw(ArgumentError("invalid episode length"))
    student = c.preset == :distill
    up = student ? 0.05f0 : 0.02f0
    adjust(x,down=up) = clamp(x+(n > 210 ? up : n < 200 ? -down : 0f0),0f0,1f0)
    c.height = adjust(c.height,student ? 0.025f0 : up)
    c.waist = adjust(c.waist)
    c.upper = adjust(c.upper)
    if !student
        factor = mean_steps > 210 ? 1f0+1f-5 : mean_steps < 40 ? 1f0-1f-5 : 1f0
        c.penalty = clamp(c.penalty*factor,0f0,1f0)
        c.randomization = clamp(c.randomization*factor,0f0,1f0)
    end
    return c
end
