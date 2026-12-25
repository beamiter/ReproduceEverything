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

"""
A column of ten 8 m terrain tiles, as in MotionTimeTerrainCurriculum.
Levels 0–9 correspond to difficulties 0.0–0.9. The initial level is
sampled from 0–2. Returning to a level reuses the same tile geometry.
"""
struct TerrainCourse
    level::Int
    highest::Int
    seed::UInt64
    promotions::Int
    demotions::Int
end
function TerrainCourse(rng::AbstractRNG; level=rand(rng,0:2))
    level isa Integer && 0 <= level <= 9 || throw(ArgumentError("invalid terrain level"))
    return TerrainCourse(level,level,rand(rng,UInt64),0,0)
end

"""
    next_terrain(course, distance, speed, remaining, timeout, rng)

Distance is measured from the tile centre, including spawn jitter. Remaining
time is the clip length minus its initial phase, not the time left at reset.
Only a timeout can promote. Passing the hardest row resamples a level.
"""
function next_terrain(c::TerrainCourse,distance,speed,remaining,timeout::Bool,rng::AbstractRNG)
    all(x -> isfinite(x) && x >= 0,(distance,speed,remaining)) ||
        throw(ArgumentError("expected finite nonnegative terrain progress"))
    up = timeout && distance > 8 * 0.3125
    down = !up && distance < speed * remaining * 0.5 && c.level > 0
    level = c.level + up - down
    level == 10 && (level = rand(rng,0:9))
    return TerrainCourse(level,max(level,c.highest),c.seed,c.promotions+up,c.demotions+down)
end
