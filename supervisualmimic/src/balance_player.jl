# State-only policies do not need the depth renderer or its delay queue.
# Retain one empty image to distinguish the first reading after a reset.
function _sense!(p::Player{P};robot=true) where {P<:Union{StandingPolicy,GaitPolicy,GaitLQRPolicy,SettledGait,RecoveryGait,LimitedGait}}
    initial = isempty(p.images)
    _sense_history!(p,initial)
    initial && push!(p.images,Float32[])
    only(p.images)
end
