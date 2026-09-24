"""
Optional Plots-based visualization for `JuliaFunBicycle`.

Load after the core module:

```julia
include("bicycle/bicycle_final.jl")
using .JuliaFunBicycle
using Plots
include("bicycle/viz.jl")
loop_for_display()
```

Or use the root shim: `include("bicycle.jl"); loop_for_display()`.
"""

using .JuliaFunBicycle
using .JuliaFunBicycle: RD, TO, SA_F64, SA
using Plots
using Plots: plot, plot!
using Altro

function loop_for_gif()
  x0 = SA_F64[0, 0, 0, 0, 4, 0]
  xf = SA[13, -0.5, deg2rad(0), 0, 1.0, 0]
  tf = 5.0
  N = 51
  plt = plot([0, 20, 20, 0, 0], 2.0 * [-1.2, -1.2, 1.2, 1.2, -1.2])
  anim = @animate for i in UnitRange(1, 40)
    bicycle = BicycleCar(x0, xf, N, tf; i = i)
    solver = ALTROSolver(bicycle...)
    solve!(solver)
    X = states(solver)
    x0 = X[2]
    plot(plt, [x[1] for x in X], [x[2] for x in X])
  end
  gif(anim, "anim_fps15.gif", fps = 1)
end

function plot_line_segment_con!(
  c::C,
  plt::P;
  pred = false,
) where {C<:Union{LineSegmentConstraint,OffsetLineSegmentConstraint},P}
  for i = 1:RD.output_dim(c)
    x1 = c.points[i, 1]
    y1 = c.points[i, 2]
    x2 = c.points[i, 3]
    y2 = c.points[i, 4]
    if pred
      plot!(plt, [x1, x2], [y1, y2]; alpha = 0.3, color = :red)
    else
      plot!(plt, [x1, x2], [y1, y2]; linewidth = 1.5, color = :red)
    end
  end
  return plt
end

# (h, k): center; a/b: semi-axes; ψ: rotation
function ellipse!(
  h::Float64,
  k::Float64,
  a::Float64,
  b::Float64,
  ψ::Float64,
  plt::P;
  alpha = 1.0,
  color = :red,
  linewidth = 1.0,
) where {P}
  (a < 0.1 || b < 0.1) && return plt
  theta = 0.0:0.1:(2π + 0.1)
  s, c = sincos(ψ)
  fx = t -> c * a * cos(t) - s * b * sin(t) + h
  fy = t -> s * a * cos(t) + c * b * sin(t) + k
  plot!(
    plt,
    [fx(i) for i in theta],
    [fy(i) for i in theta];
    alpha = alpha,
    color = color,
    linewidth = linewidth,
  )
  return plt
end

function plot_ellipse_con!(
  c::C,
  plt::P;
  pred = false,
) where {C<:Union{EllipseConstraint,OffsetEllipseConstraint},P}
  pred && return plt
  for i = 1:RD.output_dim(c)
    ellipse!(c.x[i], c.y[i], c.a[i], c.b[i], c.ψ[i], plt; linewidth = 1.5)
    ellipse!(c.x[i], c.y[i], c.a[i] - 1.0, c.b[i] - 1.0, c.ψ[i], plt; linewidth = 1.5)
  end
  return plt
end

function circle!(x::Float64, y::Float64, r::Float64, plt::P) where {P}
  theta = 0.0:0.1:(2π + 0.1)
  plot!(plt, [r * cos(i) + x for i in theta], [r * sin(i) + y for i in theta])
  return plt
end

function plot_circle_con!(c::C, plt::P) where {C<:Union{CircleConstraint,OffsetCircleConstraint},P}
  for i = 1:RD.output_dim(c)
    circle!(c.x[i], c.y[i], c.radius[i], plt)
  end
  return plt
end

function loop_for_display(; steps::Integer = 30, warm_up::Bool = false, interactive::Bool = true)
  gr()
  x0 = SA_F64[0, 0, 0, 0, 4, 0]
  xf = SA[13, -1.0, deg2rad(0), 0, 1.0, 0]
  tf = 5.0
  N = 51
  plt = plot()
  scatter!(plt, [xf[1]], [xf[2]]; markersize = 2, shape = :star5)
  his_x = Float64[]
  his_y = Float64[]
  his_x_f = Float64[]
  his_y_f = Float64[]

  for i in 1:steps
    p = plot(plt; legend = false)
    X0 = SA_F64[]
    U0 = SA_F64[0, 0]
    if warm_up
      bicycle = BicycleCar(x0, xf, N, tf; i = i, constrained = false, ref = :rear)
      solver = Altro.iLQRSolver(bicycle...; use_static = Val(true))
      solve!(solver)
      X0 = states(solver)
      plot!(
        p,
        [x[1] for x in X0],
        [x[2] for x in X0];
        linewidth = 1.5,
        linestyle = :dot,
        color = :blue,
      )
      U0 = controls(solver)
    end
    bicycle = BicycleCar(x0, xf, N, tf; X0 = X0, U0 = U0, i = i, constrained = true, ref = :rear)
    solver = ALTROSolver(bicycle...)
    solve!(solver)
    X0 = states(solver)
    scatter!(p, [x[1] for x in X0], [x[2] for x in X0]; markersize = 1.5, color = :green)

    l = 2.0
    con_list = get_constraints(bicycle[1])
    for (j, con) in enumerate(con_list.constraints)
      ids = con_list.inds[j]
      isempty(ids) && continue
      if con isa CircleConstraint || con isa OffsetCircleConstraint
        plot_circle_con!(con, p)
      elseif con isa OffsetLinearConstraint
        l = con.l
      elseif con isa EllipseConstraint || con isa OffsetEllipseConstraint
        plot_ellipse_con!(con, p; pred = ids[1] != 1)
      elseif con isa LineSegmentConstraint || con isa OffsetLineSegmentConstraint
        ids[1] == 1 && plot_line_segment_con!(con, p)
      end
    end
    push!(his_x, x0[1])
    push!(his_y, x0[2])
    push!(his_x_f, x0[1] + l * cos(x0[3]))
    push!(his_y_f, x0[2] + l * sin(x0[3]))
    scatter!(p, his_x, his_y; markersize = 2)
    scatter!(p, his_x_f, his_y_f; markersize = 1, alpha = 0.8)
    display(p)
    interactive && readline()
    x0 = X0[2]
  end
  return nothing
end
