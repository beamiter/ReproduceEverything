function loop_for_gif()
  x0 = SA_F64[0, 0, 0, 0, 4, 0]
  xf = SA[13, -0.5, deg2rad(0), 0, 1.0, 0]
  tf = 5.0
  N = 51
  plt = plot([0, 20, 20, 0, 0], 2.0 * [-1.2, -1.2, 1.2, 1.2, -1.2])
  anim = @animate for i in UnitRange(1, 40)
    @show x0
    bicycle = BicycleCar(x0, xf, N, tf, i = i)
    solver = ALTROSolver(bicycle...)
    solve!(solver)
    X = states(solver)
    U = controls(solver)
    @show size(X)
    @show size(U)
    x0 = X[2]
    p = plot(plt, [x[1] for x in X], [x[2] for x in X])
    display(p)
    sleep(5)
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
      plot!(plt, [x1, x2], [y1, y2], alpha = 0.3, color = :red)
    else
      plot!(plt, [x1, x2], [y1, y2], linewidth = 1.5, color = :red)
    end
  end
end

# (h, k): new center point, a: semimajor axes length, b: semiminor axes length,
# ψ: rotation angle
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
  if a < 0.1 || b < 0.1
    return
  end
  theta = (0.0:0.1:(2*pi+0.1))
  s, c = sincos(ψ)
  xt = t -> cos(t)
  yt = t -> sin(t)
  fx = t -> c * a * xt(t) - s * b * yt(t) + h
  fy = t -> s * a * xt(t) + c * b * yt(t) + k
  points = [
    2.5 1.0
    -2.5 1.0
    -2.5 -1.0
    2.5 -1.0
  ]
  ma = [
    c -s
    s c
  ]
  points = points * ma
  points[:, 1] .+= h
  points[:, 2] .+= k
  points = vcat(points, points[1, :]')
  plot!(plt, points[:, 1], points[:, 2], alpha = alpha, color = color, linewidth = linewidth)
  # @testset "ellipse" begin
  #   f = (x, y) -> (x / a)^2 + (y / b)^2
  #   for i in theta
  #     x = fx(i)
  #     y = fy(i)
  #     # x′ = dot((c, s), (x, y)) + dot((c, s), (-h, -k))
  #     # y′ = dot((-s, c), (x, y)) + dot((-s, c), (-h, -k))
  #     x′ = c * x + s * y + (-c * h - s * k)
  #     y′ = -s * x + c * y + (s * h - c * k)
  #     @test f(x′, y′) ≈ 1.0
  #   end
  # end
  plot!(
    plt,
    [fx(i) for i in theta],
    [fy(i) for i in theta],
    alpha = alpha,
    color = color,
    linewidth = linewidth,
  )
  # X, Y = [a * cos(i) for i in theta], [b * sin(i) for i in theta]
  # plot!(plt, c .* X .- s .* Y .+ x, s .* X .+ c .* Y .+ y)
end

function plot_ellipse_con!(
  c::C,
  plt::P;
  pred = false,
) where {C<:Union{EllipseConstraint,OffsetEllipseConstraint},P}
  for i = 1:RD.output_dim(c)
    h = c.x[i]
    k = c.y[i]
    a = c.a[i]
    b = c.b[i]
    ψ = c.ψ[i]
    if pred
      # ellipse!(h, k, a, b, ψ, plt, alpha = 0.3, color = :azure3)
      # ellipse!(h, k, a - 1.0, b - 1.0, ψ, plt, alpha = 0.3, color = :azure3)
    else
      ellipse!(h, k, a, b, ψ, plt, linewidth = 1.5)
      ellipse!(h, k, a - 1.0, b - 1.0, ψ, plt, linewidth = 1.5)
    end
  end
end

function circle!(x::Float64, y::Float64, r::Float64, plt::P, color::Symbol = :aliceblue) where {P}
  theta = (0.0:0.1:(2*pi+0.1))
  colorscheme = [
    :aliceblue,
    :aquamarine1,
    :blueviolet,
    :burlywood1,
    :darkolivegreen2,
    :darkorchid3,
    :gainsboro,
    :gray68,
    :grey23,
    :indianred1,
  ]
  plot!(plt, [r * cos(i) + x for i in theta], [r * sin(i) + y for i in theta], color = color)
end

function plot_circle_con!(c::C, plt::P) where {C<:Union{CircleConstraint,OffsetCircleConstraint},P}
  for i = 1:RD.output_dim(c)
    x = c.x[i]
    y = c.y[i]
    r = c.radius[i]
    circle!(x, y, r, plt)
  end
end

function rectangle!(
  x::Float64,
  y::Float64,
  θ::Float64,
  half_l::Float64,
  half_w::Float64,
  plt::P,
  color::Symbol = :aliceblue,
) where {P}

  cthe = cos(θ)
  sthe = sin(θ)
  dx1 = cthe * half_l
  dy1 = sthe * half_l
  dx2 = sthe * half_w
  dy2 = -cthe * half_w

  corner_1 = [x + dx1 + dx2, y + dy1 + dy2]
  corner_2 = [x + dx1 - dx2, y + dy1 - dy2]
  corner_3 = [x - dx1 - dx2, y - dy1 - dy2]
  corner_4 = [x - dx1 + dx2, y - dy1 + dy2]

  plot!(plt, [corner_1[1], corner_2[1]], [corner_1[2], corner_2[2]], linewidth = 1.5)
  plot!(plt, [corner_1[1], corner_4[1]], [corner_1[2], corner_4[2]], linewidth = 1.5)
  plot!(plt, [corner_3[1], corner_2[1]], [corner_3[2], corner_2[2]], linewidth = 1.5)
  plot!(plt, [corner_3[1], corner_4[1]], [corner_3[2], corner_4[2]], linewidth = 1.5)

end

function loop_for_display()
  gr()
  plt = plot()

  tf = 5.0
  N = 51
  # plot!(plt, [0, 30], [-4.9, -4.9], aspect_ratio = :equal, alpha = 0.4)
  # plot!(plt, [0, 30], [-6, -6], alpha = 0.4)
  # plot!(plt, [0, 30], [4.9, 4.9], alpha = 0.4)
  # plot!(plt, [0, 30], [6, 6], aspect_ratio = :equal, alpha = 0.4)
  line_segments_x = Vector{Float64}([8.5, 9.5])
  line_segments_y = Vector{Float64}([1.75, 1.75])
  # plot!(plt, line_segments_x, line_segments_y)
  line_segments_x = Vector{Float64}([24.0, 24.5])
  line_segments_y = Vector{Float64}([-1.75, -1.75])
  # plot!(plt, line_segments_x, line_segments_y)
  # scatter!(plt, [xf[1]], [xf[2]], marker_size = 2, shape = :star5)
  his_x = []
  his_y = []
  his_x_f = []
  his_y_f = []
  x0 = SA_F64[126.67, 6259.11, -1.864, 0, 0]
  xf = SA_F64[126.382, 6258.15, -1.95336, 0, 0]
  XX = Vector{SVector{5,Float64}}(undef, N)
  UU = Vector{SVector{2,Float64}}(undef, N)
  for i in UnitRange(1, 30)
    # @show x0
    p = plot(plt, legend = false)

    # X0 = SA_F64[]
    # U0 = SA_F64[0, 0]
    # 1. use ilqr to warm up
    bicycle0 = BicycleCar(x0, xf, N, tf, i = i, ref = :rear)
    solver0 = ALTROSolver(bicycle0..., use_static = Val(true), infeasible = true)
    solve!(solver0)
    # 2. warm up
    X0 = states(solver0)
    plot!(
      p,
      [x[1] for x in X0],
      [x[2] for x in X0],
      linewidth = 1.0,
      linestyle = :dot,
      color = :blue,
    )
    U0 = [z[1:2] for z in controls(solver0)]
    bicycle = BicycleCar(x0, xf, N, tf, X0 = X0, U0 = U0, i = i, ref = :rear, XX = XX, UU = UU)
    # 3. use altro to solve
    solver = ALTROSolver(bicycle..., infeasible = false)
    solve!(solver)
    X0 = states(solver)
    # scatter!(p, [x[1] for x in X0], [x[2] for x in X0], markersize = 1, c = :orange)
    # scatter!(p, [k * 0.5 for k = 1:N], [x[4] for x in X0], markersize = 1, c = :orange)
    for k = 1:N
      # circle!(X0[k][1], X0[k][2], 0.1, p, :blue)
    end
    for k = 1:N
      l = 2.99
      # circle!(X0[k][1] + l * cos(X0[k][3]), X0[k][2] + l * sin(X0[k][3]), 0.1, p, :green)
    end
    for k = 1:N
      # centerx = X0[k][1] + 1.4055 * cos(X0[k][3])
      # centery = X0[k][2] + 1.4055 * sin(X0[k][3])
      # rectangle!(centerx, centery, X0[k][3], 2.4415, 1.099, p)
    end
    for x in X0
      # @show x
    end

    l = 2.0
    con_list = get_constraints(bicycle[1])
    for (j, con) in enumerate(con_list.constraints)
      ids = con_list.inds[j]
      @assert length(ids) != 0
      # @show typeof(con)
      if con isa LinearConstraint
      elseif con isa BoundConstraint
      elseif con isa CircleConstraint
        plot_circle_con!(con, p)
      elseif con isa OffsetLinearConstraint
        l = con.l
      elseif con isa OffsetCircleConstraint
        plot_circle_con!(con, p)
      elseif con isa EllipseConstraint
        if ids[1] == 1
          plot_ellipse_con!(con, p)
        else
          plot_ellipse_con!(con, p, pred = true)
        end
      elseif con isa OffsetEllipseConstraint
        if ids[1] == 1
          plot_ellipse_con!(con, p)
        else
          plot_ellipse_con!(con, p, pred = true)
        end
      elseif con isa LineSegmentConstraint
        if ids[1] == 1
          plot_line_segment_con!(con, p)
        end
      elseif con isa OffsetLineSegmentConstraint
        # This means the current step constraint
        if ids[1] == 1
          plot_line_segment_con!(con, p)
        end
      end
    end
    push!(his_x, x0[1])
    push!(his_y, x0[2])
    push!(his_x_f, x0[1] + l * cos(x0[3]))
    push!(his_y_f, x0[2] + l * sin(x0[3]))

    r = 1.0
    # circle!(his_x[end], his_y[end], r, p)
    # circle!(his_x_f[end], his_y_f[end], r, p)
    # scatter!(p, his_x, his_y, markersize = 2)
    # scatter!(p, his_x_f, his_y_f, markersize = 1, alpha = 0.8)
    # savefig(p, "pics/$(i)_haha.png")
    display(p)
    readline()
    # x0 = X0[2]
  end
end

function loop_for_test()
  gr()
  plt = plot()

  tf = 5.0
  N = 51
  his_x = []
  his_y = []
  his_x_f = []
  his_y_f = []
  dlm = readdlm("1666342588129.806885.txt")
  d = dlm[1, :]
  dlm = dlm[2:size(dlm)[1], :]
  x0 = @SVector [d[1], d[2], d[3], d[8], 5.0]
  xf = @SVector [d[1], d[2], d[3], d[8], 5.0]
  XX = Vector{SVector{5,Float64}}(undef, N)
  UU = Vector{SVector{2,Float64}}(undef, N)
  for k = 1:N
    d = dlm[k, :]
    # @show d
    XX[k] = @SVector [d[1], d[2], d[3], d[8], 5.0]
    UU[k] = @SVector [0, 0]
  end
  for i in UnitRange(1, 30)
    # @show x0
    p = plot(plt, legend = false)

    # 1. use ilqr to warm up
    bicycle0 = BicycleCar(x0, xf, N, tf, i = i, ref = :rear, XX = XX, UU = UU, warm_start = true)
    solver0 = ALTROSolver(bicycle0..., use_static = Val(true), infeasible = false)

    # solver = Altro.get_ilqr(solver0)
    # Z=solver.Z
    # diff = solver.opts.dynamics_diffmethod
    # D = solver.D
    # model = solver.model
    # z = Z[1]
    # Altro.RobotDynamics.setdata!(z, [1,2,3,4,5,6,7])
    # @show D[1].∇f
    # RobotDynamics.jacobian!(Altro.dynamics_signature(solver), diff, model[1], D[1], z)
    # @show D[1].∇f
    # RobotDynamics.jacobian!(Altro.dynamics_signature(solver), diff, model[1], D[1], z)
    # @show D[1].∇f

    solve!(solver0)
    # 2. warm up
    X0 = states(solver0)
    # @show X0
    # plot!(
    #   p,
    #   [x[1] for x in X0],
    #   [x[2] for x in X0],
    #   linewidth = 1.0,
    #   linestyle = :dot,
    #   color = :blue,
    # )
    scatter!(p, [x[1] for x in X0], [x[2] for x in X0], markersize = 1.0, color = :blue)
    U0 = [z[1:2] for z in controls(solver0)]
    # Plot reference path
    scatter!(p, [x[1] for x in XX], [x[2] for x in XX], markersize = 0.5, c = :yellow)
    # Plot left boundary
    scatter!(p, [dlm[i, 4] for i = 1:N], [dlm[i, 5] for i = 1:N], markersize = 0.5, c = :red)
    # Plot right boundary
    scatter!(p, [dlm[i, 6] for i = 1:N], [dlm[i, 7] for i = 1:N], markersize = 0.5, c = :red)
    bicycle = BicycleCar(
      x0,
      xf,
      N,
      tf,
      X0 = X0,
      U0 = U0,
      i = i,
      ref = :rear,
      XX = XX,
      UU = UU,
      warm_start = false,
    )
    # 3. use altro to solve
    solver = ALTROSolver(bicycle..., infeasible = false)
    # solve!(solver)
    # X0 = states(solver)
    # Plot path.
    # scatter!(p, [x[1] for x in X0], [x[2] for x in X0], markersize = 1, c = :orange)
    # scatter!(p, [k * 0.5 for k = 1:N], [x[4] for x in X0], markersize = 1, c = :orange)
    for k = 1:N
      # Plot rear path circle.
      # circle!(X0[k][1], X0[k][2], 0.1, p, :blue)
    end
    for k = 1:N
      l = 2.99
      # Plot head path circle.
      # circle!(X0[k][1] + l * cos(X0[k][3]), X0[k][2] + l * sin(X0[k][3]), 0.1, p, :green)
    end
    for k = 1:N
      # Plot rectangle path.
      # centerx = X0[k][1] + 1.4055 * cos(X0[k][3])
      # centery = X0[k][2] + 1.4055 * sin(X0[k][3])
      # rectangle!(centerx, centery, X0[k][3], 2.4415, 1.099, p)
    end
    for x in X0
      # @show x
    end

    l = 2.0
    con_list = get_constraints(bicycle[1])
    for (j, con) in enumerate(con_list.constraints)
      ids = con_list.inds[j]
      @assert length(ids) != 0
      # @show typeof(con)
      if con isa LinearConstraint
      elseif con isa BoundConstraint
      elseif con isa CircleConstraint
        # plot_circle_con!(con, p)
      elseif con isa OffsetLinearConstraint
        l = con.l
      elseif con isa OffsetCircleConstraint
        # plot_circle_con!(con, p)
      elseif con isa EllipseConstraint
        if ids[1] == 1
          plot_ellipse_con!(con, p)
        else
          plot_ellipse_con!(con, p, pred = true)
        end
      elseif con isa OffsetEllipseConstraint
        if ids[1] == 1
          plot_ellipse_con!(con, p)
        else
          plot_ellipse_con!(con, p, pred = true)
        end
      elseif con isa LineSegmentConstraint
        if ids[1] == 1
          plot_line_segment_con!(con, p)
        end
      elseif con isa OffsetLineSegmentConstraint
        # This means the current step constraint
        if ids[1] == 1
          plot_line_segment_con!(con, p)
        end
      end
    end
    push!(his_x, x0[1])
    push!(his_y, x0[2])
    push!(his_x_f, x0[1] + l * cos(x0[3]))
    push!(his_y_f, x0[2] + l * sin(x0[3]))

    r = 1.0
    # circle!(his_x[end], his_y[end], r, p)
    # circle!(his_x_f[end], his_y_f[end], r, p)
    # scatter!(p, his_x, his_y, markersize = 2)
    # scatter!(p, his_x_f, his_y_f, markersize = 1, alpha = 0.8)
    # savefig(p, "pics/$(i)_haha.png")
    display(p)
    readline()
    # x0 = X0[2]
  end
end
