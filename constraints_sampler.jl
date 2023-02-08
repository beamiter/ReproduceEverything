using DelimitedFiles, CSV, DataFrames

function revise_id(
  line_segments_x::Vector{T},
  line_segments_y::Vector{T},
  id::Int,
  x0::Float64,
  y0::Float64,
) where {T}
  x_prev, y_prev = line_segments_x[id-1], line_segments_y[id-1]
  x_cur, y_cur = line_segments_x[id], line_segments_y[id]
  x_next, y_next = line_segments_x[id+1], line_segments_y[id+1]
  x0_vec = (x0 - x_cur, y0 - y_cur)
  prev_vec = (x_prev - x_cur, y_prev - y_cur)
  next_vec = (x_next - x_cur, y_next - y_cur)
  cosine1 = dot(x0_vec, prev_vec) / (prev_vec[1]^2 + prev_vec[2]^2)
  cosine2 = dot(x0_vec, next_vec) / (next_vec[1]^2 + next_vec[2]^2)
  if cosine1 > cosine2
    id = id - 1
  end
  id
end

function get_line_segments_points(
  line_segments_x::Vector{T},
  line_segments_y::Vector{T},
  X,
  ;
  l = 2.0,
) where {T}
  @assert length(line_segments_y) == length(line_segments_x)
  seg_inds = map(X) do x
    dis = []
    dis_l = []
    x0, y0, θ = x[1:3]
    xl = x0 + l * cos(θ)
    yl = y0 + l * sin(θ)
    for i = 1:(length(line_segments_x)-1)
      x1 = line_segments_x[i]
      y1 = line_segments_y[i]
      push!(dis, (x1 - x0)^2 + (y1 - y0)^2)
      push!(dis_l, (x1 - xl)^2 + (y1 - yl)^2)
    end
    argmin(dis), argmin(dis_l)
  end
  line_segments_points = []
  line_segments_points_l = []
  for (i, x) in enumerate(X)
    x0, y0, θ = x[1:3]
    xl = x0 + l * cos(θ)
    yl = y0 + l * sin(θ)
    id, id_l = seg_inds[i]

    if id != 1 && id != length(X)
      id = revise_id(line_segments_x, line_segments_y, id, x0, y0)
    end
    x_1, y_1 = line_segments_x[id], line_segments_y[id]
    x_2, y_2 = line_segments_x[id+1], line_segments_y[id+1]
    len = hypot(x_1 - x_2, y_1 - y_2)
    push!(line_segments_points, [x_1, y_1, x_2, y_2, len])

    if id_l != 1 && id_l != length(X)
      id_l = revise_id(line_segments_x, line_segments_y, id_l, xl, yl)
    end
    x_1, y_1 = line_segments_x[id_l], line_segments_y[id_l]
    x_2, y_2 = line_segments_x[id_l+1], line_segments_y[id_l+1]
    len = hypot(x_1 - x_2, y_1 - y_2)
    push!(line_segments_points_l, [x_1, y_1, x_2, y_2, len])
  end
  line_segments_points, line_segments_points_l
end

function generate_constraints(n, m, N, tf, xf; i::Int = 1, X0 = SA_F64[], warm_start::Bool = false)
  cons = ConstraintList(n, m, N)

  dlm = readdlm("1666342588129.806885.txt")
  dlm = dlm[2:size(dlm)[1], :]
  for i = 1:N
    d = dlm[i, :]
    # @show d

    xc = SA[d[4], d[6]]
    yc = SA[d[5], d[7]]
    r = SA[1.1, 1.1]
    cir = CircleConstraint(n, xc, yc, r)
    if !warm_start
      add_constraint!(cons, cir, i)
    end

    forward_length = 4
    if (i <= N - forward_length)
      p = 2
      A = zeros(p, 2)
      b = zeros(p)

      d = dlm[i+forward_length, :]

      xc = SA[d[4], d[6]]
      yc = SA[d[5], d[7]]
      r = SA[1.1, 1.1]
      cir = CircleConstraint(n, xc, yc, r)
      if !warm_start
        add_constraint!(cons, cir, i)
      end
    end
  end

  ######## bound constraint
  bnd_x_l = [Inf, Inf, Inf, -deg2rad(5), Inf]
  bnd_x_u = [Inf, Inf, Inf, deg2rad(5), Inf]
  bnd = BoundConstraint(n, m, x_min = bnd_x_l, x_max = bnd_x_u)
  # add_constraint!(cons, bnd, 1:N)

  # May no need to add goal constraint for all cases.
  # add_constraint!(cons, GoalConstraint(xf), N)

  cons
end
