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

function generate_constraints(n, m, N, tf, xf; i::Int = 1, X0 = SA_F64[])
  cons = ConstraintList(n, m, N)

  dlm = readdlm("data.txt")
  for i = 1:N
    d = dlm[i, :]
    # @show d

    p = 2
    A = zeros(p, n + m)
    A[1, 1] = -d[1]
    A[2, 1] = d[1]
    A[1, 2] = 1.0
    A[2, 2] = -1.0
    A = SMatrix{p,m + n,Float64}(A)
    b = zeros(p)
    b[1] = -d[2]
    b[2] = d[3]
    b = SVector{p,Float64}(b)
    lin = LinearConstraint(n, m, A, b, Inequality())
    @show i
    # @show A
    # @show b
    # add_constraint!(cons, lin, i)

    forward_length = 4
    if (i <= N - forward_length)
      p = 2
      A = zeros(p, 2)
      b = zeros(p)

      d = dlm[i+forward_length, :]

      A[1, 1] = -d[1]
      A[2, 1] = d[1]
      A[1, 2] = 1.0
      A[2, 2] = -1.0
      A = SMatrix{p,2,Float64}(A)
      b[1] = -d[2]
      b[2] = d[3]
      b = SVector{p,Float64}(b)
      l = 2.99
      @show "=========="
      @show A
      @show b
      off_lin = OffsetLinearConstraint(n, m, A, b, Inequality(), l)
      # add_constraint!(cons, off_lin, i)
    end
  end

  ######## linear constraint
  p = 2
  A = zeros(p, n + m)
  A[1, 2] = 1.0
  A[2, 2] = -1.0
  A = SMatrix{p,m + n,Float64}(A)
  b = zeros(p)
  b[1] = 4.9
  b[2] = 4.9
  b = SVector{p,Float64}(b)
  lin = LinearConstraint(n, m, A, b, Inequality())
  # add_constraint!(cons, lin, 1:N)
  ######## linear constraint
  p = 1
  A = zeros(p, n + m)
  A[1, 2] = -1.0
  A = SMatrix{p,m + n,Float64}(A)
  b = zeros(p)
  b[1] = -2.75
  b = SVector{p,Float64}(b)
  lin = LinearConstraint(n, m, A, b, Inequality())
  # add_constraint!(cons, lin, 18:20)
  ######## linear constraint
  for k = 1:N
    p = 2
    A = zeros(p, n + m)
    A[1, 1] = -1.0
    A[2, 1] = 1.0
    A = SMatrix{p,m + n,Float64}(A)
    b = zeros(p)
    b[1] = -(0.5 * (k - 1) - 0.1)
    b[2] = 0.5 * (k - 1) + 0.1
    b = SVector{p,Float64}(b)
    lin = LinearConstraint(n, m, A, b, Inequality())
    # add_constraint!(cons, lin, k:k)
  end
  ######## linear constraint
  p = 1
  A = zeros(p, n + m)
  A[1, 2] = 1.0
  A = SMatrix{p,m + n,Float64}(A)
  b = zeros(p)
  b[1] = -2.75
  b = SVector{p,Float64}(b)
  lin = LinearConstraint(n, m, A, b, Inequality())
  # add_constraint!(cons, lin, 49:49)
  ######## bound constraint
  bnd_x_l = [Inf, Inf, Inf, -deg2rad(45), Inf, Inf]
  bnd_x_u = [Inf, Inf, Inf, deg2rad(45), Inf, Inf]
  bnd = BoundConstraint(n, m, x_min = bnd_x_l, x_max = bnd_x_u)
  add_constraint!(cons, bnd, 1:N)
  ######## front edge constraint
  p = 2
  # A [x_a, x_b
  #    y_a, y_b]
  # b [x_c, y_c]
  A = zeros(p, 2)
  b = zeros(p)
  A[1, 2] = 1.0
  A[2, 2] = -1.0
  b[1] = 3.9
  b[2] = 3.9
  l = 2.99
  off_lin = OffsetLinearConstraint(n, m, A, b, Inequality(), l)
  add_constraint!(cons, off_lin, 1:N)
  ######## linear constraint
  p = 1
  A = zeros(p, 2)
  b = zeros(p)
  A[1, 2] = -1.0
  b[1] = -2.75
  l = 2.99
  off_lin = OffsetLinearConstraint(n, m, A, b, Inequality(), l)
  add_constraint!(cons, off_lin, 10:14)
  p = 1
  A = zeros(p, 2)
  b = zeros(p)
  A[1, 2] = 1.0
  b[1] = -2.75
  l = 2.99
  off_lin = OffsetLinearConstraint(n, m, A, b, Inequality(), l)
  add_constraint!(cons, off_lin, 49:49)

  cons
end
