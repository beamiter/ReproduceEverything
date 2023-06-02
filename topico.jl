### A Pluto.jl notebook ###
# v0.19.26

using Markdown
using InteractiveUtils

# ╔═╡ 8a878435-2c85-464b-b901-f148a2ff4bc5
# Variable	Type	Size
# State_start	double	(m x 3)
# Waypoints	double	(m x 5 x n)
# V_max	double	(m x n)
# V_min	double	(m x n)
# A_max	double	(m x n)
# A_min	double	(m x n)
# J_max	double	(m x n)
# J_min	double	(m x n)
# A_global	double	(m x 1)
# b_sync_V	bool	(m x n)
# b_sync_A	bool	(m x n)
# b_sync_J	bool	(m x n)
# b_sync_W	bool	(m x n)
# b_rotate	bool	(n-1 x n)
# b_hard_vel_limit	bool	(m x n)
# b_catch_up	bool	(m x n)
# direction	int8	(m x n)
# ts_rollout	double	(1 x 1)
# J_setp_struct	struct	(m x 1)
# solution_out	int32	(m x n)
# T_waypoints	double	(m x n)
# P	double	(m x ?)
# V	double	(m x ?)
# A	double	(m x ?)
# J	double	(m x ?)
# t	double	(m x ?)

# ╔═╡ 211dad3a-0125-4a06-9a42-35aa11016e1b
State_start = [
	0 0.5 0
    0 0.5 0
	0 0.5 0
]

# ╔═╡ f85c0d47-6231-4699-beba-9089d8410a68
Waypoints = [
	0 0.5 0 0 0
    3 0.5 0 0 0
	0 0.5 0 0 0;;;
	3 0.5 0 0 0
	3 0.5 0 0 0
	0 -0.5 0 0 0;;;	
]

# ╔═╡ 073be888-4a27-48ff-8247-9ee371e2cfd7
V_max = [
	1 1
    1 1
	1 1
]

# ╔═╡ 228fcb7c-4143-48e9-845c-caa5856fc64f
V_min = [
	-1 -1
    -1 -1
	-1 -1
]

# ╔═╡ eba5b675-e717-47bf-b0c8-ac4562180a1a
A_max = [
	0.5 0.5
	0.5 0.5
	0.5 0.5
]

# ╔═╡ 559b0ab8-7e30-4a1d-85ba-969b0f799156
A_min = [
	-0.5 -0.5
	-0.5 -0.5
	-0.5 -0.5
]

# ╔═╡ 2dd3bc04-4d16-48d2-968f-373005d519b5
J_max = [
	1 1
	1 1
	1 1
]

# ╔═╡ a289869d-7340-4e5e-94bf-00f1861195d3
J_min = [
	-1 -1
	-1 -1
	-1 -1
]

# ╔═╡ ff87a0b7-9768-4108-8a12-27dd4026cd69
A_global = [0; 0; 0;;]

# ╔═╡ 5153ccc6-5f33-480d-ad07-5b2ca86d56d5
num_axes = size(Waypoints)[1]

# ╔═╡ 3f41b321-7d24-42ff-baf0-0a10f3bb5002
num_waypoints = size(Waypoints)[3]

# ╔═╡ a7490f77-abaa-4bcd-9129-3c0bede834c3
b_sync_V = fill(true, num_axes, num_waypoints)

# ╔═╡ 68670321-c121-41c8-937a-4de2af9b5e41
b_sync_A = fill(true, num_axes, num_waypoints)

# ╔═╡ 975d61be-30c0-400f-8615-d4c5d2fa3856
b_sync_J = fill(false, num_axes, num_waypoints)

# ╔═╡ 1f845c02-9f36-44c5-bbf3-8070d68a6c67
b_sync_W = fill(false, num_axes, num_waypoints)

# ╔═╡ dea983af-9bb6-4ebf-aaf5-c7cad808c69d
b_rotate = fill(false, num_axes-1, num_waypoints)

# ╔═╡ c107843a-ebec-4cd0-abf1-8befd103f442
b_hard_V_lim = fill(false, num_axes, num_waypoints)

# ╔═╡ 158fa80b-1bc4-4874-8689-9b5dcfac3d3d
b_catch_up = fill(true, num_axes, num_waypoints)

# ╔═╡ 7569bd9d-5fb5-4618-8ca7-ccdc970c48ef
direction = zeros(Int8, num_axes, num_waypoints)

# ╔═╡ 870458e3-95f6-4ca0-a106-28396e3ae85d
ts_rollout = 0.01

# ╔═╡ 14132a80-2af1-4053-b648-9ac068f45f1b
function
	compensate_global!(State_in,A_global,A_max_in,A_min_in)
	State_in[2] += A_global
	A_max_in .+= A_global
	A_min_in .+= A_global
end

# ╔═╡ e83fb7ce-acbc-44d7-b6a6-a31e19409bcd
function evolve_waypoints!(Waypoints,T)
	num_waypoints = size(Waypoints)[1]
	for index_waypoint = 1:num_waypoints
		Waypoints[index_waypoint]
	end
end

# ╔═╡ c9c907bd-846d-4c03-9bf9-8c069726b6ab
function topico(State_start,Waypoints,V_max_in,V_min_in,A_max_in,A_min_in,J_max_in,J_min_in,A_global,b_sync_V_in,b_sync_A_in,b_sync_J_in,b_sync_W_in,b_rotate_in,b_hard_V_lim_in,b_catch_up_in,direction_in,ts_rollout)
	num_axes = length(State_start) - 2
	num_waypoints = size(Waypoints)[1]

	t_setp = zeros(Float64, num_axes, num_waypoints)

	J_setp = zeros(Float64, num_axes, num_waypoints)

	T_waypoints = zeros(Float64, num_axes, num_waypoints)
	solution_out = -ones(Int, num_axes, num_waypoints)

	# check inputs, check feasibility

	compensate_global!(State_start,A_global,A_max_in,A_min_in)

	P_curr, V_curr, A_curr = State_start

	for index_waypoint = 1:num_waypoints
		@show "Generating trajectory for waypoint "
		@show Waypoints[index_waypoint]
	end
end

# ╔═╡ Cell order:
# ╠═8a878435-2c85-464b-b901-f148a2ff4bc5
# ╠═211dad3a-0125-4a06-9a42-35aa11016e1b
# ╠═f85c0d47-6231-4699-beba-9089d8410a68
# ╠═073be888-4a27-48ff-8247-9ee371e2cfd7
# ╠═228fcb7c-4143-48e9-845c-caa5856fc64f
# ╠═eba5b675-e717-47bf-b0c8-ac4562180a1a
# ╠═559b0ab8-7e30-4a1d-85ba-969b0f799156
# ╠═2dd3bc04-4d16-48d2-968f-373005d519b5
# ╠═a289869d-7340-4e5e-94bf-00f1861195d3
# ╠═ff87a0b7-9768-4108-8a12-27dd4026cd69
# ╠═5153ccc6-5f33-480d-ad07-5b2ca86d56d5
# ╠═3f41b321-7d24-42ff-baf0-0a10f3bb5002
# ╠═a7490f77-abaa-4bcd-9129-3c0bede834c3
# ╠═68670321-c121-41c8-937a-4de2af9b5e41
# ╠═975d61be-30c0-400f-8615-d4c5d2fa3856
# ╠═1f845c02-9f36-44c5-bbf3-8070d68a6c67
# ╠═dea983af-9bb6-4ebf-aaf5-c7cad808c69d
# ╠═c107843a-ebec-4cd0-abf1-8befd103f442
# ╠═158fa80b-1bc4-4874-8689-9b5dcfac3d3d
# ╠═7569bd9d-5fb5-4618-8ca7-ccdc970c48ef
# ╠═870458e3-95f6-4ca0-a106-28396e3ae85d
# ╠═14132a80-2af1-4053-b648-9ac068f45f1b
# ╠═e83fb7ce-acbc-44d7-b6a6-a31e19409bcd
# ╠═c9c907bd-846d-4c03-9bf9-8c069726b6ab
