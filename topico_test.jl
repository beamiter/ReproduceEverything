### A Pluto.jl notebook ###
# v0.19.26

using Markdown
using InteractiveUtils

# ╔═╡ 9daeb00b-f81d-48aa-8dff-91c9f27fb0d8
using MLStyle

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

# ╔═╡ 368ac542-3b37-48e6-9771-8d938594177e
const condlut = [
    11,
    0,
    0,
    7,
    19,
    0,
    3,
    0,
    27,
    15,
    23,
    31,
    10,
    0,
    0,
    6,
    18,
    0,
    2,
    0,
    26,
    14,
    22,
    30,
    9,
    0,
    0,
    5,
    17,
    0,
    1,
    0,
    25,
    13,
    21,
    29,
    12,
    0,
    0,
    8,
    20,
    0,
    4,
    0,
    28,
    16,
    24,
    32,
]

# ╔═╡ 1593f104-ba2a-4fe6-b230-c3b8c3111b4c
begin
    caselut = Matrix{Any}(undef, 7, 32)
    caselut[1, 1] = Array{Int}([0000, 0104, 0108, 0112, 0113, 0115, 0116])
    caselut[1, 2] = Array{Int}([0000, 0107, 0110, 0112, 0114, 0115, 0116])
    caselut[1, 3] = Array{Int}([0000, 0112, 0115, 0116])
    caselut[1, 4] =
        Array{Int}([0000, 0102, 0104, 0105, 0106, 0107, 0108, 0110, 0112, 0113, 0114, 0115, 0116])
    caselut[1, 5] = Array{Int}([0000, 0108, 0109, 0111, 0113, 0115, 0116])
    caselut[1, 6] = Array{Int}([0000, 0103, 0107, 0111, 0114, 0115, 0116])
    caselut[1, 7] = Array{Int}([0000, 0111, 0115, 0116])
    caselut[1, 8] =
        Array{Int}([0000, 0101, 0103, 0105, 0106, 0107, 0108, 0109, 0111, 0113, 0114, 0115, 0116])
    caselut[1, 9] = Array{Int}([0000, 0108, 0113, 0115, 0116])
    caselut[1, 10] = Array{Int}([0000, 0107, 0114, 0115, 0116])
    caselut[1, 11] = Array{Int}([0000, 0115, 0116])
    caselut[1, 12] = Array{Int}([0000, 0105, 0106, 0107, 0108, 0113, 0114, 0115, 0116])
    caselut[1, 13] = Array{Int}([0000, 0104, 0108, 0109, 0111, 0112, 0113, 0115, 0116])
    caselut[1, 14] = Array{Int}([0000, 0103, 0107, 0110, 0111, 0112, 0114, 0115, 0116])
    caselut[1, 15] = Array{Int}([0000, 0111, 0112, 0115, 0116])
    caselut[1, 16] = Array{Int}([
        0000,
        0101,
        0102,
        0103,
        0104,
        0105,
        0106,
        0107,
        0108,
        0109,
        0110,
        0111,
        0112,
        0113,
        0114,
        0115,
        0116,
    ])
    caselut[1, 17] = Array{Int}([0000, 0108, 0116, 1101, 1103, 1105, 1107])
    caselut[1, 18] = Array{Int}([0000, 0114, 0116, 1107])
    caselut[1, 19] = Array{Int}([0000, 0116, 1107])
    caselut[1, 20] = Array{Int}([0000, 0106, 0108, 0114, 0116, 1101, 1103, 1105, 1107])
    caselut[1, 21] = Array{Int}([0000, 0104, 0108, 0112, 0116, 1101, 1103, 1105, 1107])
    caselut[1, 22] = Array{Int}([0000, 0110, 0112, 0114, 0116, 1107])
    caselut[1, 23] = Array{Int}([0000, 0112, 0116, 1107])
    caselut[1, 24] =
        Array{Int}([0000, 0102, 0104, 0106, 0108, 0110, 0112, 0114, 0116, 1101, 1103, 1105, 1107])
    caselut[1, 25] = Array{Int}([0000, 0113, 0115, 1108])
    caselut[1, 26] = Array{Int}([0000, 0107, 0115, 1102, 1104, 1106, 1108])
    caselut[1, 27] = Array{Int}([0000, 0115, 1108])
    caselut[1, 28] = Array{Int}([0000, 0105, 0107, 0113, 0115, 1102, 1104, 1106, 1108])
    caselut[1, 29] = Array{Int}([0000, 0109, 0111, 0113, 0115, 1108])
    caselut[1, 30] = Array{Int}([0000, 0103, 0107, 0111, 0115, 1102, 1104, 1106, 1108])
    caselut[1, 31] = Array{Int}([0000, 0111, 0115, 1108])
    caselut[1, 32] =
        Array{Int}([0000, 0101, 0103, 0105, 0107, 0109, 0111, 0113, 0115, 1102, 1104, 1106, 1108])
    caselut[2, 1] = Array{Int}([0000, 0202, 0204, 0217, 0218, 0220, 0227, 0229, 0231])
    caselut[2, 2] = Array{Int}([0000, 0201, 0215, 0217, 0218, 0220, 0222, 0228, 0231])
    caselut[2, 3] = Array{Int}([0000, 0217, 0218, 0220, 0231])
    caselut[2, 4] = Array{Int}([
        0000,
        0201,
        0202,
        0204,
        0206,
        0211,
        0212,
        0213,
        0215,
        0217,
        0218,
        0220,
        0222,
        0227,
        0228,
        0229,
        0231,
    ])
    caselut[2, 5] = Array{Int}([0000, 0202, 0216, 0217, 0218, 0219, 0221, 0227, 0232])
    caselut[2, 6] = Array{Int}([0000, 0201, 0203, 0217, 0218, 0219, 0228, 0230, 0232])
    caselut[2, 7] = Array{Int}([0000, 0217, 0218, 0219, 0232])
    caselut[2, 8] = Array{Int}([
        0000,
        0201,
        0202,
        0203,
        0205,
        0211,
        0212,
        0214,
        0216,
        0217,
        0218,
        0219,
        0221,
        0227,
        0228,
        0230,
        0232,
    ])
    caselut[2, 9] = Array{Int}([0000, 0202, 0217, 0218, 0227])
    caselut[2, 10] = Array{Int}([0000, 0201, 0217, 0218, 0228])
    caselut[2, 11] = Array{Int}([0000, 0217, 0218])
    caselut[2, 12] = Array{Int}([0000, 0201, 0202, 0211, 0212, 0217, 0218, 0227, 0228])
    caselut[2, 13] = Array{Int}([
        0000,
        0202,
        0204,
        0210,
        0216,
        0217,
        0218,
        0219,
        0220,
        0221,
        0223,
        0225,
        0226,
        0227,
        0229,
        0231,
        0232,
    ])
    caselut[2, 14] = Array{Int}([
        0000,
        0201,
        0203,
        0209,
        0215,
        0217,
        0218,
        0219,
        0220,
        0222,
        0224,
        0225,
        0226,
        0228,
        0230,
        0231,
        0232,
    ])
    caselut[2, 15] = Array{Int}([0000, 0217, 0218, 0219, 0220, 0225, 0226, 0231, 0232])
    caselut[2, 16] = Array{Int}([
        0000,
        0201,
        0202,
        0203,
        0204,
        0205,
        0206,
        0207,
        0208,
        0209,
        0210,
        0211,
        0212,
        0213,
        0214,
        0215,
        0216,
        0217,
        0218,
        0219,
        0220,
        0221,
        0222,
        0223,
        0224,
        0225,
        0226,
        0227,
        0228,
        0229,
        0230,
        0231,
        0232,
    ])
    caselut[2, 17] =
        Array{Int}([0000, 0202, 0216, 0218, 0232, 1201, 1203, 1205, 1207, 1209, 1211, 1213, 1215])
    caselut[2, 18] = Array{Int}([0000, 0218, 0228, 0230, 0232, 1209, 1215])
    caselut[2, 19] = Array{Int}([0000, 0218, 0232, 1209, 1215])
    caselut[2, 20] = Array{Int}([
        0000,
        0202,
        0212,
        0214,
        0216,
        0218,
        0228,
        0230,
        0232,
        1201,
        1203,
        1205,
        1207,
        1209,
        1211,
        1213,
        1215,
    ])
    caselut[2, 21] = Array{Int}([
        0000,
        0202,
        0204,
        0210,
        0216,
        0218,
        0220,
        0226,
        0232,
        1201,
        1203,
        1205,
        1207,
        1209,
        1211,
        1213,
        1215,
    ])
    caselut[2, 22] = Array{Int}([0000, 0218, 0220, 0222, 0224, 0226, 0228, 0230, 0232, 1209, 1215])
    caselut[2, 23] = Array{Int}([0000, 0218, 0220, 0226, 0232, 1209, 1215])
    caselut[2, 24] = Array{Int}([
        0000,
        0202,
        0204,
        0206,
        0208,
        0210,
        0212,
        0214,
        0216,
        0218,
        0220,
        0222,
        0224,
        0226,
        0228,
        0230,
        0232,
        1201,
        1203,
        1205,
        1207,
        1209,
        1211,
        1213,
        1215,
    ])
    caselut[2, 25] = Array{Int}([0000, 0217, 0227, 0229, 0231, 1210, 1216])
    caselut[2, 26] =
        Array{Int}([0000, 0201, 0215, 0217, 0231, 1202, 1204, 1206, 1208, 1210, 1212, 1214, 1216])
    caselut[2, 27] = Array{Int}([0000, 0217, 0231, 1210, 1216])
    caselut[2, 28] = Array{Int}([
        0000,
        0201,
        0211,
        0213,
        0215,
        0217,
        0227,
        0229,
        0231,
        1202,
        1204,
        1206,
        1208,
        1210,
        1212,
        1214,
        1216,
    ])
    caselut[2, 29] = Array{Int}([0000, 0217, 0219, 0221, 0223, 0225, 0227, 0229, 0231, 1210, 1216])
    caselut[2, 30] = Array{Int}([
        0000,
        0201,
        0203,
        0209,
        0215,
        0217,
        0219,
        0225,
        0231,
        1202,
        1204,
        1206,
        1208,
        1210,
        1212,
        1214,
        1216,
    ])
    caselut[2, 31] = Array{Int}([0000, 0217, 0219, 0225, 0231, 1210, 1216])
    caselut[2, 32] = Array{Int}([
        0000,
        0201,
        0203,
        0205,
        0207,
        0209,
        0211,
        0213,
        0215,
        0217,
        0219,
        0221,
        0223,
        0225,
        0227,
        0229,
        0231,
        1202,
        1204,
        1206,
        1208,
        1210,
        1212,
        1214,
        1216,
    ])
    caselut[3, 1] = Array{Int}([0000, 0302, 0304, 0310, 0311, 0312, 0314, 0320])
    caselut[3, 2] = Array{Int}([0000, 0301, 0311, 0312, 0314, 0316, 0318, 0320])
    caselut[3, 3] = Array{Int}([0000, 0311, 0312, 0314, 0320])
    caselut[3, 4] =
        Array{Int}([0000, 0301, 0302, 0306, 0304, 0308, 0310, 0311, 0312, 0314, 0316, 0318, 0320])
    caselut[3, 5] = Array{Int}([0000, 0302, 0311, 0312, 0313, 0315, 0317, 0319])
    caselut[3, 6] = Array{Int}([0000, 0301, 0303, 0309, 0311, 0312, 0313, 0319])
    caselut[3, 7] = Array{Int}([0000, 0311, 0312, 0313, 0319])
    caselut[3, 8] =
        Array{Int}([0000, 0301, 0302, 0303, 0305, 0307, 0309, 0311, 0312, 0313, 0315, 0317, 0319])
    caselut[3, 9] = Array{Int}([0000, 0302, 0311, 0312])
    caselut[3, 10] = Array{Int}([0000, 0301, 0311, 0312])
    caselut[3, 11] = Array{Int}([0000, 0311, 0312])
    caselut[3, 12] = Array{Int}([0000, 0301, 0302, 0311, 0312])
    caselut[3, 13] =
        Array{Int}([0000, 0302, 0304, 0310, 0311, 0312, 0313, 0314, 0315, 0317, 0319, 0320])
    caselut[3, 14] =
        Array{Int}([0000, 0301, 0303, 0309, 0311, 0312, 0313, 0314, 0316, 0318, 0319, 0320])
    caselut[3, 15] = Array{Int}([0000, 0311, 0312, 0313, 0314, 0319, 0320])
    caselut[3, 16] = Array{Int}([
        0000,
        0301,
        0302,
        0303,
        0304,
        0305,
        0306,
        0307,
        0308,
        0309,
        0310,
        0311,
        0312,
        0313,
        0314,
        0315,
        0316,
        0317,
        0318,
        0319,
        0320,
    ])
    caselut[3, 17] = Array{Int}([0000, 0302, 0310, 0312, 0320, 1301, 1303])
    caselut[3, 18] = Array{Int}([0000, 0312, 0318, 0320, 1303])
    caselut[3, 19] = Array{Int}([0000, 0312, 0320, 1303])
    caselut[3, 20] = Array{Int}([0000, 0302, 0308, 0310, 0312, 0318, 0320, 1301, 1303])
    caselut[3, 21] = Array{Int}([0000, 0302, 0304, 0310, 0312, 0314, 0320, 1301, 1303])
    caselut[3, 22] = Array{Int}([0000, 0312, 0314, 0318, 0320, 1303])
    caselut[3, 23] = Array{Int}([0000, 0312, 0314, 0320, 1303])
    caselut[3, 24] = Array{Int}([0000, 0302, 0304, 0308, 0310, 0312, 0314, 0318, 0320, 1301, 1303])
    caselut[3, 25] = Array{Int}([0000, 0311, 0317, 0319, 1304])
    caselut[3, 26] = Array{Int}([0000, 0301, 0309, 0311, 0319, 1302, 1304])
    caselut[3, 27] = Array{Int}([0000, 0311, 0319, 1304])
    caselut[3, 28] = Array{Int}([0000, 0301, 0307, 0309, 0311, 0317, 0319, 1302, 1304])
    caselut[3, 29] = Array{Int}([0000, 0311, 0313, 0317, 0319, 1304])
    caselut[3, 30] = Array{Int}([0000, 0301, 0303, 0309, 0311, 0313, 0319, 1302, 1304])
    caselut[3, 31] = Array{Int}([0000, 0311, 0313, 0319, 1304])
    caselut[3, 32] = Array{Int}([0000, 0301, 0303, 0307, 0309, 0311, 0313, 0317, 0319, 1302, 1304])
    caselut[4, 1] = Array{Int}([0000, 0402, 0403, 0404])
    caselut[4, 2] = Array{Int}([0000, 0401, 0403, 0404])
    caselut[4, 3] = Array{Int}([0000, 0403, 0404])
    caselut[4, 4] = Array{Int}([0000, 0401, 0402, 0403, 0404])
    caselut[4, 5] = Array{Int}([0000, 0402, 0403, 0404])
    caselut[4, 6] = Array{Int}([0000, 0401, 0403, 0404])
    caselut[4, 7] = Array{Int}([0000, 0403, 0404])
    caselut[4, 8] = Array{Int}([0000, 0401, 0402, 0403, 0404])
    caselut[4, 9] = Array{Int}([0000, 0402, 0403, 0404])
    caselut[4, 10] = Array{Int}([0000, 0401, 0403, 0404])
    caselut[4, 11] = Array{Int}([0000, 0403, 0404])
    caselut[4, 12] = Array{Int}([0000, 0401, 0402, 0403, 0404])
    caselut[4, 13] = Array{Int}([0000, 0402, 0403, 0404])
    caselut[4, 14] = Array{Int}([0000, 0401, 0403, 0404])
    caselut[4, 15] = Array{Int}([0000, 0403, 0404])
    caselut[4, 16] = Array{Int}([0000, 0401, 0402, 0403, 0404])
    caselut[4, 17] = Array{Int}([0000, 0402, 0404])
    caselut[4, 18] = Array{Int}([0000, 0404])
    caselut[4, 19] = Array{Int}([0000, 0404])
    caselut[4, 20] = Array{Int}([0000, 0402, 0404])
    caselut[4, 21] = Array{Int}([0000, 0402, 0404])
    caselut[4, 22] = Array{Int}([0000, 0404])
    caselut[4, 23] = Array{Int}([0000, 0404])
    caselut[4, 24] = Array{Int}([0000, 0402, 0404])
    caselut[4, 25] = Array{Int}([0000, 0403])
    caselut[4, 26] = Array{Int}([0000, 0401, 0403])
    caselut[4, 27] = Array{Int}([0000, 0403])
    caselut[4, 28] = Array{Int}([0000, 0401, 0403])
    caselut[4, 29] = Array{Int}([0000, 0403])
    caselut[4, 30] = Array{Int}([0000, 0401, 0403])
    caselut[4, 31] = Array{Int}([0000, 0403])
    caselut[4, 32] = Array{Int}([0000, 0401, 0403])
    caselut[5, 1] = Array{Int}([0000, 0501, 0502, 0505])
    caselut[5, 2] = Array{Int}([0000, 0501, 0502, 0503, 0505])
    caselut[5, 3] = Array{Int}([0000, 0501, 0502, 0505])
    caselut[5, 4] = Array{Int}([0000, 0501, 0502, 0503, 0505])
    caselut[5, 5] = Array{Int}([0000, 0501, 0502, 0504, 0506])
    caselut[5, 6] = Array{Int}([0000, 0501, 0502, 0506])
    caselut[5, 7] = Array{Int}([0000, 0501, 0502, 0506])
    caselut[5, 8] = Array{Int}([0000, 0501, 0502, 0504, 0506])
    caselut[5, 9] = Array{Int}([0000, 0501, 0502])
    caselut[5, 10] = Array{Int}([0000, 0501, 0502])
    caselut[5, 11] = Array{Int}([0000, 0501, 0502])
    caselut[5, 12] = Array{Int}([0000, 0501, 0502])
    caselut[5, 13] = Array{Int}([0000, 0501, 0502, 0504, 0505, 0506])
    caselut[5, 14] = Array{Int}([0000, 0501, 0502, 0503, 0505, 0506])
    caselut[5, 15] = Array{Int}([0000, 0501, 0502, 0505, 0506])
    caselut[5, 16] = Array{Int}([0000, 0501, 0502, 0503, 0504, 0505, 0506])
    caselut[5, 17] = Array{Int}([0000, 0502, 0504, 0506])
    caselut[5, 18] = Array{Int}([0000, 0502, 0506])
    caselut[5, 19] = Array{Int}([0000, 0502, 0506])
    caselut[5, 20] = Array{Int}([0000, 0502, 0504, 0506])
    caselut[5, 21] = Array{Int}([0000, 0502, 0504, 0506])
    caselut[5, 22] = Array{Int}([0000, 0502, 0506])
    caselut[5, 23] = Array{Int}([0000, 0502, 0506])
    caselut[5, 24] = Array{Int}([0000, 0502, 0504, 0506])
    caselut[5, 25] = Array{Int}([0000, 0501, 0505])
    caselut[5, 26] = Array{Int}([0000, 0501, 0503, 0505])
    caselut[5, 27] = Array{Int}([0000, 0501, 0505])
    caselut[5, 28] = Array{Int}([0000, 0501, 0503, 0505])
    caselut[5, 29] = Array{Int}([0000, 0501, 0505])
    caselut[5, 30] = Array{Int}([0000, 0501, 0503, 0505])
    caselut[5, 31] = Array{Int}([0000, 0501, 0505])
    caselut[5, 32] = Array{Int}([0000, 0501, 0503, 0505])
    caselut[6, 1] = Array{Int}([0000, 0601, 0602, 0604, 0606, 0607, 0608])
    caselut[6, 2] = Array{Int}([0000, 0601, 0602, 0603, 0605, 0607, 0608])
    caselut[6, 3] = Array{Int}([0000, 0601, 0602, 0607, 0608])
    caselut[6, 4] = Array{Int}([0000, 0601, 0602, 0603, 0604, 0605, 0606, 0607, 0608])
    caselut[6, 5] = Array{Int}([0000, 0601, 0602, 0604, 0606, 0607, 0608])
    caselut[6, 6] = Array{Int}([0000, 0601, 0602, 0603, 0605, 0607, 0608])
    caselut[6, 7] = Array{Int}([0000, 0601, 0602, 0607, 0608])
    caselut[6, 8] = Array{Int}([0000, 0601, 0602, 0603, 0604, 0605, 0606, 0607, 0608])
    caselut[6, 9] = Array{Int}([0000, 0601, 0602, 0604, 0606, 0607, 0608])
    caselut[6, 10] = Array{Int}([0000, 0601, 0602, 0603, 0605, 0607, 0608])
    caselut[6, 11] = Array{Int}([0000, 0601, 0602, 0607, 0608])
    caselut[6, 12] = Array{Int}([0000, 0601, 0602, 0603, 0604, 0605, 0606, 0607, 0608])
    caselut[6, 13] = Array{Int}([0000, 0601, 0602, 0604, 0606, 0607, 0608])
    caselut[6, 14] = Array{Int}([0000, 0601, 0602, 0603, 0605, 0607, 0608])
    caselut[6, 15] = Array{Int}([0000, 0601, 0602, 0607, 0608])
    caselut[6, 16] = Array{Int}([0000, 0601, 0602, 0603, 0604, 0605, 0606, 0607, 0608])
    caselut[6, 17] = Array{Int}([0000, 0602, 0604, 0606, 0608])
    caselut[6, 18] = Array{Int}([0000, 0602, 0608])
    caselut[6, 19] = Array{Int}([0000, 0602, 0608])
    caselut[6, 20] = Array{Int}([0000, 0602, 0604, 0606, 0608])
    caselut[6, 21] = Array{Int}([0000, 0602, 0604, 0606, 0608])
    caselut[6, 22] = Array{Int}([0000, 0602, 0608])
    caselut[6, 23] = Array{Int}([0000, 0602, 0608])
    caselut[6, 24] = Array{Int}([0000, 0602, 0604, 0606, 0608])
    caselut[6, 25] = Array{Int}([0000, 0601, 0607])
    caselut[6, 26] = Array{Int}([0000, 0601, 0603, 0605, 0607])
    caselut[6, 27] = Array{Int}([0000, 0601, 0607])
    caselut[6, 28] = Array{Int}([0000, 0601, 0603, 0605, 0607])
    caselut[6, 29] = Array{Int}([0000, 0601, 0607])
    caselut[6, 30] = Array{Int}([0000, 0601, 0603, 0605, 0607])
    caselut[6, 31] = Array{Int}([0000, 0601, 0607])
    caselut[6, 32] = Array{Int}([0000, 0601, 0603, 0605, 0607])
    caselut[7, 1] = Array{Int}([0000, 0701, 0702, 0704, 0706, 0708, 0710, 0712])
    caselut[7, 2] = Array{Int}([0000, 0701, 0702, 0703, 0710, 0712])
    caselut[7, 3] = Array{Int}([0000, 0701, 0702, 0710, 0712])
    caselut[7, 4] = Array{Int}([0000, 0701, 0702, 0703, 0704, 0706, 0708, 0710, 0712])
    caselut[7, 5] = Array{Int}([0000, 0701, 0702, 0704, 0709, 0711])
    caselut[7, 6] = Array{Int}([0000, 0701, 0702, 0703, 0705, 0707, 0709, 0711])
    caselut[7, 7] = Array{Int}([0000, 0701, 0702, 0709, 0711])
    caselut[7, 8] = Array{Int}([0000, 0701, 0702, 0703, 0704, 0705, 0707, 0709, 0711])
    caselut[7, 9] = Array{Int}([0000, 0701, 0702, 0704])
    caselut[7, 10] = Array{Int}([0000, 0701, 0702, 0703])
    caselut[7, 11] = Array{Int}([0000, 0701, 0702])
    caselut[7, 12] = Array{Int}([0000, 0701, 0702, 0703, 0704])
    caselut[7, 13] = Array{Int}([0000, 0701, 0702, 0704, 0706, 0708, 0709, 0710, 0711, 0712])
    caselut[7, 14] = Array{Int}([0000, 0701, 0702, 0703, 0705, 0707, 0709, 0710, 0711, 0712])
    caselut[7, 15] = Array{Int}([0000, 0701, 0702, 0709, 0710, 0711, 0712])
    caselut[7, 16] =
        Array{Int}([0000, 0701, 0702, 0703, 0704, 0705, 0706, 0707, 0708, 0709, 0710, 0711, 0712])
    caselut[7, 17] = Array{Int}([0000, 0702, 0704, 0706, 0710, 1701, 1703])
    caselut[7, 18] = Array{Int}([0000, 0702, 0710, 1703])
    caselut[7, 19] = Array{Int}([0000, 0702, 0710, 1703])
    caselut[7, 20] = Array{Int}([0000, 0702, 0704, 0706, 0710, 1701, 1703])
    caselut[7, 21] = Array{Int}([0000, 0702, 0704, 0706, 0708, 0710, 0712, 1701, 1703])
    caselut[7, 22] = Array{Int}([0000, 0702, 0710, 0712, 1703])
    caselut[7, 23] = Array{Int}([0000, 0702, 0710, 0712, 1703])
    caselut[7, 24] = Array{Int}([0000, 0702, 0704, 0706, 0708, 0710, 0712, 1701, 1703])
    caselut[7, 25] = Array{Int}([0000, 0701, 0709, 1704])
    caselut[7, 26] = Array{Int}([0000, 0701, 0703, 0705, 0709, 1702, 1704])
    caselut[7, 27] = Array{Int}([0000, 0701, 0709, 1704])
    caselut[7, 28] = Array{Int}([0000, 0701, 0703, 0705, 0709, 1702, 1704])
    caselut[7, 29] = Array{Int}([0000, 0701, 0709, 0711, 1704])
    caselut[7, 30] = Array{Int}([0000, 0701, 0703, 0705, 0707, 0709, 0711, 1702, 1704])
    caselut[7, 31] = Array{Int}([0000, 0701, 0709, 0711, 1704])
    caselut[7, 32] = Array{Int}([0000, 0701, 0703, 0705, 0707, 0709, 0711, 1702, 1704])
    # @show caselut
end

# ╔═╡ 211dad3a-0125-4a06-9a42-35aa11016e1b
State_start = [
    0 0.5 0
    0 0.5 0
    0 0.5 0
]

# ╔═╡ f85c0d47-6231-4699-beba-9089d8410a68
Waypoints = [
    0 0.5 0 0 0; 3 0.5 0 0 0; 0 0.5 0 0 0;;;
    3 0.5 0 0 0; 3 0.5 0 0 0; 0 -0.5 0 0 0
]

# ╔═╡ 073be888-4a27-48ff-8247-9ee371e2cfd7
V_max = [
    1.0 1.0
    1.0 1.0
    1.0 1.0
]

# ╔═╡ 228fcb7c-4143-48e9-845c-caa5856fc64f
V_min = [
    -1.0 -1.0
    -1.0 -1.0
    -1.0 -1.0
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
    1.0 1.0
    1.0 1.0
    1.0 1.0
]

# ╔═╡ a289869d-7340-4e5e-94bf-00f1861195d3
J_min = [
    -1.0 -1.0
    -1.0 -1.0
    -1.0 -1.0
]

# ╔═╡ ff87a0b7-9768-4108-8a12-27dd4026cd69
A_global = [0.0; 0.0; 0.0;;]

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
b_rotate = fill(false, num_axes - 1, num_waypoints)

# ╔═╡ c107843a-ebec-4cd0-abf1-8befd103f442
b_hard_V_lim = fill(false, num_axes, num_waypoints)

# ╔═╡ 158fa80b-1bc4-4874-8689-9b5dcfac3d3d
b_catch_up = fill(true, num_axes, num_waypoints)

# ╔═╡ 7569bd9d-5fb5-4618-8ca7-ccdc970c48ef
direction = zeros(Int8, num_axes, num_waypoints)

# ╔═╡ 870458e3-95f6-4ca0-a106-28396e3ae85d
ts_rollout = 0.01

# ╔═╡ 14132a80-2af1-4053-b648-9ac068f45f1b
function compensate_global(State_in, A_global, A_max_in, A_min_in)

    num_waypoints = size(A_max_in)[2]

    State_out = State_in

    State_out[:, 3] += A_global
    A_max_out = A_max_in .+ A_global
    A_min_out = A_min_in .+ A_global

    return State_out, A_max_out, A_min_out
end

# ╔═╡ e83fb7ce-acbc-44d7-b6a6-a31e19409bcd
function evolve_waypoints(Waypoints, T)
    Waypoints_evolved = Waypoints

    # for index_waypoint = 1:size(Waypoints)[3]
    # 	Waypoints_evolved[:, 1, index_waypoint] = Waypoints[:, 1, index_waypoint] + Waypoints[:, 4, index_waypoint] * T + 0.5 * Waypoints[:, 5, index_waypoint] * T^2
    # 	Waypoints_evolved[:, 4, index_waypoint] = Waypoints[:, 4, index_waypoint] + Waypoints[:, 5, index_waypoint] * T
    # end

    Waypoints_evolved[:, 1] =
        Waypoints[:, 1] + Waypoints[:, 4] .* T + 0.5 * Waypoints[:, 5] .* T .^ 2
    Waypoints_evolved[:, 4] = Waypoints[:, 4] + Waypoints[:, 5] .* T


    return Waypoints_evolved
end

# ╔═╡ 0a37cec2-df9c-4829-b3c4-defa3cccbdd7
function predict_state(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    VP_wayp,
    AP_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
)
    V_init = V_init - VP_wayp
    A_init = A_init - AP_wayp

    V_wayp = V_wayp - VP_wayp
    A_wayp = A_wayp - AP_wayp

    V_max = V_max - VP_wayp
    V_min = V_min - VP_wayp
    A_max = A_max - AP_wayp
    A_min = A_min - AP_wayp

    return P_init, V_init, A_init, P_wayp, V_wayp, A_wayp, V_max, V_min, A_max, A_min
end

# ╔═╡ fa8714e1-ac6a-4893-962a-74501ef01d70
function rotate_state(alpha, input)
    num_axes = size(input)[1]
    if num_axes == 2
        output = input
        output[1] = cos(alpha) * input[1] + sin(alpha) * input[2]
        output[2] = cos(alpha) * input[2] - sin(alpha) * input[1]
    else
        println("Error: Rotate_state can only handle 2 axes!")
    end
    return output
end

# ╔═╡ afbd05e4-3038-450b-8f34-255b1db638c6
function max_V_from_A(A, V_minmax, J)
    # @show A V_minmax J

    A = complex(A)
    V_minmax = complex(V_minmax)
    J = complex(J)

    V_wayp = real(A .^ 2 ./ (2 .* J) + V_minmax)
    # @show A V_minmax J V_wayp

    V_wayp
end

# ╔═╡ 967ab7ff-25f7-4c33-9cfc-9881b3672c00
function max_A_from_V(V, V_minmax, J)

    V = complex(V)
    V_minmax = complex(V_minmax)
    J = complex(J)

    A_wayp = real(sqrt(2 * J * (V_minmax - V)))

    A_wayp
end

# ╔═╡ def9a586-7d98-40cd-84aa-83dd3cb76c2f
function check_feasibility(V_wayp, A_wayp, V_max, V_min, A_max, A_min, J_max, J_min)

    V_max = 1.000000000001 * V_max
    V_min = 1.000000000001 * V_min
    A_max = 1.000000000001 * A_max
    A_min = 1.000000000001 * A_min

    # Use length since V_wayp can be tuple
    num_t = length(V_wayp)
    # @show V_wayp num_t
    feasibility = zeros(UInt8, num_t, 1)

    V_crit1 = max_V_from_A(A_wayp, V_wayp, -J_min)
    V_crit2 = max_V_from_A(A_wayp, V_wayp, -J_max)

    for index = 1:num_t
        if A_wayp[index] > A_max[index]
            feasibility[index] = 1
        elseif A_wayp[index] < A_min[index]
            feasibility[index] = 2
        elseif V_wayp[index] > V_max[index]
            feasibility[index] = 3
        elseif V_wayp[index] < V_min[index]
            feasibility[index] = 4
        elseif V_crit1[index] > V_max[index] && A_wayp[index] >= 0
            feasibility[index] = 5
        elseif V_crit2[index] < V_min[index] && A_wayp[index] < 0
            feasibility[index] = 6
        elseif V_crit2[index] < V_min[index] && A_wayp[index] >= 0
            feasibility[index] = 7
        elseif V_crit1[index] > V_max[index] && A_wayp[index] < 0
            feasibility[index] = 8
        end
    end

    # @show V_crit1 V_crit2 feasibility

    return feasibility
end

# ╔═╡ 7566af92-ff35-4050-82e7-99a6a665dce1
function correct_feasibility(
    P_init,
    V_init,
    A_init,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
    b_hard_V_lim,
)

    num_times = 4
    t = zeros(1, num_times)
    J = zeros(1, num_times)

    feasibility = check_feasibility(V_init, A_init, V_max, V_min, A_max, A_min, J_max, J_min)
    # TODO
    if feasibility == 1
    elseif feasibility == 2
    end
    # TODO
    if feasibility == 1 || feasibility == 2
    end
    # TODO
    if b_hard_V_lim == true && feasibility == 3
    elseif b_hard_V_lim == true && feasibility == 4
    elseif b_hard_V_lim == true && feasibility == 5
    elseif b_hard_V_lim == true && feasibility == 6
    end

    return t, J
end


# ╔═╡ c720320f-6266-4def-a56c-2983065d22e9
function simplify_setp(t_in, J_in)

    t_tol = 0.0000001

    # Find zero times and group
    index_zero = t_in .> t_tol
    t_1 = t_in[index_zero]
    J_1 = J_in[index_zero]

    if !isempty(t_1)
        # Find repeating jerks and group
        index_jerk = findall(diff(J_1) .== 0)
        for i = size(index_jerk)[1]:-1:1
            t_1[index_jerk[i]] = t_1[index_jerk[i]] + t_1[index_jerk[i]+1]
            t_1[index_jerk[i]+1] = NaN
        end
        t_out = t_1[(!isnan).(t_1)]
        J_out = J_1[(!isnan).(t_1)]
    else
        t_out = [0]
        J_out = [0]
    end
    return t_out, J_out

end

# ╔═╡ 6a81e05e-7ed3-4b5e-a148-3401aafbb55a
function construct_setp_struct(t_in2, J_in2)
    t_in = t_in2
    J_in = J_in2

    simplify = true
    num_axes = size(t_in)[1]
    num_waypoints = size(J_in)[2]

    # Use Named tuples
    # s = (time=Any, signals=(values=Any,))
    # J_setp_struct = fill(s, 1, num_axes)
    J_setp_struct = Matrix{Any}(undef, 1, num_axes)
    # @show t_in J_in J_setp_struct

    for index_axis = 1:num_axes

        t = t_in[index_axis, :]
        J = J_in[index_axis, :]
        # @show t J size(t) size(J)
        if simplify == true
            t_2, J_2 = simplify_setp(t, J)
        else
            t_2 = t
            J_2 = J
        end

        time = cat(0, cumsum(t_2), dims = 2)'
        signals = (values = cat(cumsum(J_2), 0, dims = 2),)
        s = (; time, signals)
        J_setp_struct[index_axis] = s
        # J_setp_struct[index_axis].time = cat(0,cumsum(t_2), dims=2)'
        # J_setp_struct[index_axis].signals.values = cat(cumsum(J_2), 0, dims=2)
    end

    return J_setp_struct
end

# ╔═╡ 34d941f7-3408-4f55-9433-bfafc5a9e715
function destruct_setp_struct(J_setp_struct)

    num_axes = size(J_setp_struct)[2]
    t = Matrix{Any}(undef, num_axes, 1)
    J = Matrix{Any}(undef, num_axes, 1)

    for index_axis = 1:num_axes
        t[index_axis, 1] = diff(J_setp_struct[index_axis].time[:, 1])'
        J[index_axis, 1] = J_setp_struct[index_axis].signals.values[1, 1:end-1]
    end

    return t, J
end

# ╔═╡ 26280b4d-d9e0-41eb-80d8-702e34587641
function evaluate(t, J, P_init, V_init, A_init)

    num_setpoints = length(t)
    if length(t) == size(t)[1]
        num_setpoints = length(t)
    else
        num_setpoints = size(t)[2]
    end
    if length(J) == size(J)[1]
        J = reshape(J, 1, length(J))
    end

    P = repeat(
        P_init .+ t[1] .* V_init .+ 1 / 2 .* t[1] .^ 2 .* A_init .+ 1 / 6 .* t[1]^3 .* J[:, 1],
        1,
        num_setpoints,
    )
    V = repeat(V_init .+ t[1] .* A_init .+ 1 / 2 .* t[1] .^ 2 .* J[:, 1], 1, num_setpoints)
    A = repeat(A_init .+ t[1] .* J[:, 1], 1, num_setpoints)

    for index_setpoint = 2:num_setpoints
        t_curr = t[index_setpoint]
        J_curr = J[:, index_setpoint]
        P[:, index_setpoint] =
            P[:, index_setpoint-1] +
            t_curr .* V[:, index_setpoint-1] +
            1 / 2 .* t_curr^2 .* A[:, index_setpoint-1] +
            1 / 6 .* t_curr^3 .* J_curr
        V[:, index_setpoint] =
            V[:, index_setpoint-1] + t_curr .* A[:, index_setpoint-1] + 1 / 2 .* t_curr^2 .* J_curr
        A[:, index_setpoint] = A[:, index_setpoint-1] + t_curr .* J_curr
    end

    return P, V, A
end

# ╔═╡ eec70c49-6a3f-418a-9c78-a0a11405ffe8
function cut_to_time(t_in, J_in, T)

    num_axes = size(t_in)[1]

    t_out = t_in
    J_out = J_in

    for index_axis = 1:num_axes

        t_cumsum = cumsum(t_in[index_axis], dims = 2)

        if T[index_axis] >= t_cumsum[end]
            t_out[index_axis] = cat(t_in[index_axis], T[index_axis] - t_cumsum[end], dims = 2)
            J_out[index_axis] = cat(J_in[index_axis], 0, dims = 2)
        else

            idx = t_cumsum .<= T[index_axis]

            t_cut = t_in[index_axis][idx]

            if !isempty(t_cut)
                t_out[index_axis] = cat(t_cut, T[index_axis] - sum(t_cut), dims = 2)
            else
                t_out[index_axis] = T[index_axis]
            end

            J_out[index_axis] = J_in[index_axis][1:size(t_cut)[2]+1]

        end
    end

    return t_out, J_out
end

# ╔═╡ 151c9a2b-4151-4f0d-a410-381a73558bae
function evaluate_to_time(P_init, V_init, A_init, J_setp_struct, T_in = nothing)

    num_axes = size(J_setp_struct)[2]

    if isnothing(T_in)
        T_in = zeros(num_axes, 1)
        for index_axis = 1:num_axes
            T_in[index_axis] = J_setp_struct[index_axis].time[end]
        end
    end

    if num_axes > 1 && size(T_in)[1] == 1
        T = fill(T_in, num_axes, 1)
    else
        T = T_in
    end

    P = zeros(num_axes, 1)
    V = zeros(num_axes, 1)
    A = zeros(num_axes, 1)
    J = zeros(num_axes, 1)

    t_temp, J_temp = destruct_setp_struct(J_setp_struct)
    t_remaining, J_remaining = cut_to_time(t_temp, J_temp, T)

    for index_axis = 1:num_axes

        P_eval, V_eval, A_eval = evaluate(
            t_remaining[index_axis],
            J_remaining[index_axis],
            P_init[index_axis],
            V_init[index_axis],
            A_init[index_axis],
        )

        P[index_axis, 1] = P_eval[end]
        V[index_axis, 1] = V_eval[end]
        A[index_axis, 1] = A_eval[end]
        P[index_axis, 1] = J_remaining[index_axis][end]

    end

    return P[1], V[1], A[1], J[1]
end

# ╔═╡ 07cb463d-68e5-4d76-9a61-1edf6959d0a2
function select_type(P_wayp, V_wayp, A_wayp)

    select = 0

    if !isnan(P_wayp)
        select = 100
    end

    if !isnan(V_wayp)
        select = select + 10
    end

    if !isnan(A_wayp)
        select = select + 1
    end

    return @match select begin
        0 => 0
        1 => 5
        10 => 6
        11 => 4
        100 => 7
        101 => 3
        110 => 2
        111 => 1
        _ => 0
    end
end

# ╔═╡ 76a3abe4-c517-48f1-bb78-ae0e5af6c6ab
function select_conditions(V_init, A_init, V_max, V_min, A_max, A_min, J_max, J_min)
    feasibility = check_feasibility(V_init, A_init, V_max, V_min, A_max, A_min, J_max, J_min)

    # Convert type of UInt8 to Int
    idx = @match Int(feasibility[1]) begin
        0 || 1 || 2 || 7 || 8 => 1
        3 || 5 => 2
        4 || 6 => 3
        _ => error("Error: Conditions are impossible")
    end

    linear = LinearIndices((3, 2, 2, 2, 2))

    cond = condlut[linear[idx, !isinf(V_max)+1, !isinf(V_min)+1, !isinf(A_max)+1, !isinf(A_min)+1]]

    return cond
end

# ╔═╡ a1494e77-553e-4ad0-b9fd-12d6aca1336f
function select_cases_O(n, cond)

    cases = caselut[n, cond]

    append!(cases, [0321, 0322, 0323, 0324, 1305, 1306, 1307, 1308, 1309, 1310, 1311, 1312])

    return cases
end

# ╔═╡ ebd597a7-ad18-45f4-a0cf-e4ce3ab79311
function zero_O(args...)
    t1 = 0.0
    t2 = 0.0
    t3 = 0.0
    t4 = 0.0
    t5 = 0.0
    t6 = 0.0
    t7 = 0.0
    t = [t1 t2 t3 t4 t5 t6 t7]
end

# ╔═╡ 26037a59-cef3-4789-b628-1b34a0083fb1
function abcdefg_O_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
)
    l2 = A_init .^ 2
    l3 = A_min .^ 3
    l4 = A_max .^ 2
    l6 = A_wayp .^ 2
    l7 = J_min .^ 2
    l8 = J_max .^ 2
    l9 = V_max .^ 2
    l10 = 1.0 ./ A_min
    l5 = l4 .^ 2
    t4 =
        (
            (
                l5 .* l7 - l5 .* l8 - l2 .^ 2 .* l7 .* 3.0 - A_max .* l3 .* l7 +
                A_max .* l3 .* l8 +
                A_init .^ 3 .* A_max .* l7 .* 8.0 - A_max .* A_wayp .^ 3 .* l7 .* 8.0 -
                l2 .* l4 .* l7 .* 6.0 + l7 .* l8 .* l9 .* 1.2e+1 -
                V_init .^ 2 .* l7 .* l8 .* 1.2e+1 +
                A_max .* l6 .^ 2 .* l7 .* l10 .* 3.0 +
                A_min .* A_max .* l6 .* l7 .* 6.0 +
                A_max .* P_init .* l7 .* l8 .* 2.4e+1 - A_max .* P_wayp .* l7 .* l8 .* 2.4e+1 +
                J_max .* V_init .* l2 .* l7 .* 1.2e+1 +
                J_max .* V_init .* l4 .* l7 .* 1.2e+1 - J_min .* V_max .* l4 .* l8 .* 1.2e+1 -
                A_max .* l7 .* l8 .* l9 .* l10 .* 1.2e+1 +
                A_max .* V_wayp .^ 2 .* l7 .* l8 .* l10 .* 1.2e+1 -
                A_init .* A_max .* J_max .* V_init .* l7 .* 2.4e+1 +
                A_min .* A_max .* J_min .* V_max .* l8 .* 1.2e+1 -
                A_min .* A_max .* J_max .* V_wayp .* l7 .* 1.2e+1 +
                A_max .* A_wayp .* J_max .* V_wayp .* l7 .* 2.4e+1 -
                A_max .* J_max .* V_wayp .* l6 .* l7 .* l10 .* 1.2e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_max .* V_max .* l7 .* l8)

    l2 = A_min .^ 2
    t6 =
        (
            (
                J_max .* l2 + A_wayp .^ 2 .* J_min - J_min .* (l2 + J_max .* V_wayp .* 2.0) +
                J_min .* J_max .* V_max .* 2.0
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_min .* J_max)

    l2 = A_max .^ 2
    t2 =
        (
            -l2 - J_max .* V_init .* 2.0 +
            J_max .* V_max .* 2.0 +
            A_init .^ 2 +
            (J_max .* l2) ./ J_min
        ) ./ (A_max .* J_max .* 2.0)

    t7 = -(A_min - A_wayp) ./ J_max

    t5 = A_min ./ J_min

    t3 = -A_max ./ J_min

    t1 = -(A_init - A_max) ./ J_max

    t = [t1 t2 t3 t4 t5 t6 t7]
    return t
end

# ╔═╡ 0432996f-b0db-4b36-88f2-23f3b06a9f9d
function abcefg_O_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    _,
    A_max,
    A_min,
    J_max,
    J_min,
)
    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_min .^ 2
    l6 = A_min .^ 3
    l8 = A_max .^ 2
    l9 = A_max .^ 3
    l11 = A_wayp .^ 2
    l12 = A_wayp .^ 3
    l14 = J_min .^ 2
    l15 = J_max .^ 2
    l16 = V_init .^ 2
    l17 = V_wayp .^ 2
    l18 = -A_max
    l19 = 1.0 ./ A_min
    l20 = 1.0 ./ J_min
    l21 = 1.0 ./ J_max
    l22 = sqrt(3.0)
    l26 = A_min .* J_min .* J_max .* V_wayp .* 6.0
    l27 = A_max .* J_min .* J_max .* V_wayp .* 6.0
    l4 = l2 .^ 2
    l7 = l5 .^ 2
    l10 = l8 .^ 2
    l13 = l11 .^ 2
    l23 = A_min + l18
    l24 = J_min .* l6 .* 3.0
    l25 = J_max .* l6 .* 3.0
    l28 = A_max .* J_min .* l5 .* 3.0
    l29 = A_min .* J_max .* l8 .* 3.0
    l30 = A_max .* J_max .* l5 .* 6.0
    l31 = A_min .* J_min .* l11 .* 3.0
    l32 = A_max .* J_min .* l11 .* 3.0
    l43 = A_min .* A_max .* l3 .* l14 .* 8.0
    l44 = A_min .* A_max .* l12 .* l14 .* 8.0
    l45 = l5 .* l9 .* l15 .* 3.0
    l46 = l6 .* l8 .* l15 .* 3.0
    l47 = A_init .* A_min .* A_max .* J_max .* V_init .* l14 .* 2.4e+1
    l48 = A_min .* A_max .* A_wayp .* J_max .* V_wayp .* l14 .* 2.4e+1
    l52 = A_min .* A_max .* P_init .* l14 .* l15 .* 2.4e+1
    l53 = A_min .* A_max .* P_wayp .* l14 .* l15 .* 2.4e+1
    l54 = A_min .* J_max .* V_init .* l2 .* l14 .* 1.2e+1
    l55 = A_min .* J_max .* V_init .* l8 .* l14 .* 1.2e+1
    l56 = A_max .* J_max .* V_wayp .* l5 .* l14 .* 1.2e+1
    l57 = A_max .* J_max .* V_wayp .* l11 .* l14 .* 1.2e+1
    l58 = A_min .* l2 .* l8 .* l14 .* 6.0
    l59 = A_max .* l5 .* l11 .* l14 .* 6.0
    l64 = A_min .* l14 .* l15 .* l16 .* 1.2e+1
    l65 = A_max .* l14 .* l15 .* l17 .* 1.2e+1
    l33 = A_min .* l10 .* l14
    l34 = A_max .* l7 .* l14
    l35 = A_min .* l10 .* l15
    l37 = 1.0 ./ l23
    l38 = A_min .* l4 .* l14 .* 3.0
    l39 = A_max .* l13 .* l14 .* 3.0
    l69 =
        l23 .* (
            -l33 + l34 + l35 + l38 - l39 - l43 + l44 - l45 + l46 + l47 - l48 - l52 + l53 - l54 -
            l55 +
            l56 +
            l57 +
            l58 - l59 + l64 - l65 + l7 .* l15 .* l18
        )
    l70 = sqrt(complex(l69))
    l71 = l22 .* l70
    t6 = [
        l19 .* l20 .* l21 .* l37 .* (-l24 + l25 - l26 + l27 + l28 + l29 - l30 + l31 - l32 + l71) .* (-1.0 ./ 6.0)
        (l19 .* l20 .* l21 .* l37 .* (l24 - l25 + l26 - l27 - l28 - l29 + l30 - l31 + l32 + l71)) ./ 6.0
    ]

    l2 = A_min .^ 2
    l3 = A_max .^ 2
    t2 =
        @.(
            @.(
                -J_min .* l2 + J_min .* l3 + J_max .* l2 - J_max .* l3 - A_init .^ 2 .* J_min +
                A_wayp .^ 2 .* J_min +
                J_min .* J_max .* V_init .* 2.0 - J_min .* J_max .* V_wayp .* 2.0 +
                A_min .* J_min .* J_max .* t6 .* 2.0
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_max .* J_min .* J_max)

    l2 = -A_wayp
    l3 = 1.0 ./ J_max
    l4 = A_min + l2
    l5 = l3 .* l4
    l6 = -l5
    t7 = [l6; l6]

    l2 = -A_max
    l3 = 1.0 ./ J_min
    l4 = A_min + l2
    l5 = l3 .* l4
    t3 = [l5; l5]

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t5 = [0.0; 0.0]

    t4 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]
    return t
end

# ╔═╡ 442a90c4-4e70-42fe-a28b-c9bbe74bd0ec
function abcdeg_O_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
)
    l2 = A_wayp .^ 2
    l3 = J_max .^ 2
    l4 = A_wayp .* J_min
    l5 = A_wayp .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_max .* 2.0
    l8 = J_max .* V_wayp .* 2.0
    l9 = -J_max
    l10 = 1.0 ./ J_min
    l11 = -l8
    l12 = -l6
    l13 = J_min + l9
    l14 = l3 + l12
    l16 = l2 + l7 + l11
    l15 = 1.0 ./ l14
    l17 = l10 .* l13 .* l16
    l18 = sqrt(complex(l17))
    l19 = J_min .* l18
    t7 = [l15 .* (-l4 + l5 + l19); -l15 .* (l4 - l5 + l19)]

    l2 = J_max .* t7
    l3 = A_init .^ 2
    l4 = A_max .^ 2
    l6 = J_min .^ 2
    l7 = J_max .^ 2
    l5 = l4 .^ 2
    l8 = -l2
    l9 = A_wayp .+ l8
    t4 = @. (@. (
        l5 .* l6 - l5 .* l7 - l3 .^ 2 .* l6 .* 3.0 + A_init .^ 3 .* A_max .* l6 .* 8.0 -
        l3 .* l4 .* l6 .* 6.0 +
        A_max .* l2 .^ 3 .* l6 .* 4.0 +
        A_max .* l7 .* l9 .^ 3 .* 4.0 - V_init .^ 2 .* l6 .* l7 .* 1.2e+1 +
        V_max .^ 2 .* l6 .* l7 .* 1.2e+1 +
        A_max .* l2 .^ 2 .* l6 .* l9 .* 1.2e+1 +
        A_max .* P_init .* l6 .* l7 .* 2.4e+1 - A_max .* P_wayp .* l6 .* l7 .* 2.4e+1 +
        J_max .* V_init .* l3 .* l6 .* 1.2e+1 +
        J_max .* V_init .* l4 .* l6 .* 1.2e+1 - J_min .* V_max .* l4 .* l7 .* 1.2e+1 +
        A_max .* J_max .* V_max .* l2 .* l6 .* 2.4e+1 +
        A_max .* J_min .* V_max .* l7 .* l9 .* 2.4e+1 +
        A_max .* J_min .* J_max .* l2 .* l9 .^ 2 .* 1.2e+1 -
        A_init .* A_max .* J_max .* V_init .* l6 .* 2.4e+1
    ) .* (-1.0 ./ 2.4e+1)) ./ (A_max .* V_max .* l6 .* l7)

    t5 = @. (A_wayp - J_max .* t7) ./ J_min

    l2 = A_init .^ 2
    l3 = A_max .^ 2
    l4 = J_max .* V_init .* 2.0
    l5 = J_max .* V_max .* 2.0
    l6 = 1.0 ./ A_max
    l7 = 1.0 ./ J_min
    l8 = 1.0 ./ J_max
    l9 = -l4
    l10 = -l3
    l11 = J_max .* l3 .* l7
    l12 = l2 + l5 + l9 + l10 + l11
    l13 = (l6 .* l8 .* l12) ./ 2.0
    t2 = [l13; l13]

    l2 = 1.0 ./ J_min
    l3 = A_max .* l2
    l4 = -l3
    t3 = [l4; l4]

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t6 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]
    return t

end

# ╔═╡ fc539d99-870c-4564-94f2-a50d4b434dd9
function abceg_O_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
)

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_max .^ 2
    l7 = A_wayp .^ 2
    l8 = A_wayp .^ 3
    l10 = J_min .^ 2
    l11 = J_max .^ 2
    l12 = J_max .^ 3
    l14 = J_max .^ 5
    l16 = V_init .^ 2
    l17 = V_wayp .^ 2
    l19 = sqrt(3.0)
    l20 = sqrt(6.0)
    l4 = l2 .^ 2
    l6 = l5 .^ 2
    l9 = l7 .^ 2
    l13 = l11 .^ 2
    l15 = l11 .^ 3
    l21 = J_min .* l14 .* 6.0
    l22 = A_max .* l14 .* 8.0
    l23 = A_wayp .* l14 .* 1.2e+1
    l41 = l8 .* l12 .* 1.2e+1
    l43 = A_max .* A_wayp .* J_min .* l12 .* 3.6e+1
    l44 = A_max .* J_min .* V_wayp .* l12 .* 2.4e+1
    l45 = A_wayp .* J_min .* V_wayp .* l12 .* 2.4e+1
    l46 = A_max .* l10 .* l12 .* 4.0
    l47 = J_min .* l5 .* l12 .* 6.0
    l48 = V_wayp .* l10 .* l12 .* 1.2e+1
    l49 = A_init .* A_max .* J_max .* V_init .* l10 .* 2.4e+1
    l50 = A_max .* A_wayp .* J_min .* V_wayp .* l11 .* 2.4e+1
    l52 = A_max .* l3 .* l10 .* 8.0
    l53 = A_max .* l8 .* l11 .* 8.0
    l54 = A_wayp .* l5 .* l12 .* 1.2e+1
    l55 = A_max .* l7 .* l12 .* 2.4e+1
    l57 = A_wayp .* l10 .* l12 .* 1.2e+1
    l58 = J_min .* l8 .* l11 .* 1.2e+1
    l59 = J_min .* l7 .* l12 .* 3.0e+1
    l61 = A_max .* A_wayp .* l10 .* l11 .* 1.2e+1
    l62 = A_wayp .* J_min .* l5 .* l11 .* 1.2e+1
    l63 = A_max .* J_min .* l7 .* l11 .* 2.4e+1
    l64 = A_max .* P_init .* l10 .* l11 .* 2.4e+1
    l65 = A_max .* P_wayp .* l10 .* l11 .* 2.4e+1
    l66 = J_max .* V_init .* l2 .* l10 .* 1.2e+1
    l67 = J_max .* V_init .* l5 .* l10 .* 1.2e+1
    l68 = J_min .* V_wayp .* l5 .* l11 .* 1.2e+1
    l69 = A_max .* V_wayp .* l10 .* l11 .* 2.4e+1
    l70 = J_min .* V_wayp .* l7 .* l11 .* 1.2e+1
    l71 = A_wayp .* V_wayp .* l10 .* l11 .* 2.4e+1
    l72 = l2 .* l5 .* l10 .* 6.0
    l73 = l5 .* l7 .* l11 .* 6.0
    l86 = l7 .* l10 .* l11 .* 1.2e+1
    l87 = l10 .* l11 .* l16 .* 1.2e+1
    l88 = l10 .* l11 .* l17 .* 1.2e+1
    l18 = l15 .* 3.0
    l24 = -l21
    l25 = l6 .* l10
    l26 = l6 .* l11
    l27 = -l23
    l28 = A_max .* A_wayp .* l13 .* 2.4e+1
    l29 = A_max .* J_min .* l13 .* 1.2e+1
    l30 = A_wayp .* J_min .* l13 .* 2.4e+1
    l31 = J_min .* V_wayp .* l13 .* 1.2e+1
    l32 = l4 .* l10 .* 3.0
    l33 = l5 .* l13 .* 6.0
    l34 = l9 .* l11 .* 3.0
    l35 = l10 .* l13 .* 3.0
    l42 = l7 .* l13 .* 1.8e+1
    l51 = -l45
    l75 = -l55
    l76 = -l57
    l77 = -l58
    l80 = -l62
    l84 = -l69
    l37 = -l29
    l90 = l18 + l24 + l35
    l109 = l41 + l44 + l51 + l54 + l63 + l71 + l75 + l77 + l80 + l84
    l91 = 1.0 ./ l90
    l95 = l22 + l27 + l30 + l37 + l46 + l76
    l92 = l91 .^ 2
    l93 = l91 .^ 3
    l96 = l95 .^ 2
    l97 = l95 .^ 3
    l99 = (l91 .* l95) ./ 4.0
    l111 = l91 .* l109
    l126 =
        -l91 .* (
            l25 - l26 - l32 + l34 - l49 + l50 + l52 - l53 + l64 - l65 + l66 + l67 - l68 - l70 -
            l72 + l73 - l87 + l88
        )
    l128 =
        l91 .* (
            l25 - l26 - l32 + l34 - l49 + l50 + l52 - l53 + l64 - l65 + l66 + l67 - l68 - l70 -
            l72 + l73 - l87 + l88
        ) .* 1.2e+1
    l94 = l92 .^ 2
    l98 = l96 .^ 2
    l100 = -l99
    l101 = l92 .* l96 .* (3.0 ./ 8.0)
    l102 = (l93 .* l97) ./ 8.0
    l113 =
        l93 .* l96 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86) .* (-3.0 ./ 4.0)
    l115 = (l93 .* l96 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) ./ 1.6e+1
    l116 = l92 .* l95 .* l109 .* 3.0
    l117 = (l92 .* l95 .* l109) ./ 4.0
    l105 = l94 .* l98 .* (3.0 ./ 2.56e+2)
    l106 = l94 .* l98 .* (9.0 ./ 6.4e+1)
    l118 = -l117
    l121 = (l101 + l91 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) .^ 2
    l124 = (l101 + l91 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) .^ 3 .* -2.0
    l125 =
        (l101 + l91 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) .^ 3 .*
        (-1.0 ./ 2.7e+1)
    l130 =
        (
            l102 - l111 +
            (l92 .* l95 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) ./ 2.0
        ) .^ 2
    l107 = -l106
    l123 = l121 .^ 2
    l131 = l130 .^ 2
    l132 = l130 .* 2.7e+1
    l134 = l130 ./ 2.0
    l135 =
        l130 .* (l101 + l91 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) .^ 3 .*
        -4.0
    l136 = l105 + l115 + l118 + l126
    l133 = l131 .* 2.7e+1
    l137 = l136 .^ 2
    l138 = l136 .^ 3
    l140 =
        l136 .* (l101 + l91 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) .*
        (-4.0 ./ 3.0)
    l141 =
        l136 .* (l101 + l91 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) .*
        -7.2e+1
    l142 = l123 .* l136 .* 1.6e+1
    l144 =
        l130 .* l136 .*
        (l101 + l91 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) .* -1.44e+2
    l139 = l138 .* 2.56e+2
    l143 = l121 .* l137 .* 1.28e+2
    l145 = l133 + l135 + l139 + l142 + l143 + l144
    l146 = sqrt(complex(l145))
    l147 = l19 .* l146 .* 3.0
    l148 = (l19 .* l146) ./ 1.8e+1
    l149 = l124 + l132 + l141 + l147
    l151 = l125 + l134 + l140 + l148
    l150 = sqrt(complex(l149))
    l152 = l151 .^ (1.0 ./ 3.0)
    l154 = 1.0 ./ l151 .^ (1.0 ./ 6.0)
    l153 = l152 .^ 2
    l157 =
        l152 .* (l101 + l91 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) .* 6.0
    l158 =
        l20 .* l150 .* (
            l102 - l111 +
            (l92 .* l95 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) ./ 2.0
        ) .* -3.0
    l159 =
        l20 .* l150 .* (
            l102 - l111 +
            (l92 .* l95 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) ./ 2.0
        ) .* 3.0
    l155 = l153 .* 9.0
    l160 = l107 + l113 + l116 + l121 + l128 + l155 + l157
    l161 = real(sqrt(complex(l160)))
    l162 = 1.0 ./ l160 .^ (1.0 ./ 4.0)
    l163 = l121 .* l161
    l165 = l136 .* l161 .* 1.2e+1
    l167 = l153 .* l161 .* -9.0
    l168 = (l154 .* l161) ./ 6.0
    l171 =
        l152 .* l161 .*
        (l101 + l91 .* (l28 + l31 - l33 - l42 - l43 + l47 - l48 + l59 + l61 - l86)) .* 1.2e+1
    l164 = -l163
    l169 = -l168
    l172 = l158 + l164 + l165 + l167 + l171
    l173 = l159 + l164 + l165 + l167 + l171
    l174 = sqrt(complex(l172))
    l175 = sqrt(complex(l173))
    l176 = (l154 .* l162 .* l174) ./ 6.0
    l177 = (l154 .* l162 .* l175) ./ 6.0
    t7 = [l100 + l169 - l177; l100 + l169 + l177; l100 + l168 - l176; l100 + l168 + l176]

    l2 = A_max .^ 2
    l3 = J_max .^ 2
    l4 = t7 .^ 2
    t2 =
        @.(
            @.(
                J_min .* l2 - J_max .* l2 - A_init .^ 2 .* J_min +
                A_wayp .^ 2 .* J_max +
                J_max .^ 3 .* l4 +
                J_min .* J_max .* V_init .* 2.0 - J_min .* J_max .* V_wayp .* 2.0 -
                A_wayp .* l3 .* t7 .* 2.0 - J_min .* l3 .* l4 +
                A_wayp .* J_min .* J_max .* t7 .* 2.0
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_max .* J_min .* J_max)

    t3 = -@.(A_max - A_wayp + J_max .* t7) ./ J_min

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6; l6; l6]

    t6 = [0.0; 0.0; 0.0; 0.0]

    t5 = [0.0; 0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

    return t

end

# ╔═╡ 53468c11-1aba-415f-90b5-67a436c6f4cf
function acdefg_O_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
)

    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = J_min .* J_max
    l5 = J_max .* V_init .* 2.0
    l6 = J_max .* V_max .* 2.0
    l7 = -J_max
    l8 = -l5
    l9 = -l4
    l10 = J_min + l7
    l11 = l3 + l9
    l13 = l2 + l6 + l8
    l12 = 1.0 ./ l11
    l14 = J_min .* l10 .* l13
    l15 = sqrt(complex(l14))
    l16 = l12 .* l15
    t3 = [l16; -l16]

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l5 = A_wayp .^ 2
    l6 = J_min .^ 2
    l7 = J_min .^ 3
    l9 = J_max .^ 2
    l10 = J_min .^ 5
    l11 = t3 .^ 2
    l12 = t3 .^ 3
    l4 = l3 .^ 2
    l8 = l6 .^ 2
    l13 = l11 .^ 2
    t4 =
        @.(
            @.(
                l4 .* l6 - l4 .* l9 + l2 .^ 2 .* l6 .* 3.0 - l5 .^ 2 .* l6 .* 3.0 +
                l6 .^ 3 .* l13 .* 3.0 +
                A_min .* l10 .* l12 .* 4.0 - J_max .* l10 .* l13 .* 6.0 -
                A_init .^ 3 .* A_min .* l6 .* 8.0 + A_min .* A_wayp .^ 3 .* l6 .* 8.0 -
                l3 .* l5 .* l6 .* 6.0 - l2 .* l8 .* l11 .* 6.0 +
                l8 .* l9 .* l13 .* 3.0 +
                V_init .^ 2 .* l6 .* l9 .* 1.2e+1 - V_wayp .^ 2 .* l6 .* l9 .* 1.2e+1 +
                J_max .* l2 .* l7 .* l11 .* 6.0 - J_max .* l3 .* l7 .* l11 .* 6.0 -
                V_init .* l7 .* l9 .* l11 .* 1.2e+1 + l3 .* l6 .* l9 .* l11 .* 6.0 -
                A_min .* J_max .* l8 .* l12 .* 1.2e+1 - A_min .* P_init .* l6 .* l9 .* 2.4e+1 +
                A_min .* P_wayp .* l6 .* l9 .* 2.4e+1 +
                J_min .* J_max .* l2 .* l3 .* 6.0 - J_max .* V_init .* l2 .* l6 .* 1.2e+1 -
                J_min .* V_init .* l3 .* l9 .* 1.2e+1 +
                J_max .* V_init .* l8 .* l11 .* 1.2e+1 +
                J_max .* V_wayp .* l3 .* l6 .* 1.2e+1 +
                J_max .* V_wayp .* l5 .* l6 .* 1.2e+1 +
                A_min .* l7 .* l9 .* l12 .* 8.0 - A_min .* l2 .* l7 .* t3 .* 1.2e+1 +
                A_min .* J_max .* V_init .* l7 .* t3 .* 2.4e+1 +
                A_min .* J_max .* l2 .* l6 .* t3 .* 1.2e+1 -
                A_min .* V_init .* l6 .* l9 .* t3 .* 2.4e+1 +
                A_init .* A_min .* J_max .* V_init .* l6 .* 2.4e+1 -
                A_min .* A_wayp .* J_max .* V_wayp .* l6 .* 2.4e+1
            ) .* (-1.0 ./ 1.2e+1)
        ) ./ @.(
            A_min .* l6 .*
            (J_max .* l2 - V_init .* l9 .* 2.0 - J_max .* l6 .* l11 + J_min .* l9 .* l11)
        )

    l2 = t3 .^ 2
    l3 = -A_wayp
    l4 = A_min + l3
    t6 =
        @.(
            @.(
                J_max .* V_init .* 2.0 - J_max .* V_wayp .* 2.0 - A_min .* l4 .* 2.0 +
                J_min .^ 2 .* l2 - A_init .^ 2 + l4 .^ 2 - J_min .* J_max .* l2 +
                (A_min .^ 2 .* J_max) ./ J_min
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_max)

    l2 = -A_wayp
    l3 = 1.0 ./ J_max
    l4 = A_min + l2
    l5 = l3 .* l4
    l6 = -l5
    t7 = [l6; l6]

    l2 = 1.0 ./ J_min
    l3 = A_min .* l2
    t5 = [l3; l3]

    t1 = -@.(A_init + J_min .* t3) ./ J_max

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

    return t
end

# ╔═╡ d1afab8a-8aad-4792-8882-81fb9ff5898f
function acdeg_O_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
)

    l2 = A_wayp .^ 2
    l3 = J_max .^ 2
    l4 = A_wayp .* J_min
    l5 = A_wayp .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_max .* 2.0
    l8 = J_max .* V_wayp .* 2.0
    l9 = -J_max
    l10 = -l8
    l11 = -l4
    l12 = -l5
    l13 = -l6
    l14 = J_min + l9
    l15 = l3 + l13
    l17 = l2 + l7 + l10
    l16 = 1.0 ./ l15
    l18 = J_min .* l14 .* l17
    l19 = sqrt(complex(l18))
    l20 = l4 + l12 + l19
    l21 = l5 + l11 + l19
    l22 = l16 .* l20
    l23 = l16 .* l21
    l24 = -l22
    t7 = [l23; l24; l23; l24]

    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = J_min .* J_max
    l5 = J_max .* V_init .* 2.0
    l6 = J_max .* V_max .* 2.0
    l7 = -J_max
    l8 = -l5
    l9 = -l4
    l10 = J_min + l7
    l11 = l3 + l9
    l13 = l2 + l6 + l8
    l12 = 1.0 ./ l11
    l14 = J_min .* l10 .* l13
    l15 = sqrt(complex(l14))
    l16 = l12 .* l15
    l17 = -l16
    t3 = [l16; l16; l17; l17]

    l2 = A_init .^ 2
    l3 = A_wayp .^ 2
    l4 = J_min .^ 2
    l5 = J_min .^ 3
    l7 = J_max .^ 2
    l8 = J_max .^ 3
    l10 = t3 .^ 2
    l11 = t3 .^ 3
    l12 = t7 .^ 2
    l13 = t7 .^ 3
    l6 = l4 .^ 2
    l9 = l7 .^ 2
    t4 =
        @.(
            A_init .^ 3 .* l4 .* 2.0 + A_wayp .^ 3 .* l7 - J_min .^ 5 .* l11 - J_max .^ 5 .* l13 +
            A_wayp .* l9 .* l12 .* 3.0 +
            J_max .* l6 .* l11 .* 3.0 +
            J_min .* l9 .* l13 .* 3.0 +
            P_init .* l4 .* l7 .* 6.0 - P_wayp .* l4 .* l7 .* 6.0 - l5 .* l7 .* l11 .* 2.0 -
            l4 .* l8 .* l13 .* 2.0 + l2 .* l5 .* t3 .* 3.0 - l3 .* l8 .* t7 .* 3.0 -
            J_max .* l2 .* l4 .* t3 .* 3.0 - J_max .* l2 .* l4 .* t7 .* 3.0 +
            J_min .* l2 .* l7 .* t7 .* 3.0 +
            J_min .* l3 .* l7 .* t7 .* 3.0 +
            J_max .* l6 .* l10 .* t7 .* 3.0 +
            V_init .* l4 .* l7 .* t3 .* 6.0 +
            V_init .* l4 .* l7 .* t7 .* 6.0 +
            l4 .* l8 .* l10 .* t7 .* 3.0 - l5 .* l7 .* l10 .* t7 .* 6.0 -
            A_wayp .* J_min .* J_max .* l2 .* 3.0 - A_init .* J_max .* V_init .* l4 .* 6.0 +
            A_wayp .* J_min .* V_init .* l7 .* 6.0 +
            A_wayp .* J_max .* l5 .* l10 .* 3.0 - A_wayp .* J_min .* l8 .* l12 .* 6.0 -
            J_max .* V_init .* l5 .* t3 .* 6.0 - J_min .* V_init .* l8 .* t7 .* 6.0 -
            A_wayp .* l4 .* l7 .* l10 .* 3.0 + A_wayp .* l4 .* l7 .* l12 .* 3.0
        ) ./ @.(
            J_max .* l2 .* l4 .* 3.0 - J_max .* l6 .* l10 .* 3.0 - V_init .* l4 .* l7 .* 6.0 +
            l5 .* l7 .* l10 .* 3.0
        )

    t5 = @.(A_wayp - J_max .* t7) ./ J_min

    t1 = -@.(A_init + J_min .* t3) ./ J_max

    t6 = [0.0; 0.0; 0.0; 0.0]

    t2 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]
    return t

end


# ╔═╡ c49e45a5-2064-4729-b588-e146662346b4
function acefg_O_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
)

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_min .^ 2
    l6 = A_wayp .^ 2
    l7 = A_wayp .^ 3
    l9 = J_min .^ 2
    l10 = J_min .^ 3
    l12 = J_max .^ 2
    l13 = V_init .^ 2
    l14 = V_wayp .^ 2
    l18 = sqrt(3.0)
    l19 = sqrt(6.0)
    l26 = A_init .* A_min .* J_max .* V_init .* 2.4e+1
    l27 = A_min .* A_wayp .* J_max .* V_wayp .* 2.4e+1
    l4 = l2 .^ 2
    l8 = l6 .^ 2
    l11 = l9 .^ 2
    l21 = J_max .* l10 .* 6.0
    l22 = A_min .* l3 .* 8.0
    l23 = A_min .* l7 .* 8.0
    l24 = A_min .* l10 .* 8.0
    l28 = J_min .* J_max .* l2 .* 6.0
    l29 = A_min .* J_min .* l12 .* 4.0
    l30 = J_min .* J_max .* l5 .* 6.0
    l34 = A_min .* J_max .* l9 .* 1.2e+1
    l35 = A_min .* P_init .* l12 .* 2.4e+1
    l36 = A_min .* P_wayp .* l12 .* 2.4e+1
    l37 = J_max .* V_init .* l2 .* 1.2e+1
    l38 = J_max .* V_init .* l5 .* 1.2e+1
    l39 = J_max .* V_wayp .* l5 .* 1.2e+1
    l40 = J_max .* V_wayp .* l6 .* 1.2e+1
    l41 = l2 .* l5 .* 6.0
    l42 = l5 .* l6 .* 6.0
    l43 = J_min .* V_init .* l12 .* 1.2e+1
    l44 = J_max .* V_init .* l9 .* 1.2e+1
    l45 = l2 .* l9 .* 6.0
    l46 = l5 .* l9 .* 6.0
    l47 = l9 .* l12 .* 3.0
    l55 = l12 .* l13 .* 1.2e+1
    l56 = l12 .* l14 .* 1.2e+1
    l15 = l4 .* 3.0
    l16 = l8 .* 3.0
    l17 = l11 .* 3.0
    l25 = -l21
    l48 = -l34
    l58 = l17 + l25 + l47
    l63 = l24 + l29 + l48
    l59 = 1.0 ./ l58
    l64 = l63 .^ 2
    l65 = l63 .^ 3
    l60 = l59 .^ 2
    l61 = l59 .^ 3
    l66 = l64 .^ 2
    l68 = (l59 .* l63) ./ 4.0
    l74 = -l59 .* (l28 - l30 - l43 + l44 - l45 + l46)
    l90 =
        l59 .* (
            l15 - l16 - l22 + l23 + l26 - l27 - l35 + l36 - l37 - l38 + l39 + l40 + l41 - l42 +
            l55 - l56
        ) .* 1.2e+1
    l62 = l60 .^ 2
    l69 = l60 .* l64 .* (3.0 ./ 8.0)
    l70 = (l61 .* l65) ./ 8.0
    l75 = l60 .* l63 .* (l28 - l30 - l43 + l44 - l45 + l46) .* (-1.0 ./ 2.0)
    l77 = l61 .* l64 .* (l28 - l30 - l43 + l44 - l45 + l46) .* (3.0 ./ 4.0)
    l71 = l62 .* l66 .* (3.0 ./ 2.56e+2)
    l72 = l62 .* l66 .* (9.0 ./ 6.4e+1)
    l80 = l69 + l74
    l91 = l70 + l75
    l73 = -l72
    l81 = l80 .^ 2
    l82 = l80 .^ 3
    l92 = l91 .^ 2
    l100 =
        (
            -l71 +
            l59 .* (
                l15 - l16 - l22 + l23 + l26 - l27 - l35 + l36 - l37 - l38 + l39 + l40 + l41 - l42 +
                l55 - l56
            ) +
            (l61 .* l64 .* (l28 - l30 - l43 + l44 - l45 + l46)) ./ 1.6e+1
        ) .^ 2
    l102 =
        (
            -l71 +
            l59 .* (
                l15 - l16 - l22 + l23 + l26 - l27 - l35 + l36 - l37 - l38 + l39 + l40 + l41 - l42 +
                l55 - l56
            ) +
            (l61 .* l64 .* (l28 - l30 - l43 + l44 - l45 + l46)) ./ 1.6e+1
        ) .^ 3 .* -2.56e+2
    l105 =
        l80 .* (
            -l71 +
            l59 .* (
                l15 - l16 - l22 + l23 + l26 - l27 - l35 + l36 - l37 - l38 + l39 + l40 + l41 - l42 +
                l55 - l56
            ) +
            (l61 .* l64 .* (l28 - l30 - l43 + l44 - l45 + l46)) ./ 1.6e+1
        ) .* (4.0 ./ 3.0)
    l106 =
        l80 .* (
            -l71 +
            l59 .* (
                l15 - l16 - l22 + l23 + l26 - l27 - l35 + l36 - l37 - l38 + l39 + l40 + l41 - l42 +
                l55 - l56
            ) +
            (l61 .* l64 .* (l28 - l30 - l43 + l44 - l45 + l46)) ./ 1.6e+1
        ) .* 7.2e+1
    l83 = l81 .^ 2
    l84 = l82 .* 2.0
    l86 = l82 ./ 2.7e+1
    l93 = l92 .^ 2
    l94 = l92 .* 2.7e+1
    l96 = l92 ./ 2.0
    l97 = l82 .* l92 .* 4.0
    l108 = l81 .* l100 .* 1.28e+2
    l110 =
        l80 .* l92 .* (
            -l71 +
            l59 .* (
                l15 - l16 - l22 + l23 + l26 - l27 - l35 + l36 - l37 - l38 + l39 + l40 + l41 - l42 +
                l55 - l56
            ) +
            (l61 .* l64 .* (l28 - l30 - l43 + l44 - l45 + l46)) ./ 1.6e+1
        ) .* 1.44e+2
    l85 = -l84
    l87 = -l86
    l95 = l93 .* 2.7e+1
    l98 = -l97
    l107 =
        l83 .* (
            -l71 +
            l59 .* (
                l15 - l16 - l22 + l23 + l26 - l27 - l35 + l36 - l37 - l38 + l39 + l40 + l41 - l42 +
                l55 - l56
            ) +
            (l61 .* l64 .* (l28 - l30 - l43 + l44 - l45 + l46)) ./ 1.6e+1
        ) .* -1.6e+1
    l111 = l95 + l98 + l102 + l107 + l108 + l110
    l112 = sqrt(complex(l111))
    l113 = l18 .* l112 .* 3.0
    l114 = (l18 .* l112) ./ 1.8e+1
    l115 = l85 + l94 + l106 + l113
    l117 = l87 + l96 + l105 + l114
    l116 = sqrt(complex(l115))
    l118 = l117 .^ (1.0 ./ 3.0)
    l120 = 1.0 ./ l117 .^ (1.0 ./ 6.0)
    l119 = l118 .^ 2
    l122 = l80 .* l118 .* 6.0
    l123 = l19 .* l91 .* l116 .* 3.0
    l121 = l119 .* 9.0
    l124 = -l123
    l125 = l73 + l77 + l81 + l90 + l121 + l122
    l126 = sqrt(complex(l125))
    l127 = 1.0 ./ l125 .^ (1.0 ./ 4.0)
    l128 = l81 .* l126
    l130 =
        l126 .* (
            -l71 +
            l59 .* (
                l15 - l16 - l22 + l23 + l26 - l27 - l35 + l36 - l37 - l38 + l39 + l40 + l41 - l42 +
                l55 - l56
            ) +
            (l61 .* l64 .* (l28 - l30 - l43 + l44 - l45 + l46)) ./ 1.6e+1
        ) .* -1.2e+1
    l132 = l119 .* l126 .* -9.0
    l133 = (l120 .* l126) ./ 6.0
    l135 = l80 .* l118 .* l126 .* 1.2e+1
    l129 = -l128
    l134 = -l133
    l136 = l123 + l129 + l130 + l132 + l135
    l137 = l124 + l129 + l130 + l132 + l135
    l138 = sqrt(complex(l136))
    l139 = sqrt(complex(l137))
    l140 = (l120 .* l127 .* l138) ./ 6.0
    l141 = (l120 .* l127 .* l139) ./ 6.0
    t3 = [l68 + l134 - l141; l68 + l134 + l141; l68 + l133 - l140; l68 + l133 + l140] # t3 numerical precision differs

    l2 = t3 .^ 2
    t6 =
        @.(
            @.(
                J_max .* V_init .* 2.0 - J_max .* V_wayp .* 2.0 + J_min .^ 2 .* l2 - A_init .^ 2 +
                A_wayp .^ 2 - A_min .* J_min .* t3 .* 2.0 + A_min .* J_max .* t3 .* 2.0 -
                J_min .* J_max .* l2
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_max)

    l2 = -A_wayp
    l3 = 1.0 ./ J_max
    l4 = A_min + l2
    l5 = l3 .* l4
    l6 = -l5
    t7 = [l6; l6; l6; l6]

    t1 = -@.(A_init - A_min + J_min .* t3) ./ J_max

    t5 = [0.0; 0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0; 0.0]

    t2 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

    return t

end

# ╔═╡ b25d6e58-1793-4e48-a476-295a98a9afa7
function aceg_O_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
)
    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_wayp .^ 2
    l6 = A_wayp .^ 3
    l8 = J_min .^ 2
    l9 = J_min .^ 3
    l11 = J_max .^ 2
    l12 = J_max .^ 3
    l13 = V_init .^ 2
    l14 = V_wayp .^ 2
    l17 = sqrt(3.0)
    l18 = sqrt(6.0)
    l30 = A_init .* J_min .* J_max .* V_init .* 2.4e+1
    l31 = A_wayp .* J_min .* J_max .* V_wayp .* 2.4e+1
    l4 = l2 .^ 2
    l7 = l5 .^ 2
    l10 = l8 .^ 2
    l20 = J_min .* l12 .* 2.0
    l21 = J_max .* l9 .* 4.0
    l22 = J_min .* l3 .* 8.0
    l23 = J_max .* l3 .* 8.0
    l24 = J_min .* l6 .* 8.0
    l25 = J_max .* l6 .* 8.0
    l26 = P_init .* l12 .* 2.4e+1
    l27 = P_wayp .* l12 .* 2.4e+1
    l28 = V_init .* l12 .* 1.2e+1
    l29 = V_wayp .* l12 .* 1.2e+1
    l35 = -l30
    l36 = J_min .* J_max .* l2 .* 1.2e+1
    l37 = J_min .* J_max .* l5 .* 1.2e+1
    l38 = J_max .* V_init .* l2 .* 1.2e+1
    l39 = A_init .* V_init .* l11 .* 2.4e+1
    l40 = J_max .* V_wayp .* l2 .* 1.2e+1
    l41 = J_max .* V_init .* l5 .* 1.2e+1
    l42 = J_max .* V_wayp .* l5 .* 1.2e+1
    l43 = A_wayp .* V_wayp .* l11 .* 2.4e+1
    l44 = l2 .* l5 .* 6.0
    l45 = J_min .* P_init .* l11 .* 2.4e+1
    l46 = J_min .* P_wayp .* l11 .* 2.4e+1
    l47 = J_max .* V_init .* l8 .* 1.2e+1
    l48 = J_min .* V_init .* l11 .* 2.4e+1
    l49 = J_max .* V_wayp .* l8 .* 1.2e+1
    l50 = J_min .* V_wayp .* l11 .* 2.4e+1
    l51 = l2 .* l8 .* 6.0
    l52 = l2 .* l11 .* 6.0
    l53 = l5 .* l8 .* 6.0
    l54 = l5 .* l11 .* 6.0
    l55 = l8 .* l11 .* 5.0
    l56 = V_init .* V_wayp .* l11 .* 2.4e+1
    l70 = l11 .* l13 .* 1.2e+1
    l71 = l11 .* l14 .* 1.2e+1
    l15 = l4 .* 3.0
    l16 = l7 .* 3.0
    l32 = -l23
    l33 = -l24
    l34 = -l26
    l57 = -l38
    l58 = -l42
    l59 = -l43
    l60 = -l44
    l61 = -l46
    l62 = -l48
    l63 = -l50
    l64 = -l51
    l65 = -l52
    l66 = -l53
    l67 = -l54
    l69 = -l56
    l73 = -1.0 ./ (l10 - l20 - l21 + l55)
    l74 = 1.0 ./ (l10 - l20 - l21 + l55) .^ 2
    l76 = l74 .^ 2
    l78 = l15 + l16 + l40 + l41 + l57 + l58 + l60 + l69 + l70 + l71
    l81 = l22 + l25 + l27 + l31 + l32 + l33 + l34 + l35 + l39 + l45 + l59 + l61
    l84 = l28 + l29 + l36 + l37 + l47 + l49 + l62 + l63 + l64 + l65 + l66 + l67
    l79 = l78 .^ 2
    l80 = l78 .^ 3
    l82 = l81 .^ 2
    l85 = l84 .^ 2
    l86 = l84 .^ 3
    l88 = (l78 .* -4.0) ./ (l10 - l20 - l21 + l55)
    l89 = (l78 .* -1.2e+1) ./ (l10 - l20 - l21 + l55)
    l101 = l74 .* l78 .* l84 .* (4.0 ./ 3.0)
    l102 = l74 .* l78 .* l84 .* 7.2e+1
    l83 = l82 .^ 2
    l87 = l85 .^ 2
    l91 = l80 .* 1.0 ./ (l10 - l20 - l21 + l55) .^ 3 .* 2.56e+2
    l92 = l74 .* l82 .* 2.7e+1
    l94 = (l74 .* l82) ./ 2.0
    l95 = l74 .* l85
    l97 = l86 .* 1.0 ./ (l10 - l20 - l21 + l55) .^ 3 .* 2.0
    l100 = (l86 .* 1.0 ./ (l10 - l20 - l21 + l55) .^ 3) ./ 2.7e+1
    l105 = l76 .* l79 .* l85 .* 1.28e+2
    l107 = l82 .* l86 .* 1.0 ./ (l10 - l20 - l21 + l55) .^ 5 .* 4.0
    l108 = l76 .* l78 .* l82 .* l84 .* 1.44e+2
    l93 = l76 .* l83 .* 2.7e+1
    l98 = l95 ./ 3.0
    l104 = l78 .* l87 .* 1.0 ./ (l10 - l20 - l21 + l55) .^ 5 .* 1.6e+1
    l109 = l91 + l93 + l104 + l105 + l107 + l108
    l110 = sqrt(complex(l109))
    l111 = l17 .* l110 .* 3.0
    l112 = (l17 .* l110) ./ 1.8e+1
    l113 = l92 + l97 + l102 + l111
    l115 = l94 + l100 + l101 + l112
    l114 = sqrt(complex(l113))
    l116 = l115 .^ (1.0 ./ 3.0)
    l118 = 1.0 ./ l115 .^ (1.0 ./ 6.0)
    l117 = l116 .^ 2
    l121 = (l18 .* l81 .* l114 .* -3.0) ./ (l10 - l20 - l21 + l55)
    l122 = (l18 .* l81 .* l114 .* 3.0) ./ (l10 - l20 - l21 + l55)
    l123 = (l84 .* l116 .* -2.0) ./ (l10 - l20 - l21 + l55)
    l124 = (l84 .* l116 .* -6.0) ./ (l10 - l20 - l21 + l55)
    l119 = l117 .* 3.0
    l120 = l117 .* 9.0
    l125 = l89 + l95 + l120 + l124
    l126 = l88 + l98 + l119 + l123
    l127 = sqrt(complex(l126))
    l128 = 1.0 ./ l125 .^ (1.0 ./ 4.0)
    l130 = (l17 .* l78 .* l127 .* 1.2e+1) ./ (l10 - l20 - l21 + l55)
    l132 = (l17 .* l73 .* l85 .* l127) ./ (l10 - l20 - l21 + l55)
    l134 = l17 .* l117 .* l127 .* -9.0
    l135 = (l17 .* l118 .* l127) ./ 6.0
    l137 = (l17 .* l84 .* l116 .* l127 .* -1.2e+1) ./ (l10 - l20 - l21 + l55)
    l136 = -l135
    l138 = l121 + l130 + l132 + l134 + l137
    l139 = l122 + l130 + l132 + l134 + l137
    l140 = sqrt(complex(l138))
    l141 = sqrt(complex(l139))
    l142 = (l118 .* l128 .* l140) ./ 6.0
    l143 = (l118 .* l128 .* l141) ./ 6.0
    t3 = [0.0; l135 - l143; l135 + l143; l136 - l142; l136 + l142]

    l2 = t3 .^ 2
    t7 =
        @.(
            J_max .* V_init .* 2.0 - J_max .* V_wayp .* 2.0 + J_min .^ 2 .* l2 - A_init .^ 2 +
            A_wayp .^ 2 - A_wayp .* J_min .* t3 .* 2.0 + A_wayp .* J_max .* t3 .* 2.0 -
            J_min .* J_max .* l2
        ) ./ @.(J_max .^ 2 .* t3 .* 2.0 - J_min .* J_max .* t3 .* 2.0)

    t1 = -@.(A_init - A_wayp + J_min .* t3 + J_max .* t7) ./ J_max

    t6 = [0.0; 0.0; 0.0; 0.0; 0.0]

    t5 = [0.0; 0.0; 0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0; 0.0; 0.0]

    t2 = [0.0; 0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

    return t

end




# ╔═╡ 6c4ffad6-d1c8-4c24-80ea-78eca171f812
function abc_O_VP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
)

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_max .^ 2
    l6 = A_max .^ 3
    l8 = J_max .^ 2
    l9 = V_init .^ 2
    l10 = V_wayp .^ 2
    l11 = 1.0 ./ J_min
    l17 = sqrt(3.0)
    l18 = sqrt(6.0)
    l22 = A_init .* A_max .* J_max .* V_init .* 2.4e+1
    l4 = l2 .^ 2
    l7 = l5 .^ 2
    l12 = l11 .^ 2
    l13 = l11 .^ 3
    l15 = 1.0 ./ l8
    l20 = A_max .* l3 .* 8.0
    l21 = V_wayp .* l11 .* 4.0
    l23 = -l22
    l24 = A_max .* P_init .* l8 .* 2.4e+1
    l25 = A_max .* P_wayp .* l8 .* 2.4e+1
    l26 = J_max .* V_init .* l2 .* 1.2e+1
    l27 = J_max .* V_init .* l5 .* 1.2e+1
    l28 = l2 .* l5 .* 6.0
    l29 = (A_max .* l11) ./ 3.0
    l32 = l8 .* l9 .* 1.2e+1
    l33 = l8 .* l10 .* 1.2e+1
    l14 = l12 .^ 2
    l16 = l4 .* 3.0
    l30 = -l25
    l31 = -l28
    l34 = -l29
    l35 = -l32
    l36 = A_max .* V_wayp .* l12 .* (8.0 ./ 3.0)
    l37 = l5 .* l12 .* (2.0 ./ 3.0)
    l40 = V_wayp .* l5 .* l13 .* (4.0 ./ 9.0)
    l41 = V_wayp .* l5 .* l13 .* (1.6e+1 ./ 3.0)
    l43 = l6 .* l13 .* (8.0 ./ 2.7e+1)
    l19 = -l16
    l38 = l7 .* l14 .* (4.0 ./ 9.0)
    l39 = (l7 .* l14) ./ 2.7e+1
    l44 = -l41
    l45 = l21 + l37
    l51 = l36 + l43
    l42 = -l38
    l46 = l45 .^ 2
    l47 = l45 .^ 3
    l53 = l51 .^ 2
    l61 = l7 + l19 + l20 + l23 + l24 + l26 + l27 + l30 + l31 + l33 + l35
    l48 = l46 .^ 2
    l49 = l47 .* 2.0
    l52 = l47 ./ 2.7e+1
    l54 = l53 .^ 2
    l56 = l53 .* 2.7e+1
    l58 = l53 ./ 2.0
    l59 = l47 .* l53 .* 4.0
    l62 = l12 .* l15 .* l61 .* 4.0
    l63 = (l12 .* l15 .* l61) ./ 3.0
    l50 = -l49
    l55 = -l52
    l57 = l54 .* 2.7e+1
    l60 = -l59
    l64 = -l63
    l65 = l39 + l40 + l64
    l66 = l65 .^ 2
    l67 = l65 .^ 3
    l69 = l45 .* l65 .* (4.0 ./ 3.0)
    l70 = l45 .* l65 .* 7.2e+1
    l71 = l48 .* l65 .* 1.6e+1
    l75 = l45 .* l53 .* l65 .* 1.44e+2
    l68 = l67 .* 2.56e+2
    l72 = -l69
    l73 = -l70
    l74 = l46 .* l66 .* 1.28e+2
    l76 = -l75
    l77 = l57 + l60 + l68 + l71 + l74 + l76
    l78 = sqrt(complex(l77))
    l79 = l17 .* l78 .* 3.0
    l80 = (l17 .* l78) ./ 1.8e+1
    l81 = l50 + l56 + l73 + l79
    l83 = l55 + l58 + l72 + l80
    l82 = sqrt(complex(l81))
    l84 = l83 .^ (1.0 ./ 3.0)
    l86 = 1.0 ./ l83 .^ (1.0 ./ 6.0)
    l85 = l84 .^ 2
    l88 = l45 .* l84 .* 6.0
    l89 = l18 .* l51 .* l82 .* 3.0
    l87 = l85 .* 9.0
    l90 = -l89
    l91 = l42 + l44 + l46 + l62 + l87 + l88
    l92 = sqrt(complex(l91))
    l93 = 1.0 ./ l91 .^ (1.0 ./ 4.0)
    l94 = l46 .* l92
    l96 = l65 .* l92 .* 1.2e+1
    l98 = l85 .* l92 .* -9.0
    l99 = (l86 .* l92) ./ 6.0
    l101 = l45 .* l84 .* l92 .* 1.2e+1
    l95 = -l94
    l100 = -l99
    l102 = l89 + l95 + l96 + l98 + l101
    l103 = l90 + l95 + l96 + l98 + l101
    l104 = sqrt(complex(l102))
    l105 = sqrt(complex(l103))
    l106 = (l86 .* l93 .* l104) ./ 6.0
    l107 = (l86 .* l93 .* l105) ./ 6.0
    t3 = [l34 + l100 - l106; l34 + l100 + l106; l34 + l99 - l107; l34 + l99 + l107]

    t2 =
        (
            (
                J_max .* V_init .* 2.0 - J_max .* V_wayp .* 2.0 - A_init .^ 2 +
                A_max .^ 2 +
                A_max .* J_max .* t3 .* 2.0 +
                J_min .* J_max .* t3 .^ 2
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_max .* J_max)

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6; l6; l6]

    t7 = [0.0; 0.0; 0.0; 0.0]

    t6 = [0.0; 0.0; 0.0; 0.0]

    t5 = [0.0; 0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

    return t

end



# ╔═╡ 0ec6f1d2-f4c5-4de9-a2cf-e32960006423
function abcde_O_VP(P_init, V_init, A_init, P_wayp, V_wayp, _, V_max, _, A_max, _, J_max, J_min)

    l2 = -V_max
    l3 = sqrt(2.0)
    l5 = 1.0 ./ sqrt(complex(J_min))
    l4 = V_wayp + l2
    l6 = sqrt(complex(l4))
    l7 = l3 .* l5 .* l6
    t5 = [l7; -l7]

    l2 = A_init .^ 2
    l3 = A_max .^ 2
    l5 = J_min .^ 2
    l6 = J_max .^ 2
    l4 = l3 .^ 2
    t4 =
        (
            (
                l4 .* l5 - l4 .* l6 - l2 .^ 2 .* l5 .* 3.0 + A_init .^ 3 .* A_max .* l5 .* 8.0 -
                l2 .* l3 .* l5 .* 6.0 - V_init .^ 2 .* l5 .* l6 .* 1.2e+1 +
                V_max .^ 2 .* l5 .* l6 .* 1.2e+1 +
                A_max .* J_min .^ 3 .* l6 .* t5 .^ 3 .* 4.0 +
                A_max .* P_init .* l5 .* l6 .* 2.4e+1 - A_max .* P_wayp .* l5 .* l6 .* 2.4e+1 +
                J_max .* V_init .* l2 .* l5 .* 1.2e+1 +
                J_max .* V_init .* l3 .* l5 .* 1.2e+1 - J_min .* V_max .* l3 .* l6 .* 1.2e+1 +
                A_max .* V_max .* l5 .* l6 .* t5 .* 2.4e+1 -
                A_init .* A_max .* J_max .* V_init .* l5 .* 2.4e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_max .* V_max .* l5 .* l6)

    l2 = A_init .^ 2
    l3 = A_max .^ 2
    l4 = J_max .* V_init .* 2.0
    l5 = J_max .* V_max .* 2.0
    l6 = 1.0 ./ A_max
    l7 = 1.0 ./ J_min
    l8 = 1.0 ./ J_max
    l9 = -l4
    l10 = -l3
    l11 = J_max .* l3 .* l7
    l12 = l2 + l5 + l9 + l10 + l11
    l13 = (l6 .* l8 .* l12) ./ 2.0
    t2 = [l13; l13]

    l2 = 1.0 ./ J_min
    l3 = A_max .* l2
    l4 = -l3
    t3 = [l4; l4]

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end


# ╔═╡ a9209d85-0320-49b1-9bb6-3c078a5c78df
function abcdef_O_VP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    _,
    V_max,
    _,
    A_max,
    A_min,
    J_max,
    J_min,
)

    l2 = A_max .^ 2
    t2 =
        (
            -l2 - J_max .* V_init .* 2.0 +
            J_max .* V_max .* 2.0 +
            A_init .^ 2 +
            (J_max .* l2) ./ J_min
        ) ./ (A_max .* J_max .* 2.0)

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = A_max .^ 2
    l5 = A_max .^ 3
    l7 = J_min .^ 2
    l8 = J_max .^ 2
    l9 = t2 .^ 2
    l6 = l4 .^ 2
    t4 =
        -(
            l6 .* l7 .* -3.0 - l6 .* l8 .* 3.0 - l2 .^ 2 .* l7 .* 3.0 +
            l3 .^ 2 .* l8 +
            J_min .* J_max .* l6 .* 6.0 +
            A_min .* l5 .* l7 .* 4.0 +
            A_min .* l5 .* l8 .* 8.0 +
            A_init .^ 3 .* A_min .* l7 .* 8.0 +
            l2 .* l4 .* l7 .* 6.0 - l3 .* l4 .* l8 .* 6.0 - V_init .^ 2 .* l7 .* l8 .* 1.2e+1 +
            V_wayp .^ 2 .* l7 .* l8 .* 1.2e+1 +
            J_min .* l5 .* l8 .* t2 .* 1.2e+1 - J_max .* l5 .* l7 .* t2 .* 1.2e+1 -
            l4 .* l7 .* l8 .* l9 .* 1.2e+1 - A_min .* J_min .* J_max .* l5 .* 1.2e+1 -
            A_min .* A_max .* l2 .* l7 .* 1.2e+1 + A_min .* P_init .* l7 .* l8 .* 2.4e+1 -
            A_min .* P_wayp .* l7 .* l8 .* 2.4e+1 - J_min .* J_max .* l2 .* l3 .* 6.0 -
            J_min .* J_max .* l2 .* l4 .* 6.0 +
            J_min .* J_max .* l3 .* l4 .* 6.0 +
            J_min .* V_init .* l3 .* l8 .* 1.2e+1 +
            J_max .* V_init .* l2 .* l7 .* 1.2e+1 +
            J_min .* V_init .* l4 .* l8 .* 1.2e+1 - J_max .* V_init .* l4 .* l7 .* 1.2e+1 +
            A_min .* A_max .* l7 .* l8 .* l9 .* 1.2e+1 -
            A_min .* J_max .* l2 .* l7 .* t2 .* 1.2e+1 -
            A_min .* J_min .* l4 .* l8 .* t2 .* 2.4e+1 +
            A_min .* J_max .* l4 .* l7 .* t2 .* 1.2e+1 +
            A_max .* J_min .* l3 .* l8 .* t2 .* 1.2e+1 +
            A_max .* J_max .* l2 .* l7 .* t2 .* 1.2e+1 +
            A_min .* V_init .* l7 .* l8 .* t2 .* 2.4e+1 -
            A_max .* V_init .* l7 .* l8 .* t2 .* 2.4e+1 +
            A_min .* A_max .* J_min .* J_max .* l2 .* 1.2e+1 -
            A_init .* A_min .* J_max .* V_init .* l7 .* 2.4e+1 -
            A_min .* A_max .* J_min .* V_init .* l8 .* 2.4e+1 +
            A_min .* A_max .* J_max .* V_init .* l7 .* 2.4e+1
        ) ./ (
            A_min .* J_max .* l2 .* l7 .* -1.2e+1 - A_min .* J_min .* l4 .* l8 .* 1.2e+1 +
            A_min .* J_max .* l4 .* l7 .* 1.2e+1 +
            A_min .* V_init .* l7 .* l8 .* 2.4e+1 +
            A_min .* A_max .* l7 .* l8 .* t2 .* 2.4e+1
        )

    l2 = A_max .^ 2
    t6 =
        (
            (
                J_min .* l2 - J_max .* l2 - A_init .^ 2 .* J_min +
                A_min .^ 2 .* J_max +
                J_min .* J_max .* V_init .* 2.0 - J_min .* J_max .* V_wayp .* 2.0 +
                A_max .* J_min .* J_max .* t2 .* 2.0
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_min .* J_max)

    t5 = A_min ./ J_min

    t3 = -A_max ./ J_min

    t1 = -(A_init - A_max) ./ J_max

    t7 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end


# ╔═╡ 0aeeff22-9237-423a-9b3a-093892083c74
function abcdefg_O_VP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    _,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
)

    l2 = 1.0 ./ J_max
    l3 = -V_min
    l4 = sqrt(2.0)
    l5 = sqrt(J_max)
    l6 = V_wayp + l3
    l7 = sqrt(l6)
    l8 = l4 .* l5 .* l7
    t7 = [-l2 .* (A_min + l8); -l2 .* (A_min - l8)]

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = A_min .^ 3
    l5 = A_max .^ 2
    l6 = A_max .^ 3
    l8 = J_min .^ 2
    l9 = J_max .^ 2
    l10 = V_max .^ 2
    l11 = 1.0 ./ A_min
    l12 = J_min .* J_max .* V_min .* 2.0
    l13 = J_min .* J_max .* V_max .* 2.0
    l7 = l5 .^ 2
    l14 = J_min .* l3
    l15 = J_max .* l3
    l16 = -l13
    l17 = -l15
    l18 = l12 + l14 + l16 + l17
    t4 =
        (
            (
                l7 .* l8 - l7 .* l9 - l2 .^ 2 .* l8 .* 3.0 + A_max .* l4 .* l8 .* 3.0 -
                A_min .* l6 .* l9 .* 6.0 +
                A_max .* l4 .* l9 +
                A_init .^ 3 .* A_max .* l8 .* 8.0 - l2 .* l5 .* l8 .* 6.0 +
                l8 .* l9 .* l10 .* 1.2e+1 - V_init .^ 2 .* l8 .* l9 .* 1.2e+1 -
                J_max .* l6 .* l11 .* l18 .* 6.0 +
                A_max .* J_max .^ 3 .* l8 .* t7 .^ 3 .* 4.0 +
                A_min .* J_min .* J_max .* l6 .* 6.0 +
                A_min .* A_max .* l2 .* l8 .* 6.0 +
                A_max .* P_init .* l8 .* l9 .* 2.4e+1 - A_max .* P_wayp .* l8 .* l9 .* 2.4e+1 +
                J_max .* V_init .* l2 .* l8 .* 1.2e+1 +
                J_max .* V_init .* l5 .* l8 .* 1.2e+1 - J_min .* V_max .* l5 .* l9 .* 1.2e+1 +
                A_max .* l8 .* l15 .* t7 .* 1.2e+1 - A_max .* J_min .* l2 .* l11 .* l18 .* 6.0 +
                A_max .* V_min .* l8 .* l9 .* t7 .* 2.4e+1 +
                J_min .* V_min .* l6 .* l9 .* l11 .* 1.2e+1 -
                J_min .* V_max .* l6 .* l9 .* l11 .* 1.2e+1 -
                A_max .* l8 .* l9 .* l10 .* l11 .* 1.2e+1 +
                A_min .* A_max .* l8 .* l9 .* t7 .^ 2 .* 1.2e+1 +
                A_max .* V_min .^ 2 .* l8 .* l9 .* l11 .* 1.2e+1 -
                A_min .* A_max .* J_min .* J_max .* l2 .* 6.0 -
                A_init .* A_max .* J_max .* V_init .* l8 .* 2.4e+1 +
                A_min .* A_max .* J_max .* V_min .* l8 .* 1.2e+1 +
                A_min .* A_max .* J_min .* V_max .* l9 .* 1.2e+1 +
                A_max .* J_max .* V_min .* l2 .* l8 .* l11 .* 1.2e+1 -
                A_max .* J_max .* V_max .* l2 .* l8 .* l11 .* 1.2e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_max .* V_max .* l8 .* l9)

    l2 = A_min .^ 2
    l3 = J_min .* V_max .* 2.0
    l4 = J_max .* V_min .* 2.0
    l5 = 1.0 ./ A_min
    l6 = 1.0 ./ J_min
    l7 = 1.0 ./ J_max
    l8 = l2 + l3
    l9 = l2 + l4
    l10 = J_min .* l9
    l11 = J_max .* l8
    l12 = -l11
    l13 = l10 + l12
    l14 = (l5 .* l6 .* l7 .* l13) ./ 2.0
    t6 = [l14; l14]

    l2 = A_init .^ 2
    l3 = A_max .^ 2
    l4 = J_max .* V_init .* 2.0
    l5 = J_max .* V_max .* 2.0
    l6 = 1.0 ./ A_max
    l7 = 1.0 ./ J_min
    l8 = 1.0 ./ J_max
    l9 = -l4
    l10 = -l3
    l11 = J_max .* l3 .* l7
    l12 = l2 + l5 + l9 + l10 + l11
    l13 = (l6 .* l8 .* l12) ./ 2.0
    t2 = [l13; l13]

    l2 = 1.0 ./ J_min
    l3 = A_min .* l2
    t5 = [l3; l3]

    l2 = 1.0 ./ J_min
    l3 = A_max .* l2
    l4 = -l3
    t3 = [l4; l4]

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t = [t1 t2 t3 t4 t5 t6 t7]

end


# ╔═╡ 74fcd9c4-ec46-4af5-a0e7-70433aca7a4b
function abcdeg_O_VP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    _,
    V_max,
    V_min,
    A_max,
    _,
    J_max,
    J_min,
)

    l2 = -J_min
    l3 = -V_min
    l4 = sqrt(2.0)
    l5 = sqrt(J_max)
    l6 = l5 .^ 3
    l7 = J_max + l2
    l8 = V_max + l3
    l9 = V_wayp + l3
    l10 = J_min .* l5
    l11 = sqrt(complex(l2))
    l13 = sqrt(complex(l7))
    l14 = sqrt(complex(l8))
    l15 = sqrt(complex(l9))
    l17 = J_min .* l4 .* l15
    l18 = J_max .* l4 .* l15
    l20 = l4 .* l11 .* l13 .* l14
    t7 = [(l17 - l18 + l20) ./ (l6 - l10); (l18 + l20 + l2 .* l4 .* l15) ./ (l6 - l10)]

    l2 = J_min .^ 2
    l3 = J_min .* J_max
    l4 = -J_max
    l5 = -V_max
    l6 = sqrt(2.0)
    l7 = sqrt(J_max)
    l8 = -l3
    l9 = J_min + l4
    l10 = V_min + l5
    l11 = l2 + l8
    l13 = J_min .* l9 .* l10
    l12 = 1.0 ./ l11
    l14 = -l13
    l15 = sqrt(complex(l14))
    l16 = l6 .* l7 .* l12 .* l15
    t5 = [l16; l16]

    l2 = A_init .^ 2
    l3 = A_max .^ 2
    l5 = J_min .^ 2
    l6 = J_min .^ 3
    l7 = J_max .^ 2
    l4 = l3 .^ 2
    t4 =
        (
            (
                l4 .* l5 - l4 .* l7 - l2 .^ 2 .* l5 .* 3.0 + A_init .^ 3 .* A_max .* l5 .* 8.0 -
                l2 .* l3 .* l5 .* 6.0 - V_init .^ 2 .* l5 .* l7 .* 1.2e+1 +
                V_max .^ 2 .* l5 .* l7 .* 1.2e+1 +
                A_max .* l6 .* l7 .* t5 .^ 3 .* 4.0 +
                A_max .* J_max .^ 3 .* l5 .* t7 .^ 3 .* 4.0 +
                A_max .* P_init .* l5 .* l7 .* 2.4e+1 - A_max .* P_wayp .* l5 .* l7 .* 2.4e+1 +
                J_max .* V_init .* l2 .* l5 .* 1.2e+1 +
                J_max .* V_init .* l3 .* l5 .* 1.2e+1 - J_min .* V_max .* l3 .* l7 .* 1.2e+1 +
                A_max .* V_max .* l5 .* l7 .* t5 .* 2.4e+1 +
                A_max .* V_max .* l5 .* l7 .* t7 .* 2.4e+1 +
                A_max .* l6 .* l7 .* t5 .* t7 .^ 2 .* 1.2e+1 +
                A_max .* l6 .* l7 .* t5 .^ 2 .* t7 .* 1.2e+1 -
                A_init .* A_max .* J_max .* V_init .* l5 .* 2.4e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_max .* V_max .* l5 .* l7)

    l2 = A_init .^ 2
    l3 = A_max .^ 2
    l4 = J_max .* V_init .* 2.0
    l5 = J_max .* V_max .* 2.0
    l6 = 1.0 ./ A_max
    l7 = 1.0 ./ J_min
    l8 = 1.0 ./ J_max
    l9 = -l4
    l10 = -l3
    l11 = J_max .* l3 .* l7
    l12 = l2 + l5 + l9 + l10 + l11
    l13 = (l6 .* l8 .* l12) ./ 2.0
    t2 = [l13; l13]

    l2 = 1.0 ./ J_min
    l3 = A_max .* l2
    l4 = -l3
    t3 = [l4; l4]

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t6 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end




# ╔═╡ afa52d9d-d7e9-4271-bccf-75aa46eb03ae
function abcef_O_VP(P_init, V_init, A_init, P_wayp, V_wayp, _, _, _, A_max, A_min, J_max, J_min)

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_min .^ 2
    l6 = A_min .^ 3
    l8 = A_max .^ 2
    l9 = A_max .^ 3
    l11 = J_min .^ 2
    l12 = J_max .^ 2
    l13 = V_init .^ 2
    l14 = V_wayp .^ 2
    l15 = -A_max
    l16 = sqrt(3.0)
    l20 = A_min .* J_min .* J_max .* V_wayp .* 6.0
    l21 = A_max .* J_min .* J_max .* V_wayp .* 6.0
    l4 = l2 .^ 2
    l7 = l5 .^ 2
    l10 = l8 .^ 2
    l18 = A_min + l15
    l19 = J_max .* l6 .* 3.0
    l22 = J_min .* J_max .* l5
    l23 = A_min .* J_min .* J_max .* l15
    l24 = A_min .* J_max .* l8 .* 3.0
    l25 = A_max .* J_max .* l5 .* 6.0
    l32 = A_min .* A_max .* l3 .* l11 .* 8.0
    l33 = l5 .* l9 .* l12 .* 3.0
    l34 = l6 .* l8 .* l12 .* 3.0
    l35 = A_init .* A_min .* A_max .* J_max .* V_init .* l11 .* 2.4e+1
    l38 = A_min .* A_max .* P_init .* l11 .* l12 .* 2.4e+1
    l39 = A_min .* A_max .* P_wayp .* l11 .* l12 .* 2.4e+1
    l40 = A_min .* J_max .* V_init .* l2 .* l11 .* 1.2e+1
    l41 = A_min .* J_max .* V_init .* l8 .* l11 .* 1.2e+1
    l42 = A_min .* l2 .* l8 .* l11 .* 6.0
    l45 = A_min .* l11 .* l12 .* l13 .* 1.2e+1
    l46 = A_max .* l11 .* l12 .* l14 .* 1.2e+1
    l26 = A_min .* l10 .* l11
    l27 = A_min .* l10 .* l12
    l28 = A_max .* l7 .* l12
    l29 = A_min .* l4 .* l11 .* 3.0
    l36 = -l34
    l37 = -l35
    l43 = -l39
    l44 = -l42
    l47 = l22 + l23
    l48 = -l45
    l30 = -l29
    l31 = -l27
    l49 = 1.0 ./ l47
    l50 = l26 + l28 + l30 + l31 + l32 + l33 + l36 + l37 + l38 + l40 + l41 + l43 + l44 + l46 + l48
    l51 = l18 .* l50
    l52 = -l51
    l53 = sqrt(complex(l52))
    l54 = l16 .* l53
    t6 = [
        l49 .* (l19 - l20 + l21 + l24 - l25 - l54) .* (-1.0 ./ 6.0)
        l49 .* (l19 - l20 + l21 + l24 - l25 + l54) .* (-1.0 ./ 6.0)
    ]

    l2 = A_max .^ 2
    t2 =
        (
            (
                J_min .* l2 - J_max .* l2 - A_init .^ 2 .* J_min +
                A_min .^ 2 .* J_max +
                J_min .* J_max .* V_init .* 2.0 - J_min .* J_max .* V_wayp .* 2.0 +
                A_min .* J_min .* J_max .* t6 .* 2.0
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_max .* J_min .* J_max)

    l2 = -A_max
    l3 = 1.0 ./ J_min
    l4 = A_min + l2
    l5 = l3 .* l4
    t3 = [l5; l5]

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t7 = [0.0; 0.0]

    t5 = [0.0; 0.0]

    t4 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end



# ╔═╡ f8a3fb52-3c13-4af1-bb40-a25ccd35ae3d
function abcefg_O_VP(args...)

    t1 = 0.0

    t2 = 0.0

    t3 = 0.0

    t4 = 0.0

    t5 = 0.0

    t6 = 0.0

    t7 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 8a5ce707-74af-4e00-b96a-fc0a2fd53bfc
function abceg_O_VP(args...)

    t1 = 0.0

    t2 = 0.0

    t3 = 0.0

    t4 = 0.0

    t5 = 0.0

    t6 = 0.0

    t7 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ a90035a1-d5ef-493a-8fa7-2822ee6d8632
function ac_O_VP(args...)

    t1 = 0.0

    t2 = 0.0

    t3 = 0.0

    t4 = 0.0

    t5 = 0.0

    t6 = 0.0

    t7 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end


# ╔═╡ 8d823ed9-788c-4c27-b864-9d541a72bd24
function acde_O_VP(P_init, V_init, A_init, P_wayp, V_wayp, _, V_max, _, _, _, J_max, J_min)

    l2 = A_init .^ 2
    l3 = J_max .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_init .* 2.0
    l8 = J_max .* V_max .* 2.0
    l9 = -J_max
    l10 = -l7
    l11 = -l6
    l12 = J_min + l9
    l13 = l3 + l11
    l15 = l2 + l8 + l10
    l14 = 1.0 ./ l13
    l16 = J_min .* l12 .* l15
    l17 = sqrt(complex(l16))
    t1 = [l14 .* (l4 - l5 + l17); -l14 .* (-l4 + l5 + l17)]

    l2 = t1 .^ 2
    t5 =
        -sqrt(
            J_min .* V_init .* -2.0 + J_min .* V_wayp .* 2.0 + J_max .^ 2 .* l2 + A_init .^ 2 -
            A_init .* J_min .* t1 .* 2.0 + A_init .* J_max .* t1 .* 2.0 - J_min .* J_max .* l2,
        ) ./ J_min

    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = J_max .^ 2
    l5 = t1 .^ 2
    l6 = t1 .^ 3
    t4 =
        (
            P_init .* l3 .* 6.0 - P_wayp .* l3 .* 6.0 +
            J_max .^ 3 .* l6 .* 2.0 +
            A_init .^ 3 .* 2.0 +
            J_min .^ 3 .* t5 .^ 3 - A_init .* J_min .* V_init .* 6.0 +
            A_init .* l3 .* l5 .* 3.0 +
            A_init .* l4 .* l5 .* 6.0 - J_min .* l4 .* l6 .* 3.0 + J_max .* l3 .* l6 -
            J_min .* l2 .* t1 .* 6.0 + J_max .* l2 .* t1 .* 6.0 - J_min .* l2 .* t5 .* 3.0 +
            V_init .* l3 .* t1 .* 6.0 +
            V_init .* l3 .* t5 .* 6.0 +
            A_init .* l3 .* t1 .* t5 .* 6.0 - J_min .* l4 .* l5 .* t5 .* 3.0 +
            J_max .* l3 .* l5 .* t5 .* 3.0 - A_init .* J_min .* J_max .* l5 .* 9.0 -
            J_min .* J_max .* V_init .* t1 .* 6.0 - A_init .* J_min .* J_max .* t1 .* t5 .* 6.0
        ) ./ (
            J_min .* l2 .* 3.0 - V_init .* l3 .* 6.0 - A_init .* l3 .* t1 .* 6.0 +
            J_min .* l4 .* l5 .* 3.0 - J_max .* l3 .* l5 .* 3.0 +
            A_init .* J_min .* J_max .* t1 .* 6.0
        )

    t3 = -(A_init + J_max .* t1) ./ J_min

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end


# ╔═╡ 824bf677-c5da-45e8-beb3-64ab55e4c132
function acdef_O_VP(P_init, V_init, A_init, P_wayp, V_wayp, _, V_max, _, _, A_min, J_max, J_min)

    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = J_min .* J_max
    l5 = J_max .* V_init .* 2.0
    l6 = J_max .* V_max .* 2.0
    l7 = -J_max
    l8 = -l5
    l9 = -l4
    l10 = J_min + l7
    l11 = l3 + l9
    l13 = l2 + l6 + l8
    l12 = 1.0 ./ l11
    l14 = J_min .* l10 .* l13
    l15 = sqrt(complex(l14))
    l16 = l12 .* l15
    t3 = [l16; -l16]

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = J_min .^ 2
    l5 = J_min .^ 3
    l7 = J_max .^ 2
    l8 = J_min .^ 5
    l9 = t3 .^ 2
    l10 = t3 .^ 3
    l6 = l4 .^ 2
    l11 = l9 .^ 2
    t4 =
        -(
            l2 .^ 2 .* l4 .* 3.0 - l3 .^ 2 .* l7 +
            l4 .^ 3 .* l11 .* 3.0 +
            A_min .* l8 .* l10 .* 4.0 - J_max .* l8 .* l11 .* 6.0 -
            A_init .^ 3 .* A_min .* l4 .* 8.0 - l2 .* l6 .* l9 .* 6.0 +
            l6 .* l7 .* l11 .* 3.0 +
            V_init .^ 2 .* l4 .* l7 .* 1.2e+1 - V_wayp .^ 2 .* l4 .* l7 .* 1.2e+1 +
            J_max .* l2 .* l5 .* l9 .* 6.0 - J_max .* l3 .* l5 .* l9 .* 6.0 -
            V_init .* l5 .* l7 .* l9 .* 1.2e+1 + l3 .* l4 .* l7 .* l9 .* 6.0 -
            A_min .* J_max .* l6 .* l10 .* 1.2e+1 - A_min .* P_init .* l4 .* l7 .* 2.4e+1 +
            A_min .* P_wayp .* l4 .* l7 .* 2.4e+1 +
            J_min .* J_max .* l2 .* l3 .* 6.0 - J_max .* V_init .* l2 .* l4 .* 1.2e+1 -
            J_min .* V_init .* l3 .* l7 .* 1.2e+1 +
            J_max .* V_init .* l6 .* l9 .* 1.2e+1 +
            A_min .* l5 .* l7 .* l10 .* 8.0 - A_min .* l2 .* l5 .* t3 .* 1.2e+1 +
            A_min .* J_max .* V_init .* l5 .* t3 .* 2.4e+1 +
            A_min .* J_max .* l2 .* l4 .* t3 .* 1.2e+1 -
            A_min .* V_init .* l4 .* l7 .* t3 .* 2.4e+1 +
            A_init .* A_min .* J_max .* V_init .* l4 .* 2.4e+1
        ) ./ (
            A_min .* J_max .* l2 .* l4 .* 1.2e+1 - A_min .* J_max .* l6 .* l9 .* 1.2e+1 -
            A_min .* V_init .* l4 .* l7 .* 2.4e+1 + A_min .* l5 .* l7 .* l9 .* 1.2e+1
        )

    l2 = t3 .^ 2
    t6 =
        (
            (
                J_max .* V_init .* 2.0 - J_max .* V_wayp .* 2.0 + J_min .^ 2 .* l2 - A_init .^ 2 -
                J_min .* J_max .* l2 + (A_min .^ 2 .* J_max) ./ J_min
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_max)

    l2 = 1.0 ./ J_min
    l3 = A_min .* l2
    t5 = [l3; l3]

    t1 = -(A_init + J_min .* t3) ./ J_max

    t7 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end


# ╔═╡ d503b72d-258e-4158-a48c-3e6e94ae9cd0
function acdefg_O_VP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    _,
    V_max,
    V_min,
    _,
    A_min,
    J_max,
    J_min,
)

    l2 = 1.0 ./ J_max
    l3 = -V_min
    l4 = sqrt(2.0)
    l5 = sqrt(J_max)
    l6 = V_wayp + l3
    l7 = sqrt(complex(l6))
    l8 = l4 .* l5 .* l7
    l9 = -l8
    l10 = A_min + l8
    l11 = A_min + l9
    l12 = l2 .* l10
    l13 = l2 .* l11
    l14 = -l12
    l15 = -l13
    t7 = [l14; l15; l14; l15]

    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = J_min .* J_max
    l5 = J_max .* V_init .* 2.0
    l6 = J_max .* V_max .* 2.0
    l7 = -J_max
    l8 = -l5
    l9 = -l4
    l10 = J_min + l7
    l11 = l3 + l9
    l13 = l2 + l6 + l8
    l12 = 1.0 ./ l11
    l14 = J_min .* l10 .* l13
    l15 = sqrt(complex(l14))
    l16 = l12 .* l15
    l17 = -l16
    t3 = [l16; l16; l17; l17]

    l2 = A_min .^ 2
    l3 = t3 .^ 2
    t6 =
        (
            l2 - J_max .* V_init .* 2.0 + J_max .* V_min .* 2.0 - J_min .^ 2 .* l3 +
            A_init .^ 2 +
            J_min .* J_max .* l3 - (J_max .* l2) ./ J_min
        ) ./ (A_min .* J_max .* 2.0)

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = J_min .^ 2
    l5 = J_min .^ 3
    l7 = J_max .^ 2
    l8 = t3 .^ 2
    l9 = t3 .^ 3
    l6 = l4 .^ 2
    t4 =
        (
            A_init .^ 3 .* l4 .* 2.0 + A_min .^ 3 .* l7 - J_min .^ 5 .* l9 +
            J_max .^ 3 .* l4 .* t7 .^ 3 +
            J_max .* l6 .* l9 .* 3.0 +
            P_init .* l4 .* l7 .* 6.0 - P_wayp .* l4 .* l7 .* 6.0 - l5 .* l7 .* l9 .* 2.0 +
            l2 .* l5 .* t3 .* 3.0 - J_max .* l2 .* l4 .* t3 .* 3.0 -
            J_max .* l2 .* l4 .* t6 .* 3.0 - J_max .* l2 .* l4 .* t7 .* 3.0 +
            J_min .* l3 .* l7 .* t6 .* 3.0 +
            J_min .* l3 .* l7 .* t7 .* 3.0 +
            J_max .* l6 .* l8 .* t6 .* 3.0 +
            J_max .* l6 .* l8 .* t7 .* 3.0 +
            V_init .* l4 .* l7 .* t3 .* 6.0 +
            V_init .* l4 .* l7 .* t6 .* 6.0 +
            V_init .* l4 .* l7 .* t7 .* 6.0 - l5 .* l7 .* l8 .* t6 .* 3.0 -
            l5 .* l7 .* l8 .* t7 .* 3.0 +
            A_min .* l4 .* l7 .* t6 .^ 2 .* 3.0 +
            A_min .* l4 .* l7 .* t7 .^ 2 .* 3.0 - A_min .* J_min .* J_max .* l2 .* 3.0 -
            A_init .* J_max .* V_init .* l4 .* 6.0 +
            A_min .* J_min .* V_init .* l7 .* 6.0 +
            A_min .* J_max .* l5 .* l8 .* 3.0 - J_max .* V_init .* l5 .* t3 .* 6.0 -
            A_min .* l4 .* l7 .* l8 .* 3.0 + A_min .* l4 .* l7 .* t6 .* t7 .* 6.0
        ) ./
        (l4 .* (J_max .* l2 - V_init .* l7 .* 2.0 - J_max .* l4 .* l8 + J_min .* l7 .* l8) .* 3.0)

    l2 = 1.0 ./ J_min
    l3 = A_min .* l2
    t5 = [l3; l3; l3; l3]

    t1 = -(A_init + J_min .* t3) ./ J_max

    t2 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ f7f691e4-a553-4395-be19-420a16f1b3af
function acdeg_O_VP(_, _, _, _, _, _, _, _, _, _, _, _)

    t1 = 0.0

    t2 = 0.0

    t3 = 0.0

    t4 = 0.0

    t5 = 0.0

    t6 = 0.0

    t7 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 01d03880-52d4-437d-8c05-94d4d000982a
function acef_O_VP(P_init, V_init, A_init, P_wayp, V_wayp, _, _, _, _, A_min, J_max, J_min)

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_min .^ 2
    l7 = J_min .^ 2
    l8 = J_min .^ 3
    l10 = J_max .^ 2
    l11 = V_init .^ 2
    l12 = V_wayp .^ 2
    l15 = sqrt(3.0)
    l16 = sqrt(6.0)
    l22 = A_init .* A_min .* J_max .* V_init .* 2.4e+1
    l4 = l2 .^ 2
    l6 = l5 .^ 2
    l9 = l7 .^ 2
    l18 = J_max .* l8 .* 6.0
    l19 = A_min .* l3 .* 8.0
    l20 = A_min .* l8 .* 8.0
    l23 = J_min .* J_max .* l2 .* 6.0
    l24 = A_min .* J_min .* l10 .* 4.0
    l25 = J_min .* J_max .* l5 .* 6.0
    l26 = -l22
    l28 = A_min .* J_max .* l7 .* 1.2e+1
    l29 = A_min .* P_init .* l10 .* 2.4e+1
    l30 = A_min .* P_wayp .* l10 .* 2.4e+1
    l31 = J_max .* V_init .* l2 .* 1.2e+1
    l32 = J_max .* V_init .* l5 .* 1.2e+1
    l33 = l2 .* l5 .* 6.0
    l34 = J_min .* V_init .* l10 .* 1.2e+1
    l35 = J_max .* V_init .* l7 .* 1.2e+1
    l36 = l2 .* l7 .* 6.0
    l37 = l5 .* l7 .* 6.0
    l38 = l7 .* l10 .* 3.0
    l44 = l10 .* l11 .* 1.2e+1
    l45 = l10 .* l12 .* 1.2e+1
    l13 = l4 .* 3.0
    l14 = l9 .* 3.0
    l21 = -l18
    l39 = -l28
    l40 = -l30
    l41 = -l33
    l46 = -l44
    l17 = -l13
    l47 = l14 + l21 + l38
    l52 = l20 + l24 + l39
    l48 = 1.0 ./ l47
    l53 = l52 .^ 2
    l54 = l52 .^ 3
    l64 = l6 + l17 + l19 + l26 + l29 + l31 + l32 + l40 + l41 + l45 + l46
    l49 = l48 .^ 2
    l50 = l48 .^ 3
    l55 = l53 .^ 2
    l57 = (l48 .* l52) ./ 4.0
    l63 = -l48 .* (l23 - l25 - l34 + l35 - l36 + l37)
    l69 = l48 .* l64
    l51 = l49 .^ 2
    l58 = l49 .* l53 .* (3.0 ./ 8.0)
    l59 = (l50 .* l54) ./ 8.0
    l65 = l49 .* l52 .* (l23 - l25 - l34 + l35 - l36 + l37) .* (-1.0 ./ 2.0)
    l67 = l50 .* l53 .* (l23 - l25 - l34 + l35 - l36 + l37) .* (3.0 ./ 4.0)
    l68 = l50 .* l53 .* (l23 - l25 - l34 + l35 - l36 + l37) .* (-1.0 ./ 1.6e+1)
    l70 = l69 .* 1.2e+1
    l60 = l51 .* l55 .* (3.0 ./ 2.56e+2)
    l61 = l51 .* l55 .* (9.0 ./ 6.4e+1)
    l71 = -l70
    l72 = l58 + l63
    l80 = l59 + l65
    l62 = -l61
    l73 = l72 .^ 2
    l74 = l72 .^ 3
    l81 = l80 .^ 2
    l86 = l60 + l68 + l69
    l75 = l73 .^ 2
    l76 = l74 .* 2.0
    l78 = l74 ./ 2.7e+1
    l82 = l81 .^ 2
    l83 = l81 .* 2.7e+1
    l85 = l81 ./ 2.0
    l87 = l86 .^ 2
    l88 = l86 .^ 3
    l90 = l74 .* l81 .* 4.0
    l92 = l72 .* l86 .* (4.0 ./ 3.0)
    l93 = l72 .* l86 .* 7.2e+1
    l98 = l72 .* l81 .* l86 .* 1.44e+2
    l77 = -l76
    l79 = -l78
    l84 = l82 .* 2.7e+1
    l89 = l88 .* 2.56e+2
    l91 = -l90
    l94 = -l92
    l95 = -l93
    l96 = l75 .* l86 .* 1.6e+1
    l97 = l73 .* l87 .* 1.28e+2
    l99 = -l98
    l100 = l84 + l89 + l91 + l96 + l97 + l99
    l101 = sqrt(complex(l100))
    l102 = l15 .* l101 .* 3.0
    l103 = (l15 .* l101) ./ 1.8e+1
    l104 = l77 + l83 + l95 + l102
    l106 = l79 + l85 + l94 + l103
    l105 = sqrt(complex(l104))
    l107 = l106 .^ (1.0 ./ 3.0)
    l109 = 1.0 ./ l106 .^ (1.0 ./ 6.0)
    l108 = l107 .^ 2
    l111 = l72 .* l107 .* 6.0
    l112 = l16 .* l80 .* l105 .* 3.0
    l110 = l108 .* 9.0
    l113 = -l112
    l114 = l62 + l67 + l71 + l73 + l110 + l111
    l115 = sqrt(complex(l114))
    l116 = 1.0 ./ l114 .^ (1.0 ./ 4.0)
    l117 = l73 .* l115
    l119 = l86 .* l115 .* 1.2e+1
    l121 = l108 .* l115 .* -9.0
    l122 = (l109 .* l115) ./ 6.0
    l124 = l72 .* l107 .* l115 .* 1.2e+1
    l118 = -l117
    l123 = -l122
    l125 = l112 + l118 + l119 + l121 + l124
    l126 = l113 + l118 + l119 + l121 + l124
    l127 = sqrt(complex(l125))
    l128 = sqrt(complex(l126))
    l129 = (l109 .* l116 .* l127) ./ 6.0
    l130 = (l109 .* l116 .* l128) ./ 6.0
    t3 = [l57 + l123 - l130; l57 + l123 + l130; l57 + l122 - l129; l57 + l122 + l129]

    l2 = t3 .^ 2
    t6 =
        (
            (
                J_max .* V_init .* 2.0 - J_max .* V_wayp .* 2.0 + J_min .^ 2 .* l2 - A_init .^ 2 +
                A_min .^ 2 - A_min .* J_min .* t3 .* 2.0 + A_min .* J_max .* t3 .* 2.0 -
                J_min .* J_max .* l2
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_max)

    t1 = -(A_init - A_min + J_min .* t3) ./ J_max

    t7 = [0.0; 0.0; 0.0; 0.0]

    t5 = [0.0; 0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0; 0.0]

    t2 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 6438ac63-cfd0-4671-a81f-1f4f2a4c67f4
function acefg_O_VP(_, _, _, _, _, _, _, _, _, _, _, _)

    t1 = 0.0

    t2 = 0.0

    t3 = 0.0

    t4 = 0.0

    t5 = 0.0

    t6 = 0.0

    t7 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 770397eb-eaf3-4319-a97f-191070fdb326
function aceg_O_VP(_, _, _, _, _, _, _, _, _, _, _, _)

    t1 = 0.0

    t2 = 0.0

    t3 = 0.0

    t4 = 0.0

    t5 = 0.0

    t6 = 0.0

    t7 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ c5aa3952-4f29-4574-b371-32609f796c2d
function abc_O_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, _, _, A_max, _, J_max, J_min)

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_max .^ 2
    l6 = A_max .^ 3
    l8 = A_wayp .^ 2
    l9 = A_wayp .^ 3
    l10 = J_min .^ 2
    l11 = J_max .^ 2
    l12 = V_init .^ 2
    l13 = 1.0 ./ A_max
    l14 = 1.0 ./ J_min
    l15 = 1.0 ./ J_max
    l16 = A_max .* A_wayp .* J_max .* 6.0
    l17 = J_min .* J_max .* V_init .* 6.0
    l18 = sqrt(3.0)
    l4 = l2 .^ 2
    l7 = l5 .^ 2
    l19 = J_min .* l2 .* 3.0
    l20 = J_min .* l5 .* 3.0
    l21 = J_max .* l5 .* 6.0
    l26 = A_max .* l9 .* l11 .* 4.0
    l27 = A_init .* A_max .* J_max .* V_init .* l10 .* 2.4e+1
    l28 = A_max .* l3 .* l10 .* 8.0
    l30 = A_wayp .* l6 .* l11 .* 1.2e+1
    l31 = A_max .* P_init .* l10 .* l11 .* 2.4e+1
    l32 = A_max .* P_wayp .* l10 .* l11 .* 2.4e+1
    l33 = J_max .* V_init .* l2 .* l10 .* 1.2e+1
    l34 = J_max .* V_init .* l5 .* l10 .* 1.2e+1
    l35 = l2 .* l5 .* l10 .* 6.0
    l41 = l5 .* l8 .* l11 .* 1.2e+1
    l42 = l10 .* l11 .* l12 .* 1.2e+1
    l22 = l7 .* l10
    l23 = l4 .* l10 .* 3.0
    l24 = l7 .* l11 .* 4.0
    l29 = -l26
    l36 = -l28
    l37 = -l30
    l38 = -l31
    l39 = -l33
    l40 = -l34
    l25 = -l22
    l43 = l23 + l24 + l25 + l27 + l29 + l32 + l35 + l36 + l37 + l38 + l39 + l40 + l41 + l42
    l44 = sqrt(complex(l43))
    l45 = l18 .* l44
    t2 = [
        l13 .* l14 .* l15 .* (l16 + l17 - l19 + l20 - l21 + l45) .* (-1.0 ./ 6.0)
        l13 .* l14 .* l15 .* (l16 + l17 - l19 + l20 - l21 - l45) .* (-1.0 ./ 6.0)
    ]

    l2 = -A_wayp
    l3 = 1.0 ./ J_min
    l4 = A_max + l2
    l5 = l3 .* l4
    l6 = -l5
    t3 = [l6; l6]

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t5 = [0.0; 0.0]

    t4 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 3842a0ee-d222-4877-bad7-985cd2c5a904
function abcde_O_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, A_max, _, J_max, J_min)

    l2 = A_init .^ 2
    l3 = A_max .^ 2
    l5 = J_min .^ 2
    l6 = J_max .^ 2
    l4 = l3 .^ 2
    t4 =
        (
            (
                l4 .* l5 - l4 .* l6 - l2 .^ 2 .* l5 .* 3.0 +
                A_init .^ 3 .* A_max .* l5 .* 8.0 +
                A_max .* A_wayp .^ 3 .* l6 .* 4.0 - l2 .* l3 .* l5 .* 6.0 -
                V_init .^ 2 .* l5 .* l6 .* 1.2e+1 +
                V_max .^ 2 .* l5 .* l6 .* 1.2e+1 +
                A_max .* P_init .* l5 .* l6 .* 2.4e+1 - A_max .* P_wayp .* l5 .* l6 .* 2.4e+1 +
                J_max .* V_init .* l2 .* l5 .* 1.2e+1 +
                J_max .* V_init .* l3 .* l5 .* 1.2e+1 - J_min .* V_max .* l3 .* l6 .* 1.2e+1 -
                A_init .* A_max .* J_max .* V_init .* l5 .* 2.4e+1 +
                A_max .* A_wayp .* J_min .* V_max .* l6 .* 2.4e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_max .* V_max .* l5 .* l6)

    t5 = A_wayp ./ J_min

    l2 = A_max .^ 2
    t2 =
        (
            -l2 - J_max .* V_init .* 2.0 +
            J_max .* V_max .* 2.0 +
            A_init .^ 2 +
            (J_max .* l2) ./ J_min
        ) ./ (A_max .* J_max .* 2.0)

    t3 = -A_max ./ J_min

    t1 = -(A_init - A_max) ./ J_max

    t7 = 0.0

    t6 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 55eccfa2-2b79-4881-935c-efe66cf21b8c
function abcdefg_O_AP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    _,
    A_wayp,
    V_max,
    _,
    A_max,
    A_min,
    J_max,
    J_min,
)

    l2 = A_min .^ 2
    l3 = A_wayp .^ 2
    t6 = (J_min .* l2 - J_min .* l3 - J_max .* l2 + J_max .* l3) ./ (A_min .* J_min .* J_max .* 2.0)

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = A_max .^ 2
    l6 = J_min .^ 2
    l7 = J_max .^ 2
    l8 = -A_wayp
    l5 = l4 .^ 2
    l9 = A_min + l8
    t4 =
        (
            (
                l5 .* l6 - l5 .* l7 - l2 .^ 2 .* l6 .* 3.0 +
                A_init .^ 3 .* A_max .* l6 .* 8.0 +
                A_min .^ 3 .* A_max .* l7 .* 4.0 - l2 .* l4 .* l6 .* 6.0 -
                A_max .* l6 .* l9 .^ 3 .* 4.0 - V_init .^ 2 .* l6 .* l7 .* 1.2e+1 +
                V_max .^ 2 .* l6 .* l7 .* 1.2e+1 +
                A_min .* A_max .* l6 .* l9 .^ 2 .* 1.2e+1 +
                A_max .* P_init .* l6 .* l7 .* 2.4e+1 - A_max .* P_wayp .* l6 .* l7 .* 2.4e+1 +
                J_max .* V_init .* l2 .* l6 .* 1.2e+1 +
                J_max .* V_init .* l4 .* l6 .* 1.2e+1 - J_min .* V_max .* l4 .* l7 .* 1.2e+1 -
                A_max .* J_min .* J_max .* l3 .* l9 .* 1.2e+1 -
                A_max .* J_max .* V_max .* l6 .* l9 .* 2.4e+1 +
                A_max .* J_min .* l3 .* l7 .* t6 .* 1.2e+1 +
                A_max .* V_max .* l6 .* l7 .* t6 .* 2.4e+1 +
                A_min .* A_max .* l6 .* l7 .* t6 .^ 2 .* 1.2e+1 -
                A_init .* A_max .* J_max .* V_init .* l6 .* 2.4e+1 +
                A_min .* A_max .* J_min .* V_max .* l7 .* 2.4e+1 -
                A_min .* A_max .* J_max .* l6 .* l9 .* t6 .* 2.4e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_max .* V_max .* l6 .* l7)

    t7 = -(A_min - A_wayp) ./ J_max

    l2 = A_max .^ 2
    t2 =
        (
            -l2 - J_max .* V_init .* 2.0 +
            J_max .* V_max .* 2.0 +
            A_init .^ 2 +
            (J_max .* l2) ./ J_min
        ) ./ (A_max .* J_max .* 2.0)

    t5 = A_min ./ J_min

    t3 = -A_max ./ J_min

    t1 = -(A_init - A_max) ./ J_max

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 54c21086-df4a-4780-8d5d-e5fd25762f4a
function abcefg_O_AP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    _,
    A_wayp,
    V_max,
    _,
    A_max,
    A_min,
    J_max,
    J_min,
)

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_min .^ 2
    l6 = A_min .^ 3
    l8 = A_max .^ 2
    l9 = A_max .^ 3
    l11 = A_wayp .^ 2
    l12 = A_wayp .^ 3
    l14 = J_min .^ 2
    l15 = J_max .^ 2
    l16 = V_init .^ 2
    l17 = V_max .^ 2
    l18 = -A_max
    l19 = sqrt(3.0)
    l20 = A_min .* A_max .* J_min .* J_max
    l24 = A_min .* J_min .* J_max .* V_init .* 6.0
    l25 = A_max .* J_min .* J_max .* V_init .* 6.0
    l4 = l2 .^ 2
    l7 = l5 .^ 2
    l10 = l8 .^ 2
    l13 = l11 .^ 2
    l21 = A_min + l18
    l22 = J_min .* l9 .* 3.0
    l23 = J_max .* l9 .* 3.0
    l26 = J_min .* J_max .* l8
    l27 = A_min .* J_min .* J_max .* l18
    l28 = A_min .* J_min .* l2 .* 3.0
    l29 = A_max .* J_min .* l2 .* 3.0
    l30 = A_min .* J_min .* l8 .* 3.0
    l31 = A_max .* J_max .* l5 .* 3.0
    l32 = A_min .* J_max .* l8 .* 6.0
    l42 = l12 .* l20 .* 1.2e+1
    l46 = A_min .* A_max .* l3 .* l14 .* 8.0
    l47 = A_min .* A_max .* l12 .* l14 .* 8.0
    l48 = l5 .* l9 .* l15 .* 3.0
    l49 = l6 .* l8 .* l15 .* 3.0
    l50 = A_init .* A_min .* A_max .* J_max .* V_init .* l14 .* 2.4e+1
    l51 = A_min .* A_max .* A_wayp .* J_max .* V_max .* l14 .* 2.4e+1
    l52 = A_max .* J_min .* J_max .* l5 .* l11 .* 6.0
    l57 = A_min .* A_max .* P_init .* l14 .* l15 .* 2.4e+1
    l58 = A_min .* A_max .* P_wayp .* l14 .* l15 .* 2.4e+1
    l59 = A_min .* J_max .* V_init .* l2 .* l14 .* 1.2e+1
    l60 = A_min .* J_max .* V_init .* l8 .* l14 .* 1.2e+1
    l61 = A_max .* J_max .* V_max .* l5 .* l14 .* 1.2e+1
    l62 = A_max .* J_min .* V_max .* l11 .* l15 .* 1.2e+1
    l63 = A_max .* J_max .* V_max .* l11 .* l14 .* 1.2e+1
    l64 = A_min .* l2 .* l8 .* l14 .* 6.0
    l65 = A_max .* l5 .* l11 .* l14 .* 6.0
    l70 = A_min .* l14 .* l15 .* l16 .* 1.2e+1
    l71 = A_max .* l14 .* l15 .* l17 .* 1.2e+1
    l33 = A_max .* J_min .* J_max .* l13 .* 6.0
    l34 = A_min .* l10 .* l14
    l36 = A_min .* l10 .* l15
    l37 = A_max .* l7 .* l15
    l39 = A_min .* l4 .* l14 .* 3.0
    l40 = A_max .* l13 .* l14 .* 3.0
    l41 = A_max .* l13 .* l15 .* 3.0
    l44 = l7 .* l14 .* l18
    l53 = -l47
    l54 = -l49
    l55 = -l50
    l56 = -l52
    l66 = -l58
    l67 = -l61
    l68 = -l63
    l69 = -l64
    l72 = l26 + l27
    l73 = -l70
    l38 = -l33
    l43 = -l39
    l45 = -l36
    l74 = 1.0 ./ l72
    l75 =
        l34 +
        l37 +
        l38 +
        l40 +
        l41 +
        l42 +
        l43 +
        l44 +
        l45 +
        l46 +
        l48 +
        l51 +
        l53 +
        l54 +
        l55 +
        l56 +
        l57 +
        l59 +
        l60 +
        l62 +
        l65 +
        l66 +
        l67 +
        l68 +
        l69 +
        l71 +
        l73
    l76 = l21 .* l75
    l77 = -l76
    l78 = sqrt(complex(l77))
    l79 = l19 .* l78
    t2 = [
        (l74 .* (-l22 + l23 + l24 - l25 - l28 + l29 + l30 + l31 - l32 + l79)) ./ 6.0
        l74 .* (l22 - l23 - l24 + l25 + l28 - l29 - l30 - l31 + l32 + l79) .* (-1.0 ./ 6.0)
    ]

    l2 = A_min .^ 2
    l3 = A_max .^ 2
    l4 = A_wayp .^ 2
    t6 =
        (
            J_min .* l2 - J_min .* l3 - J_min .* l4 - J_max .* l2 +
            J_max .* l3 +
            J_max .* l4 +
            A_init .^ 2 .* J_min - J_min .* J_max .* V_init .* 2.0 +
            J_min .* J_max .* V_max .* 2.0 - A_max .* J_min .* J_max .* t2 .* 2.0
        ) ./ (A_min .* J_min .* J_max .* 2.0)

    l2 = -A_wayp
    l3 = 1.0 ./ J_max
    l4 = A_min + l2
    l5 = l3 .* l4
    l6 = -l5
    t7 = [l6; l6]

    l2 = -A_max
    l3 = 1.0 ./ J_min
    l4 = A_min + l2
    l5 = l3 .* l4
    t3 = [l5; l5]

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t5 = [0.0; 0.0]

    t4 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 19eca6d8-a4e7-499a-ae40-56f68e07d031
function abceg_O_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, A_max, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_max .^ 2
    l7 = A_wayp .^ 2
    l8 = A_wayp .^ 3
    l9 = J_min .^ 2
    l10 = J_max .^ 2
    l11 = J_max .^ 3
    l13 = J_max .^ 5
    l15 = V_init .^ 2
    l16 = V_max .^ 2
    l18 = sqrt(3.0)
    l19 = sqrt(6.0)
    l4 = l2 .^ 2
    l6 = l5 .^ 2
    l12 = l10 .^ 2
    l14 = l10 .^ 3
    l20 = J_min .* l13 .* 6.0
    l21 = A_max .* l13 .* 8.0
    l22 = A_wayp .* l13 .* 1.2e+1
    l40 = A_max .* A_wayp .* J_min .* l11 .* 3.6e+1
    l41 = A_max .* J_min .* V_max .* l11 .* 2.4e+1
    l42 = A_wayp .* J_min .* V_max .* l11 .* 2.4e+1
    l43 = A_max .* l8 .* l10 .* 4.0
    l44 = A_max .* l9 .* l11 .* 4.0
    l45 = J_min .* l5 .* l11 .* 6.0
    l46 = V_max .* l9 .* l11 .* 1.2e+1
    l47 = A_init .* A_max .* J_max .* V_init .* l9 .* 2.4e+1
    l48 = A_max .* A_wayp .* J_min .* V_max .* l10 .* 2.4e+1
    l50 = A_max .* l3 .* l9 .* 8.0
    l51 = A_max .* l7 .* l11 .* 1.2e+1
    l52 = A_wayp .* l5 .* l11 .* 1.2e+1
    l54 = A_wayp .* l9 .* l11 .* 1.2e+1
    l55 = J_min .* l7 .* l11 .* 2.4e+1
    l57 = A_max .* A_wayp .* l9 .* l10 .* 1.2e+1
    l58 = A_max .* J_min .* l7 .* l10 .* 1.2e+1
    l59 = A_wayp .* J_min .* l5 .* l10 .* 1.2e+1
    l60 = A_max .* P_init .* l9 .* l10 .* 2.4e+1
    l61 = A_max .* P_wayp .* l9 .* l10 .* 2.4e+1
    l62 = J_max .* V_init .* l2 .* l9 .* 1.2e+1
    l63 = J_max .* V_init .* l5 .* l9 .* 1.2e+1
    l64 = J_min .* V_max .* l5 .* l10 .* 1.2e+1
    l65 = A_max .* V_max .* l9 .* l10 .* 2.4e+1
    l66 = A_wayp .* V_max .* l9 .* l10 .* 2.4e+1
    l67 = l2 .* l5 .* l9 .* 6.0
    l77 = l7 .* l9 .* l10 .* 1.2e+1
    l78 = l9 .* l10 .* l15 .* 1.2e+1
    l79 = l9 .* l10 .* l16 .* 1.2e+1
    l17 = l14 .* 3.0
    l23 = -l20
    l24 = l6 .* l9
    l25 = l6 .* l10
    l26 = -l22
    l27 = A_max .* A_wayp .* l12 .* 2.4e+1
    l28 = A_max .* J_min .* l12 .* 1.2e+1
    l29 = A_wayp .* J_min .* l12 .* 2.4e+1
    l30 = J_min .* V_max .* l12 .* 1.2e+1
    l31 = l4 .* l9 .* 3.0
    l32 = l5 .* l12 .* 6.0
    l33 = l9 .* l12 .* 3.0
    l39 = l7 .* l12 .* 1.2e+1
    l56 = -l47
    l69 = -l54
    l73 = -l61
    l74 = -l64
    l76 = -l67
    l80 = -l78
    l35 = -l28
    l37 = -l31
    l38 = -l25
    l81 = l17 + l23 + l33
    l82 = 1.0 ./ l81
    l86 = l21 + l26 + l29 + l35 + l44 + l69
    l103 = l24 + l37 + l38 + l43 + l48 + l50 + l56 + l60 + l62 + l63 + l73 + l74 + l76 + l79 + l80
    l83 = l82 .^ 2
    l84 = l82 .^ 3
    l87 = l86 .^ 2
    l88 = l86 .^ 3
    l90 = (l82 .* l86) ./ 4.0
    l101 = -l82 .* (l41 - l42 - l51 + l52 + l58 - l59 - l65 + l66)
    l112 = l82 .* l103
    l85 = l83 .^ 2
    l89 = l87 .^ 2
    l91 = -l90
    l92 = l83 .* l87 .* (3.0 ./ 8.0)
    l93 = (l84 .* l88) ./ 8.0
    l105 = l83 .* l86 .* (l41 - l42 - l51 + l52 + l58 - l59 - l65 + l66) .* 3.0
    l106 = l83 .* l86 .* (l41 - l42 - l51 + l52 + l58 - l59 - l65 + l66) .* (-1.0 ./ 4.0)
    l109 = (l83 .* l86 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) ./ 2.0
    l110 =
        l84 .* l87 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77) .* (-3.0 ./ 4.0)
    l113 = l112 .* 1.2e+1
    l95 = l85 .* l89 .* (3.0 ./ 2.56e+2)
    l96 = l85 .* l89 .* (9.0 ./ 6.4e+1)
    l115 = (l92 + l82 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) .^ 2
    l118 = (l92 + l82 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) .^ 3 .* -2.0
    l119 =
        (l92 + l82 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) .^ 3 .*
        (-1.0 ./ 2.7e+1)
    l120 = l93 + l101 + l109
    l99 = -l96
    l117 = l115 .^ 2
    l121 = l120 .^ 2
    l128 =
        (
            l95 + l106 - l112 +
            (l84 .* l87 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) ./ 1.6e+1
        ) .^ 2
    l131 =
        (
            l95 + l106 - l112 +
            (l84 .* l87 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) ./ 1.6e+1
        ) .^ 3 .* 2.56e+2
    l132 =
        (l92 + l82 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) .* (
            l95 + l106 - l112 +
            (l84 .* l87 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) ./ 1.6e+1
        ) .* (4.0 ./ 3.0)
    l133 =
        (l92 + l82 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) .* (
            l95 + l106 - l112 +
            (l84 .* l87 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) ./ 1.6e+1
        ) .* 7.2e+1
    l122 = l121 .^ 2
    l123 = l121 .* 2.7e+1
    l125 = l121 ./ 2.0
    l126 =
        l121 .* (l92 + l82 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) .^ 3 .*
        -4.0
    l134 = -l132
    l135 = -l133
    l137 =
        l117 .* (
            l95 + l106 - l112 +
            (l84 .* l87 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) ./ 1.6e+1
        ) .* 1.6e+1
    l138 = l115 .* l128 .* 1.28e+2
    l139 =
        l121 .* (l92 + l82 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) .* (
            l95 + l106 - l112 +
            (l84 .* l87 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) ./ 1.6e+1
        ) .* 1.44e+2
    l124 = l122 .* 2.7e+1
    l140 = -l139
    l141 = l124 + l126 + l131 + l137 + l138 + l140
    l142 = sqrt(complex(l141))
    l143 = l18 .* l142 .* 3.0
    l144 = (l18 .* l142) ./ 1.8e+1
    l145 = l118 + l123 + l135 + l143
    l147 = l119 + l125 + l134 + l144
    l146 = sqrt(complex(l145))
    l148 = l147 .^ (1.0 ./ 3.0)
    l150 = 1.0 ./ l147 .^ (1.0 ./ 6.0)
    l149 = l148 .^ 2
    l153 = l148 .* (l92 + l82 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) .* 6.0
    l154 = l19 .* l120 .* l146 .* 3.0
    l151 = l149 .* 9.0
    l155 = -l154
    l156 = l99 + l105 + l110 + l113 + l115 + l151 + l153
    l157 = sqrt(complex(l156))
    l158 = 1.0 ./ l156 .^ (1.0 ./ 4.0)
    l159 = l115 .* l157
    l162 =
        l157 .* (
            l95 + l106 - l112 +
            (l84 .* l87 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) ./ 1.6e+1
        ) .* 1.2e+1
    l164 = l149 .* l157 .* -9.0
    l165 = (l150 .* l157) ./ 6.0
    l168 =
        l148 .* l157 .*
        (l92 + l82 .* (l27 + l30 - l32 - l39 - l40 + l45 - l46 + l55 + l57 - l77)) .* 1.2e+1
    l160 = -l159
    l166 = -l165
    l169 = l154 + l160 + l162 + l164 + l168
    l170 = l155 + l160 + l162 + l164 + l168
    l171 = sqrt(complex(l169))
    l172 = sqrt(complex(l170))
    l173 = (l150 .* l158 .* l171) ./ 6.0
    l174 = (l150 .* l158 .* l172) ./ 6.0
    t7 = [l91 + l166 - l173; l91 + l166 + l173; l91 + l165 - l174; l91 + l165 + l174]

    l2 = A_max .^ 2
    l3 = J_max .^ 2
    l4 = t7 .^ 2
    t2 =
        (
            -J_min .* l2 + J_max .* l2 + A_init .^ 2 .* J_min - J_max .^ 3 .* l4 -
            J_min .* J_max .* V_init .* 2.0 +
            J_min .* J_max .* V_max .* 2.0 +
            A_wayp .* l3 .* t7 .* 2.0 +
            J_min .* l3 .* l4 - A_wayp .* J_min .* J_max .* t7 .* 2.0
        ) ./ (A_max .* J_min .* J_max .* 2.0)

    t3 = -(A_max - A_wayp + J_max .* t7) ./ J_min

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6; l6; l6]

    t6 = [0.0; 0.0; 0.0; 0.0]

    t5 = [0.0; 0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ d7abc0d4-3701-4c59-b025-f0b0080cdec9
function ac_O_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, _, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l4 = A_wayp .^ 2
    l5 = A_wayp .^ 3
    l6 = J_min .^ 2
    l7 = J_min .^ 3
    l8 = J_max .^ 2
    l10 = A_wayp .* J_min .* J_max .* 6.0
    l11 = A_init .* J_max .* V_init .* 6.0
    l12 = A_wayp .* J_max .* V_init .* 6.0
    l13 = J_min .* J_max .* V_init .* 6.0
    l14 = sqrt(3.0)
    l9 = l3 .* 2.0
    l15 = -l10
    l16 = -l11
    l17 = A_wayp .* l2 .* 3.0
    l19 = J_min .* l2 .* 3.0
    l20 = J_max .* l2 .* 3.0
    l21 = A_wayp .* l6 .* 3.0
    l22 = J_min .* l4 .* 3.0
    l23 = A_wayp .* l8 .* 3.0
    l24 = J_max .* l4 .* 3.0
    l25 = J_min .* l8 .* 2.0
    l26 = J_max .* l6 .* 3.0
    l27 = P_init .* l8 .* 6.0
    l28 = P_wayp .* l8 .* 6.0
    l29 = V_init .* l8 .* 6.0
    l30 = -l17
    l33 = -l26
    l34 = -l28
    l36 = l15 + l21 + l23
    l35 = l7 + l25 + l33
    l40 = l36 .^ 2
    l41 = l36 .^ 3
    l43 = l5 + l9 + l12 + l16 + l27 + l30 + l34
    l37 = 1.0 ./ l35
    l38 = l37 .^ 2
    l39 = l37 .^ 3
    l44 = (l36 .* l37) ./ 3.0
    l47 = l37 .* (l13 - l19 + l20 + l22 - l24 - l29) .* (-1.0 ./ 3.0)
    l48 = (l37 .* l43) ./ 2.0
    l45 = (l38 .* l40) ./ 9.0
    l46 = (l39 .* l41) ./ 2.7e+1
    l49 = l36 .* l38 .* (l13 - l19 + l20 + l22 - l24 - l29) .* (-1.0 ./ 6.0)
    l50 = l45 + l47
    l53 = l46 + l48 + l49
    l51 = l50 .^ 3
    l54 = l53 .^ 2
    l52 = -l51
    l55 = l52 + l54
    l56 = sqrt(complex(l55))
    l57 = l53 + l56
    l58 = l57 .^ (1.0 ./ 3.0)
    l59 = 1.0 ./ l58
    l60 = l58 ./ 2.0
    l61 = -l60
    l62 = l50 .* l59
    l63 = -l62
    l64 = l62 ./ 2.0
    l65 = -l64
    l66 = l58 + l63
    l67 = l14 .* l66 .* 5.0e-1i
    t3 = [l44 + l58 + l62; l44 + l61 + l65 - l67; l44 + l61 + l65 + l67]

    t1 = -(A_init - A_wayp + J_min .* t3) ./ J_max

    t7 = [0.0; 0.0; 0.0]

    t6 = [0.0; 0.0; 0.0]

    t5 = [0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0]

    t2 = [0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 1d5505cc-c99a-407f-a318-bb51a408fc56
function acde_O_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_max .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_init .* 2.0
    l8 = J_max .* V_max .* 2.0
    l9 = -J_max
    l10 = -l7
    l11 = -l6
    l12 = J_min + l9
    l13 = l3 + l11
    l15 = l2 + l8 + l10
    l14 = 1.0 ./ l13
    l16 = J_min .* l12 .* l15
    l17 = sqrt(complex(l16))
    t1 = [l14 .* (l4 - l5 + l17); -l14 .* (-l4 + l5 + l17)]

    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = J_max .^ 2
    l5 = t1 .^ 2
    l6 = t1 .^ 3
    t4 =
        (
            A_wayp .* l2 .* -3.0 + P_init .* l3 .* 6.0 - P_wayp .* l3 .* 6.0 +
            J_max .^ 3 .* l6 .* 2.0 +
            A_init .^ 3 .* 2.0 +
            A_wayp .^ 3 - A_init .* J_min .* V_init .* 6.0 +
            A_wayp .* J_min .* V_init .* 6.0 +
            A_init .* l3 .* l5 .* 3.0 +
            A_init .* l4 .* l5 .* 6.0 - A_wayp .* l4 .* l5 .* 3.0 - J_min .* l4 .* l6 .* 3.0 +
            J_max .* l3 .* l6 - J_min .* l2 .* t1 .* 6.0 +
            J_max .* l2 .* t1 .* 6.0 +
            V_init .* l3 .* t1 .* 6.0 +
            A_init .* A_wayp .* J_min .* t1 .* 6.0 - A_init .* A_wayp .* J_max .* t1 .* 6.0 -
            A_init .* J_min .* J_max .* l5 .* 9.0 + A_wayp .* J_min .* J_max .* l5 .* 3.0 -
            J_min .* J_max .* V_init .* t1 .* 6.0
        ) ./ (
            J_min .* l2 .* 3.0 - V_init .* l3 .* 6.0 - A_init .* l3 .* t1 .* 6.0 +
            J_min .* l4 .* l5 .* 3.0 - J_max .* l3 .* l5 .* 3.0 +
            A_init .* J_min .* J_max .* t1 .* 6.0
        )

    l2 = 1.0 ./ J_min
    l3 = A_wayp .* l2
    t5 = [l3; l3]

    t3 = -(A_init + J_max .* t1) ./ J_min

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ f946ac96-d692-4fbe-bdd2-2542a8ec70ba
function acdefg_O_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, A_min, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_max .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_init .* 2.0
    l8 = J_max .* V_max .* 2.0
    l9 = -J_max
    l10 = -l7
    l11 = -l6
    l12 = J_min + l9
    l13 = l3 + l11
    l15 = l2 + l8 + l10
    l14 = 1.0 ./ l13
    l16 = J_min .* l12 .* l15
    l17 = sqrt(complex(l16))
    t1 = [l14 .* (l4 - l5 + l17); -l14 .* (-l4 + l5 + l17)]

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l4 = A_min .^ 2
    l6 = A_wayp .^ 2
    l7 = A_wayp .^ 3
    l9 = J_min .^ 2
    l10 = J_max .^ 2
    l11 = J_max .^ 3
    l13 = J_max .^ 5
    l14 = t1 .^ 2
    l15 = t1 .^ 3
    l5 = l4 .^ 2
    l8 = l6 .^ 2
    l12 = l10 .^ 2
    l16 = l14 .^ 2
    t4 =
        (
            (
                l5 .* l9 - l5 .* l10 - l8 .* l9 .* 3.0 - l8 .* l10 .* 3.0 +
                l2 .^ 2 .* l10 .* 3.0 +
                l10 .^ 3 .* l16 .* 3.0 +
                J_min .* J_max .* l8 .* 6.0 +
                A_init .* l13 .* l15 .* 1.2e+1 - A_min .* l3 .* l10 .* 8.0 +
                A_min .* l7 .* l9 .* 8.0 - A_min .* l13 .* l15 .* 8.0 - J_min .* l13 .* l16 .* 6.0 +
                l2 .* l4 .* l10 .* 6.0 - l4 .* l6 .* l9 .* 6.0 +
                l2 .* l12 .* l14 .* 1.8e+1 +
                l4 .* l12 .* l14 .* 6.0 +
                l9 .* l12 .* l16 .* 3.0 +
                l3 .* l11 .* t1 .* 1.2e+1 +
                V_init .^ 2 .* l9 .* l10 .* 1.2e+1 - V_max .^ 2 .* l9 .* l10 .* 1.2e+1 -
                J_min .* l2 .* l11 .* l14 .* 3.0e+1 - J_min .* l4 .* l11 .* l14 .* 6.0 -
                J_min .* l3 .* l10 .* t1 .* 1.2e+1 +
                V_init .* l9 .* l11 .* l14 .* 1.2e+1 +
                l2 .* l9 .* l10 .* l14 .* 1.2e+1 - A_min .* J_min .* J_max .* l7 .* 1.2e+1 -
                A_init .* A_min .* l12 .* l14 .* 2.4e+1 - A_init .* J_min .* l12 .* l15 .* 2.4e+1 +
                A_min .* J_min .* l12 .* l15 .* 1.2e+1 - A_min .* P_init .* l9 .* l10 .* 2.4e+1 +
                A_min .* P_wayp .* l9 .* l10 .* 2.4e+1 +
                J_min .* J_max .* l4 .* l6 .* 6.0 - J_min .* V_init .* l2 .* l10 .* 1.2e+1 -
                J_min .* V_init .* l4 .* l10 .* 1.2e+1 - J_min .* V_init .* l12 .* l14 .* 1.2e+1 +
                J_max .* V_max .* l4 .* l9 .* 1.2e+1 - J_min .* V_max .* l6 .* l10 .* 1.2e+1 +
                J_max .* V_max .* l6 .* l9 .* 1.2e+1 +
                A_init .* l9 .* l11 .* l15 .* 1.2e+1 - A_min .* l9 .* l11 .* l15 .* 4.0 +
                A_init .* l4 .* l11 .* t1 .* 1.2e+1 - A_min .* l2 .* l11 .* t1 .* 2.4e+1 +
                A_init .* A_min .* J_min .* l11 .* l14 .* 3.6e+1 -
                A_init .* J_min .* V_init .* l11 .* t1 .* 2.4e+1 +
                A_min .* J_min .* V_init .* l11 .* t1 .* 2.4e+1 -
                A_init .* A_min .* l9 .* l10 .* l14 .* 1.2e+1 -
                A_init .* J_min .* l4 .* l10 .* t1 .* 1.2e+1 +
                A_min .* J_min .* l2 .* l10 .* t1 .* 2.4e+1 +
                A_init .* V_init .* l9 .* l10 .* t1 .* 2.4e+1 -
                A_min .* V_init .* l9 .* l10 .* t1 .* 2.4e+1 +
                A_init .* A_min .* J_min .* V_init .* l10 .* 2.4e+1 -
                A_min .* A_wayp .* J_max .* V_max .* l9 .* 2.4e+1
            ) .* (-1.0 ./ 1.2e+1)
        ) ./ (
            A_min .* J_min .* l2 .* l10 + A_min .* J_min .* l12 .* l14 -
            A_min .* V_init .* l9 .* l10 .* 2.0 - A_min .* l9 .* l11 .* l14 +
            A_init .* A_min .* J_min .* l11 .* t1 .* 2.0 -
            A_init .* A_min .* l9 .* l10 .* t1 .* 2.0
        )

    l2 = -A_wayp
    l3 = 1.0 ./ J_min
    l4 = 1.0 ./ J_max
    l5 = A_min + l2
    t6 =
        (
            l3 .* (
                J_min .* V_max .* 2.0 + (A_init + J_max .* t1) .^ 2 + A_wayp .^ 2 -
                J_min .* (
                    V_init .* 2.0 +
                    A_init .* t1 .* 2.0 +
                    A_min .^ 2 .* l3 +
                    J_max .* t1 .^ 2 +
                    l4 .* l5 .^ 2 - A_min .* l4 .* l5 .* 2.0
                )
            )
        ) ./ (A_min .* 2.0)

    l2 = -A_wayp
    l3 = 1.0 ./ J_max
    l4 = A_min + l2
    l5 = l3 .* l4
    l6 = -l5
    t7 = [l6; l6]

    l2 = 1.0 ./ J_min
    l3 = A_min .* l2
    t5 = [l3; l3]

    t3 = -(A_init + J_max .* t1) ./ J_min

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 7fef1959-45d2-4129-ad5a-5e810f79cb39
function acefg_O_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, A_min, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_min .^ 2
    l7 = A_wayp .^ 2
    l8 = A_wayp .^ 3
    l10 = J_min .^ 2
    l11 = J_max .^ 2
    l12 = J_max .^ 3
    l14 = J_max .^ 5
    l16 = V_init .^ 2
    l17 = V_max .^ 2
    l19 = sqrt(3.0)
    l20 = sqrt(6.0)
    l4 = l2 .^ 2
    l6 = l5 .^ 2
    l9 = l7 .^ 2
    l13 = l11 .^ 2
    l15 = l11 .^ 3
    l21 = J_min .* l14 .* 6.0
    l22 = A_init .* l14 .* 1.2e+1
    l23 = A_min .* l14 .* 8.0
    l43 = l3 .* l12 .* 1.2e+1
    l46 = A_init .* A_min .* J_min .* l12 .* 3.6e+1
    l47 = A_min .* J_min .* J_max .* l8 .* 1.2e+1
    l48 = A_init .* J_min .* V_init .* l12 .* 2.4e+1
    l49 = A_min .* J_min .* V_init .* l12 .* 2.4e+1
    l50 = A_min .* l10 .* l12 .* 4.0
    l51 = J_min .* l5 .* l12 .* 6.0
    l52 = V_init .* l10 .* l12 .* 1.2e+1
    l53 = A_init .* A_min .* J_min .* V_init .* l11 .* 2.4e+1
    l54 = A_min .* A_wayp .* J_max .* V_max .* l10 .* 2.4e+1
    l55 = J_min .* J_max .* l5 .* l7 .* 6.0
    l57 = A_min .* l3 .* l11 .* 8.0
    l58 = A_init .* l5 .* l12 .* 1.2e+1
    l59 = A_min .* l2 .* l12 .* 2.4e+1
    l60 = A_min .* l8 .* l10 .* 8.0
    l61 = A_init .* l10 .* l12 .* 1.2e+1
    l62 = J_min .* l3 .* l11 .* 1.2e+1
    l63 = J_min .* l2 .* l12 .* 3.0e+1
    l67 = A_init .* A_min .* l10 .* l11 .* 1.2e+1
    l68 = A_init .* J_min .* l5 .* l11 .* 1.2e+1
    l69 = A_min .* J_min .* l2 .* l11 .* 2.4e+1
    l71 = A_min .* P_init .* l10 .* l11 .* 2.4e+1
    l72 = A_min .* P_wayp .* l10 .* l11 .* 2.4e+1
    l73 = J_min .* V_init .* l2 .* l11 .* 1.2e+1
    l74 = A_init .* V_init .* l10 .* l11 .* 2.4e+1
    l75 = J_min .* V_init .* l5 .* l11 .* 1.2e+1
    l76 = A_min .* V_init .* l10 .* l11 .* 2.4e+1
    l77 = J_max .* V_max .* l5 .* l10 .* 1.2e+1
    l78 = J_min .* V_max .* l7 .* l11 .* 1.2e+1
    l79 = J_max .* V_max .* l7 .* l10 .* 1.2e+1
    l80 = l2 .* l5 .* l11 .* 6.0
    l81 = l5 .* l7 .* l10 .* 6.0
    l93 = l2 .* l10 .* l11 .* 1.2e+1
    l94 = l10 .* l11 .* l16 .* 1.2e+1
    l95 = l10 .* l11 .* l17 .* 1.2e+1
    l18 = l15 .* 3.0
    l24 = -l21
    l25 = J_min .* J_max .* l9 .* 6.0
    l26 = l6 .* l10
    l27 = l6 .* l11
    l28 = -l23
    l29 = A_init .* A_min .* l13 .* 2.4e+1
    l30 = A_init .* J_min .* l13 .* 2.4e+1
    l31 = A_min .* J_min .* l13 .* 1.2e+1
    l33 = J_min .* V_init .* l13 .* 1.2e+1
    l34 = l4 .* l11 .* 3.0
    l35 = l5 .* l13 .* 6.0
    l36 = l9 .* l10 .* 3.0
    l37 = l9 .* l11 .* 3.0
    l38 = l10 .* l13 .* 3.0
    l44 = l2 .* l13 .* 1.8e+1
    l56 = -l48
    l64 = -l50
    l66 = -l53
    l70 = -l55
    l82 = -l59
    l83 = -l60
    l84 = -l62
    l87 = -l68
    l88 = -l72
    l89 = -l76
    l90 = -l77
    l91 = -l79
    l92 = -l80
    l96 = -l94
    l32 = -l25
    l40 = -l30
    l42 = -l34
    l45 = -l26
    l97 = l18 + l24 + l38
    l115 = l43 + l49 + l56 + l58 + l69 + l74 + l82 + l84 + l87 + l89
    l98 = 1.0 ./ l97
    l102 = l22 + l28 + l31 + l40 + l61 + l64
    l132 =
        l27 +
        l32 +
        l36 +
        l37 +
        l42 +
        l45 +
        l47 +
        l54 +
        l57 +
        l66 +
        l70 +
        l71 +
        l73 +
        l75 +
        l78 +
        l81 +
        l83 +
        l88 +
        l90 +
        l91 +
        l92 +
        l95 +
        l96
    l99 = l98 .^ 2
    l100 = l98 .^ 3
    l103 = l102 .^ 2
    l104 = l102 .^ 3
    l106 = (l98 .* l102) ./ 4.0
    l117 = l98 .* l115
    l133 = l98 .* l132
    l101 = l99 .^ 2
    l105 = l103 .^ 2
    l107 = -l106
    l108 = l99 .* l103 .* (3.0 ./ 8.0)
    l109 = (l100 .* l104) ./ 8.0
    l119 = (l99 .* l102 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) ./ 2.0
    l120 =
        l100 .* l103 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93) .* (-3.0 ./ 4.0)
    l122 = (l100 .* l103 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) ./ 1.6e+1
    l123 = l99 .* l102 .* l115 .* 3.0
    l125 = (l99 .* l102 .* l115) ./ 4.0
    l134 = l133 .* 1.2e+1
    l111 = l101 .* l105 .* (3.0 ./ 2.56e+2)
    l112 = l101 .* l105 .* (9.0 ./ 6.4e+1)
    l124 = -l123
    l127 = (l108 + l98 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) .^ 2
    l130 = (l108 + l98 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) .^ 3 .* -2.0
    l131 =
        (l108 + l98 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) .^ 3 .*
        (-1.0 ./ 2.7e+1)
    l135 = -l134
    l136 = l109 + l117 + l119
    l113 = -l112
    l129 = l127 .^ 2
    l137 = l136 .^ 2
    l143 = l111 + l122 + l125 + l133
    l138 = l137 .^ 2
    l139 = l137 .* 2.7e+1
    l141 = l137 ./ 2.0
    l142 =
        l137 .* (l108 + l98 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) .^ 3 .*
        -4.0
    l144 = l143 .^ 2
    l145 = l143 .^ 3
    l147 =
        l143 .* (l108 + l98 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) .*
        (-4.0 ./ 3.0)
    l148 =
        l143 .* (l108 + l98 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) .*
        -7.2e+1
    l149 = l129 .* l143 .* 1.6e+1
    l151 =
        l137 .* l143 .*
        (l108 + l98 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) .* -1.44e+2
    l140 = l138 .* 2.7e+1
    l146 = l145 .* 2.56e+2
    l150 = l127 .* l144 .* 1.28e+2
    l152 = l140 + l142 + l146 + l149 + l150 + l151
    l153 = sqrt(complex(l152))
    l154 = l19 .* l153 .* 3.0
    l155 = (l19 .* l153) ./ 1.8e+1
    l156 = l130 + l139 + l148 + l154
    l158 = l131 + l141 + l147 + l155
    l157 = sqrt(complex(l156))
    l159 = l158 .^ (1.0 ./ 3.0)
    l161 = 1.0 ./ l158 .^ (1.0 ./ 6.0)
    l160 = l159 .^ 2
    l164 =
        l159 .* (l108 + l98 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) .* 6.0
    l165 = l20 .* l136 .* l157 .* 3.0
    l162 = l160 .* 9.0
    l166 = -l165
    l167 = l113 + l120 + l124 + l127 + l135 + l162 + l164
    l168 = sqrt(complex(l167))
    l169 = 1.0 ./ l167 .^ (1.0 ./ 4.0)
    l170 = l127 .* l168
    l172 = l143 .* l168 .* 1.2e+1
    l174 = l160 .* l168 .* -9.0
    l175 = (l161 .* l168) ./ 6.0
    l178 =
        l159 .* l168 .*
        (l108 + l98 .* (l29 + l33 - l35 - l44 - l46 + l51 - l52 + l63 + l67 - l93)) .* 1.2e+1
    l171 = -l170
    l176 = -l175
    l179 = l165 + l171 + l172 + l174 + l178
    l180 = l166 + l171 + l172 + l174 + l178
    l181 = sqrt(complex(l179))
    l182 = sqrt(complex(l180))
    l183 = (l161 .* l169 .* l181) ./ 6.0
    l184 = (l161 .* l169 .* l182) ./ 6.0
    t1 = [l107 + l176 - l183; l107 + l176 + l183; l107 + l175 - l184; l107 + l175 + l184]

    l2 = J_max .* t1
    l3 = -A_min
    l4 = -A_wayp
    l5 = 1.0 ./ J_max
    l6 = A_min + l4
    l7 = A_init + l2 + l3
    t6 =
        (
            (
                J_min .* V_init .* 2.0 - J_min .* V_max .* 2.0 + A_wayp .* l4 + l7 .^ 2 -
                l7 .* (A_init + l2) .* 2.0 +
                A_init .* J_min .* t1 .* 2.0 +
                J_min .* l2 .* t1 +
                J_min .* l5 .* l6 .^ 2 - A_min .* J_min .* l5 .* l6 .* 2.0
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_min)

    l2 = -A_wayp
    l3 = 1.0 ./ J_max
    l4 = A_min + l2
    l5 = l3 .* l4
    l6 = -l5
    t7 = [l6; l6; l6; l6]

    t3 = -(A_init - A_min + J_max .* t1) ./ J_min

    t5 = [0.0; 0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0; 0.0]

    t2 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 30b54207-8ca6-4e05-b36f-c3ff91a5f991
function aceg_O_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_wayp .^ 2
    l6 = A_wayp .^ 3
    l8 = J_min .^ 2
    l9 = J_min .^ 3
    l11 = J_max .^ 2
    l12 = J_min .^ 5
    l13 = J_max .^ 3
    l15 = V_init .^ 2
    l16 = V_max .^ 2
    l17 = sqrt(3.0)
    l18 = sqrt(6.0)
    l4 = l2 .^ 2
    l7 = l5 .^ 2
    l10 = l8 .^ 2
    l14 = l8 .^ 3
    l20 = J_max .* l12 .* 4.0
    l30 = l9 .* l13 .* 2.0
    l33 = l3 .* l9 .* 8.0
    l35 = l6 .* l9 .* 8.0
    l37 = A_init .* J_max .* V_init .* l9 .* 2.4e+1
    l38 = A_wayp .* J_max .* V_max .* l9 .* 2.4e+1
    l39 = J_min .* l5 .* l13 .* 6.0
    l40 = P_init .* l8 .* l13 .* 2.4e+1
    l41 = P_init .* l9 .* l11 .* 2.4e+1
    l42 = P_wayp .* l8 .* l13 .* 2.4e+1
    l43 = P_wayp .* l9 .* l11 .* 2.4e+1
    l44 = V_init .* l8 .* l13 .* 1.2e+1
    l45 = V_init .* l9 .* l11 .* 2.4e+1
    l46 = V_max .* l8 .* l13 .* 1.2e+1
    l47 = V_max .* l9 .* l11 .* 2.4e+1
    l48 = J_min .* J_max .* l2 .* l5 .* 6.0
    l51 = J_max .* l3 .* l8 .* 8.0
    l52 = J_max .* l2 .* l9 .* 1.2e+1
    l53 = J_min .* l6 .* l11 .* 1.2e+1
    l54 = J_max .* l5 .* l9 .* 1.8e+1
    l55 = J_max .* l6 .* l8 .* 2.0e+1
    l60 = J_max .* V_init .* l2 .* l8 .* 1.2e+1
    l61 = A_init .* V_init .* l8 .* l11 .* 2.4e+1
    l62 = J_max .* V_max .* l2 .* l8 .* 1.2e+1
    l63 = J_min .* V_init .* l5 .* l11 .* 1.2e+1
    l64 = J_max .* V_init .* l5 .* l8 .* 1.2e+1
    l65 = J_min .* V_max .* l5 .* l11 .* 1.2e+1
    l66 = J_max .* V_max .* l5 .* l8 .* 1.2e+1
    l67 = A_wayp .* V_max .* l8 .* l11 .* 2.4e+1
    l68 = l2 .* l5 .* l8 .* 6.0
    l69 = l2 .* l8 .* l11 .* 6.0
    l70 = V_init .* V_max .* l8 .* l11 .* 2.4e+1
    l78 = l5 .* l8 .* l11 .* 1.8e+1
    l80 = l8 .* l11 .* l15 .* 1.2e+1
    l81 = l8 .* l11 .* l16 .* 1.2e+1
    l21 = J_min .* J_max .* l7 .* 6.0
    l23 = J_max .* V_init .* l10 .* 1.2e+1
    l24 = J_max .* V_max .* l10 .* 1.2e+1
    l25 = l4 .* l8 .* 3.0
    l26 = l2 .* l10 .* 6.0
    l27 = l7 .* l8 .* 3.0
    l28 = l7 .* l11 .* 3.0
    l29 = l5 .* l10 .* 6.0
    l31 = l10 .* l11 .* 5.0
    l49 = -l33
    l50 = -l38
    l56 = -l41
    l57 = -l42
    l58 = -l45
    l59 = -l47
    l71 = -l55
    l72 = -l60
    l73 = -l61
    l74 = -l63
    l75 = -l66
    l76 = -l68
    l77 = -l69
    l79 = -l70
    l82 = -l78
    l22 = -l21
    l32 = -l26
    l34 = -l29
    l84 = -1.0 ./ (l14 - l20 - l30 + l31)
    l85 = 1.0 ./ (l14 - l20 - l30 + l31) .^ 2
    l93 = l35 + l37 + l40 + l43 + l49 + l50 + l51 + l53 + l56 + l57 + l67 + l71 + l73
    l87 = l85 .^ 2
    l89 = l23 + l24 + l32 + l34 + l39 + l44 + l46 + l52 + l54 + l58 + l59 + l77 + l82
    l94 = l93 .^ 2
    l96 = l22 + l25 + l27 + l28 + l48 + l62 + l64 + l65 + l72 + l74 + l75 + l76 + l79 + l80 + l81
    l90 = l89 .^ 2
    l91 = l89 .^ 3
    l95 = l94 .^ 2
    l97 = l96 .^ 2
    l98 = l96 .^ 3
    l105 = l85 .* l94 .* 2.7e+1
    l107 = (l85 .* l94) ./ 2.0
    l108 = (l96 .* -4.0) ./ (l14 - l20 - l30 + l31)
    l109 = (l96 .* -1.2e+1) ./ (l14 - l20 - l30 + l31)
    l114 = l85 .* l89 .* l96 .* (4.0 ./ 3.0)
    l115 = l85 .* l89 .* l96 .* 7.2e+1
    l119 = l87 .* l89 .* l94 .* l96 .* 1.44e+2
    l92 = l90 .^ 2
    l99 = l85 .* l90
    l101 = l91 .* 1.0 ./ (l14 - l20 - l30 + l31) .^ 3 .* 2.0
    l104 = (l91 .* 1.0 ./ (l14 - l20 - l30 + l31) .^ 3) ./ 2.7e+1
    l106 = l87 .* l95 .* 2.7e+1
    l111 = l98 .* 1.0 ./ (l14 - l20 - l30 + l31) .^ 3 .* 2.56e+2
    l113 = l91 .* l94 .* 1.0 ./ (l14 - l20 - l30 + l31) .^ 5 .* 4.0
    l118 = l87 .* l90 .* l97 .* 1.28e+2
    l102 = l99 ./ 3.0
    l117 = l92 .* l96 .* 1.0 ./ (l14 - l20 - l30 + l31) .^ 5 .* 1.6e+1
    l120 = l106 + l111 + l113 + l117 + l118 + l119
    l121 = sqrt(complex(l120))
    l122 = l17 .* l121 .* 3.0
    l123 = (l17 .* l121) ./ 1.8e+1
    l124 = l101 + l105 + l115 + l122
    l126 = l104 + l107 + l114 + l123
    l125 = sqrt(complex(l124))
    l127 = l126 .^ (1.0 ./ 3.0)
    l129 = 1.0 ./ l126 .^ (1.0 ./ 6.0)
    l128 = l127 .^ 2
    l132 = (l89 .* l127 .* -2.0) ./ (l14 - l20 - l30 + l31)
    l133 = (l89 .* l127 .* -6.0) ./ (l14 - l20 - l30 + l31)
    l134 = (l18 .* l93 .* l125 .* -3.0) ./ (l14 - l20 - l30 + l31)
    l135 = (l18 .* l93 .* l125 .* 3.0) ./ (l14 - l20 - l30 + l31)
    l130 = l128 .* 3.0
    l131 = l128 .* 9.0
    l136 = l99 + l109 + l131 + l133
    l137 = l102 + l108 + l130 + l132
    l138 = sqrt(complex(l137))
    l139 = 1.0 ./ l136 .^ (1.0 ./ 4.0)
    l141 = (l17 .* l84 .* l90 .* l138) ./ (l14 - l20 - l30 + l31)
    l143 = (l17 .* l96 .* l138 .* 1.2e+1) ./ (l14 - l20 - l30 + l31)
    l145 = l17 .* l128 .* l138 .* -9.0
    l146 = (l17 .* l129 .* l138) ./ 6.0
    l148 = (l17 .* l89 .* l127 .* l138 .* -1.2e+1) ./ (l14 - l20 - l30 + l31)
    l147 = -l146
    l149 = l134 + l141 + l143 + l145 + l148
    l150 = l135 + l141 + l143 + l145 + l148
    l151 = sqrt(complex(l149))
    l152 = sqrt(complex(l150))
    l153 = (l129 .* l139 .* l151) ./ 6.0
    l154 = (l129 .* l139 .* l152) ./ 6.0
    t3 = [l147 - l154; l147 + l154; l146 - l153; l146 + l153]

    l2 = J_min .* t3
    l3 = -A_wayp
    l4 = A_init + l2 + l3
    t7 =
        (
            J_min .* l4 .^ 2 + J_max .* l2 .^ 2 + J_min .* J_max .* V_init .* 2.0 -
            J_min .* J_max .* V_max .* 2.0 - A_init .* J_min .* l4 .* 2.0 +
            A_wayp .* J_max .* l3 +
            J_max .* l2 .* (A_wayp - l2) .* 2.0
        ) ./ (
            J_max .^ 2 .* l2 .* 2.0 + A_init .* J_min .* J_max .* 2.0 -
            A_wayp .* J_min .* J_max .* 2.0 - J_min .* J_max .* l4 .* 2.0
        )

    t1 = -(A_init - A_wayp + J_min .* t3 + J_max .* t7) ./ J_max

    t6 = [0.0; 0.0; 0.0; 0.0]

    t5 = [0.0; 0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0; 0.0]

    t2 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 8403f1da-36fd-4142-a066-92bf2a880b7c
function abcdeg_O_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, A_max, _, J_max, J_min)
    t7 = [0.0; (A_wayp .* 2.0) ./ J_max]

    l2 = A_init .^ 2
    l3 = A_max .^ 2
    l5 = A_wayp .^ 2
    l6 = J_min .^ 2
    l7 = J_max .^ 2
    l8 = J_max .^ 3
    l10 = J_max .^ 5
    l11 = t7 .^ 2
    l12 = t7 .^ 3
    l4 = l3 .^ 2
    l9 = l7 .^ 2
    l13 = l11 .^ 2
    t4 =
        -@.(
            l4 .* l6 - l4 .* l7 - l2 .^ 2 .* l6 .* 3.0 +
            l7 .^ 3 .* l13 .* 3.0 +
            A_max .* l10 .* l12 .* 8.0 - A_wayp .* l10 .* l12 .* 1.2e+1 -
            J_min .* l10 .* l13 .* 6.0 +
            A_init .^ 3 .* A_max .* l6 .* 8.0 +
            A_max .* A_wayp .^ 3 .* l7 .* 4.0 - l2 .* l3 .* l6 .* 6.0 +
            l3 .* l9 .* l11 .* 6.0 +
            l5 .* l9 .* l11 .* 1.2e+1 +
            l6 .* l9 .* l13 .* 3.0 - V_init .^ 2 .* l6 .* l7 .* 1.2e+1 +
            V_max .^ 2 .* l6 .* l7 .* 1.2e+1 - J_min .* l3 .* l8 .* l11 .* 6.0 -
            J_min .* l5 .* l8 .* l11 .* 2.4e+1 +
            V_max .* l6 .* l8 .* l11 .* 1.2e+1 +
            l5 .* l6 .* l7 .* l11 .* 1.2e+1 - A_max .* A_wayp .* l9 .* l11 .* 2.4e+1 -
            A_max .* J_min .* l9 .* l12 .* 1.2e+1 +
            A_wayp .* J_min .* l9 .* l12 .* 2.4e+1 +
            A_max .* P_init .* l6 .* l7 .* 2.4e+1 - A_max .* P_wayp .* l6 .* l7 .* 2.4e+1 +
            J_max .* V_init .* l2 .* l6 .* 1.2e+1 +
            J_max .* V_init .* l3 .* l6 .* 1.2e+1 - J_min .* V_max .* l3 .* l7 .* 1.2e+1 -
            J_min .* V_max .* l9 .* l11 .* 1.2e+1 + A_max .* l6 .* l8 .* l12 .* 4.0 -
            A_wayp .* l6 .* l8 .* l12 .* 1.2e+1 + A_max .* l5 .* l8 .* t7 .* 1.2e+1 -
            A_wayp .* l3 .* l8 .* t7 .* 1.2e+1 + A_max .* A_wayp .* J_min .* l8 .* l11 .* 3.6e+1 -
            A_max .* J_min .* V_max .* l8 .* t7 .* 2.4e+1 +
            A_wayp .* J_min .* V_max .* l8 .* t7 .* 2.4e+1 -
            A_max .* A_wayp .* l6 .* l7 .* l11 .* 1.2e+1 -
            A_max .* J_min .* l5 .* l7 .* t7 .* 1.2e+1 +
            A_wayp .* J_min .* l3 .* l7 .* t7 .* 1.2e+1 +
            A_max .* V_max .* l6 .* l7 .* t7 .* 2.4e+1 -
            A_wayp .* V_max .* l6 .* l7 .* t7 .* 2.4e+1 -
            A_init .* A_max .* J_max .* V_init .* l6 .* 2.4e+1 +
            A_max .* A_wayp .* J_min .* V_max .* l7 .* 2.4e+1
        ) ./ @.(
            A_max .* J_min .* l9 .* l11 .* -1.2e+1 +
            A_max .* V_max .* l6 .* l7 .* 2.4e+1 +
            A_max .* l6 .* l8 .* l11 .* 1.2e+1 +
            A_max .* A_wayp .* J_min .* l8 .* t7 .* 2.4e+1 -
            A_max .* A_wayp .* l6 .* l7 .* t7 .* 2.4e+1
        )

    l2 = A_max .^ 2
    l3 = J_max .^ 2
    l4 = t7 .^ 2
    t2 =
        @.(
            -J_min .* l2 + J_max .* l2 + A_init .^ 2 .* J_min - J_max .^ 3 .* l4 -
            J_min .* J_max .* V_init .* 2.0 +
            J_min .* J_max .* V_max .* 2.0 +
            A_wayp .* l3 .* t7 .* 2.0 +
            J_min .* l3 .* l4 - A_wayp .* J_min .* J_max .* t7 .* 2.0
        ) ./ (A_max .* J_min .* J_max .* 2.0)

    t5 = @.(A_wayp - J_max .* t7) ./ J_min

    l2 = 1.0 ./ J_min
    l3 = A_max .* l2
    l4 = -l3
    t3 = [l4; l4]

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t6 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 17b3a246-2b29-4b61-805c-c3b14d40cf6c
function acdeg_O_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_max .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_init .* 2.0
    l8 = J_max .* V_max .* 2.0
    l9 = -J_max
    l10 = -l7
    l11 = -l6
    l12 = J_min + l9
    l13 = l3 + l11
    l15 = l2 + l8 + l10
    l14 = 1.0 ./ l13
    l16 = J_min .* l12 .* l15
    l17 = sqrt(complex(l16))
    t1 = [l14 .* (l4 - l5 + l17); -l14 .* (-l4 + l5 + l17)]

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l4 = A_wayp .^ 2
    l5 = A_wayp .^ 3
    l6 = J_min .^ 2
    l7 = J_min .^ 3
    l9 = J_max .^ 2
    l10 = J_max .^ 3
    l12 = J_max .^ 5
    l14 = t1 .^ 2
    l15 = t1 .^ 3
    l16 = -J_min
    l17 = J_min .* J_max .* V_init .* 2.0
    l18 = J_min .* J_max .* V_max .* 2.0
    l24 = A_init .* J_min .* J_max .* t1 .* 2.0
    l8 = l6 .^ 2
    l11 = l9 .^ 2
    l13 = l9 .^ 3
    l19 = J_max .* l2
    l21 = J_max .* l4
    l22 = -l17
    l23 = J_max + l16
    l25 = l4 .* l16
    l26 = -l24
    l27 = A_init .* l9 .* t1 .* 2.0
    l28 = l10 .* l14
    l29 = J_min .* l9 .* l14
    l30 = l9 .* l14 .* l16
    l31 = l23 .^ (3.0 ./ 2.0)
    l32 = l23 .^ (5.0 ./ 2.0)
    l33 = @.(l18 + l19 + l21 + l22 + l25 + l26 + l27 + l28 + l30)
    l34 = sqrt.(complex(l33))
    l35 = l34 .^ 3
    t4 =
        -@.(
            l5 .* l8 .* -2.0 +
            l3 .* l11 .* 2.0 +
            J_max .^ 7 .* l15 .* 2.0 +
            A_init .* l13 .* l14 .* 6.0 - A_init .* l7 .* l28 .* 1.5e+1 -
            J_min .* l3 .* l10 .* 4.0 +
            J_max .* l5 .* l7 .* 7.0 +
            J_min .* l5 .* l10 .* 3.0 - J_min .* l13 .* l15 .* 7.0 + J_min .* l31 .* l35 .* 2.0 -
            J_max .* l31 .* l35 + P_init .* l6 .* l11 .* 6.0 - P_init .* l7 .* l10 .* 1.2e+1 +
            P_init .* l8 .* l9 .* 6.0 - P_wayp .* l6 .* l11 .* 6.0 + P_wayp .* l7 .* l10 .* 1.2e+1 -
            P_wayp .* l8 .* l9 .* 6.0 + l3 .* l6 .* l9 .* 2.0 - l5 .* l6 .* l9 .* 8.0 +
            l6 .* l12 .* l15 .* 9.0 - l7 .* l11 .* l15 .* 5.0 +
            l8 .* l10 .* l15 +
            l19 .* l32 .* l34 .* 3.0 +
            l28 .* l32 .* l34 .* 3.0 - l29 .* l32 .* l34 .* 3.0 + l2 .* l12 .* t1 .* 6.0 -
            J_min .* l2 .* l11 .* t1 .* 1.8e+1 + V_init .* l6 .* l11 .* t1 .* 1.8e+1 -
            V_init .* l7 .* l10 .* t1 .* 1.8e+1 +
            V_init .* l8 .* l9 .* t1 .* 6.0 +
            l2 .* l6 .* l10 .* t1 .* 1.8e+1 - l2 .* l7 .* l9 .* t1 .* 6.0 -
            A_init .* J_min .* V_init .* l11 .* 6.0 + A_wayp .* J_max .* V_max .* l8 .* 6.0 -
            A_init .* J_min .* l12 .* l14 .* 2.1e+1 + A_init .* V_init .* l6 .* l10 .* 1.2e+1 -
            A_init .* V_init .* l7 .* l9 .* 6.0 + A_wayp .* V_max .* l6 .* l10 .* 6.0 -
            A_wayp .* V_max .* l7 .* l9 .* 1.2e+1 - J_min .* V_init .* l12 .* t1 .* 6.0 +
            A_init .* l6 .* l11 .* l14 .* 2.7e+1 +
            A_init .* l8 .* l9 .* l14 .* 3.0 - J_min .* J_max .* V_init .* l32 .* l34 .* 6.0 +
            A_init .* l9 .* l32 .* l34 .* t1 .* 6.0 -
            A_init .* J_min .* J_max .* l32 .* l34 .* t1 .* 6.0
        ) ./ @.(
            l8 .* l28 .* 3.0 - J_min .* l2 .* l11 .* 3.0 - J_min .* l13 .* l14 .* 3.0 +
            V_init .* l6 .* l11 .* 6.0 - V_init .* l7 .* l10 .* 1.2e+1 +
            V_init .* l8 .* l9 .* 6.0 +
            l2 .* l6 .* l10 .* 6.0 - l2 .* l7 .* l9 .* 3.0 + l6 .* l12 .* l14 .* 9.0 -
            l7 .* l11 .* l14 .* 9.0 - A_init .* J_min .* l12 .* t1 .* 6.0 +
            A_init .* l6 .* l11 .* t1 .* 1.8e+1 - A_init .* l7 .* l10 .* t1 .* 1.8e+1 +
            A_init .* l8 .* l9 .* t1 .* 6.0
        )

    l2 = A_wayp .^ 2
    l3 = J_max .^ 2
    l4 = t1 .^ 2
    t5 =
        sqrt.(
            complex(
                -(J_min - J_max) .* @.(
                    -J_min .* l2 + J_max .* l2 + A_init .^ 2 .* J_max + J_max .^ 3 .* l4 -
                    J_min .* J_max .* V_init .* 2.0 +
                    J_min .* J_max .* V_max .* 2.0 +
                    A_init .* l3 .* t1 .* 2.0 - J_min .* l3 .* l4 -
                    A_init .* J_min .* J_max .* t1 .* 2.0
                ),
            ),
        ) ./ (J_min .^ 2 - J_min .* J_max)

    t7 = @.(A_wayp - J_min .* t5) ./ J_max

    t3 = -@.(A_init + J_max .* t1) ./ J_min

    t6 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ ef62fa52-68a0-4a80-9710-56a944d2cc9f
function abc_O_AV(_, V_init, A_init, _, V_wayp, A_wayp, _, _, A_max, _, J_max, J_min)
    l2 = A_max .^ 2
    t2 =
        (
            (
                J_min .* l2 - J_max .* l2 - A_init .^ 2 .* J_min +
                A_wayp .^ 2 .* J_max +
                J_min .* J_max .* V_init .* 2.0 - J_min .* J_max .* V_wayp .* 2.0
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_max .* J_min .* J_max)

    t3 = -(A_max - A_wayp) ./ J_min

    t1 = -(A_init - A_max) ./ J_max

    t7 = 0.0

    t6 = 0.0

    t5 = 0.0

    t4 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 88359a28-dbd9-48c0-83f4-6b81ccf74158
function ac_O_AV(_, V_init, A_init, _, V_wayp, A_wayp, _, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_wayp .^ 2
    l4 = J_min .^ 2
    l5 = A_wayp .* J_min
    l6 = A_wayp .* J_max
    l7 = J_min .* J_max
    l8 = -J_max
    l9 = V_init .* l7 .* 2.0
    l10 = V_wayp .* l7 .* 2.0
    l11 = J_min .* l2
    l13 = -l7
    l15 = J_min + l8
    l16 = l3 .* l8
    l14 = -l9
    l17 = l4 + l13
    l18 = 1.0 ./ l17
    l19 = l10 + l11 + l14 + l16
    l20 = l15 .* l19
    l21 = sqrt(complex(l20))
    t3 = [l18 .* (l5 - l6 + l21); -l18 .* (-l5 + l6 + l21)]

    t1 = -(A_init - A_wayp + J_min .* t3) ./ J_max

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t5 = [0.0; 0.0]

    t4 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 886f6d28-1367-46c5-b7d2-6a6f3d1b91fa
function a_O_A(_, _, A_init, _, _, A_wayp, _, _, _, _, J_max, _)
    t1 = -(A_init - A_wayp) ./ J_max

    t7 = 0.0

    t6 = 0.0

    t5 = 0.0

    t4 = 0.0

    t3 = 0.0

    t2 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 73f3edc5-45bb-4f78-ad3b-936021086509
function abc_O_A(_, V_init, A_init, _, _, A_wayp, _, V_min, A_max, _, J_max, J_min)
    l2 = A_max .^ 2
    l3 = A_wayp .^ 2
    t2 =
        (
            -J_min .* l2 + J_min .* l3 + J_max .* l2 - J_max .* l3 + A_init .^ 2 .* J_min -
            J_min .* J_max .* V_init .* 2.0 + J_min .* J_max .* V_min .* 2.0
        ) ./ (A_max .* J_min .* J_max .* 2.0)

    t3 = -(A_max - A_wayp) ./ J_min

    t1 = -(A_init - A_max) ./ J_max

    t7 = 0.0

    t6 = 0.0

    t5 = 0.0

    t4 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ d31fef21-f9cf-4cd1-8dab-c73c5d4fd360
function ac_O_A(_, V_init, A_init, _, _, A_wayp, _, V_min, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_wayp .^ 2
    l4 = J_min .^ 2
    l5 = A_wayp .* J_min
    l6 = A_wayp .* J_max
    l7 = J_min .* J_max
    l8 = -J_max
    l9 = V_init .* l7 .* 2.0
    l10 = V_min .* l7 .* 2.0
    l11 = J_min .* l2
    l12 = J_min .* l3
    l14 = -l7
    l16 = J_min + l8
    l17 = l3 .* l8
    l15 = -l9
    l18 = l4 + l14
    l19 = 1.0 ./ l18
    l20 = l10 + l11 + l12 + l15 + l17
    l21 = l16 .* l20
    l22 = sqrt(complex(l21))
    t3 = [l19 .* (l5 - l6 + l22); -l19 .* (-l5 + l6 + l22)]

    t1 = -(A_init - A_wayp + J_min .* t3) ./ J_max

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t5 = [0.0; 0.0]

    t4 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 04b3fc3f-ef05-41f2-8cbf-c5eababfb26b
function a_O_V(_, V_init, A_init, _, V_wayp, _, _, _, _, _, J_max, _)
    l2 = A_init .^ 2
    l3 = J_max .* V_init .* 2.0
    l4 = J_max .* V_wayp .* 2.0
    l5 = 1.0 ./ J_max
    l6 = -l3
    l7 = l2 + l4 + l6
    l8 = sqrt(complex(l7))
    t1 = [-l5 .* (A_init + l8); -l5 .* (A_init - l8)]

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t5 = [0.0; 0.0]

    t4 = [0.0; 0.0]

    t3 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 05329458-ab13-4cde-bb0a-607ed951e20c
function ab_O_V(_, V_init, A_init, _, V_wayp, _, _, _, A_max, _, J_max, _)
    t2 =
        (
            (J_max .* V_init .* 2.0 - J_max .* V_wayp .* 2.0 - A_init .^ 2 + A_max .^ 2) .*
            (-1.0 ./ 2.0)
        ) ./ (A_max .* J_max)

    t1 = -(A_init - A_max) ./ J_max

    t7 = 0.0

    t6 = 0.0

    t5 = 0.0

    t4 = 0.0

    t3 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 54518eb5-0201-48bd-a367-245de6b50384
function abc_O_V(_, V_init, A_init, _, V_wayp, _, V_max, _, A_max, _, J_max, J_min)
    l2 = J_min .^ 3
    l3 = A_max .* J_min
    l4 = 1.0 ./ J_min .^ 2
    l5 = -V_wayp
    l6 = sqrt(2.0)
    l7 = V_max + l5
    l8 = l2 .* l7
    l9 = -l8
    l10 = sqrt(complex(l9))
    l11 = l6 .* l10
    t3 = [-l4 .* (l3 - l11); -l4 .* (l3 + l11)]

    t2 =
        (
            (
                J_max .* V_init .* 2.0 - J_max .* V_wayp .* 2.0 - A_init .^ 2 +
                A_max .^ 2 +
                A_max .* J_max .* t3 .* 2.0 +
                J_min .* J_max .* t3 .^ 2
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_max .* J_max)

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t5 = [0.0; 0.0]

    t4 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 4e7e8482-cb6c-460e-a3f2-7fe31f38cabf
function ac_O_V(_, V_init, A_init, _, V_wayp, _, V_max, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_max .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_init .* 2.0
    l8 = J_max .* V_max .* 2.0
    l9 = -J_max
    l10 = -l7
    l11 = -l6
    l12 = J_min + l9
    l13 = l3 + l11
    l15 = l2 + l8 + l10
    l14 = 1.0 ./ l13
    l16 = J_min .* l12 .* l15
    l17 = sqrt(complex(l16))
    t1 = [l14 .* (l4 - l5 + l17); -l14 .* (-l4 + l5 + l17)]

    t3 =
        -(
            A_init + J_max .* t1 -
            sqrt(2.0) .* sqrt(complex(-J_min)) .* sqrt(complex(V_max - V_wayp))
        ) ./ J_min

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t5 = [0.0; 0.0]

    t4 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 1658460b-eb97-4b43-b5f4-885833977afe
function a_O_P(P_init, V_init, A_init, P_wayp, _, _, _, _, _, _, J_max, _)
    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l4 = P_init .* 6.0
    l5 = P_wayp .* 6.0
    l6 = 1.0 ./ J_max
    l10 = sqrt(3.0)
    l7 = l6 .^ 2
    l8 = l6 .^ 3
    l9 = -l5
    l11 = A_init .* l6
    l12 = V_init .* l6 .* 2.0
    l13 = -l11
    l14 = A_init .* V_init .* l7 .* 3.0
    l15 = l2 .* l7
    l16 = l3 .* l8
    l17 = l4 + l9
    l18 = -l14
    l19 = -l15
    l20 = -l16
    l21 = (l6 .* l17) ./ 2.0
    l22 = -l21
    l23 = l12 + l19
    l25 = l16 + l18 + l21
    l24 = l23 .^ 3
    l26 = l25 .^ 2
    l27 = l24 + l26
    l28 = sqrt(complex(l27))
    l29 = l14 + l20 + l22 + l28
    l30 = l29 .^ (1.0 ./ 3.0)
    l31 = 1.0 ./ l30
    l32 = l30 ./ 2.0
    l33 = -l32
    l34 = l23 .* l31
    l35 = l34 ./ 2.0
    l36 = l30 + l34
    l37 = l10 .* l36 .* 5.0e-1i
    t1 = [l13 + l30 - l34; l13 + l33 + l35 - l37; l13 + l33 + l35 + l37]

    t7 = [0.0; 0.0; 0.0]

    t6 = [0.0; 0.0; 0.0]

    t5 = [0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0]

    t3 = [0.0; 0.0; 0.0]

    t2 = [0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 2aaa920d-3cc8-4874-a8cc-cd53a4bfcd03
function ab_O_P(P_init, V_init, A_init, P_wayp, _, _, _, _, A_max, _, J_max, _)
    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_max .^ 2
    l7 = J_max .^ 2
    l8 = V_init .^ 2
    l9 = J_max .* V_init .* 6.0
    l10 = 1.0 ./ A_max
    l11 = 1.0 ./ J_max
    l15 = sqrt(3.0)
    l19 = A_init .* A_max .* J_max .* V_init .* 2.4e+1
    l4 = l2 .^ 2
    l6 = l5 .^ 2
    l12 = l2 .* 3.0
    l14 = l5 .* 3.0
    l18 = A_max .* l3 .* 8.0
    l21 = A_max .* P_init .* l7 .* 2.4e+1
    l22 = A_max .* P_wayp .* l7 .* 2.4e+1
    l23 = J_max .* V_init .* l2 .* 1.2e+1
    l24 = J_max .* V_init .* l5 .* 1.2e+1
    l25 = l2 .* l5 .* 6.0
    l29 = l7 .* l8 .* 1.2e+1
    l13 = l4 .* 3.0
    l16 = -l12
    l17 = -l6
    l20 = -l18
    l26 = -l21
    l27 = -l23
    l28 = -l24
    l30 = l13 + l17 + l19 + l20 + l22 + l25 + l26 + l27 + l28 + l29
    l31 = sqrt(complex(l30))
    l32 = l15 .* l31
    t2 = [
        l10 .* l11 .* (l9 + l14 + l16 + l32) .* (-1.0 ./ 6.0)
        l10 .* l11 .* (l9 + l14 + l16 - l32) .* (-1.0 ./ 6.0)
    ]

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t5 = [0.0; 0.0]

    t4 = [0.0; 0.0]

    t3 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ eade0de2-f409-4cb9-826f-b04f4558627e
function abc_O_P(P_init, V_init, A_init, P_wayp, _, _, V_max, _, A_max, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l5 = A_max .^ 2
    l6 = A_max .^ 3
    l8 = J_min .^ 2
    l9 = J_max .^ 2
    l10 = V_init .^ 2
    l11 = V_max .^ 2
    l12 = 1.0 ./ A_max
    l13 = 1.0 ./ J_min
    l18 = sqrt(3.0)
    l4 = l2 .^ 2
    l7 = l5 .^ 2
    l14 = 1.0 ./ l8
    l15 = l13 .^ 3
    l17 = 1.0 ./ l9
    l19 = A_max .* l13
    l27 = A_init .* A_max .* J_max .* V_init .* l8 .* 2.4e+1
    l29 = A_max .* l3 .* l8 .* 8.0
    l30 = J_min .* l6 .* l9 .* 1.2e+1
    l32 = A_max .* P_init .* l8 .* l9 .* 2.4e+1
    l33 = A_max .* P_wayp .* l8 .* l9 .* 2.4e+1
    l34 = J_max .* V_init .* l2 .* l8 .* 1.2e+1
    l35 = J_max .* V_init .* l5 .* l8 .* 1.2e+1
    l36 = J_min .* V_max .* l5 .* l9 .* 1.2e+1
    l37 = A_max .* V_max .* l8 .* l9 .* 2.4e+1
    l38 = l2 .* l5 .* l8 .* 6.0
    l41 = l8 .* l9 .* l10 .* 1.2e+1
    l42 = l8 .* l9 .* l11 .* 1.2e+1
    l16 = l14 .^ 2
    l20 = l7 .* l8
    l21 = -l19
    l22 = l4 .* l8 .* 3.0
    l23 = l5 .* l14
    l24 = l6 .* l15
    l25 = l7 .* l9 .* 3.0
    l31 = -l27
    l39 = -l33
    l40 = -l38
    l43 = -l41
    l44 = l30 + l37
    l26 = -l22
    l28 = -l24
    l45 = (l16 .* l17 .* l44) ./ 8.0
    l47 = (l12 .* l15 .* l17 .* l44) ./ 1.2e+1
    l46 = -l45
    l48 = -l47
    l52 = l20 + l25 + l26 + l29 + l31 + l32 + l34 + l35 + l36 + l39 + l40 + l42 + l43
    l49 = l23 + l48
    l53 = (l12 .* l15 .* l17 .* l52) ./ 8.0
    l50 = l49 .^ 3
    l54 = -l53
    l55 = l24 + l46 + l53
    l51 = -l50
    l56 = l55 .^ 2
    l57 = l51 + l56
    l58 = sqrt(complex(l57))
    l59 = l28 + l45 + l54 + l58
    l60 = l59 .^ (1.0 ./ 3.0)
    l61 = 1.0 ./ l60
    l62 = l60 ./ 2.0
    l63 = -l62
    l64 = l49 .* l61
    l65 = -l64
    l66 = l64 ./ 2.0
    l67 = -l66
    l68 = l60 + l65
    l69 = l18 .* l68 .* 5.0e-1i
    t3 = [l21 + l60 + l64; l21 + l63 + l67 - l69; l21 + l63 + l67 + l69]

    l2 = -A_max
    l3 = A_init + l2
    t2 =
        (
            (
                J_min .* l3 .^ 2 - J_max .* (A_max + J_min .* t3) .^ 2 +
                J_min .^ 2 .* J_max .* t3 .^ 2 +
                J_min .* J_max .* V_init .* 2.0 - J_min .* J_max .* V_max .* 2.0 -
                A_init .* J_min .* l3 .* 2.0 + A_max .* J_min .* J_max .* t3 .* 2.0
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_max .* J_min .* J_max)

    l2 = -A_max
    l3 = 1.0 ./ J_max
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6; l6]

    t7 = [0.0; 0.0; 0.0]

    t6 = [0.0; 0.0; 0.0]

    t5 = [0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 4dc17d0e-785e-4445-a7ec-214b2dcb93c6
function abcd_O_P(P_init, V_init, A_init, P_wayp, _, _, V_max, _, A_max, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_max .^ 2
    l5 = J_min .^ 2
    l6 = J_max .^ 2
    l4 = l3 .^ 2
    t4 =
        (
            -l4 .* l5 + l4 .* l6 + l2 .^ 2 .* l5 .* 3.0 - A_init .^ 3 .* A_max .* l5 .* 8.0 +
            l2 .* l3 .* l5 .* 6.0 +
            V_init .^ 2 .* l5 .* l6 .* 1.2e+1 - V_max .^ 2 .* l5 .* l6 .* 1.2e+1 -
            A_max .* P_init .* l5 .* l6 .* 2.4e+1 + A_max .* P_wayp .* l5 .* l6 .* 2.4e+1 -
            J_max .* V_init .* l2 .* l5 .* 1.2e+1 - J_max .* V_init .* l3 .* l5 .* 1.2e+1 +
            J_min .* V_max .* l3 .* l6 .* 1.2e+1 +
            A_init .* A_max .* J_max .* V_init .* l5 .* 2.4e+1
        ) ./ (A_max .* V_max .* l5 .* l6 .* 2.4e+1)

    l2 = A_max .^ 2
    t2 =
        (
            -l2 - J_max .* V_init .* 2.0 +
            J_max .* V_max .* 2.0 +
            A_init .^ 2 +
            (J_max .* l2) ./ J_min
        ) ./ (A_max .* J_max .* 2.0)

    t3 = -A_max ./ J_min

    t1 = -(A_init - A_max) ./ J_max

    t7 = 0.0

    t6 = 0.0

    t5 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ b945f4d7-f061-4f96-a72c-dcc0165cf960
function ac_O_P(P_init, V_init, A_init, P_wayp, _, _, V_max, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l4 = J_min .^ 2
    l5 = J_min .^ 3
    l7 = J_max .^ 2
    l8 = J_max .^ 3
    l10 = J_max .^ 5
    l11 = J_max .* V_init .* 2.0
    l12 = J_max .* V_max .* 2.0
    l13 = -J_min
    l16 = sqrt(3.0)
    l6 = l4 .^ 2
    l9 = l7 .^ 2
    l14 = -l11
    l15 = J_min .* l10
    l17 = J_max + l13
    l18 = P_init .* l10 .* 6.0
    l19 = P_wayp .* l10 .* 6.0
    l20 = V_init .* l10 .* 6.0
    l26 = sqrt(complex(l13))
    l33 = l3 .* l5 .* 2.0
    l34 = l3 .* l8 .* 2.0
    l37 = l5 .* l8 .* 3.0
    l38 = A_init .* J_max .* V_init .* l5 .* 6.0
    l39 = P_init .* l5 .* l7 .* 6.0
    l40 = P_wayp .* l5 .* l7 .* 6.0
    l41 = V_init .* l4 .* l8 .* 6.0
    l42 = V_max .* l5 .* l7 .* 6.0
    l47 = A_init .* J_min .* V_init .* l8 .* 1.8e+1
    l48 = J_min .* l2 .* l8 .* 6.0
    l49 = J_min .* l3 .* l7 .* 6.0
    l50 = J_max .* l3 .* l4 .* 6.0
    l52 = P_init .* l4 .* l8 .* 1.8e+1
    l53 = P_wayp .* l4 .* l8 .* 1.8e+1
    l55 = V_max .* l4 .* l8 .* 1.2e+1
    l62 = A_init .* V_init .* l4 .* l7 .* 1.8e+1
    l63 = l2 .* l4 .* l7 .* 3.0
    l21 = -l19
    l22 = -l20
    l23 = A_init .* V_init .* l9 .* 6.0
    l24 = J_min .* V_max .* l9 .* 6.0
    l25 = l6 .* l7
    l27 = l26 .^ 3
    l28 = l26 .^ 5
    l30 = J_min .* P_init .* l9 .* 1.8e+1
    l31 = J_min .* P_wayp .* l9 .* 1.8e+1
    l32 = J_min .* V_init .* l9 .* 1.2e+1
    l35 = l2 .* l9 .* 3.0
    l36 = l4 .* l9 .* 3.0
    l44 = -l33
    l51 = -l39
    l54 = -l41
    l56 = sqrt(complex(l17))
    l58 = -l48
    l59 = -l49
    l60 = -l53
    l61 = -l55
    l64 = -l62
    l65 = l2 + l12 + l14
    l29 = -l23
    l43 = -l30
    l45 = -l25
    l46 = -l36
    l57 = l56 .^ 3
    l66 = sqrt(complex(l65))
    l85 = l22 + l24 + l32 + l35 + l42 + l54 + l58 + l61 + l63
    l67 = l66 .^ 3
    l68 = l15 + l37 + l45 + l46
    l73 = J_max .* V_init .* l28 .* l56 .* l66 .* 6.0
    l74 = l2 .* l28 .* l56 .* l66 .* 3.0
    l75 = l9 .* l26 .* l56 .* l66 .* 3.0
    l76 = l7 .* l28 .* l56 .* l66 .* 3.0
    l77 = l8 .* l27 .* l56 .* l66 .* 6.0
    l79 = J_max .* l2 .* l27 .* l56 .* l66 .* 6.0
    l80 = V_init .* l8 .* l26 .* l56 .* l66 .* 6.0
    l82 = V_init .* l7 .* l27 .* l56 .* l66 .* 1.2e+1
    l83 = l2 .* l7 .* l26 .* l56 .* l66 .* 3.0
    l69 = 1.0 ./ l68
    l72 = l27 .* l57 .* l67
    l78 = -l74
    l81 = -l79
    l84 = -l83
    l87 = l75 + l76 + l77
    l70 = l69 .^ 2
    l71 = l69 .^ 3
    l86 = (l69 .* l85) ./ 3.0
    l88 = l87 .^ 2
    l89 = l87 .^ 3
    l90 = (l69 .* l87) ./ 3.0
    l100 =
        l18 +
        l21 +
        l29 +
        l31 +
        l34 +
        l38 +
        l40 +
        l43 +
        l44 +
        l47 +
        l50 +
        l51 +
        l52 +
        l59 +
        l60 +
        l64 +
        l72 +
        l73 +
        l78 +
        l80 +
        l81 +
        l82 +
        l84
    l91 = -l90
    l92 = (l70 .* l88) ./ 9.0
    l93 = (l71 .* l89) ./ 2.7e+1
    l95 = (l70 .* l85 .* l87) ./ 6.0
    l101 = (l69 .* l100) ./ 2.0
    l94 = -l93
    l96 = -l95
    l97 = l86 + l92
    l102 = -l101
    l103 = l93 + l95 + l101
    l98 = l97 .^ 3
    l104 = l103 .^ 2
    l99 = -l98
    l105 = l99 + l104
    l106 = sqrt(complex(l105))
    l107 = l94 + l96 + l102 + l106
    l108 = l107 .^ (1.0 ./ 3.0)
    l109 = 1.0 ./ l108
    l110 = l108 ./ 2.0
    l111 = -l110
    l112 = l97 .* l109
    l113 = -l112
    l114 = l112 ./ 2.0
    l115 = -l114
    l116 = l108 + l113
    l117 = l16 .* l116 .* 5.0e-1i
    t3 = [l91 + l108 + l112; l91 + l111 + l115 - l117; l91 + l111 + l115 + l117]

    l2 = A_init .^ 2
    l3 = J_max .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_init .* 2.0
    l8 = J_max .* V_max .* 2.0
    l9 = -J_max
    l10 = -l7
    l11 = -l5
    l12 = -l6
    l13 = J_min + l9
    l14 = l3 + l12
    l16 = l2 + l8 + l10
    l15 = 1.0 ./ l14
    l17 = J_min .* l13 .* l16
    l18 = sqrt(complex(l17))
    l19 = l4 + l11 + l18
    l20 = l15 .* l19
    t1 = [l20; l20; l20]

    t7 = [0.0; 0.0; 0.0]

    t6 = [0.0; 0.0; 0.0]

    t5 = [0.0; 0.0; 0.0]

    t4 = [0.0; 0.0; 0.0]

    t2 = [0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 90d1dac4-6d11-4f22-a574-761c9d59980b
function acd_O_P(P_init, V_init, A_init, P_wayp, _, _, V_max, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_max .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_init .* 2.0
    l8 = J_max .* V_max .* 2.0
    l9 = -J_max
    l10 = -l7
    l11 = -l6
    l12 = J_min + l9
    l13 = l3 + l11
    l15 = l2 + l8 + l10
    l14 = 1.0 ./ l13
    l16 = J_min .* l12 .* l15
    l17 = sqrt(complex(l16))
    t1 = [l14 .* (l4 - l5 + l17); -l14 .* (-l4 + l5 + l17)]

    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = J_max .^ 2
    l5 = t1 .^ 2
    l6 = t1 .^ 3
    t4 =
        (
            P_init .* l3 .* 6.0 - P_wayp .* l3 .* 6.0 +
            J_max .^ 3 .* l6 .* 2.0 +
            A_init .^ 3 .* 2.0 - A_init .* J_min .* V_init .* 6.0 +
            A_init .* l3 .* l5 .* 3.0 +
            A_init .* l4 .* l5 .* 6.0 - J_min .* l4 .* l6 .* 3.0 + J_max .* l3 .* l6 -
            J_min .* l2 .* t1 .* 6.0 +
            J_max .* l2 .* t1 .* 6.0 +
            V_init .* l3 .* t1 .* 6.0 - A_init .* J_min .* J_max .* l5 .* 9.0 -
            J_min .* J_max .* V_init .* t1 .* 6.0
        ) ./ (
            J_min .* l2 .* 3.0 - V_init .* l3 .* 6.0 - A_init .* l3 .* t1 .* 6.0 +
            J_min .* l4 .* l5 .* 3.0 - J_max .* l3 .* l5 .* 3.0 +
            A_init .* J_min .* J_max .* t1 .* 6.0
        )

    t3 = -(A_init + J_max .* t1) ./ J_min

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t5 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ b50a2e33-0896-484a-b3c6-768e4a66e257
function abcdefg_NO_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    _,
    _,
    A_min,
    J_max,
    J_min,
)
    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l5 = A_wayp .^ 2
    l6 = J_min .^ 2
    l7 = J_max .^ 2
    l4 = l3 .^ 2
    t4 =
        (
            l4 .* l6 .* 2.0 - l4 .* l7 .* 2.0 + l2 .^ 2 .* l7 .* 3.0 - l5 .^ 2 .* l6 .* 3.0 -
            A_init .^ 3 .* A_min .* l7 .* 8.0 +
            A_min .* A_wayp .^ 3 .* l6 .* 8.0 +
            l2 .* l3 .* l7 .* 6.0 - l3 .* l5 .* l6 .* 6.0 + V_init .^ 2 .* l6 .* l7 .* 1.2e+1 -
            V_wayp .^ 2 .* l6 .* l7 .* 1.2e+1 - A_min .* P_init .* l6 .* l7 .* 2.4e+1 +
            A_min .* P_wayp .* l6 .* l7 .* 2.4e+1 - J_min .* V_init .* l2 .* l7 .* 1.2e+1 -
            J_min .* V_init .* l3 .* l7 .* 1.2e+1 - J_min .* V_max .* l3 .* l7 .* 1.2e+1 +
            J_max .* V_max .* l3 .* l6 .* 1.2e+1 +
            J_max .* V_wayp .* l3 .* l6 .* 1.2e+1 +
            J_max .* V_wayp .* l5 .* l6 .* 1.2e+1 +
            A_init .* A_min .* J_min .* V_init .* l7 .* 2.4e+1 -
            A_min .* A_wayp .* J_max .* V_wayp .* l6 .* 2.4e+1
        ) ./ (A_min .* V_max .* l6 .* l7 .* 2.4e+1)

    l2 = A_min .^ 2
    t6 =
        (
            (
                J_max .* l2 + A_wayp .^ 2 .* J_min - J_min .* (l2 + J_max .* V_wayp .* 2.0) +
                J_min .* J_max .* V_max .* 2.0
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_min .* J_max)

    l2 = A_min .^ 2
    t2 =
        (
            -l2 - J_min .* V_init .* 2.0 +
            J_min .* V_max .* 2.0 +
            A_init .^ 2 +
            (J_min .* l2) ./ J_max
        ) ./ (A_min .* J_min .* 2.0)

    t7 = -(A_min - A_wayp) ./ J_max

    t5 = A_min ./ J_min

    t3 = -A_min ./ J_max

    t1 = -(A_init - A_min) ./ J_min

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 000d8dd9-94f0-467f-9017-3c364a679e6e
function abcdeg_NO_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    _,
    _,
    A_min,
    J_max,
    J_min,
)
    l2 = A_wayp .^ 2
    l3 = J_max .^ 2
    l4 = A_wayp .* J_min
    l5 = A_wayp .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_max .* 2.0
    l8 = J_max .* V_wayp .* 2.0
    l9 = -J_max
    l10 = 1.0 ./ J_min
    l11 = -l8
    l12 = -l6
    l13 = J_min + l9
    l14 = l3 + l12
    l16 = l2 + l7 + l11
    l15 = 1.0 ./ l14
    l17 = l10 .* l13 .* l16
    l18 = sqrt(complex(l17))
    l19 = J_min .* l18
    t7 = [l15 .* (-l4 + l5 + l19); -l15 .* (l4 - l5 + l19)]

    l2 = J_max .* t7
    l3 = A_init .^ 2
    l4 = A_min .^ 2
    l6 = J_min .^ 2
    l7 = J_max .^ 2
    l5 = l4 .^ 2
    l8 = -l2
    l9 = A_wayp + l8
    t4 =
        (
            (
                -l5 .* l6 + l5 .* l7 - l3 .^ 2 .* l7 .* 3.0 + A_init .^ 3 .* A_min .* l7 .* 8.0 -
                l3 .* l4 .* l7 .* 6.0 +
                A_min .* l2 .^ 3 .* l6 .* 4.0 +
                A_min .* l7 .* l9 .^ 3 .* 4.0 - V_init .^ 2 .* l6 .* l7 .* 1.2e+1 +
                V_max .^ 2 .* l6 .* l7 .* 1.2e+1 +
                A_min .* l2 .^ 2 .* l6 .* l9 .* 1.2e+1 +
                A_min .* P_init .* l6 .* l7 .* 2.4e+1 - A_min .* P_wayp .* l6 .* l7 .* 2.4e+1 +
                J_min .* V_init .* l3 .* l7 .* 1.2e+1 +
                J_min .* V_init .* l4 .* l7 .* 1.2e+1 - J_max .* V_max .* l4 .* l6 .* 1.2e+1 +
                A_min .* J_max .* V_max .* l2 .* l6 .* 2.4e+1 +
                A_min .* J_min .* V_max .* l7 .* l9 .* 2.4e+1 +
                A_min .* J_min .* J_max .* l2 .* l9 .^ 2 .* 1.2e+1 -
                A_init .* A_min .* J_min .* V_init .* l7 .* 2.4e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_min .* V_max .* l6 .* l7)

    t5 = (A_wayp - J_max .* t7) ./ J_min

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = J_min .* V_init .* 2.0
    l5 = J_min .* V_max .* 2.0
    l6 = 1.0 ./ A_min
    l7 = 1.0 ./ J_min
    l8 = 1.0 ./ J_max
    l9 = -l4
    l10 = -l3
    l11 = J_min .* l3 .* l8
    l12 = l2 + l5 + l9 + l10 + l11
    l13 = (l6 .* l7 .* l12) ./ 2.0
    t2 = [l13; l13]

    l2 = 1.0 ./ J_max
    l3 = A_min .* l2
    l4 = -l3
    t3 = [l4; l4]

    l2 = -A_min
    l3 = 1.0 ./ J_min
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t6 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 21d55650-20c6-48a7-b271-4d5078f0a2bb
function acdefg_NO_AVP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    _,
    _,
    A_min,
    J_max,
    J_min,
)
    l2 = A_init .^ 2
    l3 = J_min .* V_init .* 2.0
    l4 = J_min .* V_max .* 2.0
    l5 = -J_max
    l7 = sqrt(J_max)
    l6 = -l3
    l8 = l7 .^ 3
    l9 = J_min + l5
    l10 = J_min .* l7
    l12 = l2 + l4 + l6
    l14 = -1.0 ./ (l8 - l10)
    l15 = l9 .* l12
    l16 = -l15
    l17 = sqrt(complex(l16))
    l18 = l14 .* l17
    t3 = [l18; l17 ./ (l8 - l10)]

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l5 = A_wayp .^ 2
    l6 = J_min .^ 2
    l7 = J_max .^ 2
    l8 = J_max .^ 3
    l10 = J_max .^ 5
    l11 = t3 .^ 2
    l12 = t3 .^ 3
    l4 = l3 .^ 2
    l9 = l7 .^ 2
    l13 = l11 .^ 2
    t4 =
        (
            (
                l4 .* l6 - l4 .* l7 + l2 .^ 2 .* l7 .* 3.0 - l5 .^ 2 .* l6 .* 3.0 +
                l7 .^ 3 .* l13 .* 3.0 +
                A_min .* l10 .* l12 .* 4.0 - J_min .* l10 .* l13 .* 6.0 -
                A_init .^ 3 .* A_min .* l7 .* 8.0 +
                A_min .* A_wayp .^ 3 .* l6 .* 8.0 +
                l2 .* l3 .* l7 .* 6.0 - l3 .* l5 .* l6 .* 6.0 - l2 .* l9 .* l11 .* 6.0 -
                l3 .* l9 .* l11 .* 6.0 +
                l6 .* l9 .* l13 .* 3.0 +
                V_init .^ 2 .* l6 .* l7 .* 1.2e+1 - V_wayp .^ 2 .* l6 .* l7 .* 1.2e+1 +
                J_min .* l2 .* l8 .* l11 .* 6.0 +
                J_min .* l3 .* l8 .* l11 .* 6.0 - V_init .* l6 .* l8 .* l11 .* 1.2e+1 -
                A_min .* J_min .* l9 .* l12 .* 1.2e+1 - A_min .* P_init .* l6 .* l7 .* 2.4e+1 +
                A_min .* P_wayp .* l6 .* l7 .* 2.4e+1 - J_min .* V_init .* l2 .* l7 .* 1.2e+1 -
                J_min .* V_init .* l3 .* l7 .* 1.2e+1 +
                J_min .* V_init .* l9 .* l11 .* 1.2e+1 +
                J_max .* V_wayp .* l3 .* l6 .* 1.2e+1 +
                J_max .* V_wayp .* l5 .* l6 .* 1.2e+1 +
                A_min .* l6 .* l8 .* l12 .* 8.0 - A_min .* l2 .* l8 .* t3 .* 1.2e+1 +
                A_min .* J_min .* V_init .* l8 .* t3 .* 2.4e+1 +
                A_min .* J_min .* l2 .* l7 .* t3 .* 1.2e+1 -
                A_min .* V_init .* l6 .* l7 .* t3 .* 2.4e+1 +
                A_init .* A_min .* J_min .* V_init .* l7 .* 2.4e+1 -
                A_min .* A_wayp .* J_max .* V_wayp .* l6 .* 2.4e+1
            ) .* (-1.0 ./ 1.2e+1)
        ) ./ (
            A_min .* J_min .* l2 .* l7 - A_min .* J_min .* l9 .* l11 -
            A_min .* V_init .* l6 .* l7 .* 2.0 + A_min .* l6 .* l8 .* l11
        )

    l2 = A_min .^ 2
    l3 = t3 .^ 2
    t6 =
        (
            J_min .* l2 - J_max .* l2 + A_init .^ 2 .* J_max - A_wayp .^ 2 .* J_min -
            J_max .^ 3 .* l3 - J_min .* J_max .* V_init .* 2.0 +
            J_min .* J_max .* V_wayp .* 2.0 +
            J_min .* J_max .^ 2 .* l3
        ) ./ (A_min .* J_min .* J_max .* 2.0)

    l2 = -A_wayp
    l3 = 1.0 ./ J_max
    l4 = A_min + l2
    l5 = l3 .* l4
    l6 = -l5
    t7 = [l6; l6]

    l2 = 1.0 ./ J_min
    l3 = A_min .* l2
    t5 = [l3; l3]

    t1 = -(A_init + J_max .* t3) ./ J_min

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 0b9ba040-9417-4574-acd9-735b2c323da8
function acdeg_NO_AVP(P_init, V_init, A_init, P_wayp, V_wayp, A_wayp, V_max, _, _, _, J_max, J_min)
    l2 = A_wayp .^ 2
    l3 = J_max .^ 2
    l4 = A_wayp .* J_min
    l5 = A_wayp .* J_max
    l6 = J_min .* J_max
    l7 = J_max .* V_max .* 2.0
    l8 = J_max .* V_wayp .* 2.0
    l9 = -J_max
    l10 = -l8
    l11 = -l4
    l12 = -l5
    l13 = -l6
    l14 = J_min + l9
    l15 = l3 + l13
    l17 = l2 + l7 + l10
    l16 = 1.0 ./ l15
    l18 = J_min .* l14 .* l17
    l19 = sqrt(complex(l18))
    l20 = l4 + l12 + l19
    l21 = l5 + l11 + l19
    l22 = l16 .* l20
    l23 = l16 .* l21
    l24 = -l22
    t7 = [l23; l24; l23; l24]

    l2 = A_init .^ 2
    l3 = J_min .* V_init .* 2.0
    l4 = J_min .* V_max .* 2.0
    l5 = -J_max
    l7 = sqrt(J_max)
    l6 = -l3
    l8 = l7 .^ 3
    l9 = J_min + l5
    l10 = J_min .* l7
    l12 = l2 + l4 + l6
    l14 = -1.0 ./ (l8 - l10)
    l15 = l9 .* l12
    l16 = -l15
    l17 = sqrt(complex(l16))
    l18 = l14 .* l17
    l19 = l17 ./ (l8 - l10)
    t3 = [l18; l18; l19; l19]

    l2 = A_init .^ 2
    l3 = A_wayp .^ 2
    l4 = J_min .^ 2
    l5 = J_max .^ 2
    l6 = J_max .^ 3
    l7 = t3 .^ 2
    l8 = t3 .^ 3
    l9 = t7 .^ 2
    l10 = t7 .^ 3
    t4 =
        -(
            A_wayp .* l2 .* 3.0 - P_init .* l4 .* 6.0 + P_wayp .* l4 .* 6.0 + l6 .* l8 + l6 .* l10 -
            A_init .^ 3 .* 2.0 - A_wayp .^ 3 + A_init .* J_min .* V_init .* 6.0 -
            A_wayp .* J_min .* V_init .* 6.0 - A_wayp .* l5 .* l7 .* 3.0 -
            A_wayp .* l4 .* l9 .* 3.0 - A_wayp .* l5 .* l9 .* 3.0 - J_min .* l5 .* l8 .* 3.0 +
            J_max .* l4 .* l8 .* 2.0 - J_min .* l5 .* l10 .* 3.0 +
            J_max .* l4 .* l10 .* 2.0 +
            J_min .* l2 .* t3 .* 3.0 - J_max .* l2 .* t3 .* 3.0 + J_min .* l2 .* t7 .* 3.0 -
            J_min .* l3 .* t7 .* 3.0 - J_max .* l2 .* t7 .* 3.0 + J_max .* l3 .* t7 .* 3.0 -
            V_init .* l4 .* t3 .* 6.0 - V_init .* l4 .* t7 .* 6.0 + l6 .* l7 .* t7 .* 3.0 -
            J_min .* l5 .* l7 .* t7 .* 6.0 +
            J_max .* l4 .* l7 .* t7 .* 3.0 +
            A_wayp .* J_min .* J_max .* l7 .* 3.0 +
            A_wayp .* J_min .* J_max .* l9 .* 6.0 +
            J_min .* J_max .* V_init .* t3 .* 6.0 +
            J_min .* J_max .* V_init .* t7 .* 6.0
        ) ./ (
            J_min .* l2 .* 3.0 - V_init .* l4 .* 6.0 - J_min .* l5 .* l7 .* 3.0 +
            J_max .* l4 .* l7 .* 3.0
        )

    t5 = (A_wayp - J_max .* t7) ./ J_min

    t1 = -(A_init + J_max .* t3) ./ J_min

    t6 = [0.0; 0.0; 0.0; 0.0]

    t2 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 4d98f466-b6fb-4f30-b9ee-834ebacbab6e
function abcde_NO_VP(P_init, V_init, A_init, P_wayp, V_wayp, _, V_max, _, _, A_min, J_max, J_min)
    l2 = -V_max
    l3 = sqrt(2.0)
    l5 = 1.0 ./ sqrt(complex(J_min))
    l4 = V_wayp + l2
    l6 = sqrt(complex(l4))
    l7 = l3 .* l5 .* l6
    t5 = [l7; -l7]

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l5 = J_min .^ 2
    l6 = J_max .^ 2
    l4 = l3 .^ 2
    t4 =
        (
            (
                -l4 .* l5 + l4 .* l6 - l2 .^ 2 .* l6 .* 3.0 + A_init .^ 3 .* A_min .* l6 .* 8.0 -
                l2 .* l3 .* l6 .* 6.0 - V_init .^ 2 .* l5 .* l6 .* 1.2e+1 +
                V_max .^ 2 .* l5 .* l6 .* 1.2e+1 +
                A_min .* J_min .^ 3 .* l6 .* t5 .^ 3 .* 4.0 +
                A_min .* P_init .* l5 .* l6 .* 2.4e+1 - A_min .* P_wayp .* l5 .* l6 .* 2.4e+1 +
                J_min .* V_init .* l2 .* l6 .* 1.2e+1 +
                J_min .* V_init .* l3 .* l6 .* 1.2e+1 - J_max .* V_max .* l3 .* l5 .* 1.2e+1 +
                A_min .* V_max .* l5 .* l6 .* t5 .* 2.4e+1 -
                A_init .* A_min .* J_min .* V_init .* l6 .* 2.4e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_min .* V_max .* l5 .* l6)

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = J_min .* V_init .* 2.0
    l5 = J_min .* V_max .* 2.0
    l6 = 1.0 ./ A_min
    l7 = 1.0 ./ J_min
    l8 = 1.0 ./ J_max
    l9 = -l4
    l10 = -l3
    l11 = J_min .* l3 .* l8
    l12 = l2 + l5 + l9 + l10 + l11
    l13 = (l6 .* l7 .* l12) ./ 2.0
    t2 = [l13; l13]

    l2 = 1.0 ./ J_max
    l3 = A_min .* l2
    l4 = -l3
    t3 = [l4; l4]

    l2 = -A_min
    l3 = 1.0 ./ J_min
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ b2874bb7-5ee9-4149-a905-af7afa1e6d2b
function abcdef_NO_VP(P_init, V_init, A_init, P_wayp, V_wayp, _, V_max, _, _, A_min, J_max, J_min)
    l2 = A_min .^ 2
    t2 =
        (
            -l2 - J_min .* V_init .* 2.0 +
            J_min .* V_max .* 2.0 +
            A_init .^ 2 +
            (J_min .* l2) ./ J_max
        ) ./ (A_min .* J_min .* 2.0)

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = A_min .^ 3
    l6 = J_min .^ 2
    l7 = J_max .^ 2
    l5 = l3 .^ 2
    t4 =
        -(
            l5 .* l6 .* 5.0 + l5 .* l7 .* 8.0 - l2 .^ 2 .* l7 .* 3.0 -
            J_min .* J_max .* l5 .* 1.2e+1 + A_init .^ 3 .* A_min .* l7 .* 8.0 -
            l2 .* l3 .* l7 .* 1.2e+1 - V_init .^ 2 .* l6 .* l7 .* 1.2e+1 +
            V_wayp .^ 2 .* l6 .* l7 .* 1.2e+1 +
            J_min .* l4 .* l7 .* t2 .* 1.2e+1 - J_max .* l4 .* l6 .* t2 .* 1.2e+1 +
            A_min .* P_init .* l6 .* l7 .* 2.4e+1 - A_min .* P_wayp .* l6 .* l7 .* 2.4e+1 +
            J_min .* J_max .* l2 .* l3 .* 6.0 +
            J_min .* V_init .* l2 .* l7 .* 1.2e+1 +
            J_min .* V_init .* l3 .* l7 .* 2.4e+1 - J_max .* V_init .* l3 .* l6 .* 1.2e+1 -
            A_init .* A_min .* J_min .* V_init .* l7 .* 2.4e+1
        ) ./ (
            J_min .* l4 .* l7 .* 1.2e+1 - J_max .* l4 .* l6 .* 1.2e+1 +
            l3 .* l6 .* l7 .* t2 .* 2.4e+1 - A_min .* J_min .* l2 .* l7 .* 1.2e+1 +
            A_min .* V_init .* l6 .* l7 .* 2.4e+1
        )

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    t6 =
        (
            J_min .* l3 + J_max .* l2 .* 2.0 -
            J_max .* (l2 + l3 .* 2.0 + J_min .* V_init .* 2.0 + A_min .* J_min .* t2 .* 2.0) +
            J_min .* J_max .* V_wayp .* 2.0
        ) ./ (A_min .* J_min .* J_max .* 2.0)

    t5 = A_min ./ J_min

    t3 = -A_min ./ J_max

    t1 = -(A_init - A_min) ./ J_min

    t7 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 56ac45cf-d7cf-41ce-bfd8-91fb69892b37
function abcdefg_NO_VP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    _,
    V_max,
    V_min,
    _,
    A_min,
    J_max,
    J_min,
)
    l2 = 1.0 ./ J_max
    l3 = -V_min
    l4 = sqrt(2.0)
    l5 = sqrt(J_max)
    l6 = V_wayp + l3
    l7 = sqrt(l6)
    l8 = l4 .* l5 .* l7
    t7 = [-l2 .* (A_min + l8); -l2 .* (A_min - l8)]

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l5 = J_min .^ 2
    l6 = J_max .^ 2
    l4 = l3 .^ 2
    t4 =
        (
            (
                l4 .* l5 .* 2.0 + l4 .* l6 .* 2.0 - l2 .^ 2 .* l6 .* 3.0 +
                A_init .^ 3 .* A_min .* l6 .* 8.0 - l2 .* l3 .* l6 .* 6.0 -
                V_init .^ 2 .* l5 .* l6 .* 1.2e+1 +
                V_min .^ 2 .* l5 .* l6 .* 1.2e+1 +
                A_min .^ 3 .* J_max .* l5 .* t7 .* 1.2e+1 +
                l3 .* l5 .* l6 .* t7 .^ 2 .* 1.2e+1 +
                A_min .* J_max .^ 3 .* l5 .* t7 .^ 3 .* 4.0 +
                A_min .* P_init .* l5 .* l6 .* 2.4e+1 - A_min .* P_wayp .* l5 .* l6 .* 2.4e+1 +
                J_min .* V_init .* l2 .* l6 .* 1.2e+1 +
                J_min .* V_init .* l3 .* l6 .* 1.2e+1 +
                J_max .* V_min .* l3 .* l5 .* 1.2e+1 +
                J_min .* V_max .* l3 .* l6 .* 1.2e+1 - J_max .* V_max .* l3 .* l5 .* 1.2e+1 +
                A_min .* V_min .* l5 .* l6 .* t7 .* 2.4e+1 -
                A_init .* A_min .* J_min .* V_init .* l6 .* 2.4e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_min .* V_max .* l5 .* l6)

    l2 = A_min .^ 2
    l3 = J_min .* V_max .* 2.0
    l4 = J_max .* V_min .* 2.0
    l5 = 1.0 ./ A_min
    l6 = 1.0 ./ J_min
    l7 = 1.0 ./ J_max
    l8 = l2 + l3
    l9 = l2 + l4
    l10 = J_min .* l9
    l11 = J_max .* l8
    l12 = -l11
    l13 = l10 + l12
    l14 = (l5 .* l6 .* l7 .* l13) ./ 2.0
    t6 = [l14; l14]

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = J_min .* V_init .* 2.0
    l5 = J_min .* V_max .* 2.0
    l6 = 1.0 ./ A_min
    l7 = 1.0 ./ J_min
    l8 = 1.0 ./ J_max
    l9 = -l4
    l10 = -l3
    l11 = J_min .* l3 .* l8
    l12 = l2 + l5 + l9 + l10 + l11
    l13 = (l6 .* l7 .* l12) ./ 2.0
    t2 = [l13; l13]

    l2 = 1.0 ./ J_min
    l3 = A_min .* l2
    t5 = [l3; l3]

    l2 = 1.0 ./ J_max
    l3 = A_min .* l2
    l4 = -l3
    t3 = [l4; l4]

    l2 = -A_min
    l3 = 1.0 ./ J_min
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ f0c61fce-36e5-4801-9941-b624bcc3fc1b
function abcdeg_NO_VP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    _,
    V_max,
    V_min,
    _,
    A_min,
    J_max,
    J_min,
)
    l2 = -J_min
    l3 = -V_min
    l4 = sqrt(2.0)
    l5 = sqrt(J_max)
    l6 = l5 .^ 3
    l7 = J_max + l2
    l8 = V_max + l3
    l9 = V_wayp + l3
    l10 = J_min .* l5
    l11 = sqrt(complex(l2))
    l13 = sqrt(complex(l7))
    l14 = sqrt(complex(l8))
    l15 = sqrt(complex(l9))
    l17 = J_min .* l4 .* l15
    l18 = J_max .* l4 .* l15
    l20 = l4 .* l11 .* l13 .* l14
    t7 = [(l17 - l18 + l20) ./ (l6 - l10); (l18 + l20 + l2 .* l4 .* l15) ./ (l6 - l10)]

    l2 = J_min .^ 2
    l3 = J_min .* J_max
    l4 = -J_max
    l5 = -V_max
    l6 = sqrt(2.0)
    l7 = sqrt(J_max)
    l8 = -l3
    l9 = J_min + l4
    l10 = V_min + l5
    l11 = l2 + l8
    l13 = J_min .* l9 .* l10
    l12 = 1.0 ./ l11
    l14 = -l13
    l15 = sqrt(complex(l14))
    l16 = l6 .* l7 .* l12 .* l15
    t5 = [l16; l16]

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l5 = J_min .^ 2
    l6 = J_min .^ 3
    l7 = J_max .^ 2
    l4 = l3 .^ 2
    t4 =
        (
            (
                -l4 .* l5 + l4 .* l7 - l2 .^ 2 .* l7 .* 3.0 + A_init .^ 3 .* A_min .* l7 .* 8.0 -
                l2 .* l3 .* l7 .* 6.0 - V_init .^ 2 .* l5 .* l7 .* 1.2e+1 +
                V_max .^ 2 .* l5 .* l7 .* 1.2e+1 +
                A_min .* l6 .* l7 .* t5 .^ 3 .* 4.0 +
                A_min .* J_max .^ 3 .* l5 .* t7 .^ 3 .* 4.0 +
                A_min .* P_init .* l5 .* l7 .* 2.4e+1 - A_min .* P_wayp .* l5 .* l7 .* 2.4e+1 +
                J_min .* V_init .* l2 .* l7 .* 1.2e+1 +
                J_min .* V_init .* l3 .* l7 .* 1.2e+1 - J_max .* V_max .* l3 .* l5 .* 1.2e+1 +
                A_min .* V_max .* l5 .* l7 .* t5 .* 2.4e+1 +
                A_min .* V_max .* l5 .* l7 .* t7 .* 2.4e+1 +
                A_min .* l6 .* l7 .* t5 .* t7 .^ 2 .* 1.2e+1 +
                A_min .* l6 .* l7 .* t5 .^ 2 .* t7 .* 1.2e+1 -
                A_init .* A_min .* J_min .* V_init .* l7 .* 2.4e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_min .* V_max .* l5 .* l7)

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = J_min .* V_init .* 2.0
    l5 = J_min .* V_max .* 2.0
    l6 = 1.0 ./ A_min
    l7 = 1.0 ./ J_min
    l8 = 1.0 ./ J_max
    l9 = -l4
    l10 = -l3
    l11 = J_min .* l3 .* l8
    l12 = l2 + l5 + l9 + l10 + l11
    l13 = (l6 .* l7 .* l12) ./ 2.0
    t2 = [l13; l13]

    l2 = 1.0 ./ J_max
    l3 = A_min .* l2
    l4 = -l3
    t3 = [l4; l4]

    l2 = -A_min
    l3 = 1.0 ./ J_min
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t6 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ d5ad32dc-afd5-4a0d-8583-30d2f3aac7d8
function acde_NO_VP(P_init, V_init, A_init, P_wayp, V_wayp, _, V_max, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_min .* V_init .* 2.0
    l4 = J_min .* V_max .* 2.0
    l5 = -J_max
    l7 = sqrt(J_max)
    l6 = -l3
    l8 = l7 .^ 3
    l9 = J_min + l5
    l10 = J_min .* l7
    l12 = l2 + l4 + l6
    l14 = -1.0 ./ (l8 - l10)
    l15 = l9 .* l12
    l16 = -l15
    l17 = sqrt(complex(l16))
    l18 = l14 .* l17
    t3 = [l18; l17 ./ (l8 - l10)]

    l2 = t3 .^ 2
    t5 =
        -sqrt(
            J_min .* V_init .* -2.0 + J_min .* V_wayp .* 2.0 - J_max .^ 2 .* l2 +
            A_init .^ 2 +
            J_min .* J_max .* l2,
        ) ./ J_min

    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = J_max .^ 2
    l5 = t3 .^ 2
    l6 = t3 .^ 3
    t4 =
        (
            P_init .* l3 .* 6.0 - P_wayp .* l3 .* 6.0 - J_max .^ 3 .* l6 +
            A_init .^ 3 .* 2.0 +
            J_min .^ 3 .* t5 .^ 3 - A_init .* J_min .* V_init .* 6.0 + J_min .* l4 .* l6 .* 3.0 -
            J_max .* l3 .* l6 .* 2.0 - J_min .* l2 .* t3 .* 3.0 - J_min .* l2 .* t5 .* 3.0 +
            J_max .* l2 .* t3 .* 3.0 +
            V_init .* l3 .* t3 .* 6.0 +
            V_init .* l3 .* t5 .* 6.0 +
            J_min .* l4 .* l5 .* t5 .* 3.0 - J_max .* l3 .* l5 .* t5 .* 3.0 -
            J_min .* J_max .* V_init .* t3 .* 6.0
        ) ./ (
            J_min .* l2 .* 3.0 - V_init .* l3 .* 6.0 - J_min .* l4 .* l5 .* 3.0 +
            J_max .* l3 .* l5 .* 3.0
        )

    t1 = -(A_init + J_max .* t3) ./ J_min

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ d3e39c49-ca09-4240-909f-fdf7a4e94e6f
function acdef_NO_VP(P_init, V_init, A_init, P_wayp, V_wayp, _, V_max, _, _, A_min, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_min .* V_init .* 2.0
    l4 = J_min .* V_max .* 2.0
    l5 = -J_max
    l7 = sqrt(J_max)
    l6 = -l3
    l8 = l7 .^ 3
    l9 = J_min + l5
    l10 = J_min .* l7
    l12 = l2 + l4 + l6
    l14 = -1.0 ./ (l8 - l10)
    l15 = l9 .* l12
    l16 = -l15
    l17 = sqrt(complex(l16))
    l18 = l14 .* l17
    t3 = [l18; l17 ./ (l8 - l10)]

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = J_min .^ 2
    l5 = J_max .^ 2
    l6 = J_max .^ 3
    l7 = t3 .^ 2
    l8 = t3 .^ 3
    l9 = l7 .^ 2
    t4 =
        -(
            A_init .^ 3 .* A_min .* -8.0 + l2 .* l3 .* 6.0 + V_init .^ 2 .* l4 .* 1.2e+1 -
            V_wayp .^ 2 .* l4 .* 1.2e+1 +
            l5 .^ 2 .* l9 .* 3.0 +
            l2 .^ 2 .* 3.0 - l3 .^ 2 - A_min .* P_init .* l4 .* 2.4e+1 +
            A_min .* P_wayp .* l4 .* 2.4e+1 - J_min .* V_init .* l2 .* 1.2e+1 -
            J_min .* V_init .* l3 .* 1.2e+1 + A_min .* l6 .* l8 .* 4.0 - J_min .* l6 .* l9 .* 6.0 -
            l2 .* l5 .* l7 .* 6.0 - l3 .* l5 .* l7 .* 6.0 +
            l4 .* l5 .* l9 .* 3.0 +
            A_init .* A_min .* J_min .* V_init .* 2.4e+1 - A_min .* J_min .* l5 .* l8 .* 1.2e+1 +
            A_min .* J_max .* l4 .* l8 .* 8.0 +
            A_min .* J_min .* l2 .* t3 .* 1.2e+1 - A_min .* J_max .* l2 .* t3 .* 1.2e+1 +
            J_min .* J_max .* l2 .* l7 .* 6.0 +
            J_min .* J_max .* l3 .* l7 .* 6.0 - A_min .* V_init .* l4 .* t3 .* 2.4e+1 +
            J_min .* V_init .* l5 .* l7 .* 1.2e+1 - J_max .* V_init .* l4 .* l7 .* 1.2e+1 +
            A_min .* J_min .* J_max .* V_init .* t3 .* 2.4e+1
        ) ./ (
            A_min .* J_min .* l2 .* 1.2e+1 - A_min .* V_init .* l4 .* 2.4e+1 -
            A_min .* J_min .* l5 .* l7 .* 1.2e+1 + A_min .* J_max .* l4 .* l7 .* 1.2e+1
        )

    l2 = t3 .^ 2
    t6 =
        (
            (
                J_min .* V_init .* 2.0 - J_min .* V_wayp .* 2.0 + J_max .^ 2 .* l2 - A_init .^ 2 +
                A_min .^ 2 - J_min .* J_max .* l2
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_min)

    l2 = 1.0 ./ J_min
    l3 = A_min .* l2
    t5 = [l3; l3]

    t1 = -(A_init + J_max .* t3) ./ J_min

    t7 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 9233e4c8-d0a4-489d-9777-4f3880cb1688
function acdefg_NO_VP(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    _,
    V_max,
    V_min,
    _,
    A_min,
    J_max,
    J_min,
)
    l2 = 1.0 ./ J_max
    l3 = -V_min
    l4 = sqrt(2.0)
    l5 = sqrt(J_max)
    l6 = V_wayp + l3
    l7 = sqrt(complex(l6))
    l8 = l4 .* l5 .* l7
    l9 = -l8
    l10 = A_min + l8
    l11 = A_min + l9
    l12 = l2 .* l10
    l13 = l2 .* l11
    l14 = -l12
    l15 = -l13
    t7 = [l14; l15; l14; l15]

    l2 = A_init .^ 2
    l3 = J_min .* V_init .* 2.0
    l4 = J_min .* V_max .* 2.0
    l5 = -J_max
    l7 = sqrt(J_max)
    l6 = -l3
    l8 = l7 .^ 3
    l9 = J_min + l5
    l10 = J_min .* l7
    l12 = l2 + l4 + l6
    l14 = -1.0 ./ (l8 - l10)
    l15 = l9 .* l12
    l16 = -l15
    l17 = sqrt(complex(l16))
    l18 = l14 .* l17
    l19 = l17 ./ (l8 - l10)
    t3 = [l18; l18; l19; l19]

    l2 = J_max .* t3
    l3 = J_max .^ 2
    l4 = A_init + l2
    t6 =
        (
            (
                A_min .^ 2 .* J_max - J_min .* l2 .^ 2 + J_max .* l4 .^ 2 -
                J_min .* (A_min + J_max .* t7) .^ 2 + J_min .* J_max .* V_init .* 2.0 -
                J_min .* J_max .* V_min .* 2.0 - A_init .* J_max .* l4 .* 2.0 +
                J_min .* l3 .* t7 .^ 2 +
                A_min .* J_min .* J_max .* t7 .* 2.0
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_min .* J_max)

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = J_min .^ 2
    l5 = J_max .^ 2
    l6 = t3 .^ 2
    l7 = t3 .^ 3
    t4 =
        (
            A_min .* l2 .* -3.0 + P_init .* l4 .* 6.0 - P_wayp .* l4 .* 6.0 - J_max .^ 3 .* l7 +
            A_init .^ 3 .* 2.0 +
            A_min .^ 3 - A_init .* J_min .* V_init .* 6.0 +
            A_min .* J_min .* V_init .* 6.0 +
            A_min .* l5 .* l6 .* 3.0 +
            J_min .* l5 .* l7 .* 3.0 - J_max .* l4 .* l7 .* 2.0 - J_min .* l2 .* t3 .* 3.0 +
            J_max .* l2 .* t3 .* 3.0 - J_min .* l2 .* t6 .* 3.0 - J_min .* l2 .* t7 .* 3.0 +
            J_min .* l3 .* t6 .* 3.0 +
            J_min .* l3 .* t7 .* 3.0 +
            V_init .* l4 .* t3 .* 6.0 +
            V_init .* l4 .* t6 .* 6.0 +
            V_init .* l4 .* t7 .* 6.0 +
            A_min .* l4 .* t6 .^ 2 .* 3.0 +
            A_min .* l4 .* t7 .^ 2 .* 3.0 +
            J_max .* l4 .* t7 .^ 3 +
            A_min .* l4 .* t6 .* t7 .* 6.0 +
            J_min .* l5 .* l6 .* t6 .* 3.0 +
            J_min .* l5 .* l6 .* t7 .* 3.0 - J_max .* l4 .* l6 .* t6 .* 3.0 -
            J_max .* l4 .* l6 .* t7 .* 3.0 - A_min .* J_min .* J_max .* l6 .* 3.0 -
            J_min .* J_max .* V_init .* t3 .* 6.0
        ) ./ (
            J_min .* l2 .* 3.0 - V_init .* l4 .* 6.0 - J_min .* l5 .* l6 .* 3.0 +
            J_max .* l4 .* l6 .* 3.0
        )

    l2 = 1.0 ./ J_min
    l3 = A_min .* l2
    t5 = [l3; l3; l3; l3]

    t1 = -(A_init + J_max .* t3) ./ J_min

    t2 = [0.0; 0.0; 0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 702d109a-3520-4318-b0d1-a7f1224a0d77
function acdeg_NO_VP(_, _, _, _, _, _, _, _, _, _, _, _)
    t1 = 0.0

    t2 = 0.0

    t3 = 0.0

    t4 = 0.0

    t5 = 0.0

    t6 = 0.0

    t7 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ e6b8d7c6-ea97-4426-8b5e-00bb9978d8dd
function abcde_NO_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, A_min, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l5 = J_min .^ 2
    l6 = J_max .^ 2
    l4 = l3 .^ 2
    t4 =
        (
            (
                -l4 .* l5 + l4 .* l6 - l2 .^ 2 .* l6 .* 3.0 +
                A_init .^ 3 .* A_min .* l6 .* 8.0 +
                A_min .* A_wayp .^ 3 .* l6 .* 4.0 - l2 .* l3 .* l6 .* 6.0 -
                V_init .^ 2 .* l5 .* l6 .* 1.2e+1 +
                V_max .^ 2 .* l5 .* l6 .* 1.2e+1 +
                A_min .* P_init .* l5 .* l6 .* 2.4e+1 - A_min .* P_wayp .* l5 .* l6 .* 2.4e+1 +
                J_min .* V_init .* l2 .* l6 .* 1.2e+1 +
                J_min .* V_init .* l3 .* l6 .* 1.2e+1 - J_max .* V_max .* l3 .* l5 .* 1.2e+1 -
                A_init .* A_min .* J_min .* V_init .* l6 .* 2.4e+1 +
                A_min .* A_wayp .* J_min .* V_max .* l6 .* 2.4e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_min .* V_max .* l5 .* l6)

    t5 = A_wayp ./ J_min

    l2 = A_min .^ 2
    t2 =
        (
            -l2 - J_min .* V_init .* 2.0 +
            J_min .* V_max .* 2.0 +
            A_init .^ 2 +
            (J_min .* l2) ./ J_max
        ) ./ (A_min .* J_min .* 2.0)

    t3 = -A_min ./ J_max

    t1 = -(A_init - A_min) ./ J_min

    t7 = 0.0

    t6 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 22bb050c-ff00-47e5-be3f-51bf9ee36b67
function acde_NO_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_min .* V_init .* 2.0
    l8 = J_min .* V_max .* 2.0
    l9 = -J_max
    l11 = sqrt(J_max)
    l10 = -l7
    l12 = -l6
    l13 = J_min + l9
    l14 = l3 + l12
    l16 = l2 + l8 + l10
    l15 = 1.0 ./ l14
    l17 = l13 .* l16
    l18 = -l17
    l19 = sqrt(complex(l18))
    l20 = l11 .* l19
    t1 = [l15 .* (-l4 + l5 + l20); -l15 .* (l4 - l5 + l20)]

    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = J_min .^ 3
    l6 = J_max .^ 2
    l7 = t1 .^ 2
    l8 = t1 .^ 3
    l5 = l3 .^ 2
    t4 =
        (
            A_init .^ 3 .* l3 .* 2.0 +
            A_wayp .^ 3 .* l6 +
            J_min .^ 5 .* l8 .* 2.0 +
            A_init .* l5 .* l7 .* 6.0 - J_max .* l5 .* l8 .* 3.0 + P_init .* l3 .* l6 .* 6.0 -
            P_wayp .* l3 .* l6 .* 6.0 +
            l4 .* l6 .* l8 +
            l2 .* l4 .* t1 .* 6.0 - J_max .* l2 .* l3 .* t1 .* 6.0 +
            V_init .* l3 .* l6 .* t1 .* 6.0 - A_wayp .* J_min .* J_max .* l2 .* 3.0 -
            A_init .* J_max .* V_init .* l3 .* 6.0 + A_wayp .* J_min .* V_init .* l6 .* 6.0 -
            A_init .* J_max .* l4 .* l7 .* 9.0 - A_wayp .* J_max .* l4 .* l7 .* 3.0 -
            J_max .* V_init .* l4 .* t1 .* 6.0 +
            A_init .* l3 .* l6 .* l7 .* 3.0 +
            A_wayp .* l3 .* l6 .* l7 .* 3.0 - A_init .* A_wayp .* J_max .* l3 .* t1 .* 6.0 +
            A_init .* A_wayp .* J_min .* l6 .* t1 .* 6.0
        ) ./ (
            J_max .* l2 .* l3 .* 3.0 + J_max .* l5 .* l7 .* 3.0 - V_init .* l3 .* l6 .* 6.0 -
            l4 .* l6 .* l7 .* 3.0 + A_init .* J_max .* l4 .* t1 .* 6.0 -
            A_init .* l3 .* l6 .* t1 .* 6.0
        )

    l2 = 1.0 ./ J_min
    l3 = A_wayp .* l2
    t5 = [l3; l3]

    t3 = -(A_init + J_min .* t1) ./ J_max

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 8e337974-f747-4d54-b8d5-b5cf70e39649
function abcdefg_NO_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, A_min, J_max, J_min)
    l2 = A_min .^ 2
    l3 = A_wayp .^ 2
    t6 = (J_min .* l2 - J_min .* l3 - J_max .* l2 + J_max .* l3) ./ (A_min .* J_min .* J_max .* 2.0)

    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l4 = A_min .^ 3
    l6 = J_min .^ 2
    l7 = J_max .^ 2
    l5 = l3 .^ 2
    t4 =
        (
            (
                l5 .* l6 .* 7.0 + l5 .* l7 .* 5.0 - l2 .^ 2 .* l7 .* 3.0 -
                J_min .* J_max .* l5 .* 1.2e+1 - A_wayp .* l4 .* l6 .* 1.2e+1 +
                A_init .^ 3 .* A_min .* l7 .* 8.0 +
                A_min .* A_wayp .^ 3 .* l6 .* 4.0 - l2 .* l3 .* l7 .* 6.0 -
                V_init .^ 2 .* l6 .* l7 .* 1.2e+1 +
                V_max .^ 2 .* l6 .* l7 .* 1.2e+1 +
                J_min .* l4 .* l7 .* t6 .* 1.2e+1 - J_max .* l4 .* l6 .* t6 .* 2.4e+1 +
                l3 .* l6 .* l7 .* t6 .^ 2 .* 1.2e+1 +
                A_wayp .* J_min .* J_max .* l4 .* 1.2e+1 +
                A_min .* P_init .* l6 .* l7 .* 2.4e+1 - A_min .* P_wayp .* l6 .* l7 .* 2.4e+1 +
                J_min .* V_init .* l2 .* l7 .* 1.2e+1 +
                J_min .* V_init .* l3 .* l7 .* 1.2e+1 +
                J_min .* V_max .* l3 .* l7 .* 2.4e+1 - J_max .* V_max .* l3 .* l6 .* 3.6e+1 +
                A_wayp .* J_max .* l3 .* l6 .* t6 .* 2.4e+1 +
                A_min .* V_max .* l6 .* l7 .* t6 .* 2.4e+1 -
                A_init .* A_min .* J_min .* V_init .* l7 .* 2.4e+1 +
                A_min .* A_wayp .* J_max .* V_max .* l6 .* 2.4e+1
            ) .* (-1.0 ./ 2.4e+1)
        ) ./ (A_min .* V_max .* l6 .* l7)

    t7 = -(A_min - A_wayp) ./ J_max

    l2 = A_min .^ 2
    t2 =
        (
            -l2 - J_min .* V_init .* 2.0 +
            J_min .* V_max .* 2.0 +
            A_init .^ 2 +
            (J_min .* l2) ./ J_max
        ) ./ (A_min .* J_min .* 2.0)

    t5 = A_min ./ J_min

    t3 = -A_min ./ J_max

    t1 = -(A_init - A_min) ./ J_min

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 7ead86ac-3ea9-4e9f-b2f9-045f3e2707f6
function acdefg_NO_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, A_min, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_min .* V_init .* 2.0
    l8 = J_min .* V_max .* 2.0
    l9 = -J_max
    l11 = sqrt(J_max)
    l10 = -l7
    l12 = -l6
    l13 = J_min + l9
    l14 = l3 + l12
    l16 = l2 + l8 + l10
    l15 = 1.0 ./ l14
    l17 = l13 .* l16
    l18 = -l17
    l19 = sqrt(complex(l18))
    l20 = l11 .* l19
    t1 = [l15 .* (-l4 + l5 + l20); -l15 .* (l4 - l5 + l20)]

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l4 = A_min .^ 2
    l6 = A_wayp .^ 2
    l7 = A_wayp .^ 3
    l9 = J_min .^ 2
    l10 = J_min .^ 3
    l12 = J_max .^ 2
    l13 = J_min .^ 5
    l14 = t1 .^ 2
    l15 = t1 .^ 3
    l5 = l4 .^ 2
    l8 = l6 .^ 2
    l11 = l9 .^ 2
    l16 = l14 .^ 2
    t4 =
        @.(
            @.(
                l5 .* l9 - l5 .* l12 - l8 .* l9 .* 3.0 - l8 .* l12 .* 3.0 +
                l2 .^ 2 .* l9 .* 3.0 +
                l9 .^ 3 .* l16 .* 3.0 +
                J_min .* J_max .* l8 .* 6.0 +
                A_init .* l13 .* l15 .* 1.2e+1 - A_min .* l3 .* l9 .* 8.0 +
                A_min .* l7 .* l9 .* 8.0 - A_min .* l13 .* l15 .* 8.0 - J_max .* l13 .* l16 .* 6.0 -
                l4 .* l6 .* l9 .* 6.0 +
                l2 .* l11 .* l14 .* 1.8e+1 +
                l11 .* l12 .* l16 .* 3.0 +
                l3 .* l10 .* t1 .* 1.2e+1 +
                V_init .^ 2 .* l9 .* l12 .* 1.2e+1 - V_max .^ 2 .* l9 .* l12 .* 1.2e+1 -
                J_max .* l2 .* l10 .* l14 .* 3.0e+1 + J_max .* l4 .* l10 .* l14 .* 6.0 -
                J_max .* l3 .* l9 .* t1 .* 1.2e+1 +
                V_init .* l10 .* l12 .* l14 .* 1.2e+1 +
                l2 .* l9 .* l12 .* l14 .* 1.2e+1 - l4 .* l9 .* l12 .* l14 .* 6.0 -
                A_min .* J_min .* J_max .* l7 .* 1.2e+1 - A_init .* A_min .* l11 .* l14 .* 2.4e+1 -
                A_init .* J_max .* l11 .* l15 .* 2.4e+1 + A_min .* J_max .* l11 .* l15 .* 1.2e+1 -
                A_min .* P_init .* l9 .* l12 .* 2.4e+1 +
                A_min .* P_wayp .* l9 .* l12 .* 2.4e+1 +
                J_min .* J_max .* l2 .* l4 .* 6.0 +
                J_min .* J_max .* l4 .* l6 .* 6.0 - J_max .* V_init .* l2 .* l9 .* 1.2e+1 -
                J_min .* V_init .* l4 .* l12 .* 1.2e+1 - J_max .* V_init .* l11 .* l14 .* 1.2e+1 +
                J_max .* V_max .* l4 .* l9 .* 1.2e+1 +
                J_max .* V_max .* l6 .* l9 .* 1.2e+1 - J_min .* V_max .* l6 .* l12 .* 1.2e+1 +
                A_init .* l10 .* l12 .* l15 .* 1.2e+1 - A_min .* l10 .* l12 .* l15 .* 4.0 -
                A_min .* l2 .* l10 .* t1 .* 2.4e+1 +
                A_init .* A_min .* J_max .* l10 .* l14 .* 3.6e+1 -
                A_init .* J_max .* V_init .* l10 .* t1 .* 2.4e+1 +
                A_min .* J_max .* V_init .* l10 .* t1 .* 2.4e+1 -
                A_init .* A_min .* l9 .* l12 .* l14 .* 1.2e+1 +
                A_init .* J_max .* l4 .* l9 .* t1 .* 1.2e+1 -
                A_init .* J_min .* l4 .* l12 .* t1 .* 1.2e+1 +
                A_min .* J_max .* l2 .* l9 .* t1 .* 2.4e+1 +
                A_init .* V_init .* l9 .* l12 .* t1 .* 2.4e+1 -
                A_min .* V_init .* l9 .* l12 .* t1 .* 2.4e+1 +
                A_init .* A_min .* J_max .* V_init .* l9 .* 2.4e+1 -
                A_min .* A_wayp .* J_max .* V_max .* l9 .* 2.4e+1
            ) .* (-1.0 ./ 1.2e+1)
        ) ./ @.(
            A_min .* J_max .* l2 .* l9 + A_min .* J_max .* l11 .* l14 -
            A_min .* V_init .* l9 .* l12 .* 2.0 - A_min .* l10 .* l12 .* l14 +
            A_init .* A_min .* J_max .* l10 .* t1 .* 2.0 -
            A_init .* A_min .* l9 .* l12 .* t1 .* 2.0
        )

    l2 = -A_wayp
    l3 = 1.0 ./ J_min
    l4 = 1.0 ./ J_max
    l5 = A_min + l2
    t6 =
        @.(
            l3 .* l4 .* @.(
                A_wayp .^ 2 .* J_max + J_min .* (A_init + J_min .* t1) .^ 2 -
                J_min .* J_max .* (
                    V_init .* 2.0 +
                    A_init .* t1 .* 2.0 +
                    A_min .^ 2 .* l3 +
                    J_min .* t1 .^ 2 +
                    l4 .* l5 .^ 2 - A_min .* l4 .* l5 .* 2.0
                ) + J_min .* J_max .* V_max .* 2.0
            )
        ) ./ (A_min .* 2.0)

    l2 = -A_wayp
    l3 = 1.0 ./ J_max
    l4 = A_min + l2
    l5 = l3 .* l4
    l6 = -l5
    t7 = [l6; l6]

    l2 = 1.0 ./ J_min
    l3 = A_min .* l2
    t5 = [l3; l3]

    t3 = -(A_init .+ J_min .* t1) ./ J_max

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ a617b8fe-00e1-49e4-a91e-34363e046f40
function abcdeg_NO_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, A_min, J_max, J_min)
    t7 = [0.0; (A_wayp .* 2.0) ./ J_max]

    l2 = J_max .* t7
    l3 = A_init .^ 2
    l4 = A_min .^ 2
    l5 = A_min .^ 3
    l7 = A_wayp .^ 2
    l8 = J_min .^ 2
    l9 = J_max .^ 2
    l15 = J_min .* J_max .* V_init .* 2.0
    l16 = J_min .* J_max .* V_max .* 2.0
    l6 = l4 .^ 2
    l14 = -l2
    l17 = J_max .* l3
    l18 = J_min .* l4
    l19 = J_max .* l4
    l20 = -l15
    l21 = A_wayp .* J_min .* l2 .* 2.0
    l25 = A_wayp .* J_max .* l2 .* 2.0
    l26 = J_max .* l2 .^ 2
    l27 = J_min .* l2 .^ 2
    l22 = -l19
    l23 = -l21
    l24 = A_wayp .+ l14
    l28 = J_max .* l2 .* l14
    l29 = @.(l16 + l17 + l18 + l20 + l22 + l23 + l25 + l27 + l28)
    t4 =
        -@.(
            l6 .* l8 .* 8.0 - l6 .* l9 .* 2.0 + l17 .* l18 .* 1.2e+1 + l18 .* l26 .* 6.0 -
            l17 .* l29 .* 6.0 - l18 .* l29 .* 1.2e+1 + l29 .^ 2 .* 3.0 -
            l2 .^ 2 .* l4 .* l9 .* 6.0 - J_min .* J_max .* l6 .* 6.0 -
            A_wayp .* l5 .* l9 .* 1.2e+1 - V_init .* l8 .* l19 .* 1.2e+1 +
            V_init .* l8 .* l26 .* 1.2e+1 - V_init .* l9 .* l27 .* 1.2e+1 +
            V_max .* l9 .* l18 .* 1.2e+1 +
            A_init .^ 3 .* A_min .* l9 .* 8.0 +
            l2 .* l5 .* l9 .* 1.2e+1 - l3 .* l4 .* l9 .* 6.0 +
            l5 .* l9 .* l24 .* 1.2e+1 +
            A_min .* l2 .^ 3 .* l8 .* 1.6e+1 +
            A_min .* l2 .^ 3 .* l9 .* 1.2e+1 +
            A_min .* l9 .* l24 .^ 3 .* 4.0 - V_init .^ 2 .* l8 .* l9 .* 2.4e+1 -
            A_min .* A_wayp .* l2 .^ 2 .* l8 .* 2.4e+1 -
            A_min .* A_wayp .* l2 .^ 2 .* l9 .* 3.6e+1 +
            A_min .* l2 .^ 2 .* l8 .* l24 .* 1.2e+1 +
            A_min .* A_wayp .* J_min .* l26 .* 6.0e+1 - A_min .* J_min .* l2 .* l26 .* 2.4e+1 -
            A_wayp .* J_max .* l2 .* l18 .* 1.2e+1 + A_min .* P_init .* l8 .* l9 .* 2.4e+1 -
            A_min .* P_wayp .* l8 .* l9 .* 2.4e+1 +
            J_min .* V_init .* l3 .* l9 .* 1.2e+1 +
            V_init .* V_max .* l8 .* l9 .* 2.4e+1 +
            A_min .* l2 .* l7 .* l9 .* 2.4e+1 +
            A_wayp .* l2 .* l4 .* l9 .* 1.2e+1 - A_min .* J_min .* J_max .* l2 .* l7 .* 2.4e+1 +
            A_min .* J_min .* V_init .* l2 .* l9 .* 2.4e+1 +
            A_min .* J_min .* V_init .* l9 .* l24 .* 2.4e+1 -
            A_min .* J_min .* V_max .* l2 .* l9 .* 2.4e+1 +
            A_min .* J_max .* V_max .* l2 .* l8 .* 2.4e+1 +
            A_wayp .* J_min .* V_init .* l2 .* l9 .* 2.4e+1 -
            A_wayp .* J_max .* V_init .* l2 .* l8 .* 2.4e+1 +
            A_min .* J_min .* J_max .* l2 .* l24 .^ 2 .* 1.2e+1 -
            A_init .* A_min .* J_min .* V_init .* l9 .* 2.4e+1 -
            A_min .* A_wayp .* J_min .* V_init .* l9 .* 2.4e+1 +
            A_min .* A_wayp .* J_min .* V_max .* l9 .* 2.4e+1
        ) ./ @.(
            A_min .* l8 .* l26 .* 1.2e+1 - A_min .* l9 .* l27 .* 1.2e+1 +
            A_min .* V_max .* l8 .* l9 .* 2.4e+1 +
            A_min .* A_wayp .* J_min .* l2 .* l9 .* 2.4e+1 -
            A_min .* A_wayp .* J_max .* l2 .* l8 .* 2.4e+1
        )

    l2 = J_max .* t7
    l3 = -A_min
    l4 = -l2
    l5 = A_init + l3
    l6 = A_wayp .+ l4
    t2 =
        @.(
            @.(
                J_min .* V_init .* 2.0 - J_min .* V_max .* 2.0 - A_init .* l5 .* 2.0 - A_wayp .^ 2 +
                l5 .^ 2 +
                l6 .^ 2 +
                J_min .* l2 .* t7 +
                J_min .* l6 .* t7 .* 2.0 +
                (A_min .* J_min .* l3) ./ J_max
            ) .* (-1.0 ./ 2.0)
        ) ./ (A_min .* J_min)

    t5 = @.(A_wayp - J_max .* t7) ./ J_min

    l2 = 1.0 ./ J_max
    l3 = A_min .* l2
    l4 = -l3
    t3 = [l4; l4]

    l2 = -A_min
    l3 = 1.0 ./ J_min
    l4 = A_init + l2
    l5 = l3 .* l4
    l6 = -l5
    t1 = [l6; l6]

    t6 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 89ac2fa4-bae9-4f3c-be36-49b74a3045e8
function acdeg_NO_AP(P_init, V_init, A_init, P_wayp, _, A_wayp, V_max, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_min .* V_init .* 2.0
    l8 = J_min .* V_max .* 2.0
    l9 = -J_max
    l11 = sqrt(J_max)
    l10 = -l7
    l12 = -l6
    l13 = J_min + l9
    l14 = l3 + l12
    l16 = l2 + l8 + l10
    l15 = 1.0 ./ l14
    l17 = l13 .* l16
    l18 = -l17
    l19 = sqrt(complex(l18))
    l20 = l11 .* l19
    t1 = [l15 .* (-l4 + l5 + l20); -l15 .* (l4 - l5 + l20)]

    l2 = A_init .^ 2
    l3 = A_init .^ 3
    l4 = A_wayp .^ 2
    l5 = A_wayp .^ 3
    l6 = J_min .^ 2
    l7 = J_min .^ 3
    l9 = J_max .^ 2
    l10 = J_min .^ 5
    l11 = J_max .^ 3
    l14 = t1 .^ 2
    l15 = t1 .^ 3
    l16 = -J_min
    l17 = J_min .* J_max .* V_init .* 2.0
    l18 = J_min .* J_max .* V_max .* 2.0
    l24 = A_init .* J_min .* J_max .* t1 .* 2.0
    l8 = l6 .^ 2
    l12 = l6 .^ 3
    l13 = l9 .^ 2
    l19 = J_min .* l2
    l21 = J_max .* l4
    l22 = -l17
    l23 = J_max + l16
    l25 = l4 .* l16
    l26 = -l24
    l27 = A_init .* l6 .* t1 .* 2.0
    l28 = l7 .* l14
    l29 = J_max .* l6 .* l14
    l30 = -l29
    l31 = l23 .^ (3.0 ./ 2.0)
    l32 = l23 .^ (5.0 ./ 2.0)
    l33 = @.(l18 + l19 + l21 + l22 + l25 + l26 + l27 + l28 + l30)
    l34 = sqrt.(complex(l33))
    l35 = l34 .^ 3
    t4 =
        -@.(
            l3 .* l8 .* 2.0 - l5 .* l8 .* 2.0 +
            J_min .^ 7 .* l15 .* 2.0 +
            A_init .* l12 .* l14 .* 6.0 - A_init .* l11 .* l28 .* 1.5e+1 -
            J_max .* l3 .* l7 .* 4.0 +
            J_max .* l5 .* l7 .* 7.0 +
            J_min .* l5 .* l11 .* 3.0 - J_max .* l12 .* l15 .* 7.0 + J_min .* l31 .* l35 .* 2.0 -
            J_max .* l31 .* l35 + P_init .* l8 .* l9 .* 6.0 - P_init .* l7 .* l11 .* 1.2e+1 +
            P_init .* l6 .* l13 .* 6.0 - P_wayp .* l8 .* l9 .* 6.0 + P_wayp .* l7 .* l11 .* 1.2e+1 -
            P_wayp .* l6 .* l13 .* 6.0 + l3 .* l6 .* l9 .* 2.0 - l5 .* l6 .* l9 .* 8.0 -
            l8 .* l11 .* l15 .* 5.0 +
            l9 .* l10 .* l15 .* 9.0 +
            l7 .* l13 .* l15 +
            l19 .* l32 .* l34 .* 3.0 +
            l28 .* l32 .* l34 .* 3.0 - l29 .* l32 .* l34 .* 3.0 + l2 .* l10 .* t1 .* 6.0 -
            J_max .* l2 .* l8 .* t1 .* 1.8e+1 + V_init .* l8 .* l9 .* t1 .* 1.8e+1 -
            V_init .* l7 .* l11 .* t1 .* 1.8e+1 +
            V_init .* l6 .* l13 .* t1 .* 6.0 +
            l2 .* l7 .* l9 .* t1 .* 1.8e+1 - l2 .* l6 .* l11 .* t1 .* 6.0 -
            A_init .* J_max .* V_init .* l8 .* 6.0 + A_wayp .* J_max .* V_max .* l8 .* 6.0 -
            A_init .* J_max .* l10 .* l14 .* 2.1e+1 + A_init .* V_init .* l7 .* l9 .* 1.2e+1 -
            A_init .* V_init .* l6 .* l11 .* 6.0 - A_wayp .* V_max .* l7 .* l9 .* 1.2e+1 +
            A_wayp .* V_max .* l6 .* l11 .* 6.0 - J_max .* V_init .* l10 .* t1 .* 6.0 +
            A_init .* l8 .* l9 .* l14 .* 2.7e+1 +
            A_init .* l6 .* l13 .* l14 .* 3.0 - J_min .* J_max .* V_init .* l32 .* l34 .* 6.0 +
            A_init .* l6 .* l32 .* l34 .* t1 .* 6.0 -
            A_init .* J_min .* J_max .* l32 .* l34 .* t1 .* 6.0
        ) ./ @.(
            l13 .* l28 .* 3.0 - J_max .* l2 .* l8 .* 3.0 - J_max .* l12 .* l14 .* 3.0 +
            V_init .* l8 .* l9 .* 6.0 - V_init .* l7 .* l11 .* 1.2e+1 +
            V_init .* l6 .* l13 .* 6.0 +
            l2 .* l7 .* l9 .* 6.0 - l2 .* l6 .* l11 .* 3.0 - l8 .* l11 .* l14 .* 9.0 +
            l9 .* l10 .* l14 .* 9.0 - A_init .* J_max .* l10 .* t1 .* 6.0 +
            A_init .* l8 .* l9 .* t1 .* 1.8e+1 - A_init .* l7 .* l11 .* t1 .* 1.8e+1 +
            A_init .* l6 .* l13 .* t1 .* 6.0
        )

    l2 = A_wayp .^ 2
    l3 = J_min .^ 2
    l4 = t1 .^ 2
    t5 =
        sqrt.(
            complex(
                -(J_min - J_max) .* @.(
                    -J_min .* l2 + J_max .* l2 + A_init .^ 2 .* J_min + J_min .^ 3 .* l4 -
                    J_min .* J_max .* V_init .* 2.0 +
                    J_min .* J_max .* V_max .* 2.0 +
                    A_init .* l3 .* t1 .* 2.0 - J_max .* l3 .* l4 -
                    A_init .* J_min .* J_max .* t1 .* 2.0
                ),
            ),
        ) ./ @.(l3 - J_min .* J_max)

    t7 = @.(A_wayp - J_min .* t5) ./ J_max

    t3 = -@.(A_init + J_min .* t1) ./ J_max

    t6 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 8e27e2d2-7145-479a-b22f-e9c929fc56d0
function abcd_NO_P(P_init, V_init, A_init, P_wayp, _, _, V_max, _, _, A_min, J_max, J_min)
    l2 = A_init .^ 2
    l3 = A_min .^ 2
    l5 = J_min .^ 2
    l6 = J_max .^ 2
    l4 = l3 .^ 2
    t4 =
        (
            l4 .* l5 - l4 .* l6 + l2 .^ 2 .* l6 .* 3.0 - A_init .^ 3 .* A_min .* l6 .* 8.0 +
            l2 .* l3 .* l6 .* 6.0 +
            V_init .^ 2 .* l5 .* l6 .* 1.2e+1 - V_max .^ 2 .* l5 .* l6 .* 1.2e+1 -
            A_min .* P_init .* l5 .* l6 .* 2.4e+1 + A_min .* P_wayp .* l5 .* l6 .* 2.4e+1 -
            J_min .* V_init .* l2 .* l6 .* 1.2e+1 - J_min .* V_init .* l3 .* l6 .* 1.2e+1 +
            J_max .* V_max .* l3 .* l5 .* 1.2e+1 +
            A_init .* A_min .* J_min .* V_init .* l6 .* 2.4e+1
        ) ./ (A_min .* V_max .* l5 .* l6 .* 2.4e+1)

    l2 = A_min .^ 2
    t2 =
        (
            -l2 - J_min .* V_init .* 2.0 +
            J_min .* V_max .* 2.0 +
            A_init .^ 2 +
            (J_min .* l2) ./ J_max
        ) ./ (A_min .* J_min .* 2.0)

    t3 = -A_min ./ J_max

    t1 = -(A_init - A_min) ./ J_min

    t7 = 0.0

    t6 = 0.0

    t5 = 0.0

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 23d12bcc-b0e2-4859-aba2-64029453282a
function acd_NO_P(P_init, V_init, A_init, P_wayp, _, _, V_max, _, _, _, J_max, J_min)
    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = A_init .* J_min
    l5 = A_init .* J_max
    l6 = J_min .* J_max
    l7 = J_min .* V_init .* 2.0
    l8 = J_min .* V_max .* 2.0
    l9 = -J_max
    l11 = sqrt(J_max)
    l10 = -l7
    l12 = -l6
    l13 = J_min + l9
    l14 = l3 + l12
    l16 = l2 + l8 + l10
    l15 = 1.0 ./ l14
    l17 = l13 .* l16
    l18 = -l17
    l19 = sqrt(complex(l18))
    l20 = l11 .* l19
    t1 = [l15 .* (-l4 + l5 + l20); -l15 .* (l4 - l5 + l20)]

    l2 = A_init .^ 2
    l3 = J_min .^ 2
    l4 = J_max .^ 2
    l5 = t1 .^ 2
    l6 = t1 .^ 3
    t4 =
        (
            P_init .* l4 .* 6.0 - P_wayp .* l4 .* 6.0 +
            J_min .^ 3 .* l6 .* 2.0 +
            A_init .^ 3 .* 2.0 - A_init .* J_max .* V_init .* 6.0 +
            A_init .* l3 .* l5 .* 6.0 +
            A_init .* l4 .* l5 .* 3.0 +
            J_min .* l4 .* l6 - J_max .* l3 .* l6 .* 3.0 + J_min .* l2 .* t1 .* 6.0 -
            J_max .* l2 .* t1 .* 6.0 + V_init .* l4 .* t1 .* 6.0 -
            A_init .* J_min .* J_max .* l5 .* 9.0 - J_min .* J_max .* V_init .* t1 .* 6.0
        ) ./ (
            J_max .* l2 .* 3.0 - V_init .* l4 .* 6.0 - A_init .* l4 .* t1 .* 6.0 -
            J_min .* l4 .* l5 .* 3.0 +
            J_max .* l3 .* l5 .* 3.0 +
            A_init .* J_min .* J_max .* t1 .* 6.0
        )

    t3 = -(A_init + J_min .* t1) ./ J_max

    t7 = [0.0; 0.0]

    t6 = [0.0; 0.0]

    t5 = [0.0; 0.0]

    t2 = [0.0; 0.0]

    t = [t1 t2 t3 t4 t5 t6 t7]

end

# ╔═╡ 7ba420ae-20d3-4a80-bb1d-ee3a7b5b0a1d
function check(
    t,
    J,
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
    t_sync = nothing,
)

    P_tol = 0.0001
    V_tol = 0.0001
    A_tol = 0.0001
    t_tol = 0.001

    V_max = 1.0001 * V_max
    V_min = 1.0001 * V_min
    A_max = 1.0001 * A_max
    A_min = 1.0001 * A_min
    J_max = 1.0001 * J_max
    J_min = 1.0001 * J_min
    t_min = -0.0001
    t_max_imag = 0.0001


    num_t = size(t)[1]
    valid = falses(1, num_t)

    for index = 1:num_t
        if all(imag(t[index, :]) .<= t_max_imag) && all(x -> (real(x) >= t_min) && (imag(x) >= t_min), t[index, :])
            sum_t = sum(t[index, :])
            if isnothing(t_sync) || t_sync - t_tol < sum_t && t_sync + t_tol > sum_t
                p, v, a = evaluate(real(t[index, :]), J, P_init, V_init, A_init)

                valid_0 =
                    check_feasibility(V_init, A_init, V_max, V_min, A_max, A_min, J_max, J_min)
                valid_2 = check_feasibility(v[2], a[2], V_max, V_min, A_max, A_min, J_max, J_min)
                valid_7 = check_feasibility(v[7], a[7], V_max, V_min, A_max, A_min, J_max, J_min)

                if all(v .<= V_max) &&
                   all(v .>= V_min) && valid_0 == 0 && valid_2 == 0 && valid_7 == 0 ||
                   all(v[3:end] .<= V_max) && all(v[3:end] .>= V_min) && valid_0 != 0 ||
                   all(v .<= V_max) &&
                   all(v .>= V_min) &&
                   !isnan(V_wayp) &&
                   !isnan(A_wayp) &&
                   (valid_0 == 0 || valid_0 == 5) &&
                   (valid_2 == 0 || valid_2 == 5) &&
                   valid_7 == 5 &&
                   all(v .<= V_max) &&
                   all(v .>= V_min) &&
                   !isnan(V_wayp) &&
                   !isnan(A_wayp) &&
                   (valid_0 == 0 || valid_0 == 6) &&
                   (valid_2 == 0 || valid_2 == 6) &&
                   valid_7 == 6 &&
                   all(a .<= A_max) &&
                   all(a .>= A_min) &&
                   all(J .<= J_max) &&
                   all(J .>= J_min) &&
                   (p[end] <= P_wayp + P_tol && p[end] >= P_wayp - P_tol || isnan(P_wayp)) &&
                   (v[end] <= V_wayp + V_tol && v[end] >= V_wayp - V_tol || isnan(V_wayp)) &&
                   (a[end] <= A_wayp + A_tol && a[end] >= A_wayp - A_tol || isnan(A_wayp))
                    valid[index] = true
                end
            end
        end
    end

    return valid
end

# ╔═╡ 17c10711-2d8f-4c08-a6ee-03b87f3ce8d4
function solve_O(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
)

    num_valid = 0
    num_times = 7

    num_valid_max = 100
    t_out = zeros(num_valid_max, num_times)
    J_out = zeros(num_valid_max, num_times)
    solution_out = zeros(Int, num_valid_max, 1)

    n = select_type(P_wayp, V_wayp, A_wayp)
    cond = select_conditions(V_init, A_init, V_max, V_min, A_max, A_min, J_max, J_min)
    cases = select_cases_O(n, cond)
    @show cases

    num_cases = size(cases)[1]
    for index = 1:num_cases
        solution = cases[index]
        if mod(floor(Float64(solution) / 1000), 2) == 0
            if mod(solution, 2) == 1
                J_test = [J_max, 0.0, J_min, 0.0, J_min, 0.0, J_max]
            else
                J_test = [J_min, 0.0, J_max, 0.0, J_max, 0.0, J_min]
            end
        else
            if mod(solution, 2) == 1
                J_test = [J_min, 0.0, J_max, 0.0, J_min, 0.0, J_max]
            else
                J_test = [J_max, 0.0, J_min, 0.0, J_max, 0.0, J_min]
            end
        end

        @switch solution begin
            @case 0000
            t_test = zero_O(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0101
            t_test = abcdefg_O_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0102
            t_test = abcdefg_O_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0103
            t_test = abcdeg_O_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0104
            t_test = abcdeg_O_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0105
            t_test = abcefg_O_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0106
            t_test = abcefg_O_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0107
            t_test = abceg_O_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0108
            t_test = abceg_O_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0109
            t_test = acdefg_O_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0110
            t_test = acdefg_O_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0111
            t_test = acdeg_O_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0112
            t_test = acdeg_O_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0113
            t_test = acefg_O_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0114
            t_test = acefg_O_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0115
            t_test = aceg_O_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0116
            t_test = aceg_O_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )

            @case 0201
            t_test = abc_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0202
            t_test = abc_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0203
            t_test = abcde_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0204
            t_test = abcde_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0205
            t_test = abcdef_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0206
            t_test = abcdef_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0207
            t_test = abcdefg_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0208
            t_test = abcdefg_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0209
            t_test = abcdeg_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0210
            t_test = abcdeg_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0211
            t_test = abcef_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0212
            t_test = abcef_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0213
            t_test = abcefg_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0214
            t_test = abcefg_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0215
            t_test = abceg_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0216
            t_test = abceg_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0217
            t_test = ac_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0218
            t_test = ac_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0219
            t_test = acde_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0220
            t_test = acde_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0221
            t_test = acdef_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0222
            t_test = acdef_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0223
            t_test = acdefg_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0224
            t_test = acdefg_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0225
            t_test = acdeg_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0226
            t_test = acdeg_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0227
            t_test = acef_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0228
            t_test = acef_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0229
            t_test = acefg_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0230
            t_test = acefg_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0231
            t_test = aceg_O_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0232
            t_test = aceg_O_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )

            @case 0301
            t_test = abc_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0302
            t_test = abc_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0303
            t_test = abcde_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0304
            t_test = abcde_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0305
            t_test = abcdefg_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0306
            t_test = abcdefg_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0307
            t_test = abcefg_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0308
            t_test = abcefg_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0309
            t_test = abceg_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0310
            t_test = abceg_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0311
            t_test = ac_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0312
            t_test = ac_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0313
            t_test = acde_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0314
            t_test = acde_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0315
            t_test = acdefg_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0316
            t_test = acdefg_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0317
            t_test = acefg_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0318
            t_test = acefg_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0319
            t_test = aceg_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0320
            t_test = aceg_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0321
            t_test = abcdeg_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0322
            t_test = abcdeg_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0323
            t_test = acdeg_O_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0324
            t_test = acdeg_O_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )

            @case 0401
            t_test = abc_O_AV(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0402
            t_test = abc_O_AV(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0403
            t_test = ac_O_AV(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0404
            t_test = ac_O_AV(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0501
            t_test = a_O_A(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0502
            t_test = a_O_A(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0503
            t_test = abc_O_A(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0504
            t_test = abc_O_A(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0505
            t_test = ac_O_A(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0506
            t_test = ac_O_A(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )

            @case 0601
            t_test = a_O_V(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0602
            t_test = a_O_V(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0603
            t_test = ab_O_V(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0604
            t_test = ab_O_V(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0605
            t_test = abc_O_V(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0606
            t_test = abc_O_V(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0607
            t_test = ac_O_V(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0608
            t_test = ac_O_V(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )

            @case 0701
            t_test = a_O_P(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0702
            t_test = a_O_P(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0703
            t_test = ab_O_P(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0704
            t_test = ab_O_P(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0705
            t_test = abc_O_P(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0706
            t_test = abc_O_P(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0707
            t_test = abcd_O_P(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0708
            t_test = abcd_O_P(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0709
            t_test = ac_O_P(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0710
            t_test = ac_O_P(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 0711
            t_test = acd_O_P(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 0712
            t_test = acd_O_P(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )

            @case 01101
            t_test = abcdefg_NO_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01102
            t_test = abcdefg_NO_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01103
            t_test = abcdeg_NO_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01104
            t_test = abcdeg_NO_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01105
            t_test = acdefg_NO_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01106
            t_test = acdefg_NO_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01107
            t_test = acdeg_NO_AVP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01108
            t_test = acdeg_NO_AVP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )

            @case 01201
            t_test = abcde_NO_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01202
            t_test = abcde_NO_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01203
            t_test = abcdef_NO_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01204
            t_test = abcdef_NO_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01205
            t_test = abcdefg_NO_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01206
            t_test = abcdefg_NO_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01207
            t_test = abcdeg_NO_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01208
            t_test = abcdeg_NO_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01209
            t_test = acde_NO_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01210
            t_test = acde_NO_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01211
            t_test = acdef_NO_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01212
            t_test = acdef_NO_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01213
            t_test = acdefg_NO_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01214
            t_test = acdefg_NO_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01215
            t_test = acdeg_NO_VP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01216
            t_test = acdeg_NO_VP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )

            @case 01301
            t_test = abcde_NO_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01302
            t_test = abcde_NO_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01303
            t_test = acde_NO_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01304
            t_test = acde_NO_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01305
            t_test = abcdefg_NO_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01306
            t_test = abcdefg_NO_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01307
            t_test = acdefg_NO_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01308
            t_test = acdefg_NO_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01309
            t_test = abcdeg_NO_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01310
            t_test = abcdeg_NO_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01311
            t_test = acdeg_NO_AP(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01312
            t_test = acdeg_NO_AP(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )

            @case 01701
            t_test = abcd_NO_P(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01702
            t_test = abcd_NO_P(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case 01703
            t_test = acd_NO_P(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            @case 01704
            t_test = acd_NO_P(
                -P_init,
                -V_init,
                -A_init,
                -P_wayp,
                -V_wayp,
                -A_wayp,
                -V_min,
                -V_max,
                -A_min,
                -A_max,
                -J_min,
                -J_max,
            )
            @case _
            t_test = zero_O(
                P_init,
                V_init,
                A_init,
                P_wayp,
                V_wayp,
                A_wayp,
                V_max,
                V_min,
                A_max,
                A_min,
                J_max,
                J_min,
            )
            print("Error: Solution priror ")
            println(solution)
            print(" is not valid")
        end
        valid = check(
            t_test,
            J_test,
            P_init,
            V_init,
            A_init,
            P_wayp,
            V_wayp,
            A_wayp,
            V_max,
            V_min,
            A_max,
            A_min,
            J_max,
            J_min,
        )
		for index_t = 1:size(valid)[2]
			if valid[index_t] == true
				t_test_valid = max.(real(t_test[index_t, :]), 0)
				b_existing = false
				for idx = 1:num_valid
					t_test_simpl, J_test_simpl = simplify_setp(t_test_valid, J_test)
					t_out_simpl, J_out_simpl = simplify_setp(t_out[idx,:], J_out[idx, :])
					t_tol = 0.0000001
					J_tol = 0.0000001
                    # index 17 core
					b_existing = (size(t_test_simpl)[1] == size(t_out_simpl)[1] && size(J_test_simpl)[1] == size(J_out_simpl)[1]) && all(abs(t_test_simpl - t_out_simpl) < t_tol) && all(abs(J_test_simpl - J_out_simpl) < J_tol)
					if b_existing == true
						break
					end
				end
				if b_existing == false
					num_valid += 1
					t_out[num_valid, :] = t_test_valid
					J_out[num_valid, :] = J_test
					solution_out[num_valid, :] .= solution
				end
			end
		end
    end
	t_out = t_out[1:num_valid, :]
	J_out = J_out[1:num_valid, :]
	solution_out = solution_out[1:num_valid, :]

	if num_valid == 0
		println("Error: Could not find valid optimal solution!")
	elseif num_valid > 1
		print("Debug: Multiple (")
		print(num_valid)
		println(") optimal solutions!")
		_, index_sorted = sort(sum(t_out, dims=2))
		t_out = t_out[index_sorted, :]
		J_out = J_out[index_sorted, :]
		solution_out = solution_out[index_sorted, :]
	end

end

# ╔═╡ 8c4f3011-baf0-4a2a-aa8d-6c1b4b3a66d5
function synchronize_trajectory(
    P_init,
    V_init,
    A_init,
    P_wayp,
    V_wayp,
    A_wayp,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
    b_sync_V,
    b_sync_A,
    b_sync_J,
    b_sync_W,
    b_hard_V_lim,
    T_catch_up,
    direction,
)

    num_axes = size(P_init)[1]

    solution_out = -ones(Int, num_axes, 1)

    num_times_red = 4
    num_times_opt = 7
    num_times_tim = 11
    num_times_out = 7
    num_times = 11

    # TODO: Need to fix this hack
    for index_axis = 1:num_axes
        if J_max[index_axis] == -J_min[index_axis]
            J_min[index_axis] = -J_max[index_axis] * 0.98
        end
        if A_max[index_axis] == -A_min[index_axis]
            A_min[index_axis] = -A_max[index_axis] * 0.98
        end
    end
    # @show J_max J_min A_max A_min

    t_red = Matrix{Any}(undef, num_axes, 1)
    # @show size(t_red)
    for index_axis = 1:num_axes
        t_red[index_axis] = zeros(0, num_times_red)
    end
    # @show t_red
    J_red = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        J_red[index_axis] = zeros(0, num_times_red)
    end
    t_opt = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        t_opt[index_axis] = zeros(0, num_times_opt)
    end
    J_opt = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        J_opt[index_axis] = zeros(0, num_times_opt)
    end
    t_tim = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        t_tim[index_axis] = zeros(0, num_times_tim)
    end
    J_tim = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        J_tim[index_axis] = zeros(0, num_times_tim)
    end
    t_out = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        t_out[index_axis] = zeros(0, num_times_out)
    end
    J_out = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        J_out[index_axis] = zeros(0, num_times_out)
    end
    t = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        t[index_axis] = zeros(0, num_times)
    end
    J = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        J[index_axis] = zeros(0, num_times)
    end
    solution_opt = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        solution_opt[index_axis] = -1
    end
    solution_tim = Matrix{Any}(undef, num_axes, 1)
    for index_axis = 1:num_axes
        solution_tim[index_axis] = -1
    end

    for index_axis = 1:num_axes
        # J_max[index_axis] = map(x -> if isinf(x) 1e6 else x end, J_max[index_axis])
        if isinf(J_max[index_axis])
            J_max[index_axis] = 10^6
        end
        if isinf(J_min[index_axis])
            J_min[index_axis] = -10^6
        end
    end

    # Correct Feasibility
    for index_axis = 1:num_axes
        print("Debug: Ax[")
        print(index_axis)
        println("] Correcting feasibility!")
        t_red[index_axis], J_red[index_axis] = correct_feasibility(
            P_init[index_axis],
            V_init[index_axis],
            A_init[index_axis],
            V_max[index_axis],
            V_min[index_axis],
            A_max[index_axis],
            A_min[index_axis],
            J_max[index_axis],
            J_min[index_axis],
            b_hard_V_lim[index_axis],
        )
        # @show t_red J_red

        P_init[index_axis], V_init[index_axis], A_init[index_axis] = evaluate_to_time(
            P_init[index_axis],
            V_init[index_axis],
            A_init[index_axis],
            construct_setp_struct(t_red[index_axis], J_red[index_axis]),
        )
    end


    # Find optimal solution
    for index_axis = 1:num_axes
        print("Debug: AX[")
        print(index_axis)
        println("] Generating optimal solutions!")
        solve_O(
            P_init[index_axis],
            V_init[index_axis],
            A_init[index_axis],
            P_wayp[index_axis],
            V_wayp[index_axis],
            A_wayp[index_axis],
            V_max[index_axis],
            V_min[index_axis],
            A_max[index_axis],
            A_min[index_axis],
            J_max[index_axis],
            J_min[index_axis],
        )
    end

    # Find timed solution

end

# ╔═╡ c9c907bd-846d-4c03-9bf9-8c069726b6ab
function topico(
    State_start,
    Waypoints,
    V_max_in,
    V_min_in,
    A_max_in,
    A_min_in,
    J_max_in,
    J_min_in,
    A_global,
    b_sync_V_in,
    b_sync_A_in,
    b_sync_J_in,
    b_sync_W_in,
    b_rotate_in,
    b_hard_V_lim_in,
    b_catch_up_in,
    direction_in,
    ts_rollout,
)
    num_axes = size(Waypoints)[1]
    num_waypoints = size(Waypoints)[3]
    # @show num_axes num_waypoints

    t_setp = Matrix{Any}(undef, num_axes, num_waypoints)

    J_setp = Matrix{Any}(undef, num_axes, num_waypoints)

    T_waypoints = zeros(Float64, num_axes, num_waypoints)
    solution_out = -ones(Int, num_axes, num_waypoints)
    # @show t_setp J_setp T_waypoints solution_out

    # check inputs, check feasibility

    State_start, A_max_in, A_min_in = compensate_global(State_start, A_global, A_max_in, A_min_in)
    @show State_start A_max_in A_min_in

    P_curr = State_start[:, 1]
    V_curr = State_start[:, 2]
    A_curr = State_start[:, 3]
    # @show P_curr V_curr A_curr

    for index_waypoint = 1:num_waypoints
        print("Generating trajectory for ")
        @show Waypoints[:, :, index_waypoint]
        # @show size(Waypoints[:,:,index_waypoint])

        # Evolve
        # @show sum(T_waypoints[:, 1:index_waypoint-1], dims=2)
        # @show size(sum(T_waypoints[:, 1:index_waypoint-1], dims=2))
        Waypoint_evolved = evolve_waypoints(
            Waypoints[:, :, index_waypoint],
            sum(T_waypoints[:, 1:index_waypoint-1], dims = 2),
        )
        # @show Waypoint_evolved

        # Assign Variables
        P_wayp = Waypoint_evolved[:, 1]
        V_wayp = Waypoint_evolved[:, 2]
        A_wayp = Waypoint_evolved[:, 3]
        VP_wayp = Waypoint_evolved[:, 4]
        AP_wayp = Waypoint_evolved[:, 5]
        # @show P_wayp V_wayp A_wayp VP_wayp AP_wayp

        V_max = V_max_in[:, index_waypoint]
        V_min = V_min_in[:, index_waypoint]
        A_max = A_max_in[:, index_waypoint]
        A_min = A_min_in[:, index_waypoint]
        J_max = J_max_in[:, index_waypoint]
        J_min = J_min_in[:, index_waypoint]
        # @show V_max V_min A_max A_min J_max J_min

        b_sync_V = b_sync_V_in[:, index_waypoint]
        b_sync_A = b_sync_A_in[:, index_waypoint]
        b_sync_J = b_sync_J_in[:, index_waypoint]
        b_sync_W = b_sync_W_in[:, index_waypoint]
        b_rotate = b_rotate_in[:, index_waypoint]
        b_hard_V_lim = b_hard_V_lim_in[:, index_waypoint]
        b_catch_up = b_catch_up_in[:, index_waypoint]
        direction = direction_in[:, index_waypoint]
        # @show b_sync_V b_sync_A b_sync_J b_sync_W b_rotate b_hard_V_lim b_catch_up direction

        # Prediction
        P_curr_pred,
        V_curr_pred,
        A_curr_pred,
        P_wayp_pred,
        V_wayp_pred,
        A_wayp_pred,
        V_max_pred,
        V_min_pred,
        A_max_pred,
        A_min_pred = predict_state(
            P_curr,
            V_curr,
            A_curr,
            P_wayp,
            V_wayp,
            A_wayp,
            VP_wayp,
            AP_wayp,
            V_max,
            V_min,
            A_max,
            A_min,
        )
        # @show P_curr_pred V_curr_pred A_curr_pred P_wayp_pred V_wayp_pred A_wayp_pred V_max_pred V_min_pred A_max_pred A_min_pred

        # Catch up
        T_catch_up =
            (
                maximum(sum(T_waypoints[:, 1:index_waypoint-1], dims = 2), dims = 2) -
                sum(T_waypoints[:, 1:index_waypoint-1], dims = 2)
            ) .* b_catch_up
        # @show T_catch_up

        # Rotation
        num_rot = num_axes - 1
        theta = zeros(num_rot, 1)
        # @show theta
        for index_rot = 1:num_rot
            if b_rotate[index_rot] == true
                axis_rot = index_rot + 1
                theta[index_rot] = atan(
                    P_wayp_pred[axis_rot] - P_curr_pred[axis_rot],
                    P_wayp_pred[1] - P_curr_pred[1],
                )
                P_curr_pred[[1, axis_rot]] =
                    rotate_state(theta[index_rot], P_curr_pred[[1, axis_rot]])
                V_curr_pred[[1, axis_rot]] =
                    rotate_state(theta[index_rot], V_curr_pred[[1, axis_rot]])
                A_curr_pred[[1, axis_rot]] =
                    rotate_state(theta[index_rot], A_curr_pred[[1, axis_rot]])
                P_wayp_pred[[1, axis_rot]] =
                    rotate_state(theta[index_rot], P_wayp_pred[[1, axis_rot]])
                V_wayp_pred[[1, axis_rot]] =
                    rotate_state(theta[index_rot], V_wayp_pred[[1, axis_rot]])
                A_wayp_pred[[1, axis_rot]] =
                    rotate_state(theta[index_rot], A_wayp_pred[[1, axis_rot]])
            end
        end
        # @show size(P_curr_pred)

        # Generate Trajectory
        synchronize_trajectory(
            P_curr_pred,
            V_curr_pred,
            A_curr_pred,
            P_wayp_pred,
            V_wayp_pred,
            A_wayp_pred,
            V_max_pred,
            V_min_pred,
            A_max_pred,
            A_min_pred,
            J_max,
            J_min,
            b_sync_V,
            b_sync_A,
            b_sync_J,
            b_sync_W,
            b_hard_V_lim,
            T_catch_up,
            direction,
        )

        # Rotation

        break
    end
end

# ╔═╡ 02e3a1b4-fe9d-4b8b-87c8-cfde2407dc61
topico(
    State_start,
    Waypoints,
    V_max,
    V_min,
    A_max,
    A_min,
    J_max,
    J_min,
    A_global,
    b_sync_V,
    b_sync_A,
    b_sync_J,
    b_sync_W,
    b_rotate,
    b_hard_V_lim,
    b_catch_up,
    direction,
    ts_rollout,
)

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
MLStyle = "d8e11817-5142-5d16-987a-aa16d5891078"

[compat]
MLStyle = "~0.4.17"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.9.1"
manifest_format = "2.0"
project_hash = "025e4cd0b9a4d7771d914b6f8891e676a3ce3e99"

[[deps.MLStyle]]
git-tree-sha1 = "bc38dff0548128765760c79eb7388a4b37fae2c8"
uuid = "d8e11817-5142-5d16-987a-aa16d5891078"
version = "0.4.17"
"""

# ╔═╡ Cell order:
# ╠═8a878435-2c85-464b-b901-f148a2ff4bc5
# ╠═9daeb00b-f81d-48aa-8dff-91c9f27fb0d8
# ╠═368ac542-3b37-48e6-9771-8d938594177e
# ╠═1593f104-ba2a-4fe6-b230-c3b8c3111b4c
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
# ╠═0a37cec2-df9c-4829-b3c4-defa3cccbdd7
# ╠═fa8714e1-ac6a-4893-962a-74501ef01d70
# ╠═afbd05e4-3038-450b-8f34-255b1db638c6
# ╠═967ab7ff-25f7-4c33-9cfc-9881b3672c00
# ╠═def9a586-7d98-40cd-84aa-83dd3cb76c2f
# ╠═7566af92-ff35-4050-82e7-99a6a665dce1
# ╠═c720320f-6266-4def-a56c-2983065d22e9
# ╠═6a81e05e-7ed3-4b5e-a148-3401aafbb55a
# ╠═151c9a2b-4151-4f0d-a410-381a73558bae
# ╠═34d941f7-3408-4f55-9433-bfafc5a9e715
# ╠═26280b4d-d9e0-41eb-80d8-702e34587641
# ╠═eec70c49-6a3f-418a-9c78-a0a11405ffe8
# ╠═07cb463d-68e5-4d76-9a61-1edf6959d0a2
# ╠═76a3abe4-c517-48f1-bb78-ae0e5af6c6ab
# ╠═a1494e77-553e-4ad0-b9fd-12d6aca1336f
# ╠═ebd597a7-ad18-45f4-a0cf-e4ce3ab79311
# ╠═26037a59-cef3-4789-b628-1b34a0083fb1
# ╠═0432996f-b0db-4b36-88f2-23f3b06a9f9d
# ╠═442a90c4-4e70-42fe-a28b-c9bbe74bd0ec
# ╠═fc539d99-870c-4564-94f2-a50d4b434dd9
# ╠═53468c11-1aba-415f-90b5-67a436c6f4cf
# ╠═d1afab8a-8aad-4792-8882-81fb9ff5898f
# ╠═c49e45a5-2064-4729-b588-e146662346b4
# ╠═b25d6e58-1793-4e48-a476-295a98a9afa7
# ╠═6c4ffad6-d1c8-4c24-80ea-78eca171f812
# ╠═0ec6f1d2-f4c5-4de9-a2cf-e32960006423
# ╠═a9209d85-0320-49b1-9bb6-3c078a5c78df
# ╠═0aeeff22-9237-423a-9b3a-093892083c74
# ╠═74fcd9c4-ec46-4af5-a0e7-70433aca7a4b
# ╠═afa52d9d-d7e9-4271-bccf-75aa46eb03ae
# ╠═f8a3fb52-3c13-4af1-bb40-a25ccd35ae3d
# ╠═8a5ce707-74af-4e00-b96a-fc0a2fd53bfc
# ╠═a90035a1-d5ef-493a-8fa7-2822ee6d8632
# ╠═8d823ed9-788c-4c27-b864-9d541a72bd24
# ╠═824bf677-c5da-45e8-beb3-64ab55e4c132
# ╠═d503b72d-258e-4158-a48c-3e6e94ae9cd0
# ╠═f7f691e4-a553-4395-be19-420a16f1b3af
# ╠═01d03880-52d4-437d-8c05-94d4d000982a
# ╠═6438ac63-cfd0-4671-a81f-1f4f2a4c67f4
# ╠═770397eb-eaf3-4319-a97f-191070fdb326
# ╠═c5aa3952-4f29-4574-b371-32609f796c2d
# ╠═3842a0ee-d222-4877-bad7-985cd2c5a904
# ╠═55eccfa2-2b79-4881-935c-efe66cf21b8c
# ╠═54c21086-df4a-4780-8d5d-e5fd25762f4a
# ╠═19eca6d8-a4e7-499a-ae40-56f68e07d031
# ╠═d7abc0d4-3701-4c59-b025-f0b0080cdec9
# ╠═1d5505cc-c99a-407f-a318-bb51a408fc56
# ╠═f946ac96-d692-4fbe-bdd2-2542a8ec70ba
# ╠═7fef1959-45d2-4129-ad5a-5e810f79cb39
# ╠═30b54207-8ca6-4e05-b36f-c3ff91a5f991
# ╠═8403f1da-36fd-4142-a066-92bf2a880b7c
# ╠═17b3a246-2b29-4b61-805c-c3b14d40cf6c
# ╠═ef62fa52-68a0-4a80-9710-56a944d2cc9f
# ╠═88359a28-dbd9-48c0-83f4-6b81ccf74158
# ╠═886f6d28-1367-46c5-b7d2-6a6f3d1b91fa
# ╠═73f3edc5-45bb-4f78-ad3b-936021086509
# ╠═d31fef21-f9cf-4cd1-8dab-c73c5d4fd360
# ╠═04b3fc3f-ef05-41f2-8cbf-c5eababfb26b
# ╠═05329458-ab13-4cde-bb0a-607ed951e20c
# ╠═54518eb5-0201-48bd-a367-245de6b50384
# ╠═4e7e8482-cb6c-460e-a3f2-7fe31f38cabf
# ╠═1658460b-eb97-4b43-b5f4-885833977afe
# ╠═2aaa920d-3cc8-4874-a8cc-cd53a4bfcd03
# ╠═eade0de2-f409-4cb9-826f-b04f4558627e
# ╠═4dc17d0e-785e-4445-a7ec-214b2dcb93c6
# ╠═b945f4d7-f061-4f96-a72c-dcc0165cf960
# ╠═90d1dac4-6d11-4f22-a574-761c9d59980b
# ╠═b50a2e33-0896-484a-b3c6-768e4a66e257
# ╠═000d8dd9-94f0-467f-9017-3c364a679e6e
# ╠═21d55650-20c6-48a7-b271-4d5078f0a2bb
# ╠═0b9ba040-9417-4574-acd9-735b2c323da8
# ╠═4d98f466-b6fb-4f30-b9ee-834ebacbab6e
# ╠═b2874bb7-5ee9-4149-a905-af7afa1e6d2b
# ╠═56ac45cf-d7cf-41ce-bfd8-91fb69892b37
# ╠═f0c61fce-36e5-4801-9941-b624bcc3fc1b
# ╠═d5ad32dc-afd5-4a0d-8583-30d2f3aac7d8
# ╠═d3e39c49-ca09-4240-909f-fdf7a4e94e6f
# ╠═9233e4c8-d0a4-489d-9777-4f3880cb1688
# ╠═702d109a-3520-4318-b0d1-a7f1224a0d77
# ╠═e6b8d7c6-ea97-4426-8b5e-00bb9978d8dd
# ╠═22bb050c-ff00-47e5-be3f-51bf9ee36b67
# ╠═8e337974-f747-4d54-b8d5-b5cf70e39649
# ╠═7ead86ac-3ea9-4e9f-b2f9-045f3e2707f6
# ╠═a617b8fe-00e1-49e4-a91e-34363e046f40
# ╠═89ac2fa4-bae9-4f3c-be36-49b74a3045e8
# ╠═8e27e2d2-7145-479a-b22f-e9c929fc56d0
# ╠═23d12bcc-b0e2-4859-aba2-64029453282a
# ╠═7ba420ae-20d3-4a80-bb1d-ee3a7b5b0a1d
# ╠═17c10711-2d8f-4c08-a6ee-03b87f3ce8d4
# ╠═8c4f3011-baf0-4a2a-aa8d-6c1b4b3a66d5
# ╠═02e3a1b4-fe9d-4b8b-87c8-cfde2407dc61
# ╠═c9c907bd-846d-4c03-9bf9-8c069726b6ab
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
