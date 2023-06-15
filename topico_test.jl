### A Pluto.jl notebook ###
# v0.19.26

using Markdown
using InteractiveUtils

# ╔═╡ 9daeb00b-f81d-48aa-8dff-91c9f27fb0d8
using Match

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
        t_out = 0
        J_out = 0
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

    num_setpoints = size(t)[2]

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

# ╔═╡ 42e959a1-0de7-4bd2-8cfa-d56332146549
begin
    linear = LinearIndices((3, 2, 2, 2, 2))
    linear[1, 2, 2, 2, 2]
end

# ╔═╡ 76a3abe4-c517-48f1-bb78-ae0e5af6c6ab
function select_conditions(V_init, A_init, V_max, V_min, A_max, A_min, J_max, J_min)
    feasibility = check_feasibility(V_init, A_init, V_max, V_min, A_max, A_min, J_max, J_min)

    idx = @match feasibility[1] begin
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

    num_cases = size(cases)[1]
    for index = 1:num_cases
        solution = cases[index]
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
Match = "7eb4fadd-790c-5f42-8a69-bfa0b872bfbf"

[compat]
Match = "~1.2.0"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.8.5"
manifest_format = "2.0"
project_hash = "3c15812beb86c0a68bc03b8bc3c887cbed78762e"

[[deps.Match]]
git-tree-sha1 = "1d9bc5c1a6e7ee24effb93f175c9342f9154d97f"
uuid = "7eb4fadd-790c-5f42-8a69-bfa0b872bfbf"
version = "1.2.0"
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
# ╠═42e959a1-0de7-4bd2-8cfa-d56332146549
# ╠═76a3abe4-c517-48f1-bb78-ae0e5af6c6ab
# ╠═a1494e77-553e-4ad0-b9fd-12d6aca1336f
# ╠═17c10711-2d8f-4c08-a6ee-03b87f3ce8d4
# ╠═8c4f3011-baf0-4a2a-aa8d-6c1b4b3a66d5
# ╠═02e3a1b4-fe9d-4b8b-87c8-cfde2407dc61
# ╠═c9c907bd-846d-4c03-9bf9-8c069726b6ab
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
