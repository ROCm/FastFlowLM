/// \file kernel_source.hpp
/// \brief HIP source of FLM's own Qwen4 kernels. hiprtc compiles it when the model loads.
///
/// HIP EP's graphs read a weight again for every token that uses it. These
/// kernels decode a weight group once for up to eight tokens, and leave no
/// synchronization between one split and the next.
///
/// The three lattice tables are data from ggml-common.h of llama.cpp,
/// Copyright (c) 2023-2026 The ggml authors, under the MIT License.
#pragma once

#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace flm::qwen4::adaptive {

namespace detail {
// Each entry holds the level of every weight of one lattice point: eight
// two-bit levels in the first table, four three-bit levels in the others.
inline constexpr uint16_t iq2s[] = {
    0, 2, 5, 8, 10, 17, 20, 22, 25, 32, 34, 37, 40, 65, 68, 70, 73, 80, 82, 85, 88, 97, 100, 102, 105, 128, 130,
    133, 136, 145, 148, 160, 165, 170, 257, 260, 262, 265, 272, 274, 277, 280, 289, 292, 320, 322, 325, 328, 337,
    340, 342, 345, 352, 357, 360, 385, 388, 400, 402, 405, 417, 420, 512, 514, 517, 520, 529, 532, 544, 554, 577,
    580, 582, 585, 592, 597, 640, 645, 650, 660, 674, 1025, 1028, 1030, 1033, 1040, 1042, 1045, 1048, 1057, 1060,
    1062, 1065, 1088, 1090, 1093, 1096, 1098, 1105, 1108, 1110, 1113, 1120, 1122, 1125, 1153, 1156, 1158, 1161,
    1168, 1173, 1176, 1185, 1188, 1280, 1282, 1285, 1288, 1290, 1297, 1300, 1302, 1305, 1312, 1317, 1320, 1345,
    1348, 1350, 1353, 1360, 1362, 1365, 1368, 1377, 1380, 1408, 1410, 1413, 1416, 1425, 1428, 1440, 1537, 1540,
    1542, 1545, 1552, 1557, 1600, 1605, 1608, 1617, 1620, 1632, 1665, 1668, 1680, 2048, 2050, 2053, 2056, 2065,
    2068, 2070, 2073, 2080, 2085, 2090, 2113, 2116, 2118, 2121, 2128, 2130, 2133, 2136, 2145, 2148, 2176, 2181,
    2196, 2218, 2305, 2308, 2320, 2322, 2325, 2328, 2337, 2368, 2373, 2376, 2385, 2388, 2400, 2433, 2448, 2560,
    2577, 2580, 2594, 2600, 2602, 2640, 2713, 4097, 4100, 4102, 4105, 4112, 4114, 4117, 4120, 4129, 4132, 4134,
    4160, 4162, 4165, 4168, 4177, 4180, 4182, 4185, 4192, 4194, 4197, 4200, 4225, 4228, 4230, 4240, 4245, 4248,
    4257, 4260, 4352, 4354, 4357, 4360, 4362, 4369, 4372, 4374, 4377, 4384, 4386, 4389, 4392, 4417, 4420, 4422,
    4425, 4432, 4434, 4437, 4440, 4449, 4452, 4480, 4482, 4485, 4488, 4497, 4500, 4609, 4612, 4617, 4624, 4629,
    4641, 4644, 4672, 4677, 4689, 4692, 4737, 4740, 4752, 5120, 5122, 5125, 5128, 5137, 5140, 5142, 5145, 5152,
    5157, 5160, 5185, 5188, 5190, 5193, 5200, 5202, 5205, 5208, 5217, 5220, 5248, 5250, 5253, 5256, 5265, 5268,
    5280, 5377, 5380, 5382, 5385, 5392, 5394, 5397, 5400, 5409, 5412, 5440, 5442, 5445, 5448, 5457, 5460, 5472,
    5505, 5508, 5520, 5632, 5637, 5640, 5649, 5652, 5664, 5697, 5700, 5712, 5760, 5802, 6145, 6148, 6150, 6153,
    6160, 6165, 6168, 6177, 6208, 6210, 6213, 6216, 6225, 6228, 6240, 6273, 6276, 6400, 6402, 6405, 6408, 6417,
    6420, 6432, 6465, 6468, 6480, 6505, 6562, 6660, 6672, 6720, 6742, 8192, 8194, 8197, 8200, 8209, 8212, 8214,
    8217, 8224, 8229, 8234, 8257, 8260, 8272, 8274, 8277, 8292, 8320, 8330, 8340, 8362, 8449, 8452, 8464, 8466,
    8469, 8481, 8512, 8514, 8517, 8529, 8532, 8544, 8577, 8580, 8592, 8704, 8714, 8738, 8744, 8746, 8772, 8784,
    8840, 8842, 8872, 9217, 9220, 9222, 9225, 9232, 9237, 9240, 9249, 9252, 9280, 9282, 9285, 9288, 9297, 9300,
    9312, 9345, 9348, 9360, 9472, 9477, 9480, 9489, 9492, 9504, 9537, 9540, 9552, 9574, 9600, 9729, 9732, 9744,
    9792, 9817, 10240, 10245, 10257, 10260, 10305, 10308, 10320, 10378, 10410, 10497, 10500, 10512, 10645, 10762,
    10786, 10852, 10888, 10890, 16385, 16388, 16390, 16393, 16400, 16402, 16405, 16408, 16410, 16417, 16420, 16422,
    16448, 16450, 16453, 16456, 16458, 16465, 16468, 16470, 16473, 16480, 16482, 16485, 16513, 16516, 16528, 16533,
    16536, 16545, 16548, 16640, 16642, 16645, 16648, 16657, 16660, 16662, 16665, 16672, 16674, 16677, 16705, 16708,
    16710, 16713, 16720, 16722, 16725, 16728, 16737, 16740, 16768, 16770, 16773, 16776, 16785, 16788, 16800, 16897,
    16900, 16912, 16914, 16917, 16920, 16932, 16960, 16965, 16968, 16977, 16980, 16992, 17025, 17028, 17408, 17410,
    17413, 17416, 17418, 17425, 17428, 17430, 17433, 17440, 17442, 17445, 17448, 17473, 17476, 17478, 17481, 17488,
    17490, 17493, 17496, 17505, 17508, 17536, 17538, 17541, 17544, 17553, 17556, 17568, 17665, 17668, 17670, 17673,
    17680, 17682, 17685, 17688, 17697, 17700, 17728, 17730, 17733, 17736, 17745, 17748, 17760, 17770, 17793, 17796,
    17808, 17920, 17922, 17925, 17928, 17937, 17940, 17952, 17985, 17988, 18000, 18048, 18085, 18433, 18436, 18441,
    18448, 18450, 18453, 18456, 18465, 18468, 18496, 18498, 18501, 18504, 18513, 18516, 18528, 18564, 18576, 18688,
    18690, 18693, 18696, 18705, 18708, 18720, 18753, 18756, 18768, 18816, 18838, 18945, 18948, 18960, 19008, 20480,
    20482, 20485, 20488, 20497, 20500, 20502, 20505, 20512, 20514, 20517, 20520, 20545, 20548, 20550, 20553, 20560,
    20562, 20565, 20568, 20577, 20580, 20608, 20610, 20613, 20616, 20625, 20628, 20737, 20740, 20742, 20745, 20752,
    20754, 20757, 20760, 20769, 20772, 20800, 20802, 20805, 20808, 20817, 20820, 20832, 20865, 20868, 20880, 20992,
    20997, 21000, 21009, 21012, 21024, 21057, 21060, 21072, 21097, 21120, 21505, 21508, 21510, 21513, 21520, 21522,
    21525, 21528, 21537, 21540, 21568, 21570, 21573, 21576, 21585, 21588, 21600, 21633, 21636, 21648, 21760, 21762,
    21765, 21768, 21777, 21780, 21792, 21825, 21828, 21840, 21888, 22017, 22020, 22032, 22054, 22080, 22528, 22530,
    22533, 22536, 22545, 22548, 22560, 22593, 22596, 22608, 22618, 22656, 22785, 22788, 22800, 22848, 23040, 23065,
    23173, 23208, 24577, 24580, 24582, 24592, 24594, 24597, 24600, 24609, 24612, 24640, 24645, 24648, 24657, 24660,
    24672, 24708, 24720, 24832, 24834, 24837, 24840, 24849, 24852, 24864, 24897, 24900, 24912, 24960, 24985, 25092,
    25104, 25152, 25174, 25249, 25600, 25605, 25608, 25617, 25620, 25632, 25665, 25668, 25680, 25728, 25857, 25860,
    25872, 25920, 25930, 25960, 26002, 26112, 26260, 26625, 26628, 26640, 26725, 26776, 26880, 26922, 27202, 27297,
    32768, 32770, 32773, 32776, 32785, 32788, 32793, 32800, 32805, 32833, 32836, 32848, 32850, 32853, 32856, 32865,
    32896, 32901, 32913, 32916, 33025, 33028, 33033, 33040, 33042, 33045, 33048, 33057, 33060, 33088, 33090, 33093,
    33096, 33105, 33108, 33153, 33156, 33168, 33193, 33280, 33285, 33290, 33297, 33300, 33345, 33348, 33360, 33793,
    33796, 33798, 33801, 33808, 33810, 33813, 33816, 33825, 33856, 33858, 33861, 33864, 33873, 33876, 33888, 33921,
    33924, 33936, 34048, 34050, 34053, 34056, 34065, 34068, 34080, 34113, 34116, 34128, 34176, 34186, 34305, 34308,
    34320, 34345, 34368, 34816, 34821, 34833, 34836, 34881, 34884, 34896, 34978, 35073, 35076, 35136, 35173, 35362,
    35416, 35418, 35458, 35490, 36865, 36868, 36873, 36880, 36882, 36885, 36888, 36900, 36928, 36930, 36933, 36936,
    36945, 36948, 36960, 36993, 36996, 37008, 37120, 37125, 37137, 37140, 37185, 37188, 37200, 37210, 37377, 37380,
    37392, 37440, 37542, 37888, 37890, 37893, 37896, 37905, 37908, 37920, 37953, 37956, 37968, 38016, 38038, 38145,
    38148, 38160, 38208, 38296, 38305, 38400, 38470, 38500, 38913, 38916, 38928, 38950, 38976, 39081, 39168, 39241,
    39250, 39568, 40960, 40965, 40970, 40980, 40994, 41002, 41025, 41028, 41040, 41122, 41130, 41280, 41317, 41474,
    41482, 41506, 41512, 41514, 41602, 41608, 41610, 41640, 41985, 41988, 42000, 42048, 42121, 42148, 42240, 42265,
    42577, 43018, 43048, 43170, 43348, 43398, 43528, 43530, 43552, 43554, 43560, 43656, 43690};
inline constexpr uint16_t iq3xxs[] = {
    0, 2, 4, 9, 11, 15, 16, 18, 25, 34, 59, 61, 65, 67, 72, 74, 81, 85, 88, 90, 97, 108, 120, 128, 130, 132, 137,
    144, 146, 153, 155, 159, 169, 175, 189, 193, 199, 200, 202, 213, 248, 267, 287, 292, 303, 315, 317, 321, 327,
    346, 362, 413, 436, 456, 460, 462, 483, 497, 513, 515, 520, 522, 529, 531, 536, 538, 540, 551, 552, 576, 578,
    585, 592, 594, 641, 643, 648, 650, 657, 664, 698, 704, 706, 720, 729, 742, 758, 769, 773, 808, 848, 852, 870,
    889, 901, 978, 992, 1024, 1026, 1033, 1035, 1040, 1042, 1046, 1049, 1058, 1089, 1091, 1093, 1096, 1098, 1105,
    1112, 1139, 1143, 1144, 1152, 1154, 1161, 1167, 1168, 1170, 1183, 1184, 1197, 1217, 1224, 1228, 1272, 1276,
    1309, 1323, 1347, 1367, 1377, 1404, 1473, 1475, 1486, 1509, 1537, 1544, 1546, 1553, 1555, 1576, 1589, 1594,
    1600, 1602, 1616, 1625, 1636, 1638, 1665, 1667, 1672, 1685, 1706, 1722, 1737, 1755, 1816, 1831, 1850, 1856,
    1862, 1874, 1901, 1932, 1950, 1971, 2011, 2032, 2052, 2063, 2077, 2079, 2091, 2095, 2172, 2192, 2207, 2208,
    2224, 2230, 2247, 2277, 2308, 2345, 2356, 2389, 2403, 2424, 2501, 2504, 2506, 2520, 2570, 2593, 2616, 2624,
    2630, 2646, 2669, 2700, 2714, 2746, 2754, 2795, 2824, 2835, 2839, 2874, 2882, 2905, 2984, 3028, 3042, 3092,
    3108, 3110, 3124, 3153, 3185, 3215, 3252, 3288, 3294, 3364, 3397, 3434, 3483, 3523, 3537, 3587, 3589, 3591,
    3592, 3610, 3626, 3670, 3680, 3722, 3749, 3754, 3776, 3789, 3803, 3824, 3857, 3873, 3904, 3906, 3924, 3992};
inline constexpr uint16_t iq3s[] = {
    0, 1, 2, 5, 7, 8, 9, 10, 12, 14, 16, 17, 21, 27, 32, 34, 37, 39, 41, 43, 48, 50, 57, 60, 63, 64, 65, 66, 68, 72,
    73, 77, 80, 83, 87, 89, 93, 100, 113, 117, 122, 128, 129, 133, 135, 136, 139, 142, 145, 149, 152, 156, 162, 165,
    167, 169, 171, 184, 187, 195, 201, 205, 208, 210, 217, 219, 222, 228, 232, 234, 247, 249, 253, 256, 267, 271,
    273, 276, 282, 288, 291, 297, 312, 322, 324, 336, 338, 342, 347, 353, 357, 359, 374, 379, 390, 393, 395, 409,
    426, 441, 448, 450, 452, 464, 466, 470, 475, 488, 492, 512, 513, 514, 516, 520, 521, 523, 525, 527, 528, 530,
    537, 540, 542, 556, 558, 561, 570, 576, 577, 579, 582, 584, 588, 593, 600, 603, 609, 616, 618, 632, 638, 640,
    650, 653, 655, 656, 660, 666, 672, 675, 685, 688, 698, 705, 708, 711, 712, 715, 721, 727, 728, 732, 737, 754,
    760, 771, 773, 778, 780, 793, 795, 802, 806, 808, 812, 833, 840, 843, 849, 856, 858, 873, 912, 916, 919, 932,
    934, 961, 963, 968, 970, 977, 989, 993, 1010, 1016, 1024, 1025, 1027, 1029, 1031, 1032, 1034, 1036, 1038, 1041,
    1043, 1047, 1048, 1050, 1057, 1059, 1061, 1064, 1066, 1079, 1080, 1083, 1085, 1088, 1090, 1096, 1099, 1103,
    1106, 1109, 1113, 1116, 1122, 1129, 1153, 1156, 1159, 1169, 1171, 1176, 1183, 1185, 1195, 1199, 1209, 1212,
    1216, 1218, 1221, 1225, 1234, 1236, 1241, 1243, 1250, 1256, 1270, 1281, 1287, 1296, 1299, 1306, 1309, 1313,
    1338, 1341, 1348, 1353, 1362, 1375, 1376, 1387, 1400, 1408, 1410, 1415, 1425, 1453, 1457, 1477, 1481, 1494,
    1496, 1507, 1512, 1538, 1545, 1547, 1549, 1551, 1554, 1561, 1563, 1565, 1570, 1572, 1575, 1577, 1587, 1593,
    1601, 1603, 1605, 1612, 1617, 1619, 1632, 1648, 1658, 1662, 1664, 1674, 1680, 1690, 1692, 1704, 1729, 1736,
    1740, 1745, 1747, 1751, 1752, 1761, 1763, 1767, 1773, 1787, 1795, 1801, 1806, 1810, 1817, 1834, 1840, 1844,
    1857, 1864, 1866, 1877, 1882, 1892, 1902, 1915, 1934, 1953, 1985, 1987, 2000, 2002, 2013, 2048, 2052, 2058,
    2064, 2068, 2071, 2074, 2081, 2088, 2104, 2114, 2119, 2121, 2123, 2130, 2136, 2141, 2147, 2153, 2157, 2177,
    2179, 2184, 2189, 2193, 2203, 2208, 2223, 2226, 2232, 2244, 2249, 2251, 2256, 2258, 2265, 2269, 2304, 2306,
    2324, 2335, 2336, 2361, 2373, 2375, 2385, 2418, 2443, 2460, 2480, 2504, 2509, 2520, 2531, 2537, 2562, 2568,
    2572, 2578, 2592, 2596, 2599, 2602, 2614, 2620, 2625, 2627, 2629, 2634, 2641, 2650, 2682, 2688, 2697, 2707,
    2712, 2718, 2731, 2754, 2759, 2760, 2775, 2788, 2793, 2805, 2811, 2817, 2820, 2832, 2842, 2854, 2890, 2902,
    2921, 2923, 2978, 3010, 3012, 3026, 3081, 3083, 3085, 3097, 3099, 3120, 3136, 3152, 3159, 3188, 3210, 3228,
    3234, 3245, 3250, 3256, 3264, 3276, 3281, 3296, 3349, 3363, 3378, 3392, 3395, 3420, 3440, 3461, 3488, 3529,
    3531, 3584, 3588, 3591, 3600, 3602, 3614, 3616, 3628, 3634, 3650, 3657, 3668, 3683, 3685, 3713, 3716, 3720,
    3726, 3729, 3736, 3753, 3778, 3802, 3805, 3819, 3841, 3845, 3851, 3856, 3880, 3922, 3938, 3970, 3993, 4032};

/// "#define <name> 0x...,0x..." with one byte per weight.
inline std::string grid(const char* name, std::span<const uint16_t> points, int bits, std::span<const uint8_t> levels) {
    std::string text = std::string("#define ") + name + ' ';
    for (const auto point : points) {
        uint64_t bytes = 0;
        for (int i = 0; i < (bits == 2 ? 8 : 4); ++i)
            bytes |= uint64_t{levels[(point >> (i * bits)) & ((1 << bits) - 1)]} << (8 * i);
        char item[24];
        std::snprintf(item, sizeof(item), "0x%llxull,", static_cast<unsigned long long>(bytes));
        text += item;
    }
    return text + '\n';
}
} // namespace detail

/// The complete translation unit.
inline std::string kernel_source() {
    constexpr uint8_t two[] = {8, 25, 43}, three[] = {4, 12, 20, 28, 36, 44, 52, 62}, odd[] = {1, 3, 5, 7, 9, 11, 13, 15};
    std::string text = detail::grid("IQ2_S_GRID", detail::iq2s, 2, two) +
                       detail::grid("IQ3_XXS_GRID", detail::iq3xxs, 3, three) +
                       detail::grid("IQ3_S_GRID", detail::iq3s, 3, odd);
    // Separate literals: a compiler need not accept a longer one.
    text += R"HIP(
// Compiled when the model loads, by the installed hiprtc.
// Without the bound the compiler reserves registers for groups of 1024 threads and spills.
#define GROUP __launch_bounds__(256)

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

__constant__ u64 grid2[1024] = {IQ2_S_GRID};
__constant__ u32 grid3x[256] = {IQ3_XXS_GRID};
__constant__ u32 grid3s[512] = {IQ3_S_GRID};

constexpr int W = 8; // tokens per lane group, sharing decoded weights
constexpr int C = 4; // output columns per lane group, sharing loaded activations
constexpr int G = 8, E = 2; // the same for an expert's two input matrices

/// One entry per G routes of one expert.
struct Entry {
    int slot, first, count, chunks, index;
};

template<class T> __device__ __forceinline__ T load(const u8* p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(T));
    return v;
}
__device__ __forceinline__ float half_at(const u8* p) { return static_cast<float>(load<_Float16>(p)); }
// Magnitudes are never zero, so a per-byte negation cannot carry.
__device__ __forceinline__ int with_signs(u32 magnitudes, u32 bits) {
    const u32 mask = (((bits & 15) * 0x00204081u) & 0x01010101u) * 0xffu;
    return static_cast<int>((magnitudes ^ mask) + (mask & 0x01010101u));
}
__device__ __forceinline__ int dot4(int a, int b, int sum) {
    return __builtin_amdgcn_sudot4(true, a, true, b, sum, false);
}
template<int Lanes> __device__ __forceinline__ float lane_sum(float v) {
    for (int o = Lanes / 2; o; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

/// N partial sums per lane become one complete sum in each lane: lane i of
/// the first N gets number owner<N>(i). That takes N - 1 shuffles, not five for
/// each sum. Lanes are `First` apart; `Lanes` / `First` of them take part.
template<int N, int First = 1> __device__ __forceinline__ int owner(int lane) {
    int index = 0;
    for (int n = 1, o = First; n < N; n *= 2, o *= 2) index = index * 2 + (lane & o ? 1 : 0);
    return index;
}
template<int Lanes, int N, int First = 1> __device__ __forceinline__ float scatter(float* v, int lane) {
    int o = First;
#pragma unroll
    for (int n = N / 2; n; n /= 2, o *= 2) {
        const bool upper = lane & o;
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float low = v[i], high = v[i + n];
            v[i] = (upper ? high : low) + __shfl_xor(upper ? low : high, o, 32);
        }
    }
    float sum = v[0];
    for (; o < Lanes; o *= 2) sum += __shfl_xor(sum, o, 32);
    return sum;
}

/// decode(): group g of a 256-value block as 32 signed bytes in eight words,
/// and the scales of its two halves (one for both unless `halves`). With
/// `minimum`, s[1] is instead subtracted from every scaled weight.
struct Iq2S {
    static constexpr int bytes = 82;
    static constexpr bool halves = true, minimum = false;
    __device__ __forceinline__ static void decode(const u8* b, int g, int (&w)[8], float (&s)[2]) {
        const u32 low = load<u32>(b + 2 + 4 * g), signs = load<u32>(b + 34 + 4 * g), high = b[66 + g];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u64 m = grid2[((low >> (8 * l)) & 255) | ((high << (8 - 2 * l)) & 0x300)];
            const u32 bits = signs >> (8 * l);
            w[2 * l] = with_signs(static_cast<u32>(m), bits);
            w[2 * l + 1] = with_signs(static_cast<u32>(m >> 32), bits >> 4);
        }
        const float d = half_at(b) * 0.25f;
        const int scale = b[74 + g];
        s[0] = d * (0.5f + (scale & 15));
        s[1] = d * (0.5f + (scale >> 4));
    }
};
struct Iq3Xxs {
    static constexpr int bytes = 98;
    static constexpr bool halves = false, minimum = false;
    __device__ __forceinline__ static void decode(const u8* b, int g, int (&w)[8], float (&s)[2]) {
        const u64 points = load<u64>(b + 2 + 8 * g);
        const u32 packed = load<u32>(b + 66 + 4 * g);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            u32 bits = (packed >> (7 * l)) & 127; // the eighth sign makes their number even
            bits |= (__builtin_popcount(bits) & 1) << 7;
            w[2 * l] = with_signs(grid3x[(points >> (16 * l)) & 255], bits);
            w[2 * l + 1] = with_signs(grid3x[(points >> (16 * l + 8)) & 255], bits >> 4);
        }
        s[0] = s[1] = half_at(b) * 0.5f * (0.5f + (packed >> 28));
    }
};
struct Iq3S {
    static constexpr int bytes = 110;
    static constexpr bool halves = false, minimum = false;
    __device__ __forceinline__ static void decode(const u8* b, int g, int (&w)[8], float (&s)[2]) {
        const u64 points = load<u64>(b + 2 + 8 * g);
        const u32 high = b[66 + g], signs = load<u32>(b + 74 + 4 * g);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u32 bits = signs >> (8 * l);
            w[2 * l] = with_signs(grid3s[((points >> (16 * l)) & 255) | ((high << (8 - 2 * l)) & 256)], bits);
            w[2 * l + 1] = with_signs(grid3s[((points >> (16 * l + 8)) & 255) | ((high << (7 - 2 * l)) & 256)], bits >> 4);
        }
        s[0] = s[1] = half_at(b) * (1 + 2 * ((b[106 + g / 2] >> (4 * (g & 1))) & 15));
    }
};

template<class Block> __device__ __forceinline__ float product(const int (&w)[8], const float (&s)[2], const int (&a)[8]) {
    int first = 0, second = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        first = dot4(a[i], w[i], first);
        second = dot4(a[i + 4], w[i + 4], second);
    }
    return Block::halves ? s[0] * first + s[1] * second : s[0] * (first + second);
}

/// Symmetric 8-bit groups of 32 values with an F32 scale, as GGML's Q8_0. One
/// wave a group.
__device__ __forceinline__ void quantize_group(float v, int lane, signed char* q, float* s) {
    float most = fabsf(v);
    for (int o = 16; o; o >>= 1) most = fmaxf(most, __shfl_xor(most, o, 32));
    const float scale = most / 127.0f;
    q[lane] = scale == 0.0f ? 0 : static_cast<signed char>(roundf(v / scale));
    if (!lane) *s = scale;
}
extern "C" __global__ void GROUP quantize(const float* __restrict__ x, signed char* __restrict__ q, float* __restrict__ s) {
    const int lane = threadIdx.x & 31;
    const size_t group = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    quantize_group(x[group * 32 + lane], lane, q + group * 32, s + group);
}
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/// The 8-bit activations of up to T tokens, K values each, in local memory. A
/// group of 256 threads loads them once and multiplies them with many columns.
/// With `Sums`, also each group's scaled sum, for weights with a minimum.
template<int T, int K, bool Sums = false> struct Local {
    int words[T][K / 4];
    float scale[T][K / 32], sum[Sums ? T : 1][Sums ? K / 32 : 1];
    // `at` gives a token's row in q and s.
    template<class At>
    __device__ __forceinline__ void fill(const signed char* q, const float* s, int count, At at) {
        const int thread = threadIdx.x;
        for (int j = 0; j < count; ++j) {
            const size_t row = at(j);
            const int* from = reinterpret_cast<const int*>(q + row * K);
            for (int i = thread; i < K / 4; i += 256) words[j][i] = from[i];
            if (thread < K / 32) scale[j][thread] = s[row * (K / 32) + thread];
        }
        __syncthreads();
        if (!Sums) return;
        for (int j = 0; j < count && thread < K / 32; ++j) {
            int total = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) total = dot4(words[j][thread * 8 + i], 0x01010101, total);
            sum[j][thread] = scale[j][thread] * total;
        }
        __syncthreads();
    }
};

/// silu(gate x) * (up x) for each route: hidden[route][512]. A group computes
/// 512 / kSwigluGroups columns of one entry, a wave E of them at a time.
constexpr int kSwigluGroups = 4;
template<class Block, bool Full>
__device__ __forceinline__ void swiglu(const int* route, int n, int first, const u8* gate, const u8* up, float* hidden,
                                       const Local<G, 2048>& x) {
    constexpr int columns = 512, groups = 64, row = groups / 8 * Block::bytes, span = columns / kSwigluGroups;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int m = 0; m < span / (8 * E); ++m) {
        const int column = first + (m * 8 + wave) * E;
        float g[E * G] = {}, u[E * G] = {};
        for (int group = lane; group < groups; group += 32) {
            int gw[E][8], uw[E][8];
            float gs[E][2], us[E][2];
#pragma unroll
            for (int c = 0; c < E; ++c) {
                const size_t block = (column + c) * row + (group >> 3) * Block::bytes;
                Block::decode(gate + block, group & 7, gw[c], gs[c]);
                Block::decode(up + block, group & 7, uw[c], us[c]);
            }
#pragma unroll
            for (int j = 0; j < G; ++j) {
                if (!Full && j >= n) continue;
                int a[8];
                __builtin_memcpy(a, x.words[j] + group * 8, 32);
                const float scale = x.scale[j][group];
#pragma unroll
                for (int c = 0; c < E; ++c) {
                    g[c * G + j] += scale * product<Block>(gw[c], gs[c], a);
                    u[c * G + j] += scale * product<Block>(uw[c], us[c], a);
                }
            }
        }
        const float a = scatter<32, E * G>(g, lane), b = scatter<32, E * G>(u, lane);
        const int mine = owner<E * G>(lane), j = mine % G;
        if (lane < E * G && j < n) hidden[static_cast<size_t>(route[j]) * columns + column + mine / G] = a * sigmoid(a) * b;
    }
}

/// coefficient * (down hidden) for each route: part[route][2048]. Half a wave
/// computes E columns at a time.
constexpr int kProjectGroups = 8;
template<class Block, bool Full>
__device__ __forceinline__ void project(const int* route, int n, int first, const u8* down, const float* coefficients, float* part,
                                        const Local<G, 512>& x) {
    constexpr int columns = 2048, groups = 16, row = groups / 8 * Block::bytes, span = columns / kProjectGroups;
    const int group = threadIdx.x & 15, half = threadIdx.x >> 4;
    int a[G][8];
    float scale[G];
#pragma unroll
    for (int j = 0; j < G; ++j) {
        if (!Full && j >= n) continue;
        __builtin_memcpy(a[j], x.words[j] + group * 8, 32);
        scale[j] = x.scale[j][group] * coefficients[route[j]];
    }
    down += (group >> 3) * Block::bytes;
    const int mine = owner<16>(group);
    for (int m = 0; m < span / (16 * E); ++m) {
        const int column = first + (m * 16 + half) * E;
        int w[E][8];
        float ws[E][2], v[E * G] = {};
#pragma unroll
        for (int c = 0; c < E; ++c) Block::decode(down + static_cast<size_t>(column + c) * row, group & 7, w[c], ws[c]);
#pragma unroll
        for (int j = 0; j < G; ++j) {
            if (!Full && j >= n) continue;
#pragma unroll
            for (int c = 0; c < E; ++c) v[c * G + j] = scale[j] * product<Block>(w[c], ws[c], a[j]);
        }
#pragma unroll
        for (int i = 0; i < E * G; i += 16) {
            const float sum = scatter<16, 16>(v + i, group);
            const int j = (i + mine) % G;
            if (j < n) part[static_cast<size_t>(route[j]) * columns + column + (i + mine) / G] = sum;
        }
    }
}

/// The place of a group: consecutive groups are the entries of one expert at
/// the same columns, so that they share its weights in the cache.
struct Place {
    const int* route;
    int slot, count, column;
    __device__ __forceinline__ Place(const Entry* entries, const int* members, int groups, int columns) {
        const Entry e = entries[blockIdx.x / groups];
        const int unit = e.index * groups + blockIdx.x % groups, at = unit % e.chunks * G;
        route = members + e.first + at, slot = e.slot, count = min(G, e.count - at), column = unit / e.chunks * (columns / groups);
    }
};

#define ROUTED_KERNELS(name, Pair, Down)                                                                               \
    extern "C" __global__ void GROUP swiglu_##name(                                                                    \
        const Entry* __restrict__ entries, const int* __restrict__ members, const u8* __restrict__ gate,               \
        const u8* __restrict__ up, size_t stride, const signed char* __restrict__ q, const float* __restrict__ s,      \
        float* __restrict__ hidden) {                                                                                  \
        __shared__ Local<G, 2048> x;                                                                                   \
        const Place p(entries, members, kSwigluGroups, 512);                                                           \
        x.fill(q, s, p.count, [&](int j) { return static_cast<size_t>(p.route[j] >> 3); });                            \
        gate += p.slot * stride, up += p.slot * stride;                                                                \
        if (p.count == G) swiglu<Pair, true>(p.route, G, p.column, gate, up, hidden, x);                               \
        else swiglu<Pair, false>(p.route, p.count, p.column, gate, up, hidden, x);                                     \
    }                                                                                                                  \
    extern "C" __global__ void GROUP project_##name(                                                                   \
        const Entry* __restrict__ entries, const int* __restrict__ members, const u8* __restrict__ down, size_t stride,\
        const signed char* __restrict__ q, const float* __restrict__ s, const float* __restrict__ coefficients,        \
        float* __restrict__ part) {                                                                                    \
        __shared__ Local<G, 512> x;                                                                                    \
        const Place p(entries, members, kProjectGroups, 2048);                                                         \
        x.fill(q, s, p.count, [&](int j) { return static_cast<size_t>(p.route[j]); });                                 \
        down += p.slot * stride;                                                                                       \
        if (p.count == G) project<Down, true>(p.route, G, p.column, down, coefficients, part, x);                      \
        else project<Down, false>(p.route, p.count, p.column, down, coefficients, part, x);                            \
    }
ROUTED_KERNELS(early, Iq2S, Iq3Xxs)
ROUTED_KERNELS(late, Iq3Xxs, Iq3S)

/// Add a token's eight parts in router order: out[token][2048].
extern "C" __global__ void GROUP add_routes(const float* __restrict__ part, float* __restrict__ out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t token = i / 2048, column = i % 2048;
    float sum = part[token * 8 * 2048 + column];
    for (int r = 1; r < 8; ++r) sum += part[(token * 8 + r) * 2048 + column];
    out[i] = sum;
}
)HIP";
    text += R"HIP(
// ---- Dense products.

/// 32 values of a 256-value block, minimum subtracted: s[0] * w - s[1].
__device__ __forceinline__ void scale_min(const u8* b, int g, float (&s)[2]) {
    const u8* v = b + 4;
    const int scale = g < 4 ? v[g] & 63 : (v[g + 4] & 15) | ((v[g - 4] >> 6) << 4);
    const int minimum = g < 4 ? v[g + 4] & 63 : (v[g + 4] >> 4) | ((v[g] >> 6) << 4);
    s[0] = half_at(b) * scale;
    s[1] = half_at(b + 2) * minimum;
}
struct Q4K {
    static constexpr int bytes = 144;
    static constexpr bool halves = false, minimum = true;
    __device__ __forceinline__ static void decode(const u8* b, int g, int (&w)[8], float (&s)[2]) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            w[i] = static_cast<int>((load<u32>(b + 16 + (g >> 1) * 32 + 4 * i) >> (4 * (g & 1))) & 0x0f0f0f0fu);
        scale_min(b, g, s);
    }
};
struct Q5K {
    static constexpr int bytes = 176;
    static constexpr bool halves = false, minimum = true;
    __device__ __forceinline__ static void decode(const u8* b, int g, int (&w)[8], float (&s)[2]) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            w[i] = static_cast<int>(((load<u32>(b + 48 + (g >> 1) * 32 + 4 * i) >> (4 * (g & 1))) & 0x0f0f0f0fu) |
                                    (((load<u32>(b + 16 + 4 * i) >> g) & 0x01010101u) << 4));
        scale_min(b, g, s);
    }
};
struct Q6K {
    static constexpr int bytes = 210;
    static constexpr bool halves = true, minimum = false;
    __device__ __forceinline__ static void decode(const u8* b, int g, int (&w)[8], float (&s)[2]) {
        const int part = g & 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const u32 low = load<u32>(b + (g >> 2) * 64 + (part & 1) * 32 + 4 * i) >> (4 * (part >> 1));
            const u32 high = load<u32>(b + 128 + (g >> 2) * 32 + 4 * i) >> (2 * part);
            const u32 v = (low & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4); // 0..63, stored plus 32
            w[i] = static_cast<int>(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        const float d = half_at(b + 208);
        s[0] = d * static_cast<signed char>(b[192 + 2 * g]);
        s[1] = d * static_cast<signed char>(b[193 + 2 * g]);
    }
};

struct Q8_0 {
    static constexpr int bytes = 8 * 34;
    static constexpr bool halves = false, minimum = false;
    __device__ __forceinline__ static void decode(const u8* b, int g, int (&w)[8], float (&s)[2]) {
        __builtin_memcpy(w, b + g * 34 + 2, 32);
        s[0] = s[1] = half_at(b + g * 34);
    }
};

/// Rows [N][K] of weights from `column` on, times T tokens' K values, for
/// M * (the lane groups) * C columns: write(token, column, value).
template<class Block, int K, int N, int T, int M, bool Full, class Activations, class Write>
__device__ __forceinline__ void dense_group(const u8* weights, int column, int first, int n, const Activations& x, Write write) {
    constexpr int groups = K / 32, row = groups / 8 * Block::bytes, lanes = groups < 32 ? groups : 32, each = 256 / lanes;
    const int lane = threadIdx.x & (lanes - 1);
    column += threadIdx.x / lanes * C;
    for (int m = 0; m < M; ++m, column += each * C) {
        if (column >= N) return;
        const u8* rows = weights + static_cast<size_t>(column) * row;
        float sums[C * T] = {};
        for (int group = lane; group < groups; group += lanes) {
            int w[C][8];
            float scales[C][2];
#pragma unroll
            for (int c = 0; c < C; ++c) Block::decode(rows + c * row + (group >> 3) * Block::bytes, group & 7, w[c], scales[c]);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                if (!Full && j >= n) continue;
                int a[8];
                __builtin_memcpy(a, x.words[j] + group * 8, 32);
                const float scale = x.scale[j][group], sum = Block::minimum ? x.sum[j][group] : 0;
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const float v = scale * product<Block>(w[c], scales[c], a);
                    sums[c * T + j] += Block::minimum ? v - scales[c][1] * sum : v;
                }
            }
        }
        constexpr int part = C * T < lanes ? C * T : lanes; // sums that one lane group completes at once
        const int mine = owner<part>(lane);
#pragma unroll
        for (int i = 0; i < C * T; i += part) {
            const float v = scatter<lanes, part>(sums + i, lane);
            const int j = (i + mine) % T;
            if (lane < part && j < n) write(static_cast<size_t>(first + j), column + (i + mine) / T, v);
        }
    }
}

/// weights [N][K] times each token's K values. A run of `run` groups passes
/// the same columns, then the next ones: the weights are read from memory once
/// per run. HipKernels::dense() must agree.
template<class Block, int K, int N, int T, int M, class Activations, class Write>
__device__ __forceinline__ void dense(const u8* weights, const signed char* q, const float* s, int tokens, int run,
                                      Activations& x, Write write) {
    constexpr int span = M * C * (K < 1024 ? 256 / (K / 32) : 8), spans = (N + span - 1) / span;
    static_assert(N % C == 0);
    const int unit = blockIdx.x % (spans * run), first = (blockIdx.x / (spans * run) * run + unit % run) * T;
    const int n = min(T, tokens - first), column = unit / run * span;
    if (n <= 0) return;
    x.fill(q, s, n, [&](int j) { return static_cast<size_t>(first + j); });
    if (n == T) dense_group<Block, K, N, T, M, true>(weights, column, first, n, x, write);
    else dense_group<Block, K, N, T, M, false>(weights, column, first, n, x, write);
}
#define DENSE_KERNEL(name, Block, K, N)                                                                                \
    extern "C" __global__ void GROUP name(const u8* __restrict__ weights, const signed char* __restrict__ q,                 \
                                    const float* __restrict__ s, float* __restrict__ out, int tokens, int run) {       \
        __shared__ Local<W, K, Block::minimum> x;                                                                      \
        dense<Block, K, N, W, 16 / C>(weights, q, s, tokens, run, x, [&](size_t token, int column, float v) {               \
            out[token * N + column] = v;                                                                               \
        });                                                                                                            \
    }
DENSE_KERNEL(dense_qkv, Q4K, 2048, 8192)
DENSE_KERNEL(dense_z, Q4K, 2048, 4096)
DENSE_KERNEL(dense_gdn_out, Q6K, 4096, 2048)
DENSE_KERNEL(dense_shared_in, Q5K, 2048, 512)
DENSE_KERNEL(dense_shared_out, Q5K, 512, 2048)

// ---- The mixer in front of attention and the FFN (lower_hc_mix).

/// One group per token and stream: inverse[token][4], and the normalized,
/// weighted streams as 8-bit groups q[token][8192].
extern "C" __global__ void GROUP mix_normalize(const float* __restrict__ residual, const float* __restrict__ gamma,
                                         float* __restrict__ inverse, signed char* __restrict__ q, float* __restrict__ s) {
    __shared__ float parts[8];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const size_t stream = blockIdx.x;
    const float* x = residual + stream * 2048;
    gamma += (stream & 3) * 2048;
    float v[8], squares = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = x[(wave * 8 + i) * 32 + lane];
        squares += v[i] * v[i];
    }
    squares = lane_sum<32>(squares);
    if (!lane) parts[wave] = squares;
    __syncthreads();
    float sum = 0;
    for (int i = 0; i < 8; ++i) sum += parts[i];
    const float scale_all = 1.0f / sqrtf(sum / 2048 + 1e-6f);
    if (!threadIdx.x) inverse[stream] = scale_all;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int group = wave * 8 + i;
        quantize_group(v[i] * scale_all * gamma[group * 32 + lane], lane, q + stream * 2048 + group * 32, s + stream * 64 + group);
    }
}

/// The 260 outputs are low[token][256] = silu(p / 4), then post[token][4] =
/// 2 sigmoid(p / 4).
extern "C" __global__ void GROUP mix_down(const u8* __restrict__ down, const signed char* __restrict__ q, const float* __restrict__ s,
                                    float* __restrict__ low, float* __restrict__ post, int tokens, int run) {
    __shared__ Local<4, 8192> local;
    dense<Q8_0, 8192, 260, 4, 8 / C>(down, q, s, tokens, run, local, [&](size_t token, int column, float p) {
        const float x = 0.25f * p;
        if (column < 256) low[token * 256 + column] = x * sigmoid(x);
        else post[token * 4 + column - 256] = 2.0f * sigmoid(x);
    });
}

/// up is [4 * 2048][256] Q6_K, one block a row. mixed[token][feature] is the
/// mean of the normalized streams, each times the sigmoid of its gate.
extern "C" __global__ void GROUP mix_up(const u8* __restrict__ up, const signed char* __restrict__ q, const float* __restrict__ s,
                                        const float* __restrict__ residual, const float* __restrict__ gamma,
                                        const float* __restrict__ inverse, float* __restrict__ mixed, int tokens) {
    const int lane = threadIdx.x & 31, group = lane & 7, stream = lane >> 3;
    const u32 task = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int feature = task % (2048 / C) * C, first = task / (2048 / C) * W;
    const int n = min(W, tokens - first);
    if (n <= 0) return;
    int w[C][8];
    float scales[C][2], gates[C * W] = {};
#pragma unroll
    for (int c = 0; c < C; ++c)
        Q6K::decode(up + static_cast<size_t>(stream * 2048 + feature + c) * Q6K::bytes, group, w[c], scales[c]);
#pragma unroll
    for (int j = 0; j < W; ++j) {
        if (j >= n) continue;
        const size_t at = static_cast<size_t>(first + j) * 8 + group;
        int a[8];
        __builtin_memcpy(a, q + at * 32, 32);
        const float scale = s[at];
#pragma unroll
        for (int c = 0; c < C; ++c) gates[c * W + j] = scale * product<Q6K>(w[c], scales[c], a);
    }
    // Eight lanes complete the gates of one stream, then four streams the mean.
    static_assert(C * W == 32);
    float parts[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gate = scatter<8, 8>(gates + i * 8, lane);
        const int mine = i * 8 + owner<8>(lane), j = mine % W, column = feature + mine / W;
        const size_t row = static_cast<size_t>(first + j) * 4 + stream;
        parts[i] = j < n ? sigmoid(gate) * residual[row * 2048 + column] * inverse[row] * gamma[stream * 2048 + column] : 0;
    }
    const float mean = 0.25f * scatter<32, 4, 8>(parts, lane);
    const int mine = owner<4, 8>(lane) * 8 + owner<8>(lane), j = mine % W;
    if (j < n) mixed[static_cast<size_t>(first + j) * 2048 + feature + mine / W] = mean;
}
)HIP";
    text += R"HIP(
// ---- The recurrent block.

/// out[row][8192] = silu(sum of 4 taps over rows row-3..row), then the last
/// three raw rows. past holds the three before row 0.
extern "C" __global__ void GROUP causal_conv(const float* __restrict__ raw, const float* __restrict__ taps, const float* __restrict__ past,
                                       float* __restrict__ out, int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int row = i / 8192, column = i % 8192;
    if (row >= tokens + 3) return;
    const auto at = [&](int r) { return r < 0 ? past[(r + 3) * 8192 + column] : raw[static_cast<size_t>(r) * 8192 + column]; };
    if (row >= tokens) {
        out[i] = at(row - 3);
        return;
    }
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) sum += taps[column * 4 + k] * at(row - 3 + k);
    out[i] = sum * sigmoid(sum);
}

/// ssm_beta_alpha is [64][2048] Q8_0. gates[token] = 32 write gates, then 32
/// decay factors: the stored multiplier is already negative.
extern "C" __global__ void GROUP gdn_gates(const u8* __restrict__ weights, const signed char* __restrict__ q, const float* __restrict__ s,
                                     const float* __restrict__ bias, const float* __restrict__ rate, float* __restrict__ gates,
                                     int tokens, int run) {
    __shared__ Local<W, 2048> local;
    dense<Q8_0, 2048, 64, W, 4 / C>(weights, q, s, tokens, run, local, [&](size_t token, int column, float x) {
        if (column >= 32) {
            x += bias[column - 32];
            x = expf(rate[column - 32] * (x > 20.0f ? x : log1pf(expf(x))));
        }
        gates[token * 64 + column] = column < 32 ? sigmoid(x) : x;
    });
}

/// The 16 query and 16 key heads of each token, each to unit length.
extern "C" __global__ void GROUP gdn_units(const float* __restrict__ qkv, float* __restrict__ units) {
    const int lane = threadIdx.x & 31;
    const size_t head = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const float* x = qkv + head / 32 * 8192 + head % 32 * 128;
    float v[4], squares = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) v[e] = x[e * 32 + lane], squares += v[e] * v[e];
    const float inverse = 1.0f / sqrtf(lane_sum<32>(squares) + 1e-6f);
#pragma unroll
    for (int e = 0; e < 4; ++e) units[head * 128 + e * 32 + lane] = v[e] * inverse;
}

/// The gated delta rule, token by token. For each of 32 value heads with state
/// S[128][128], S = decay * S; S += gate * (v - S k) k'; out = S q. A wave
/// keeps four rows of one head in registers from the first token to the last,
/// so no thread waits for another wave. The state follows the last output row.
/// GGML scales the output by 1 / sqrt(128).
extern "C" __global__ void GROUP gdn_rule(const float* __restrict__ units, const float* __restrict__ gates, const float* __restrict__ qkv,
                                    const float* __restrict__ before, float* __restrict__ out, int tokens) {
    constexpr int R = 4;
    const int lane = threadIdx.x & 31, wave = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int head = wave / (128 / R), row = wave % (128 / R) * R;
    const size_t place = static_cast<size_t>(head * 128 + row) * 128 + lane;
    float S[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) S[r][e] = before[place + r * 128 + e * 32];
    for (size_t t = 0; t < static_cast<size_t>(tokens); ++t) {
        const float* query = units + t * 4096 + head % 16 * 128 + lane;
        const float* value = qkv + t * 8192 + 4096 + head * 128 + row;
        const float gate = gates[t * 64 + head], decay = gates[t * 64 + 32 + head];
        float k[4], q[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) q[e] = query[e * 32], k[e] = query[2048 + e * 32];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float known = 0, sum = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) S[r][e] *= decay, known += S[r][e] * k[e];
            const float change = gate * (value[r] - lane_sum<32>(known));
#pragma unroll
            for (int e = 0; e < 4; ++e) S[r][e] += k[e] * change, sum += S[r][e] * q[e];
            sum = lane_sum<32>(sum);
            if (!lane) out[t * 4096 + head * 128 + row + r] = 0.0883883476f * sum;
        }
    }
    float* after = out + static_cast<size_t>(tokens) * 4096 + place;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) after[r * 128 + e * 32] = S[r][e];
}

/// rms_norm(attended[token][32][128]) * norm * sigmoid(z), as 8-bit groups.
extern "C" __global__ void GROUP gdn_join(const float* __restrict__ attended, const float* __restrict__ norm, const float* __restrict__ z,
                                    signed char* __restrict__ q, float* __restrict__ s) {
    const int lane = threadIdx.x & 31;
    const size_t head = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const float* x = attended + head * 128;
    float squares = 0;
    for (int g = 0; g < 4; ++g) squares += x[g * 32 + lane] * x[g * 32 + lane];
    const float inverse = 1.0f / sqrtf(lane_sum<32>(squares) / 128 + 1e-6f);
    for (int g = 0; g < 4; ++g) {
        const int i = g * 32 + lane;
        quantize_group(x[i] * inverse * norm[i] * sigmoid(z[head * 128 + i]), lane, q + (head * 4 + g) * 32, s + head * 4 + g);
    }
}
)HIP";
    text += R"HIP(
// ---- The FFN around the experts, and the residual update.

/// silu(gate) * up as 8-bit groups, one wave per 32 values.
extern "C" __global__ void GROUP shared_swiglu(const float* __restrict__ gate, const float* __restrict__ up, signed char* __restrict__ q,
                                         float* __restrict__ s) {
    const int lane = threadIdx.x & 31;
    const size_t group = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5), i = group * 32 + lane;
    quantize_group(gate[i] * sigmoid(gate[i]) * up[i], lane, q + group * 32, s + group);
}

/// out = routed + sigmoid(gate . x) * shared, one group per token.
extern "C" __global__ void GROUP shared_join(const float* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ shared,
                                       const float* __restrict__ routed, float* __restrict__ out) {
    __shared__ float parts[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * 2048;
    float sum = 0;
    for (int i = 0; i < 8; ++i) sum += gate[i * 256 + threadIdx.x] * x[base + i * 256 + threadIdx.x];
    sum = lane_sum<32>(sum);
    if (!(threadIdx.x & 31)) parts[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = 0;
    for (int i = 0; i < 8; ++i) sum += parts[i];
    const float open = sigmoid(sum);
    for (int i = 0; i < 8; ++i) {
        const size_t at = base + i * 256 + threadIdx.x;
        out[at] = routed[at] + open * shared[at];
    }
}

/// out[token][4][2048] = residual + block[token] * post[token][stream]
extern "C" __global__ void GROUP combine(const float* __restrict__ block, const float* __restrict__ residual, const float* __restrict__ post,
                                   float* __restrict__ out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    out[i] = residual[i] + block[i / 8192 * 2048 + i % 2048] * post[i / 2048];
}

/// logits[token][256] of the F32 router [256][2048].
extern "C" __global__ void GROUP router_logits(const float* __restrict__ weights, const float* __restrict__ x,
                                               float* __restrict__ logits, int tokens) {
    const int lane = threadIdx.x & 31;
    const u32 task = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int expert = task % (256 / C) * C, first = task / (256 / C) * W;
    const int n = min(W, tokens - first);
    if (n <= 0) return;
    float sums[C * W] = {};
    for (int i = lane; i < 2048; i += 32) {
        float w[C];
#pragma unroll
        for (int c = 0; c < C; ++c) w[c] = weights[(expert + c) * 2048 + i];
#pragma unroll
        for (int j = 0; j < W; ++j) {
            if (j >= n) continue;
            const float v = x[static_cast<size_t>(first + j) * 2048 + i];
#pragma unroll
            for (int c = 0; c < C; ++c) sums[c * W + j] += w[c] * v;
        }
    }
    const float v = scatter<32, C * W>(sums, lane);
    const int mine = owner<C * W>(lane), j = mine % W;
    if (lane < C * W && j < n) logits[static_cast<size_t>(first + j) * 256 + expert + mine / W] = v;
}

/// The eight largest, first the largest, a tie to the lower expert; their
/// softmax over all experts renormalized to one is their own softmax.
extern "C" __global__ void GROUP router_top(const float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ coefficients, int tokens) {
    const int lane = threadIdx.x & 31;
    const size_t token = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (token >= static_cast<size_t>(tokens)) return;
    float v[8], best[8], sum = 0;
    int chosen[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = logits[token * 256 + i * 32 + lane];
    for (int k = 0; k < 8; ++k) {
        float most = v[0];
        int id = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i)
            if (v[i] > most) most = v[i], id = i * 32 + lane;
        for (int o = 16; o; o >>= 1) {
            const float other = __shfl_xor(most, o, 32);
            const int other_id = __shfl_xor(id, o, 32);
            if (other > most || (other == most && other_id < id)) most = other, id = other_id;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (id == i * 32 + lane) v[i] = -__builtin_inff();
        best[k] = expf(k ? most - best[0] : 0.0f);
        if (!k) best[0] = most;
        chosen[k] = id;
        sum += k ? best[k] : 1.0f;
    }
    best[0] = 1.0f;
    if (lane < 8) {
        ids[token * 8 + lane] = chosen[lane];
        coefficients[token * 8 + lane] = best[lane] / sum;
    }
}
)HIP";
    return text;
}

} // namespace flm::qwen4::adaptive
