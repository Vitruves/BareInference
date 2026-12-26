// The formats of 2 bits of ggml whose codes are indices into a grid of vectors (IQ2_XXS, IQ2_XS, IQ2_S): rows to floats, for every
// path that reads any format, and rows times one vector. Those of 3 bits are in iq3.h.
#include "bare.h"
#include "iq2.h"
#include <arm_neon.h>
#include <string.h>

// The grids of ggml (MIT license): in each entry, hexadecimal, the first value is in the low bits. 8 values of 2 bits, levels 8, 25
// and 43.
static const char packed_iq2_xxs[] =
    "0000000200050008000a00110014002000220028002a00410044005000580061006400800082008a00a2010101040110011501400184019802000202"
    "0222028204010404041004210424044004420448046004810484049004a405000502050805200546056905800591060906100640068406a408000805"
    "08080814082808410844085008520888090409400a020a141001100410101021104010601084109010951100110811201150115a1180122412451400"
    "140814201425144914801518156216001616180118041810184018811900190519a01a5120002002200a204420612080208221292148220022022401"
    "240424102440245625002541256426902808282028942a44400140044010401840214024404040484056406040814084409041004120416141804185"
    "42014210424842564268440044084420448044994512452446004801480448104840484549004958496149824a454a90500050085011501950205080"
    "50885104514251a4529154905492550a56015654580058115819586459405a0860046010604060686100615562186260640064056510651265846842"
    "80008002800a804180828104811881408211840184048410841584408460850085468594860986408660880289048a11900490109024904090a19116"
    "91809245940094229444955198819920a002a050a085a109a200a418a850a904";
static const char packed_iq2_xs[] =
    "0000000200050008000a0011001400160019002000220025002800410044004600490050005200550058006100640080008200850088009100940099"
    "00a001010104010601090110011201150118011a01210124014001420145014801510154016001680181018401900200020202050208021102140220"
    "02410244025002550280028a040104040406040904100412041504180421042404400442044504480451045404560460048104840490050005020505"
    "05080511051405200541054405500561058006010604061006260640064206840800080208050808080a081108140820082508410844085008580880"
    "08a008aa0901090409100940098109890a000a200a280a960aa010011004100610091010101210151018102110241040104210451048105110541060"
    "106a10811084109011001102110511081111111411201141114411501180119411961201120412061210124012601400140214051408141114141420"
    "144114441449145014641480150115041510154016001614164918011804181018121840185418861900190519661a511aa92000200220052008200a"
    "201120142020204120442050208020a021012104211021402148216522002222228022a82401240424102429244025002541255225992601261a26a6"
    "28002808280a28202855288828a2296829902a082a202a822a882a8a40014004400640094010401240154018402140244040404240454048404a4051"
    "40544060406540814084409041004102410541084111411441204141414441504180418541a242014204421042124229424044004402440544084411"
    "4414441944204441444444504480449445014504451045244540459a4600460a46444650480148044810484048454854486249004911494449504969"
    "4a045000500250055008501150145020502850415044505050805101510451105115514051425200524452aa540154045410542154405460548154a1"
    "55005508558055885621566856a158005814584158505899591a594059425a85600160046010604060546062608660a961006224624a629264006416"
    "65106540654565a46801686a69256a066a546a628000800280058008801180148020802a8041804480508080808280a880aa81018104810681108140"
    "81518159820082208280828282a082a8840184048410841284158440846084898500854485a58618866a880088088825885a8880888288a889068a22"
    "8a808a888a968aa890019004901090409056908491009122916492569289940094059444945094589529959095929641985198a699499a159a60a000"
    "a002a008a00aa020a02aa0a0a151a159a1a6a200a202a208a22aa280a2a0a440a495a665a698a80aa820a822a828a8a0a8a8a904a984a986aa28aa2a"
    "aa91aaaa";
static const uint16_t packed_iq2_s[1024] = {IQ2_S_GRID};
static uint64_t grid2_xxs[256], grid2_xs[512], grid2_s[1024];
static uint64_t sign8[256], sign7[128];                 // a bit for each of 8 values -> bytes 1 or -1; sign7: the 8th makes the count even

static void unpack(const char *s, int digits, int values, int bits, const uint8_t *levels, void *out) {
    uint8_t *o = out;
    for (; *s; s += digits) {
        unsigned v = 0;
        for (int i = 0; i < digits; i++) v = v << 4 | (unsigned)(s[i] <= '9' ? s[i] - '0' : s[i] - 'a' + 10);
        for (int i = 0; i < values; i++, v >>= bits) *o++ = levels[v & ((1u << bits) - 1)];
    }
}
__attribute__((constructor)) static void grids(void) {
    static const uint8_t two[] = {8, 25, 43, 0};
    unpack(packed_iq2_xxs, 4, 8, 2, two, grid2_xxs);
    unpack(packed_iq2_xs, 4, 8, 2, two, grid2_xs);
    for (int i = 0; i < 1024; i++) for (int j = 0; j < 8; j++) grid2_s[i] |= (uint64_t)two[packed_iq2_s[i] >> 2 * j & 3] << 8 * j;
    for (int i = 0; i < 256; i++) for (int j = 0; j < 8; j++) sign8[i] |= (i >> j & 1 ? 0xffull : 1ull) << (8 * j);
    for (int i = 0; i < 128; i++) sign7[i] = sign8[i | (__builtin_popcount((unsigned)i) & 1) << 7];
}

static inline float half(const uint8_t *p) { __fp16 h; memcpy(&h, p, 2); return h; }
static inline uint32_t word(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline int8x16_t pair(const uint64_t *a, const uint64_t *b) {
    return vreinterpretq_s8_u64(vcombine_u64(vld1_u64(a), vld1_u64(b)));
}
// 16 values: two places in a grid and the signs of both
static inline int8x16_t values(const uint64_t *a, const uint64_t *b, const uint64_t *sa, const uint64_t *sb) { return vmulq_s8(pair(a, b), pair(sa, sb)); }

// The next 16 values of a block, i = 0 to 15, without their scale. The layouts are at the decoders
static inline int8x16_t xxs16(const uint8_t *w, int i) {
    const uint8_t *q = w + 2 + 8 * (i / 2) + 2 * (i & 1);
    uint32_t s = word(w + 6 + 8 * (i / 2)) >> 14 * (i & 1);
    return values(grid2_xxs + q[0], grid2_xxs + q[1], sign7 + (s & 127), sign7 + (s >> 7 & 127));
}
static inline int8x16_t xs16(const uint8_t *w, int i) {
    uint32_t q = word(w + 2 + 4 * i);
    return values(grid2_xs + (q & 511), grid2_xs + (q >> 16 & 511), sign7 + (q >> 9 & 127), sign7 + (q >> 25));
}
static inline int8x16_t s16(const uint8_t *w, int i) {
    const uint8_t *q = w + 2 + 2 * i;
    uint32_t h = (uint32_t)w[66 + i / 2] >> 4 * (i & 1);
    return values(grid2_s + (q[0] | (h & 3) << 8), grid2_s + (q[1] | (h >> 2 & 3) << 8), sign8 + q[32], sign8 + q[33]);
}
static inline float *put16(float *y, int8x16_t c, float d) {
    int16x8_t lo = vmovl_s8(vget_low_s8(c)), hi = vmovl_high_s8(c);
    vst1q_f32(y, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), d));
    vst1q_f32(y + 4, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(lo)), d));
    vst1q_f32(y + 8, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), d));
    vst1q_f32(y + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(hi)), d));
    return y + 16;
}

// Blocks of 256 values. {f16 d; 8 x {u8 q[4]; 4 x 7 signs, 4 bits of scale}}
void k_dequant_iq2_xxs(const uint8_t *w, size_t nb, float *y) {
    for (; nb--; w += 66) for (int i = 0; i < 16; i++)
        y = put16(y, xxs16(w, i), half(w) * (0.5f + (float)(w[9 + 8 * (i / 2)] >> 4)) * 0.25f);
}
// {f16 d; u16 q[32]: 9 bits and 7 signs; u8 scales[8]: 4 bits for 16 values}
void k_dequant_iq2_xs(const uint8_t *w, size_t nb, float *y) {
    for (; nb--; w += 74) for (int i = 0; i < 16; i++)
        y = put16(y, xs16(w, i), half(w) * (0.5f + (float)(w[66 + i / 2] >> 4 * (i & 1) & 15)) * 0.25f);
}
// {f16 d; u8 q[32]; u8 signs[32]; u8 qh[8]: 2 bits for each index; u8 scales[8]}
void k_dequant_iq2_s(const uint8_t *w, size_t nb, float *y) {
    for (; nb--; w += 82) for (int i = 0; i < 16; i++)
        y = put16(y, s16(w, i), half(w) * (0.5f + (float)(w[74 + i / 2] >> 4 * (i & 1) & 15)) * 0.25f);
}

// ---- rows times one vector of 8-bit codes x, whose scales sx hold for 32 values each; a scale here is d (2 s + 1) / 8
static inline int32x4_t sums(const int32x4_t *a) { return vpaddq_s32(vpaddq_s32(a[0], a[1]), vpaddq_s32(a[2], a[3])); }
static inline int32x4_t odd(uint32x4_t s) { return vreinterpretq_s32_u32(vorrq_u32(vshlq_n_u32(s, 1), vdupq_n_u32(1))); }

void k_iq2_xxs_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows) {
    for (; rows--; w += rb) {
        const uint8_t *p = w;
        const int8_t *x = hi;
        const float *sx = scales;
        float32x4_t all = vdupq_n_f32(0);
        for (size_t b = 0; b < nb; b++, p += 66, x += 256, sx += 8) {
            float32x4_t t = vdupq_n_f32(0);
            for (int i = 0; i < 2; i++) {
                int32x4_t a[4];
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; j++) {
                    int at = 8 * i + 2 * j;
                    a[j] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), xxs16(p, at), vld1q_s8(x + 16 * at)), xxs16(p, at + 1), vld1q_s8(x + 16 * at + 16));
                }
                uint32x4_t s = vshrq_n_u32(vuzp2q_u32(vreinterpretq_u32_u8(vld1q_u8(p + 2 + 32 * i)), vreinterpretq_u32_u8(vld1q_u8(p + 18 + 32 * i))), 28);
                t = vfmaq_f32(t, vcvtq_f32_s32(vmulq_s32(sums(a), odd(s))), vld1q_f32(sx + 4 * i));
            }
            all = vfmaq_n_f32(all, t, half(p));
        }
        *out++ = vaddvq_f32(all) * 0.125f;
    }
}
// The other two have a scale for 16 values, in the last 8 bytes of a block
// All 32 places of a block of IQ2_S at once: their 2 upper bits are taken apart in vectors
static inline void places_s(const uint8_t *w, uint16_t *at) {
    const int8x16_t down = vreinterpretq_s8_u32(vdupq_n_u32(0xfafcfe00));              // 0, -2, -4, -6
    uint8x16_t h = vcombine_u8(vld1_u8(w + 66), vdup_n_u8(0)), hh = vzip1q_u8(h, h);
    uint8x16x2_t q = vld1q_u8_x2(w + 2);
    for (int i = 0; i < 2; i++) {
        uint8x16_t four = i ? vzip2q_u8(hh, hh) : vzip1q_u8(hh, hh), top = vandq_u8(vshlq_u8(four, down), vdupq_n_u8(3));
        vst1q_u8((uint8_t *)(at + 16 * i), vzip1q_u8(q.val[i], top));
        vst1q_u8((uint8_t *)(at + 16 * i + 8), vzip2q_u8(q.val[i], top));
    }
}
static inline __attribute__((always_inline)) void rows_16(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows,
                                                          size_t bytes, int is_s) {
    for (; rows--; w += rb) {
        const uint8_t *p = w;
        const int8_t *x = hi;
        const float *sx = scales;
        float32x4_t all = vdupq_n_f32(0);
        for (size_t b = 0; b < nb; b++, p += bytes, x += 256, sx += 8) {
            uint16_t at[32];
            if (is_s) places_s(p, at);
            uint8x8_t two = vld1_u8(p + bytes - 8);
            uint8x16_t s = vzip1q_u8(vcombine_u8(vand_u8(two, vdup_n_u8(15)), two), vcombine_u8(vshr_n_u8(two, 4), two));
            uint16x8_t half0 = vmovl_u8(vget_low_u8(s)), half1 = vmovl_high_u8(s);
            uint32x4_t each[4] = {vmovl_u16(vget_low_u16(half0)), vmovl_high_u16(half0), vmovl_u16(vget_low_u16(half1)), vmovl_high_u16(half1)};
            float32x4_t t = vdupq_n_f32(0);
            for (int i = 0; i < 2; i++) {
                int32x4_t a[8];
                #pragma clang loop unroll(full)
                for (int j = 0; j < 8; j++) {
                    int k = 8 * i + j;
                    int8x16_t v = is_s ? values(grid2_s + at[2 * k], grid2_s + at[2 * k + 1], sign8 + p[34 + 2 * k], sign8 + p[35 + 2 * k]) : xs16(p, k);
                    a[j] = vdotq_s32(vdupq_n_s32(0), v, vld1q_s8(x + 16 * k));
                }
                int32x4_t v = vpaddq_s32(vmulq_s32(sums(a), odd(each[2 * i])), vmulq_s32(sums(a + 4), odd(each[2 * i + 1])));
                t = vfmaq_f32(t, vcvtq_f32_s32(v), vld1q_f32(sx + 4 * i));
            }
            all = vfmaq_n_f32(all, t, half(p));
        }
        *out++ = vaddvq_f32(all) * 0.125f;
    }
}
void k_iq2_xs_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows) {
    rows_16(w, rb, hi, scales, nb, out, rows, 74, 0);
}
void k_iq2_s_dot_rows_q8(const uint8_t *w, size_t rb, const int8_t *hi, const float *scales, size_t nb, float *out, size_t rows) {
    rows_16(w, rb, hi, scales, nb, out, rows, 82, 1);
}
