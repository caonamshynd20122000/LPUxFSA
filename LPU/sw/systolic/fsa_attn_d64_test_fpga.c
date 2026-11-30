#include <stdint.h>
#include "fsa_driver.h"

#define MIRROR_BASE  0x20050000u
#define SRAM_Q_TILE  0x20060000u /* [32][64] int8  = 2 KB */
#define SRAM_K_TILE  0x20060800u /* [32][64] int8  = 2 KB */
#define SRAM_VT_TILE 0x20061000u /* [64][32] int8  = 2 KB */
#define SRAM_OT_TILE 0x20062000u /* [64][32] int32 = 8 KB */

#define SRAM_Q_ALL   0x20070000u /* [32][768] int8  = 24 KB */
#define SRAM_K_ALL   0x20076000u /* [32][768] int8  = 24 KB */
#define SRAM_V_ALL   0x2007C000u /* [32][768] int8  = 24 KB */
#define SRAM_OF_ALL  0x20084000u /* [32][768] int32 = 96 KB */
#define SRAM_OR_ALL  0x2009C000u /* [32][768] int32 = 96 KB */

#define SPINS        20000000u
#define N_HEAD       12
#define D_HEAD       64
#define D_MODEL      768

static inline uint32_t rdcycle32(void) {
    uint32_t c;
    __asm__ volatile("csrr %0, mcycle" : "=r"(c));
    return c;
}

static uint32_t lcg_state = 0x12345678u;
static inline int8_t rand_qk(void) {
    /* Approx Gaussian in [-12, 12], std ~ 4 (sum of 4 uniform [-3, 3]) */
    int s = 0;
    for (int i = 0; i < 4; i++) {
        lcg_state = lcg_state * 1664525u + 1013904223u;
        s += (int)((lcg_state >> 24) % 7u) - 3;
    }
    return (int8_t)s;
}
static inline int8_t rand_v(void) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (int8_t)((int)((lcg_state >> 24) & 0x7Fu) - 64);
}

/* Exact bit-accurate model of Int8MacUnit EXP_S1 (dk=64 -> scale=23) + 16-piece PWL EXP2 */
static inline int8_t ref_exp2_p8(int32_t diff32) {
    int64_t s1 = (int64_t)diff32 * 23LL;
    int32_t x = (s1 < -2048LL) ? -2048 : ((s1 > 0LL) ? 0 : (int32_t)s1);
    uint32_t u = (uint32_t)(x + 2048);
    uint32_t k_raw = (u >> 7) & 0x1Fu;
    uint32_t frac_raw = u & 0x7Fu;
    uint32_t k_idx = (k_raw == 16u) ? 15u : (k_raw & 0xFu);
    uint32_t frac  = (k_raw == 16u) ? 128u : frac_raw;
    static const int32_t intercepts[16] = {
        256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
        65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608
    };
    static const uint32_t slopes[16] = {
        0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 2, 4, 8, 16, 32, 64
    };
    int32_t pwl = intercepts[k_idx] + (int32_t)((frac * slopes[k_idx]) << 10);
    if (pwl > (1 << 24)) pwl = (1 << 24);
    if (pwl < 0)         pwl = 0;
    int32_t ps = (pwl + (1 << 16)) >> 17;
    if (ps > 127) ps = 127;
    if (ps < 0)   ps = 0;
    return (int8_t)ps;
}

/* Exact bit-accurate CPU reference for one 32x32x64 head (matching Int8ArithmeticImpl) */
static void ref_attn_d64_row(
    const int8_t *q_row, const int8_t *K, const int8_t *V_t,
    int32_t *out_d, int k_len, int causal_limit)
{
    int32_t S[32];
    int32_t rmax = (-2147483647 - 1);
    for (int k = 0; k < k_len; k++) {
        if (k > causal_limit) {
            S[k] = (-2147483647 - 1);
        } else {
            const int8_t *kr = K + k * D_HEAD;
            int32_t dot = 0;
            for (int d = 0; d < D_HEAD; d++)
                dot += (int32_t)q_row[d] * (int32_t)kr[d];
            S[k] = dot;
            if (dot > rmax) rmax = dot;
        }
    }
    int8_t P[32];
    int32_t L = 0;
    for (int k = 0; k < k_len; k++) {
        int64_t d64 = (int64_t)S[k] - (int64_t)rmax;
        if (d64 < -2147483648LL) d64 = -2147483648LL;
        if (d64 >  2147483647LL) d64 =  2147483647LL;
        P[k] = ref_exp2_p8((int32_t)d64);
        L += (int32_t)P[k];
    }
    uint32_t denom = (L == 0) ? 1u : (uint32_t)L;
    uint32_t scale = 16777216u / denom;
    for (int d = 0; d < D_HEAD; d++) {
        const int8_t *vr = V_t + d * 32;
        int32_t acc = 0;
        for (int k = 0; k < k_len; k++)
            acc += (int32_t)P[k] * (int32_t)vr[k];
        out_d[d] = (int32_t)(((int64_t)(int32_t)scale * (int64_t)acc) >> 24);
    }
}

static uint32_t check_tile_err(const volatile int32_t *O_t, const int32_t *O_ref_q_d) {
    uint32_t max_err = 0;
    for (int q = 0; q < 32; q++) {
        for (int d = 0; d < D_HEAD; d++) {
            int32_t hw  = O_t[d * 32 + q];
            int32_t ref = O_ref_q_d[q * D_HEAD + d];
            int32_t diff = hw - ref;
            if (diff < 0) diff = -diff;
            if ((uint32_t)diff > max_err) max_err = (uint32_t)diff;
        }
    }
    return max_err;
}

int main(void) {
    volatile uint32_t *mir = (volatile uint32_t *)MIRROR_BASE;
    mir[0] = 0xA7700001u; /* ENTER */
    mir[1] = 0u;
    (void)fsa_reset_semaphores(SPINS);

    int8_t *Q  = (int8_t *)(uintptr_t)SRAM_Q_TILE;
    int8_t *K  = (int8_t *)(uintptr_t)SRAM_K_TILE;
    int8_t *Vt = (int8_t *)(uintptr_t)SRAM_VT_TILE;
    volatile int32_t *Ot = (volatile int32_t *)(uintptr_t)SRAM_OT_TILE;
    int32_t *O_ref = (int32_t *)(uintptr_t)SRAM_OR_ALL;

    /* Populate T1/T2 32x64 Q, K, V_t */
    for (int i = 0; i < 32 * D_HEAD; i++) {
        Q[i] = rand_qk();
        K[i] = rand_qk();
    }
    for (int d = 0; d < D_HEAD; d++)
        for (int k = 0; k < 32; k++)
            Vt[d * 32 + k] = rand_v();

    uint32_t pass_mask = 0u;
    uint32_t rc_pack = 0u;

    /* ---- T1: 32x32x64 Full Attention (causal=0) ---- */
    for (int i = 0; i < 64 * 32; i++) Ot[i] = (int32_t)0xDEADBEEFu;
    __asm__ volatile("fence rw, rw" ::: "memory");
    uint32_t c0 = rdcycle32();
    int rc1 = fsa_attention_d64(SRAM_Q_TILE, 64u, SRAM_K_TILE, 64u,
                                SRAM_VT_TILE, SRAM_OT_TILE, 0, SPINS);
    uint32_t t1_cyc = rdcycle32() - c0;
    uint32_t t1_exec = *(const volatile uint32_t *)FSA_REG_PERF_EXEC;
    for (int q = 0; q < 32; q++)
        ref_attn_d64_row(Q + q * D_HEAD, K, Vt, O_ref + q * D_HEAD, 32, 31);
    uint32_t e1 = (rc1 == 0) ? check_tile_err(Ot, O_ref) : 999999u;
    if (rc1 == 0 && e1 == 0u) pass_mask |= 1u;
    rc_pack |= ((uint32_t)(rc1 & 0xFF));
    mir[3] = e1; mir[7] = t1_cyc; mir[8] = t1_exec;
    for (int d = 0; d < 4; d++) {
        mir[16 + d] = (uint32_t)Ot[d * 32 + 0];
        mir[20 + d] = (uint32_t)O_ref[d];
    }

    /* ---- T2: 32x32x64 Causal Attention (causal=1) ---- */
    for (int i = 0; i < 64 * 32; i++) Ot[i] = (int32_t)0xDEADBEEFu;
    __asm__ volatile("fence rw, rw" ::: "memory");
    c0 = rdcycle32();
    int rc2 = fsa_attention_d64(SRAM_Q_TILE, 64u, SRAM_K_TILE, 64u,
                                SRAM_VT_TILE, SRAM_OT_TILE, 1, SPINS);
    uint32_t t2_cyc = rdcycle32() - c0;
    uint32_t t2_exec = *(const volatile uint32_t *)FSA_REG_PERF_EXEC;
    for (int q = 0; q < 32; q++)
        ref_attn_d64_row(Q + q * D_HEAD, K, Vt, O_ref + q * D_HEAD, 32, q);
    uint32_t e2 = (rc2 == 0) ? check_tile_err(Ot, O_ref) : 999999u;
    if (rc2 == 0 && e2 == 0u) pass_mask |= 2u;
    rc_pack |= ((uint32_t)(rc2 & 0xFF) << 8);
    mir[4] = e2; mir[9] = t2_cyc; mir[10] = t2_exec;

    /* ---- T3: 12 Heads Back-to-Back Prefill (32 tokens, causal=1) ---- */
    int8_t  *Q_all  = (int8_t  *)(uintptr_t)SRAM_Q_ALL;
    int8_t  *K_all  = (int8_t  *)(uintptr_t)SRAM_K_ALL;
    int8_t  *V_all  = (int8_t  *)(uintptr_t)SRAM_V_ALL;
    int32_t *Of_all = (int32_t *)(uintptr_t)SRAM_OF_ALL;
    int32_t *Or_all = (int32_t *)(uintptr_t)SRAM_OR_ALL;
    for (int i = 0; i < 32 * D_MODEL; i++) {
        Q_all[i] = rand_qk();
        K_all[i] = rand_qk();
        V_all[i] = rand_v();
    }

    int rc3 = 0;
    c0 = rdcycle32();
    for (int h = 0; h < N_HEAD; h++) {
        int off = h * D_HEAD;
        /* Transpose V[32][64] -> Vt[64][32]; Q & K read directly via stride=768! */
        for (int k = 0; k < 32; k++) {
            const int8_t *vr = V_all + k * D_MODEL + off;
            for (int d = 0; d < D_HEAD; d++)
                Vt[d * 32 + k] = vr[d];
        }
        __asm__ volatile("fence rw, rw" ::: "memory");
        int rc = fsa_attention_d64(SRAM_Q_ALL + (uint32_t)off, (uint32_t)D_MODEL,
                                   SRAM_K_ALL + (uint32_t)off, (uint32_t)D_MODEL,
                                   SRAM_VT_TILE, SRAM_OT_TILE, 1, SPINS);
        if (rc != 0) { rc3 = rc; break; }
        /* Unpack O_t[64][32] -> Of_all[q][off + d] */
        for (int d = 0; d < D_HEAD; d++) {
            const volatile int32_t *row = Ot + d * 32;
            for (int q = 0; q < 32; q++)
                Of_all[q * D_MODEL + off + d] = row[q];
        }
    }
    uint32_t t3_fsa = rdcycle32() - c0;

    c0 = rdcycle32();
    for (int h = 0; h < N_HEAD; h++) {
        int off = h * D_HEAD;
        for (int k = 0; k < 32; k++) {
            const int8_t *vr = V_all + k * D_MODEL + off;
            const int8_t *kr = K_all + k * D_MODEL + off;
            for (int d = 0; d < D_HEAD; d++) {
                Vt[d * 32 + k] = vr[d];
                K[k * D_HEAD + d] = kr[d];
            }
        }
        for (int q = 0; q < 32; q++) {
            ref_attn_d64_row(Q_all + q * D_MODEL + off, K, Vt,
                             Or_all + q * D_MODEL + off, 32, q);
        }
    }
    uint32_t t3_cpu = rdcycle32() - c0;

    uint32_t e3 = (rc3 == 0) ? 0u : 999999u;
    if (rc3 == 0) {
        for (int i = 0; i < 32 * D_MODEL; i++) {
            int32_t diff = Of_all[i] - Or_all[i];
            if (diff < 0) diff = -diff;
            if ((uint32_t)diff > e3) e3 = (uint32_t)diff;
        }
    }
    if (rc3 == 0 && e3 == 0u) pass_mask |= 4u;
    rc_pack |= ((uint32_t)(rc3 & 0xFF) << 16);
    mir[5] = e3; mir[11] = t3_fsa; mir[12] = t3_cpu;

    /* ---- T4: Decode M=1, seq_kv=16 (12 Heads) via row q=15 + causal=1 ---- */
    const int cur_len = 16;
    const int q_idx   = cur_len - 1;
    int rc4 = 0;
    /* Zero Q/K/Vt padding rows once */
    for (int i = 0; i < 32 * D_HEAD; i++) { Q[i] = 0; K[i] = 0; Vt[i] = 0; }
    c0 = rdcycle32();
    for (int h = 0; h < N_HEAD; h++) {
        int off = h * D_HEAD;
        /* Place 1 query vector at row q_idx (15); K rows 0..15; V_t cols 0..15 */
        const int8_t *qs = Q_all + q_idx * D_MODEL + off;
        int8_t *qd = Q + q_idx * D_HEAD;
        for (int d = 0; d < D_HEAD; d++) qd[d] = qs[d];
        for (int k = 0; k < cur_len; k++) {
            const int8_t *ks = K_all + k * D_MODEL + off;
            const int8_t *vs = V_all + k * D_MODEL + off;
            int8_t *kd = K + k * D_HEAD;
            for (int d = 0; d < D_HEAD; d++) {
                kd[d] = ks[d];
                Vt[d * 32 + k] = vs[d];
            }
        }
        __asm__ volatile("fence rw, rw" ::: "memory");
        int rc = fsa_attention_d64(SRAM_Q_TILE, 64u, SRAM_K_TILE, 64u,
                                   SRAM_VT_TILE, SRAM_OT_TILE, 1 /* causal masks k>=16 */, SPINS);
        if (rc != 0) { rc4 = rc; break; }
        for (int d = 0; d < D_HEAD; d++)
            Of_all[off + d] = Ot[d * 32 + q_idx];
    }
    uint32_t t4_fsa = rdcycle32() - c0;

    c0 = rdcycle32();
    for (int h = 0; h < N_HEAD; h++) {
        int off = h * D_HEAD;
        for (int k = 0; k < cur_len; k++) {
            const int8_t *ks = K_all + k * D_MODEL + off;
            const int8_t *vs = V_all + k * D_MODEL + off;
            for (int d = 0; d < D_HEAD; d++) {
                K[k * D_HEAD + d] = ks[d];
                Vt[d * 32 + k] = vs[d];
            }
        }
        ref_attn_d64_row(Q_all + q_idx * D_MODEL + off, K, Vt,
                         Or_all + off, cur_len, q_idx);
    }
    uint32_t t4_cpu = rdcycle32() - c0;

    uint32_t e4 = (rc4 == 0) ? 0u : 999999u;
    if (rc4 == 0) {
        for (int i = 0; i < D_MODEL; i++) {
            int32_t diff = Of_all[i] - Or_all[i];
            if (diff < 0) diff = -diff;
            if ((uint32_t)diff > e4) e4 = (uint32_t)diff;
        }
    }
    if (rc4 == 0 && e4 == 0u) pass_mask |= 8u;
    rc_pack |= ((uint32_t)(rc4 & 0xFF) << 24);
    mir[6]  = e4;
    mir[13] = t4_fsa;
    mir[14] = t4_cpu;
    mir[15] = rc_pack;
    mir[2]  = pass_mask;
    mir[1]  = (pass_mask == 0xFu) ? 0xA7700002u : 0xA770EEEEu;

    /* Park core cleanly: rom_boot_crt0 enters main via "tail main" (ra uninitialized). */
    for (;;) {
        __asm__ volatile("wfi");
    }
    return 0;
}
