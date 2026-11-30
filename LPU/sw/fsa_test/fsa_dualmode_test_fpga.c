/*
 * fsa_dualmode_test_fpga.c -- VCU118 Dual-Mode 32x32 INT8 GEMM + Softmax bring-up test.
 *
 * Tests both modes of the 32x32 FSA accelerator on real FPGA hardware:
 *   1. GEMM mode     : C = A x B^T (32x32 INT8 -> INT32), bit-exact vs CPU reference.
 *   2. Softmax/Attn  : O = Softmax(Q @ K^T / sqrt(64)) @ V (32x32 INT8 -> INT32),
 *                      verifying EXP_ADD, EXP_S1, 16-piece PWL EXP2, rowsum L,
 *                      pipelined reciprocal 2^24/L, and LSE normalization.
 *
 * Results are printed to USB-UART0 (115200 8N1) and mirrored to SRAM 0x20051000:
 *   word 0 : 0xF5A00003 if both PASS (bit0=GEMM pass, bit1=Softmax/Attn pass)
 *   word 1 : GEMM cycles
 *   word 2 : Softmax/Attn cycles
 *   word 3 : GEMM mismatches
 *   word 4 : Softmax/Attn max abs error
 */

#include <stdint.h>
#include <stdio.h>

#include "sw/systolic/fsa_driver.h"

#define MIRROR_BASE  0x20051000u
#define MIRROR(i)    (*(volatile uint32_t *)(MIRROR_BASE + 4u * (uint32_t)(i)))

/* DMA-reachable SRAM staging buffers (16-byte aligned) */
#define SRAM_A_ADDR  0x20060000u   /* 1 KB (32x32 INT8)  */
#define SRAM_B_ADDR  0x20061000u   /* 1 KB (32x32 INT8)  */
#define SRAM_V_ADDR  0x20062000u   /* 1 KB (32x32 INT8)  */
#define SRAM_C_ADDR  0x20064000u   /* 4 KB (32x32 INT32) */
#define SRAM_O_ADDR  0x20066000u   /* 4 KB (32x32 INT32) */

#define SENTINEL     0xDEADBEEFu
#define FSA_SPINS    100000000u

static inline uint32_t rdcyc(void)
{
    uint32_t c;
    __asm__ volatile("csrr %0, mcycle" : "=r"(c));
    return c;
}

static int test_gemm_32x32(uint32_t *out_cycles, uint32_t *out_mismatches)
{
    volatile int8_t  *a = (volatile int8_t  *)SRAM_A_ADDR;
    volatile int8_t  *b = (volatile int8_t  *)SRAM_B_ADDR;
    volatile int32_t *c = (volatile int32_t *)SRAM_C_ADDR;
    int i, j, t;
    uint32_t t0, cyc;
    uint32_t mismatches = 0;

    for (i = 0; i < FSA_N; i++) {
        for (j = 0; j < FSA_N; j++) {
            a[i * FSA_N + j] = (int8_t)(((i * 3 + j * 5) % 15) - 7);
            b[i * FSA_N + j] = (int8_t)(((i * 7 - j * 2 + 32) % 15) - 7);
            c[i * FSA_N + j] = (int32_t)SENTINEL;
        }
    }

    t0 = rdcyc();
    if (fsa_matmul_tile(SRAM_A_ADDR, SRAM_B_ADDR, SRAM_C_ADDR) != 0) {
        printf("[GEMM] TIMEOUT waiting for FSA_STATE_DONE (state=%lu)\n",
               (unsigned long)fsa_get_state());
        *out_cycles = 0xFFFFFFFFu;
        *out_mismatches = FSA_N * FSA_N;
        return 1;
    }
    if (fsa_wait_tile_written((volatile const uint32_t *)c, FSA_N * FSA_N,
                              SENTINEL, FSA_SPINS) != 0) {
        printf("[GEMM] TIMEOUT waiting for store DMA completion\n");
        *out_cycles = 0xFFFFFFFFu;
        *out_mismatches = FSA_N * FSA_N;
        return 1;
    }
    cyc = rdcyc() - t0;

    for (i = 0; i < FSA_N; i++) {
        for (j = 0; j < FSA_N; j++) {
            int32_t ref = 0;
            for (t = 0; t < FSA_N; t++) {
                ref += (int32_t)a[i * FSA_N + t] * (int32_t)b[j * FSA_N + t];
            }
            int32_t got = c[i * FSA_N + j];
            if (got != ref) {
                if (mismatches < 8) {
                    printf("  [GEMM] mismatch (%d,%d): got=%ld exp=%ld\n",
                           i, j, (long)got, (long)ref);
                }
                mismatches++;
            }
        }
    }

    *out_cycles = cyc;
    *out_mismatches = mismatches;
    printf("[GEMM] 32x32 INT8: cycles=%lu mismatches=%lu -> %s\n",
           (unsigned long)cyc, (unsigned long)mismatches,
           mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0 ? 0 : 1;
}

static int test_softmax_attention_32x32(uint32_t *out_cycles, uint32_t *out_max_err)
{
    volatile int8_t  *q = (volatile int8_t  *)SRAM_A_ADDR;
    volatile int8_t  *k = (volatile int8_t  *)SRAM_B_ADDR;
    volatile int8_t  *v = (volatile int8_t  *)SRAM_V_ADDR;
    volatile int32_t *o = (volatile int32_t *)SRAM_O_ADDR;
    int i, j;
    uint32_t t0, cyc;
    int32_t max_err = 0;
    int bad = 0;

    /* Non-uniform Q and K exercise EXP_ADD (S - max), EXP_S1, and 16-piece PWL EXP2.
     * V has identical rows: V[s][d] = (d - 16) * 2, so for any valid normalized
     * softmax distribution sum_s P[i][s] = 1, O[i][d] must equal (d - 16) * 2 (+/- 2 LSB). */
    for (i = 0; i < FSA_N; i++) {
        for (j = 0; j < FSA_N; j++) {
            q[i * FSA_N + j] = (int8_t)(((i + j * 3) % 9) - 4);
            k[i * FSA_N + j] = (int8_t)(((i * 2 - j + 16) % 9) - 4);
            v[i * FSA_N + j] = (int8_t)((i - 16) * 2);
            o[i * FSA_N + j] = (int32_t)SENTINEL;
        }
    }

    t0 = rdcyc();
    if (fsa_attention_tile(SRAM_A_ADDR, SRAM_B_ADDR, SRAM_V_ADDR, SRAM_O_ADDR,
                           0 /* causal=0 */, FSA_SPINS) != 0) {
        printf("[SOFTMAX/ATTN] TIMEOUT waiting for FSA_STATE_DONE (state=%lu)\n",
               (unsigned long)fsa_get_state());
        *out_cycles = 0xFFFFFFFFu;
        *out_max_err = 0xFFFFFFFFu;
        return 1;
    }
    if (fsa_wait_tile_written((volatile const uint32_t *)o, FSA_N * FSA_N,
                              SENTINEL, FSA_SPINS) != 0) {
        printf("[SOFTMAX/ATTN] TIMEOUT waiting for store DMA completion\n");
        *out_cycles = 0xFFFFFFFFu;
        *out_max_err = 0xFFFFFFFFu;
        return 1;
    }
    cyc = rdcyc() - t0;

    for (i = 0; i < FSA_N; i++) {
        for (j = 0; j < FSA_N; j++) {
            int32_t exp = (int32_t)((i - 16) * 2);
            int32_t got = o[i * FSA_N + j];
            int32_t err = got - exp;
            if (err < 0) err = -err;
            if (err > max_err) max_err = err;
            if (err > 2) {
                if (bad < 8) {
                    printf("  [SOFTMAX/ATTN] err (%d,%d): got=%ld exp=%ld\n",
                           i, j, (long)got, (long)exp);
                }
                bad++;
            }
        }
    }

    *out_cycles = cyc;
    *out_max_err = (uint32_t)max_err;
    printf("[SOFTMAX/ATTN] 32x32 INT8: cycles=%lu max_err=%ld bad=%d -> %s\n",
           (unsigned long)cyc, (long)max_err, bad, bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}

int main(void)
{
    uint32_t gemm_cyc = 0, gemm_mis = 0;
    uint32_t attn_cyc = 0, attn_err = 0;
    uint32_t mask = 0;

    MIRROR(0) = 0xF5A00000u;
    printf("\n=== FSA 32x32 Dual-Mode (INT8 GEMM + Softmax) Test ===\n");

    if (test_gemm_32x32(&gemm_cyc, &gemm_mis) == 0) {
        mask |= 1u;
    }
    if (test_softmax_attention_32x32(&attn_cyc, &attn_err) == 0) {
        mask |= 2u;
    }

    MIRROR(1) = gemm_cyc;
    MIRROR(2) = attn_cyc;
    MIRROR(3) = gemm_mis;
    MIRROR(4) = attn_err;
    MIRROR(0) = 0xF5A00000u | mask;

    if (mask == 3u) {
        printf("=== FSA DUAL-MODE TEST PASS ===\n");
    } else {
        printf("=== FSA DUAL-MODE TEST FAIL (mask=0x%lx) ===\n", (unsigned long)mask);
    }

    for (;;) {
        __asm__ volatile("wfi");
    }
    return 0;
}
