/*
 * fsa_bisect_test.c -- find which FSA instruction pattern makes the FSA stop
 * draining its instruction queue (FPGA bring-up, ZCU102 FSA bitstream).
 *
 * Background: gpt2_inference_hardware_int_fpga hangs in systolic_wl_fc() while
 * pushing words to FSA_REG_INST_QUEUE (0x30000000); the 256-word queue fills
 * because the FSA stops consuming. This test runs small, bounded programs
 * (always < 256 words, so no store can block) and POLLS the FSA state with a
 * timeout instead of wfi, so the core never hangs on the FSA and the result
 * is always reported.
 *
 * Variants, run in order; the first timeout stops the run (FSA is stuck):
 *   0  FENCE(stop) only
 *   1  DMA load weight tile from DDR4 + FENCE
 *   2  DMA load A tile from SRAM + FENCE
 *   3  MATRIX LOAD_STATIONARY + FENCE
 *   4  one full K-tile (DMA, LOAD_STATIONARY, DMA, GEMM) + DMA store + FENCE
 *   5..8  same as 4 with 2 / 4 / 8 / 16 K-tiles (14 words per K-tile)
 *
 * Results are mirrored to SRAM 0x20051000 (debug host 0x420051000); read them
 * with the host, never with DTCM.
 *   word 0   marker: 0xB15E0001 started, 0xB15E0002 variant running,
 *                    0xB15E0003 polling state, 0xB15E00DD all done,
 *                    0xB15E00FF stopped at a timeout
 *   word 1   variant index currently running
 *   word 2   last FSA state read (0 IDLE, 1 ACTIVE, 2 DONE)
 *   word 8+4*v : result  (0 = DONE, 1 = TIMEOUT)
 *   word 9+4*v : cycles to DONE (0xFFFFFFFF on timeout)
 *   word 10+4*v: FSA state at end
 *   word 11+4*v: first word of C tile (0xDEADBEEF = untouched by store DMA)
 *   0x200517F0..: trap info if a trap fired: 'TRAP', mcause, mepc, mtval
 */
#include <stdint.h>

#include "fsa_driver.h"

#define MIRROR       0x20051000u
#define MR(i)        (*(volatile uint32_t *)(MIRROR + 4u * (uint32_t)(i)))

#define A_TILE       0x20040100u   /* same staging addresses as systolic_wl_fc */
#define C_TILE       0x20040200u
#define W_DDR        0xC0000000u

#define TIMEOUT_CYC  200000000u    /* 2 s at 100 MHz */

#define NUM_VARIANTS 9

__attribute__((naked, aligned(4)))
static void trap_handler(void)
{
    __asm__ volatile(
        "li   t0, 0x200517F0\n"
        "li   t1, 0x54524150\n"        /* 'TRAP' */
        "sw   t1, 0(t0)\n"
        "csrr t1, mcause\n  sw t1, 4(t0)\n"
        "csrr t1, mepc\n    sw t1, 8(t0)\n"
        "csrr t1, mtval\n   sw t1, 12(t0)\n"
        "1: wfi\n j 1b\n");
}

static inline uint32_t rdcyc(void)
{
    uint32_t c;
    __asm__ volatile("csrr %0, mcycle" : "=r"(c));
    return c;
}

/* One K-tile exactly as systolic_wl_fc() issues it (14 words). */
static void push_ktile(uint32_t k, int first)
{
    fsa_push_dma(FSA_DMA_LD_SRAM, 0, 0, 1, W_DDR + k * 128u,
                 FSA_FP16_ROW_BYTES, FSA_FP16_ROW_BYTES, FSA_N, 0);
    fsa_push_matrix(FSA_MX_LOAD_STATIONARY, 0, 1, 0, 0, 0, 0);
    fsa_push_dma(FSA_DMA_LD_SRAM, 0, 8, 1, A_TILE,
                 FSA_FP16_ROW_BYTES, FSA_FP16_ROW_BYTES, FSA_N, 0);
    fsa_push_matrix(FSA_MX_GEMM, 8, 1, 0, 1, first ? 1 : 0, 0);
}

static void push_program(int v)
{
    uint32_t k, n;
    switch (v) {
    case 0:
        fsa_push_fence(1, 0, 0);
        break;
    case 1:
        fsa_push_dma(FSA_DMA_LD_SRAM, 0, 0, 1, W_DDR,
                     FSA_FP16_ROW_BYTES, FSA_FP16_ROW_BYTES, FSA_N, 0);
        fsa_push_fence(1, 1, 0);
        break;
    case 2:
        fsa_push_dma(FSA_DMA_LD_SRAM, 0, 8, 1, A_TILE,
                     FSA_FP16_ROW_BYTES, FSA_FP16_ROW_BYTES, FSA_N, 0);
        fsa_push_fence(1, 1, 0);
        break;
    case 3:
        fsa_push_matrix(FSA_MX_LOAD_STATIONARY, 0, 1, 0, 0, 0, 0);
        fsa_push_fence(1, 0, 1);
        break;
    default:
        n = (v == 4) ? 1u : (1u << (v - 4));   /* 4->1, 5->2, 6->4, 7->8, 8->16 */
        for (k = 0; k < n; k++) push_ktile(k, k == 0);
        fsa_push_dma(FSA_DMA_ST_SRAM, 1, 0, 1, C_TILE,
                     FSA_FP32_ROW_BYTES, FSA_FP32_ROW_BYTES, FSA_N, 0);
        fsa_push_fence(1, 1, 1);
        break;
    }
}

int main(void)
{
    uint32_t i, v, t0, s = 0, cyc = 0;
    int timed_out = 0;
    volatile uint16_t *a = (volatile uint16_t *)A_TILE;
    volatile uint32_t *c = (volatile uint32_t *)C_TILE;

    __asm__ volatile("csrw mtvec, %0" :: "r"((uint32_t)(uintptr_t)trap_handler));

    for (i = 0; i < 0x40; i++) MR(i) = 0;
    MR(0) = 0xB15E0001u;

    for (i = 0; i < 64; i++) a[i] = 0x3C00u;              /* FP16 1.0 */
    for (i = 0; i < 64; i++) c[i] = 0xDEADBEEFu;

    for (v = 0; v < NUM_VARIANTS && !timed_out; v++) {
        MR(1) = v;
        MR(0) = 0xB15E0002u;
        c[0] = 0xDEADBEEFu;

        fsa_start();                                       /* state -> ACTIVE */
        push_program((int)v);

        MR(0) = 0xB15E0003u;
        t0 = rdcyc();
        for (;;) {
            s = fsa_get_state();
            MR(2) = s;
            cyc = rdcyc() - t0;
            if (s == 2u) break;                            /* DONE */
            if (cyc > TIMEOUT_CYC) { timed_out = 1; break; }
        }

        MR(8  + 4u * v) = timed_out ? 1u : 0u;
        MR(9  + 4u * v) = timed_out ? 0xFFFFFFFFu : cyc;
        MR(10 + 4u * v) = s;
        MR(11 + 4u * v) = c[0];
    }

    MR(0) = timed_out ? 0xB15E00FFu : 0xB15E00DDu;
    for (;;) { __asm__ volatile("wfi"); }
    return 0;
}
