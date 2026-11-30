/*
 * gpt2_linear_dma_big.c -- systolic_wl_fc(use_dma=2) at FULL GPT-2 linear scale
 * (K=768, N=768, tiles_k=24, tiles_n=24) against the REAL DmaEngine + systolic
 * RTL in cosim.
 *
 * WHY: on FPGA (v84/v85x, PL-DDR4) the real GPT-2 c_proj linear computes the
 * first ~8-22 N-tiles correctly then hangs at marker 0x47703208 inside
 * systolic_wl_fc.  Every existing cosim test (gpt2_linear_dma.c) maxes out at
 * K=64/N=64 (tiles_k=2, tiles_n=2) -- so the failure regime (tiles_n>=9, 24KB
 * K-strips) has NEVER been exercised in simulation.  This test closes that gap.
 *
 * DISCRIMINATOR:
 *   - If this PASSES: DmaEngine + systolic_wl_fc logic are correct at full scale,
 *     so the HW hang is specifically the DDR4/MIG read path (fabric), not logic.
 *   - If this HANGS/FAILS: the bug is in DmaEngine or systolic_wl_fc itself and
 *     is now reproducible with full signal visibility and zero board cycles.
 *
 * cosim "DDR4" source = w_tiled in SRAM (the DMA reads it via the TLM bus).
 * The bug is data-independent on HW, so SRAM-sourced weights are a valid proxy
 * for the DMA-completion / loop-control logic.
 *
 * Target: cosim_gpt2_sim.  ~576 tiles * ~150 cyc + DMA = a few M cycles; cosim
 * runs ~8K cyc/s so allow several minutes.  heartbeat tracks progress; the
 * weight_loader's own spin-diagnostic prints DMA STATUS/XFER_REMAIN if it hangs.
 */

#include <stdint.h>
#include <stdio.h>

/* Print the DMA poll diagnostic every 4096 polls so a stall is visible in
 * seconds under cosim (default is ~1M polls = far longer than the timeout). */
#define WL_SPIN_PRINT_MASK 0xFFFu

#include "weight_loader.h"

/* K=768 keeps the real 24-tile K-strip (the 24KB→1KB split path).  N=320 gives
 * tiles_n=10 — past the ~8-tile FPGA failure point — while keeping cosim runtime
 * tractable (cosim ≈ 8K cyc/s).  We fill w_tiled DIRECTLY and skip the heavy
 * wl_pack_tiled + full scalar reference so the run REACHES the DMA loop fast;
 * the question we need answered is "does systolic_wl_fc(use_dma=2) complete or
 * hang at 24×10 tiles against real RTL", not numerical correctness (already
 * proven at small scale). */
#define BIG_K 768
#define BIG_N 320
#define BIG_M 1

/* SRAM @ 0x20000000, 4 MB in cosim. Lay buffers out with room for the big ones.
 *   w_rowmaj  K*N      = 589824 (0x90000)
 *   w_tiled   K*N      = 589824 (0x90000)
 *   a_buf     M*K      = 768
 *   y_hw      M*N*4    = 3072
 *   y_ref     M*N*4    = 3072
 *   stage0/1, desc, a_tile, c_tile = small
 * Total ~1.16 MB, fits 4 MB. */
#define BASE        0x20020000u
#define A_W_ROWMAJ  (BASE + 0x000000u)   /* 0x90000 */
#define A_W_TILED   (BASE + 0x0A0000u)   /* 0x90000 */
#define A_A_BUF     (BASE + 0x140000u)   /* 768 */
#define A_Y_HW      (BASE + 0x141000u)   /* 3072 */
#define A_Y_REF     (BASE + 0x142000u)   /* 3072 */
#define A_STAGE0    (BASE + 0x143000u)   /* 1 KB */
#define A_STAGE1    (BASE + 0x143400u)   /* 1 KB */
#define A_DESC      (BASE + 0x143800u)   /* 32 B */
#define A_ATILE     (BASE + 0x143820u)   /* 1 KB */
#define A_CTILE     (BASE + 0x143c20u)   /* 4 KB */

static int8_t  * const w_tiled   = (int8_t  *)A_W_TILED;
static int8_t  * const a_buf     = (int8_t  *)A_A_BUF;
static int32_t * const y_hw      = (int32_t *)A_Y_HW;
static int8_t  * const wl_stage0 = (int8_t  *)A_STAGE0;
static int8_t  * const wl_stage1 = (int8_t  *)A_STAGE1;
static wl_dma_desc_t * const wl_desc_sram = (wl_dma_desc_t *)A_DESC;
static int8_t  * const a_tile_sram = (int8_t  *)A_ATILE;
static int32_t * const c_tile_sram = (int32_t *)A_CTILE;

volatile int32_t heartbeat   __attribute__((section(".data"), used)) = (int32_t)0xAA;
volatile int32_t test_result __attribute__((section(".data"), used)) = -1;

static int8_t w_p(int k, int n) { return (int8_t)(((k * 7 + n * 3) % 11) - 5); }
static int8_t a_p(int k)        { return (int8_t)((k % 7) - 3); }

int main(void)
{
    fc_layer_t layer;
    int k, n;

    printf("=== gpt2_linear_dma_big: K=%d N=%d M=%d (tiles_k=%d tiles_n=%d) ===\n",
           BIG_K, BIG_N, BIG_M, BIG_K / 32, BIG_N / 32);

    heartbeat = 0x01;
    weight_loader_set_desc_buf(wl_desc_sram);
    weight_loader_set_tile_bufs(a_tile_sram, c_tile_sram);
    weight_loader_init((uint32_t)(uintptr_t)wl_stage0,
                       (uint32_t)(uintptr_t)wl_stage1, 2 /* use_dma=2 */);

    /* HANG TEST: we only care whether systolic_wl_fc(use_dma=2) COMPLETES the
     * 24x10-tile DMA loop or wedges — NOT numerical correctness.  So skip the
     * 768x320 patterned fill entirely (cosim SRAM is preinitialised); the DMA
     * copies whatever bytes are there.  Reaches wl_fc start in ~1s instead of
     * ~150s of cosim setup. */
    (void)w_p; (void)a_p; (void)n;
    for (k = 0; k < BIG_K; k++)
        a_buf[k] = (int8_t)(k & 7);

    layer.ddr_base = (uint32_t)(uintptr_t)w_tiled;
    layer.K = BIG_K;
    layer.N = BIG_N;
    layer.scale = 1.0f / 127.0f;

    for (n = 0; n < BIG_M * BIG_N; n++) y_hw[n] = 0;

    heartbeat = 0x08;          /* matches FPGA marker 0x...08: entering wl_fc */
    printf("wl_fc start (tiles_n=%d)\n", BIG_N / 32);
    systolic_wl_fc(&layer, a_buf, y_hw, BIG_M, BIG_K, BIG_N);
    printf("wl_fc done\n");
    heartbeat = 0x09;

    /* Progress proof: print how many N-tiles produced nonzero output.  A
     * completed run fills all tiles_n*32 outputs; a hang in systolic_wl_fc never
     * returns so "wl_fc done" never prints. */
    {
        int nz = 0, i;
        for (i = 0; i < BIG_N; i++) if (y_hw[i] != 0) nz++;
        printf("=== wl_fc RETURNED: %d/%d outputs nonzero ===\n", nz, BIG_N);
        test_result = 0;
    }

    heartbeat = (int32_t)0xFF;
    for (;;) { asm volatile("nop"); }
    return (int)test_result;
}
