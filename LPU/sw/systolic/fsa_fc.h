/*
 * fsa_fc.h — fully-connected layer (INT8 x INT8 -> INT32) on the FSA 32x32 INT8 array.
 *
 * Provides what gpt2_layer.h / gpt2_inference.h need from the matmul back end:
 *   fc_layer_t, SYSTOLIC_N, systolic_wl_fc() (alias of fsa_wl_fc()), fsa_pack_tiled().
 *
 * WEIGHT LAYOUT: TRANSPOSED TILES, outer-N / inner-K
 * --------------------------------------------------
 * fc_layer_t.ddr_base points to the weights as 1 KB tiles of FSA_N x FSA_N INT8.
 * Tile (tk, tj) starts at byte offset
 *
 *   (tj * tiles_k + tk) * 1024          where  tiles_k = K / FSA_N
 *
 * and holds the TRANSPOSED block   row n_l, column k_l = W[tk*32 + k_l][tj*32 + n_l]   because the FSA
 * computes C = M x S^T (M moving, S stationary).  Use fsa_pack_tiled() or pack_gpt2_weights.py.
 * The K strip of one N tile is contiguous in memory.
 *
 * DATA PATH (all addresses must be reachable by the FSA DMA: SRAM 0x2000_0000.., DDR4 0xC000_0000..)
 *   weights  DDR4 --DMA--> spad (stationary)       one 1 KB tile per K step
 *   input    CPU copies [M][K] INT8 into SRAM once per M tile, then --DMA--> spad (moving),
 *            rows FSA_N bytes wide at stride K  (no CPU packing)
 *   output   accumulator --DMA--> SRAM C buffer, CPU copies into `output` (DTCM is not DMA-reachable)
 *
 * SEMANTICS: output[m*N + n] is ASSIGNED (not accumulated); callers need not pre-zero it.
 * M is processed in tiles of FSA_N rows.  The DMA always moves FSA_N rows (the input copy in SRAM is followed by
 * stale data for the rows past M); define FSA_FC_PARTIAL_ROW_DMA to move only the valid rows (hangs the FSA).
 */
#pragma once

#include <stdint.h>
#include <stddef.h>

#include "fsa_driver.h"

#define SYSTOLIC_N FSA_N   /* tile edge used by the model code for alignment checks */

/* Callers skip their "zero the accumulator buffer" loops under this macro (output is assigned). */
#ifndef WL_ARRAY_ACCUMULATE
#define WL_ARRAY_ACCUMULATE 1
#endif

typedef struct {
    uint32_t ddr_base;
    int      K;
    int      N;
    float    scale;
} fc_layer_t;

/* ---- SRAM staging buffers (uncached on-chip SRAM, 1 MiB at 0x20000000) -------------------------
 * Keep clear of: logits 0x20000000..0x20031180, debug canaries 0x20050000..0x20051FFF.
 * A buffer holds the input rows of one M tile: FSA_N * K bytes (K <= 4096 -> 128 KiB). */
#ifndef FSA_FC_A_SRAM
#define FSA_FC_A_SRAM   0x20060000u
#endif
#ifndef FSA_FC_A_BYTES
#define FSA_FC_A_BYTES  0x00020000u
#endif
#ifndef FSA_FC_C_SRAM
#define FSA_FC_C_SRAM   0x20080000u   /* FSA_N rows x 128 B = 4 KiB */
#endif
#ifndef FSA_FC_USE_IRQ
#define FSA_FC_USE_IRQ  1             /* 0: poll the state register + result sentinel instead of the PLIC */
#endif
#ifndef FSA_FC_SPINS
#define FSA_FC_SPINS    100000000u
#endif

#define FSA_FC_SENTINEL 0xDEADBEEFu

/* CPU access to the SRAM staging buffers (override on a build machine, see fsa_fc_host_test.c). */
#ifndef FSA_SRAM_PTR
#define FSA_SRAM_PTR(addr) ((volatile void *)(uintptr_t)(addr))
#endif

/* Non-zero after any FSA timeout / bad shape; the layer output is then undefined. */
static volatile int fsa_fc_status = 0;
#define FSA_FC_ERR_SHAPE     1
#define FSA_FC_ERR_TIMEOUT   2
#define FSA_FC_ERR_INPUT_BIG 3

#ifdef WL_PROFILE_SUBSTEP
static inline uint32_t wl__rdc(void) {
    uint32_t c; __asm__ volatile("csrr %0, mcycle" : "=r"(c)); return c;
}
#endif

/* Word copy: plain lw/sw only (newlib memcpy may emit RVV instructions before the vector unit is up). */
static inline void fsa_fc__copy(volatile void *dst, const volatile void *src, size_t n) {
    volatile uint8_t       *d = (volatile uint8_t *)dst;
    const volatile uint8_t *s = (const volatile uint8_t *)src;
    if ((((uintptr_t)d | (uintptr_t)s) & 3u) == 0u) {
        volatile uint32_t       *d4 = (volatile uint32_t *)d;
        const volatile uint32_t *s4 = (const volatile uint32_t *)s;
        size_t w = n >> 2, i;
        for (i = 0; i < w; i++) d4[i] = s4[i];
        d += w << 2; s += w << 2; n &= 3u;
    }
    while (n--) *d++ = *s++;
}

/* Convert row-major W[K][N] INT8 into the transposed-tile layout described above.
 * dst must hold K*N bytes; K and N multiples of FSA_N. */
static inline void fsa_pack_tiled(const int8_t *src, int8_t *dst, int K, int N) {
    int tiles_k = K / FSA_N, tiles_n = N / FSA_N, tj, tk, n_l, k_l;
    for (tj = 0; tj < tiles_n; tj++)
        for (tk = 0; tk < tiles_k; tk++) {
            int8_t *t = dst + (size_t)(tj * tiles_k + tk) * FSA_N * FSA_N;
            for (n_l = 0; n_l < FSA_N; n_l++)
                for (k_l = 0; k_l < FSA_N; k_l++)
                    t[n_l * FSA_N + k_l] = src[(size_t)(tk * FSA_N + k_l) * N + (tj * FSA_N + n_l)];
        }
}

/* One-time setup: PLIC source for the FSA done irq. */
static inline void fsa_fc_init(void) {
#if FSA_FC_USE_IRQ
    fsa_plic_init();
#endif
}

/* output[M][N] = input[M][K] x W[K][N]   (INT32 result, assigned) */
static inline void fsa_wl_fc(const fc_layer_t *layer,
                             const int8_t     *input,
                             int32_t          *output,
                             int M, int K, int N)
{
    const int tiles_k = K / FSA_N;
    const int tiles_n = N / FSA_N;
    const int tiles_m = (M + FSA_N - 1) / FSA_N;
    int ti, tj, r, c;

    if (M < 1 || K < (int)FSA_N || N < (int)FSA_N || (K % FSA_N) || (N % FSA_N)) {
        fsa_fc_status = FSA_FC_ERR_SHAPE;
        return;
    }

    for (ti = 0; ti < tiles_m; ti++) {
        int valid_m = M - ti * (int)FSA_N;
        if (valid_m > (int)FSA_N) valid_m = (int)FSA_N;
        /* DMA row counts must be a multiple of the 8 DMA channels: the SoC simulation (fpga/scripts/
         * run_soc_fsa32_mem_test.sh) hangs for 1 and 5 rows and passes for 32.  So always move FSA_N rows;
         * rows past valid_m hold stale SRAM data, which only affects the unused output rows. */
        const unsigned dma_rows =
#ifdef FSA_FC_PARTIAL_ROW_DMA
            (unsigned)valid_m;     /* diagnostic only: reproduces the RTL hang */
#else
            FSA_N;
#endif

        if ((uint32_t)dma_rows * (uint32_t)K > FSA_FC_A_BYTES) {
            fsa_fc_status = FSA_FC_ERR_INPUT_BIG;
            return;
        }

        /* Stage this M tile's input rows in SRAM; rows keep their natural stride K. */
        fsa_fc__copy(FSA_SRAM_PTR(FSA_FC_A_SRAM),
                     (const volatile void *)(input + (size_t)ti * FSA_N * K),
                     (size_t)valid_m * (size_t)K);

        /* Opt 2 (M == 1): preload A[0..K-1] once into SPAD.
         * Under FSA_V330: Batched Ping-Pong (B=16) + 2/3/4-slot shadow ring-buffer + exact Store C(repeat=batch_n).
         * Under !FSA_V330 (legacy v103): 1 N-tile/Fence + Store C(repeat=8). */
#if FSA_V330
        if (M == 1 && (fsa_v330_a_spad_base((uint32_t)tiles_k) + (uint32_t)tiles_k) <= 192u) {
            const uint32_t k_tiles     = (uint32_t)tiles_k;
            const uint32_t n_tiles_u   = (uint32_t)tiles_n;
            const uint32_t n_slots     = fsa_v330_ring_slots(k_tiles);
            const uint32_t a_spad_base = n_slots * (uint32_t)FSA_N;
            const uint32_t nt_stride   = k_tiles * (uint32_t)(FSA_N * FSA_N);
            const uint32_t bmax        = fsa_v330_batch_max(k_tiles);
            const uint32_t n_batches   = (n_tiles_u + bmax - 1u) / bmax;

            fsa_start();
            (void)fsa_poll_not_done(FSA_FC_SPINS);
            fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, a_spad_base, 1, FSA_FC_A_SRAM,
                           FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, (uint16_t)k_tiles,
                           fsa_sem_bits(1, 0, 0, 1, 0));
            fsa_push_fence(1, 1, 1);
            if (FSA_FC_USE_IRQ) fsa_poll_done();
            else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
                fsa_fc_status = FSA_FC_ERR_TIMEOUT;
                return;
            }

            /* Batch 0: prime BUF0 uninterrupted */
            {
                uint32_t b0_n = (n_tiles_u < bmax) ? n_tiles_u : bmax;
                fsa_v330_launch_batch(layer->ddr_base, k_tiles, a_spad_base,
                                      n_slots, b0_n, FSA_V330_BUF0, FSA_FC_SPINS);
            }

            /* Batches 1..n_batches-1: Fit-in-IQ Ping-Pong (push full batch + STOP first, THEN copy prev!) */
            for (uint32_t b = 1u; b < n_batches; b++) {
                uint32_t cur_base  = b * bmax;
                uint32_t cur_n     = n_tiles_u - cur_base;
                if (cur_n > bmax) cur_n = bmax;
                uint32_t prev_base = (b - 1u) * bmax;
                uint32_t cur_buf   = (b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
                uint32_t prev_buf  = (b & 1u) ? FSA_V330_BUF0 : FSA_V330_BUF1;

                if (FSA_FC_USE_IRQ) fsa_poll_done();
                else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
                    fsa_fc_status = FSA_FC_ERR_TIMEOUT;
                    return;
                }
                fsa_drain_cycles(32u);

                fsa_v330_launch_batch(layer->ddr_base + cur_base * nt_stride,
                                      k_tiles, a_spad_base, n_slots, cur_n, cur_buf, FSA_FC_SPINS);

                for (uint32_t j = 0u; j < bmax; j++) {
                    const volatile int32_t *src = (const volatile int32_t *)FSA_SRAM_PTR(prev_buf + (j << 7));
                    int32_t *o = output + (size_t)(prev_base + j) * FSA_N;
                    for (c = 0; c < (int)FSA_N; c++) o[c] = src[c];
                }
            }

            /* Final batch completion & copy */
            if (FSA_FC_USE_IRQ) fsa_poll_done();
            else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
                fsa_fc_status = FSA_FC_ERR_TIMEOUT;
                return;
            }
            fsa_drain_cycles(32u);
            {
                uint32_t last_b    = n_batches - 1u;
                uint32_t last_base = last_b * bmax;
                uint32_t last_n    = n_tiles_u - last_base;
                uint32_t last_buf  = (last_b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
                for (uint32_t j = 0u; j < last_n; j++) {
                    const volatile int32_t *src = (const volatile int32_t *)FSA_SRAM_PTR(last_buf + (j << 7));
                    int32_t *o = output + (size_t)(last_base + j) * FSA_N;
                    for (c = 0; c < (int)FSA_N; c++) o[c] = src[c];
                }
            }
            continue;
        }
#else
        if (M == 1 && (tiles_k % 8) == 0 && (64 + tiles_k) <= 192) {
            const uint32_t a_spad_base = 64u;
            const unsigned store_rows_m1 = 8u;
            fsa_start();
            (void)fsa_poll_not_done(FSA_FC_SPINS);
            fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, a_spad_base, 1, FSA_FC_A_SRAM,
                           FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, (uint16_t)tiles_k,
                           fsa_sem_bits(1, 0, 0, 1, 0));
            fsa_push_fence(1, 1, 1);
            if (FSA_FC_USE_IRQ) fsa_poll_done();
            else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
                fsa_fc_status = FSA_FC_ERR_TIMEOUT;
                return;
            }

            for (tj = 0; tj < tiles_n; tj++) {
                const uint32_t stat = layer->ddr_base + (uint32_t)tj * (uint32_t)tiles_k * (FSA_N * FSA_N);
                volatile uint32_t *cv = (volatile uint32_t *)FSA_SRAM_PTR(FSA_FC_C_SRAM);

#if !FSA_FC_USE_IRQ
                for (r = 0; r < (int)store_rows_m1 * (int)FSA_N; r++) cv[r] = FSA_FC_SENTINEL;
#endif
                if (fsa_gemm_m1_preloaded(stat, FSA_N * FSA_N, (unsigned)tiles_k, a_spad_base,
                                          FSA_FC_C_SRAM, FSA_I32_ROW_BYTES, store_rows_m1,
                                          FSA_FC_USE_IRQ, FSA_FC_SPINS)) {
                    fsa_fc_status = FSA_FC_ERR_TIMEOUT;
                    return;
                }
#if !FSA_FC_USE_IRQ
                if (fsa_wait_tile_written(cv, store_rows_m1 * FSA_N, FSA_FC_SENTINEL, FSA_FC_SPINS)) {
                    fsa_fc_status = FSA_FC_ERR_TIMEOUT;
                    return;
                }
#endif
                {
                    int32_t *o = output + (size_t)tj * FSA_N;
                    for (c = 0; c < (int)FSA_N; c++) o[c] = (int32_t)cv[c];
                }
            }
            continue;
        }
#endif

        for (tj = 0; tj < tiles_n; tj++) {
            const uint32_t stat = layer->ddr_base + (uint32_t)tj * (uint32_t)tiles_k * (FSA_N * FSA_N);
            volatile uint32_t *cv = (volatile uint32_t *)FSA_SRAM_PTR(FSA_FC_C_SRAM);

#if !FSA_FC_USE_IRQ
            for (r = 0; r < (int)dma_rows * (int)FSA_N; r++) cv[r] = FSA_FC_SENTINEL;
#endif
            if (fsa_gemm_ktiles(stat, FSA_N * FSA_N,
                                FSA_FC_A_SRAM, FSA_N, (uint32_t)K, dma_rows,
                                (unsigned)tiles_k,
                                FSA_FC_C_SRAM, FSA_I32_ROW_BYTES, dma_rows,
                                FSA_FC_USE_IRQ, FSA_FC_SPINS)) {
                fsa_fc_status = FSA_FC_ERR_TIMEOUT;
                return;
            }
#if !FSA_FC_USE_IRQ
            if (fsa_wait_tile_written(cv, dma_rows * FSA_N, FSA_FC_SENTINEL, FSA_FC_SPINS)) {
                fsa_fc_status = FSA_FC_ERR_TIMEOUT;
                return;
            }
#endif
            for (r = 0; r < valid_m; r++) {
                int32_t *o = output + (size_t)(ti * (int)FSA_N + r) * N + (size_t)tj * FSA_N;
                for (c = 0; c < (int)FSA_N; c++) o[c] = (int32_t)cv[r * (int)FSA_N + c];
            }
        }
    }
}

/* Fused M=1 FC + Bias + INT8 Requant with Ping-Pong Store C (0x20080000 / 0x20080400).
 * Overlaps CPU post-processing (bias add + RV32M mulh requant) of N-tile (nt-1)
 * behind FSA execution of N-tile nt. Eliminates intermediate INT32 buffers in DTCM. */
static inline void fsa_wl_fc_rq(const fc_layer_t *fc,
                                const int8_t     *in_i8,
                                int8_t           *out_i8,
                                int M, int K, int N,
                                const int32_t    *bias,
                                int32_t rq_mult, int32_t rq_shift)
{
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t n_tiles = (uint32_t)(N / FSA_N);

    if (M != 1 || K < (int)FSA_N || N < (int)FSA_N ||
        (K % FSA_N) != 0 || (N % FSA_N) != 0 ||
#if FSA_V330
        (fsa_v330_a_spad_base(k_tiles) + k_tiles) > 192u || K > 4096) {
#else
        (k_tiles % 8u) != 0u || (64u + k_tiles) > 192u || K > 4096) {
#endif
        fsa_fc_status = FSA_FC_ERR_SHAPE;
        return;
    }

    fsa_fc__copy(FSA_SRAM_PTR(FSA_FC_A_SRAM), (const volatile void *)in_i8, (size_t)K);

#if FSA_V330
    const uint32_t n_slots     = fsa_v330_ring_slots(k_tiles);
    const uint32_t a_spad_base = n_slots * (uint32_t)FSA_N;
    const uint32_t nt_stride   = k_tiles * (uint32_t)(FSA_N * FSA_N);
    const uint32_t bmax        = fsa_v330_batch_max(k_tiles);
    const uint32_t n_batches   = (n_tiles + bmax - 1u) / bmax;

    fsa_start();
    (void)fsa_poll_not_done(FSA_FC_SPINS);
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, a_spad_base, 1, FSA_FC_A_SRAM,
                   FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, (uint16_t)k_tiles,
                   fsa_sem_bits(1, 0, 0, 1, 0));
    fsa_push_fence(1, 1, 1);
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return;
    }

    {
        uint32_t b0_n = (n_tiles < bmax) ? n_tiles : bmax;
        fsa_v330_launch_batch(fc->ddr_base, k_tiles, a_spad_base,
                              n_slots, b0_n, FSA_V330_BUF0, FSA_FC_SPINS);
    }

    for (uint32_t b = 1u; b < n_batches; b++) {
        uint32_t cur_base  = b * bmax;
        uint32_t cur_n     = n_tiles - cur_base;
        if (cur_n > bmax) cur_n = bmax;
        uint32_t prev_base = (b - 1u) * bmax;
        uint32_t cur_buf   = (b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        uint32_t prev_buf  = (b & 1u) ? FSA_V330_BUF0 : FSA_V330_BUF1;

        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return;
        }
        fsa_drain_cycles(32u);

        fsa_v330_launch_batch(fc->ddr_base + cur_base * nt_stride,
                              k_tiles, a_spad_base, n_slots, cur_n, cur_buf, FSA_FC_SPINS);

        for (uint32_t j = 0u; j < bmax; j++) {
            uint32_t col = (prev_base + j) << 5;
            fsa__post_rq_tile(prev_buf + (j << 7), out_i8 + col,
                              bias ? (bias + col) : NULL, rq_mult, rq_shift);
        }
    }

    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return;
    }
    fsa_drain_cycles(32u);
    {
        uint32_t last_b    = n_batches - 1u;
        uint32_t last_base = last_b * bmax;
        uint32_t last_n    = n_tiles - last_base;
        uint32_t last_buf  = (last_b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        for (uint32_t j = 0u; j < last_n; j++) {
            uint32_t col = (last_base + j) << 5;
            fsa__post_rq_tile(last_buf + (j << 7), out_i8 + col,
                              bias ? (bias + col) : NULL, rq_mult, rq_shift);
        }
    }
#else
    const uint32_t a_spad_base = 64u;
    fsa_start();
    (void)fsa_poll_not_done(FSA_FC_SPINS);
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, a_spad_base, 1, FSA_FC_A_SRAM,
                   FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, (uint16_t)k_tiles,
                   fsa_sem_bits(1, 0, 0, 1, 0));
    fsa_push_fence(1, 1, 1);
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return;
    }

    const uint32_t nt_stride = k_tiles * (uint32_t)(FSA_N * FSA_N);
    fsa__opt2_launch_ntile(fc->ddr_base, k_tiles, FSA_OUT_BUF0);
    for (uint32_t nt = 1u; nt < n_tiles; nt++) {
        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return;
        }
        fsa_drain_cycles(32u);
        uint32_t cur_buf  = FSA_OUT_BUF0 + ((nt & 1u) << 10);
        uint32_t prev_buf = FSA_OUT_BUF0 + (((nt - 1u) & 1u) << 10);
        fsa__opt2_launch_ntile(fc->ddr_base + nt * nt_stride, k_tiles, cur_buf);
        uint32_t col = (nt - 1u) << 5;
        fsa__post_rq_tile(prev_buf, out_i8 + col, bias ? (bias + col) : NULL,
                          rq_mult, rq_shift);
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return;
    }
    fsa_drain_cycles(32u);
    {
        uint32_t last     = n_tiles - 1u;
        uint32_t last_buf = FSA_OUT_BUF0 + ((last & 1u) << 10);
        uint32_t col      = last << 5;
        fsa__post_rq_tile(last_buf, out_i8 + col, bias ? (bias + col) : NULL,
                          rq_mult, rq_shift);
    }
#endif
}

/* Unroll x4 SRAM argmax helper (exact tie-breaking: strictly greater, lowest index wins). */
static inline void fsa__argmax_tile_u4(
    const volatile int32_t *c_row, int col, int lim,
    int32_t *best_io, int *best_tok_io)
{
    int32_t best = *best_io;
    int best_tok = *best_tok_io;
    int c = 0;
    for (; c + 4 <= lim; c += 4) {
        int32_t v0 = c_row[c + 0];
        int32_t v1 = c_row[c + 1];
        int32_t v2 = c_row[c + 2];
        int32_t v3 = c_row[c + 3];
        if (v0 > best) { best = v0; best_tok = col + c + 0; }
        if (v1 > best) { best = v1; best_tok = col + c + 1; }
        if (v2 > best) { best = v2; best_tok = col + c + 2; }
        if (v3 > best) { best = v3; best_tok = col + c + 3; }
    }
    for (; c < lim; c++) {
        int32_t v = c_row[c];
        if (v > best) { best = v; best_tok = col + c; }
    }
    *best_io     = best;
    *best_tok_io = best_tok;
}

/* Fused M=1 LM-head + greedy argmax with Ping-Pong Store C (0x20080000 / 0x20080800).
 * Hides logit readback + argmax of previous batch behind FSA execution of current batch.
 * Returns best token id in [0, real_vocab), or -1 on error (fsa_fc_status set). */
static inline int fsa_wl_fc_argmax(const fc_layer_t *layer,
                                   const int8_t     *input,
                                   int K, int N, int real_vocab)
{
    const int tiles_k = K / FSA_N;
    const int tiles_n = N / FSA_N;
    const int RV = (real_vocab > 0 && real_vocab <= N) ? real_vocab : N;
    int c;
    int best_tok = 0;
    int32_t best = (int32_t)0x80000000; /* INT32_MIN */

    if (K < (int)FSA_N || N < (int)FSA_N || (K % FSA_N) || (N % FSA_N)) {
        fsa_fc_status = FSA_FC_ERR_SHAPE;
        return -1;
    }
    if ((uint32_t)FSA_N * (uint32_t)K > FSA_FC_A_BYTES) {
        fsa_fc_status = FSA_FC_ERR_INPUT_BIG;
        return -1;
    }

    fsa_fc__copy(FSA_SRAM_PTR(FSA_FC_A_SRAM), (const volatile void *)input, (size_t)K);

#if FSA_V330
    if ((fsa_v330_a_spad_base((uint32_t)tiles_k) + (uint32_t)tiles_k) <= 192u) {
        const uint32_t k_tiles      = (uint32_t)tiles_k;
        const uint32_t n_slots      = fsa_v330_ring_slots(k_tiles);
        const uint32_t a_spad_base  = n_slots * (uint32_t)FSA_N;
        const uint32_t active_tiles = (uint32_t)((RV + (int)FSA_N - 1) / (int)FSA_N);
        const uint32_t nt_stride    = k_tiles * (uint32_t)(FSA_N * FSA_N);
        const uint32_t bmax         = fsa_v330_batch_max(k_tiles);
        const uint32_t n_batches    = (active_tiles + bmax - 1u) / bmax;

        if (active_tiles == 0u) return 0;

        fsa_start();
        (void)fsa_poll_not_done(FSA_FC_SPINS);
        fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, a_spad_base, 1, FSA_FC_A_SRAM,
                       FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, (uint16_t)k_tiles,
                       fsa_sem_bits(1, 0, 0, 1, 0));
        fsa_push_fence(1, 1, 1);
        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return -1;
        }

        /* Batch 0: prime BUF0 uninterrupted */
        {
            uint32_t b0_n = (active_tiles < bmax) ? active_tiles : bmax;
            fsa_v330_launch_batch(layer->ddr_base, k_tiles, a_spad_base,
                                  n_slots, b0_n, FSA_V330_BUF0, FSA_FC_SPINS);
        }

        /* Batches 1..n_batches-1: Fit-in-IQ Ping-Pong (push full cur batch + STOP FIRST, THEN argmax prev!) */
        for (uint32_t b = 1u; b < n_batches; b++) {
            uint32_t cur_base  = b * bmax;
            uint32_t cur_n     = active_tiles - cur_base;
            if (cur_n > bmax) cur_n = bmax;
            uint32_t prev_base = (b - 1u) * bmax;
            uint32_t cur_buf   = (b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
            uint32_t prev_buf  = (b & 1u) ? FSA_V330_BUF0 : FSA_V330_BUF1;

            if (FSA_FC_USE_IRQ) fsa_poll_done();
            else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
                fsa_fc_status = FSA_FC_ERR_TIMEOUT;
                return -1;
            }
            fsa_drain_cycles(32u);

            fsa_v330_launch_batch(layer->ddr_base + cur_base * nt_stride,
                                  k_tiles, a_spad_base, n_slots, cur_n, cur_buf, FSA_FC_SPINS);

            /* All prev tiles (b < n_batches) are strictly before the last tile -> full 32 elements each */
            for (uint32_t j = 0u; j < bmax; j++) {
                const volatile int32_t *c_row = (const volatile int32_t *)FSA_SRAM_PTR(prev_buf + (j << 7));
                int col = (int)((prev_base + j) << 5);
                int lim = RV - col;
                if (lim > (int)FSA_N) lim = (int)FSA_N;
                fsa__argmax_tile_u4(c_row, col, lim, &best, &best_tok);
            }
        }

        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return -1;
        }
        fsa_drain_cycles(32u);
        {
            uint32_t last_b    = n_batches - 1u;
            uint32_t last_base = last_b * bmax;
            uint32_t last_n    = active_tiles - last_base;
            uint32_t last_buf  = (last_b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
            for (uint32_t j = 0u; j < last_n; j++) {
                const volatile int32_t *c_row = (const volatile int32_t *)FSA_SRAM_PTR(last_buf + (j << 7));
                int col = (int)((last_base + j) << 5);
                int lim = RV - col;
                if (lim > (int)FSA_N) lim = (int)FSA_N;
                fsa__argmax_tile_u4(c_row, col, lim, &best, &best_tok);
            }
        }
        return best_tok;
    }
#else
    if ((tiles_k % 8) == 0 && (64 + tiles_k) <= 192) {
        const uint32_t a_spad_base  = 64u;
        const uint32_t active_tiles = (uint32_t)((RV + (int)FSA_N - 1) / (int)FSA_N);
        const uint32_t nt_stride    = (uint32_t)tiles_k * (uint32_t)(FSA_N * FSA_N);

        if (active_tiles == 0u) return 0;

        fsa_start();
        (void)fsa_poll_not_done(FSA_FC_SPINS);
        fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, a_spad_base, 1, FSA_FC_A_SRAM,
                       FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, (uint16_t)tiles_k,
                       fsa_sem_bits(1, 0, 0, 1, 0));
        fsa_push_fence(1, 1, 1);
        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return -1;
        }

        fsa__opt2_launch_ntile(layer->ddr_base, (uint32_t)tiles_k, FSA_OUT_BUF0);
        for (uint32_t nt = 1u; nt < active_tiles; nt++) {
            if (FSA_FC_USE_IRQ) fsa_poll_done();
            else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
                fsa_fc_status = FSA_FC_ERR_TIMEOUT;
                return -1;
            }
            fsa_drain_cycles(32u);
            uint32_t cur_buf  = FSA_OUT_BUF0 + ((nt & 1u) << 10);
            uint32_t prev_buf = FSA_OUT_BUF0 + (((nt - 1u) & 1u) << 10);
            fsa__opt2_launch_ntile(layer->ddr_base + nt * nt_stride, (uint32_t)tiles_k, cur_buf);

            const volatile int32_t *c_row0 = (const volatile int32_t *)FSA_SRAM_PTR(prev_buf);
            int col = (int)((nt - 1u) << 5);
            int lim = RV - col;
            if (lim > (int)FSA_N) lim = (int)FSA_N;
            for (c = 0; c < lim; c++) {
                int32_t v = c_row0[c];
                if (v > best) { best = v; best_tok = col + c; }
            }
        }
        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return -1;
        }
        fsa_drain_cycles(32u);
        {
            uint32_t last = active_tiles - 1u;
            uint32_t last_buf = FSA_OUT_BUF0 + ((last & 1u) << 10);
            const volatile int32_t *c_row0 = (const volatile int32_t *)FSA_SRAM_PTR(last_buf);
            int col = (int)(last << 5);
            int lim = RV - col;
            if (lim > (int)FSA_N) lim = (int)FSA_N;
            for (c = 0; c < lim; c++) {
                int32_t v = c_row0[c];
                if (v > best) { best = v; best_tok = col + c; }
            }
        }
        return best_tok;
    }
#endif

    /* Fallback when K/32 is not divisible by 8 or exceeds 128 tiles */
    for (int tj = 0; tj < tiles_n; tj++) {
        int col_base = tj * (int)FSA_N;
        int lim = RV - col_base;
        const uint32_t stat = layer->ddr_base + (uint32_t)tj * (uint32_t)tiles_k * (FSA_N * FSA_N);
        volatile uint32_t *cv = (volatile uint32_t *)FSA_SRAM_PTR(FSA_FC_C_SRAM);
        volatile int32_t  *c_row0 = (volatile int32_t *)cv;
        if (lim <= 0) break;
        if (lim > (int)FSA_N) lim = (int)FSA_N;

#if !FSA_FC_USE_IRQ
        {
            int r;
            for (r = 0; r < (int)FSA_N * (int)FSA_N; r++) cv[r] = FSA_FC_SENTINEL;
        }
#endif
        if (fsa_gemm_ktiles(stat, FSA_N * FSA_N,
                            FSA_FC_A_SRAM, FSA_N, (uint32_t)K, FSA_N,
                            (unsigned)tiles_k,
                            FSA_FC_C_SRAM, FSA_I32_ROW_BYTES, FSA_N,
                            FSA_FC_USE_IRQ, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return -1;
        }
#if !FSA_FC_USE_IRQ
        if (fsa_wait_tile_written(cv, FSA_N * FSA_N, FSA_FC_SENTINEL, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return -1;
        }
#endif
        for (c = 0; c < lim; c++) {
            int32_t v = c_row0[c];
            if (v > best) { best = v; best_tok = col_base + c; }
        }
    }
    return best_tok;
}

/* Name the model code (gpt2_layer.h, gpt2_inference.h) calls. */
#define systolic_wl_fc fsa_wl_fc
