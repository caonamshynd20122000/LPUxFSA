#include <stdio.h>  /* for printf in DMA spin diagnostic — safe in all variants */

/*
 * weight_loader.h — Double-buffered weight tile streaming for the LPU
 *                   32×32 INT8 systolic array.
 *
 * PROBLEM SOLVED
 * --------------
 * systolic_fc_int8() assumes all weight data is already in CPU-accessible
 * memory (DTCM/SRAM).  For full GPT-2 inference where K=768, N=768, the
 * weight tensor per layer is 576 KiB — too large for DTCM and must live in
 * DDR4 (0x80000000+).  Without pipelining, the CPU stalls loading each 1 KB
 * tile sequentially before every compute invocation.
 *
 * This header solves the problem with a double-buffered DMA pipeline:
 *   DMA prefetches tile (tj, tk+1) from DDR→SRAM concurrently with the
 *   systolic array computing tile (tj, tk).  When both finish, the roles swap
 *   (ping-pong).  On hardware the 1024-byte DMA transfer (~256 DDR beats)
 *   completes in well under the ~2692 cycles needed for load+compute+read,
 *   so the DDR→SRAM latency is fully hidden.
 *
 * WEIGHT LAYOUT: TILED FORMAT
 * ----------------------------
 * fc_layer_t.ddr_base must point to weights in "outer-N, inner-K" TILED
 * layout.  Tile (tk, tj) starts at byte offset:
 *
 *   (tj * tiles_k + tk) * 1024      where  tiles_k = K/32
 *
 * Each tile is 32×32 INT8 row-major = 1024 bytes.
 * Use wl_pack_tiled() to convert from standard row-major B[K][N] to this
 * layout before passing to systolic_wl_fc().
 *
 * DMA PATH vs MEMCPY FALLBACK
 * ----------------------------
 * Pass use_dma=2 to weight_loader_init() on real hardware for the full DMA
 * pipeline (DDR→SRAM→WEIGHT_BUF, DTCM→INPUT_BUF, OUTPUT_BUF→DTCM via DMA).
 * Pass use_dma=1 for DDR→SRAM DMA only (CPU writes WEIGHT_BUF/INPUT_BUF).
 * Pass use_dma=0 in simulation (no real DDR4/DMA) or for bring-up — the same
 * double-buffered loop runs, but transfers are synchronous word-copy.
 *
 * NOTE ON WORD-COPY vs memcpy
 * ----------------------------
 * newlib's memcpy on -march=rv32imf_zve32x_zicsr_zifencei may emit RVV
 * vector instructions (vle8.v / vse8.v) that fault when the vector unit is
 * not yet initialised.  wl__copy_words() uses plain scalar lw/sw and is safe
 * for both bring-up and production use.
 *
 * HARDWARE CONSTRAINTS
 * --------------------
 * use_dma=2 requires CrossbarConfig to include "systolic" and "weight_sram" in
 * the DMA connections list (both added; see CrossbarConfig.scala line 124).
 *
 * Phase A: weight transfers target WEIGHT_SRAM (0x31000000, WeightSramFetcher)
 * rather than WEIGHT_BUF.  The per-N-tile outer loop now issues one K-strip DMA
 * (tiles_k * 1024 bytes) before the inner K/M-tile loops.  Inside those loops
 * only a systolic_set_weight_tile(tk) MMIO write selects the active tile —
 * no per-tile weight data movement at all.  The double-buffer ping-pong for
 * weight prefetch is therefore replaced by a single bulk K-strip fill.
 *
 * DMA descriptor poll: desc.poll_addr/poll_mask/poll_value let the DMA engine
 * hardware-wait for a memory-mapped condition before starting a transfer.
 * Used here to wait for STATUS.done=1 before OUTPUT_BUF readback.
 *
 * DMA registers (base 0x40050000):
 *   CTRL     +0x00  [0]=enable [1]=start (write-1-set, self-clear)
 *   STATUS   +0x04  [0]=busy [1]=done [2]=error [7:4]=error_code
 *   DESC_ADDR+0x08  address of first descriptor (must be in SRAM/DDR)
 *
 * DMA descriptor: 32-byte aligned, 8 × uint32_t fields (see wl_dma_desc_t).
 *
 * CROSS-PLATFORM
 * --------------
 * Compiles clean on both bare-metal RISC-V and host gcc/clang (for unit
 * tests run via the Verilator simulator).
 *
 * COMPILE CHECKS
 * --------------
 *   Host:
 *     gcc -std=c99 -Wall -Wextra -c -x c /dev/null \
 *         -include sw/systolic/weight_loader.h -o /dev/null
 *
 *   RISC-V:
 *     riscv32-unknown-elf-gcc -std=c99 -Wall \
 *         -march=rv32imf_zve32x_zicsr_zifencei \
 *         -c -x c /dev/null -include sw/systolic/weight_loader.h -o /dev/null
 */

#pragma once

#include <stdint.h>
#include <stddef.h>   /* size_t */

#include "systolic_driver.h"

/* =========================================================================
 * DMA register map  (base 0x40050000 — from CrossbarConfig / dma.md)
 * ========================================================================= */

#define WL_DMA_BASE          UINT32_C(0x40050000)
#define WL_DMA_CTRL         (WL_DMA_BASE + 0x00u)
#define WL_DMA_STATUS       (WL_DMA_BASE + 0x04u)
#define WL_DMA_DESC_ADDR    (WL_DMA_BASE + 0x08u)

#define WL_DMA_CTRL_ENABLE  (1u << 0)
#define WL_DMA_CTRL_START   (1u << 1)
#define WL_DMA_STATUS_BUSY  (1u << 0)
#define WL_DMA_STATUS_DONE  (1u << 1)
#define WL_DMA_STATUS_ERR   (1u << 2)

/* =========================================================================
 * wl_dma_desc_t — DMA transfer descriptor
 *
 * Matches the DmaEngine.scala hardware format exactly.
 * Must be 32-byte aligned and placed in SRAM (0x20000000+) or DDR.
 * wl__desc below is declared static with aligned(32) to satisfy both.
 *
 * len_flags field:
 *   [23: 0]  xfer_len     — transfer length in bytes
 *   [26:24]  beat_width   — log2(beat bytes): 2 = 4-byte beats
 *   [27]     src_fixed    — source address does not increment
 *   [28]     dst_fixed    — destination address does not increment
 *   [31:29]  reserved
 * ========================================================================= */

typedef struct {
    uint32_t src_addr;
    uint32_t dst_addr;
    uint32_t len_flags;
    uint32_t next_desc;   /* 0 = end of chain */
    uint32_t poll_addr;   /* 0 = no flow-control polling */
    uint32_t poll_mask;
    uint32_t poll_value;
    uint32_t _reserved;
} __attribute__((packed, aligned(32))) wl_dma_desc_t;

/* =========================================================================
 * fc_layer_t — fully-connected layer descriptor
 *
 * ddr_base  DDR4 (or SRAM) address of the weight tensor in TILED layout.
 *           Tile (tk, tj) at: ddr_base + (tj * (K/32) + tk) * 1024.
 *           Use wl_pack_tiled() to convert from row-major B[K][N].
 * K         Accumulation depth — rows of weight matrix; multiple of 32.
 * N         Output width       — cols of weight matrix; multiple of 32.
 * scale     Dequant factor: fp32_output = int32_accum * scale.
 * ========================================================================= */

typedef struct {
    uint32_t ddr_base;
    int      K;
    int      N;
    float    scale;
} fc_layer_t;

/* =========================================================================
 * Internal state (file-scope static — one instance per compilation unit)
 * ========================================================================= */

static wl_dma_desc_t  wl__desc_default_ __attribute__((aligned(32)));
static wl_dma_desc_t *wl__desc_buf = &wl__desc_default_;

/* Descriptor-chain array for the WL_DMA_DIRECT_OUTPUT batched (M>1) drain.
 * The DmaEngine walks a linked list via each descriptor's next_desc field
 * (sequential or pipelined path re-fetches at next_desc when != 0, ending
 * the chain — and asserting DONE — only when next_desc == 0). One start +
 * one wait then drains up to SYSTOLIC_N N-strided output rows. Each entry
 * is a full 32-byte descriptor; the engine fetches it as two 16-byte reads
 * at desc_addr and desc_addr+16, so the array (like wl__desc_buf) must be
 * 32-byte aligned and DMA-reachable. The default static lives in DTCM,
 * unreachable by the DMA master on FPGA/cosim — point it at SRAM via
 * weight_loader_set_desc_chain_buf() on those paths (same as
 * weight_loader_set_desc_buf for wl__desc_buf). */
static wl_dma_desc_t  wl__desc_chain_default_[SYSTOLIC_N] __attribute__((aligned(32)));
static wl_dma_desc_t *wl__desc_chain = &wl__desc_chain_default_[0];

static uint32_t       wl__stage[2];
static int            wl__use_dma;
static int            wl__use_irq;   /* 1 = systolic_start_with_irq + systolic_wait_irq */

/* Phase-A weight-DMA burst size, in 32x32 tiles per DMA transaction. Default 1 =
 * v84-safe (1 KB/transfer). Raise (e.g. 4, 8, 24) on v87 to amortize per-DMA
 * overhead — see wl__fill_weight_sram (use_dma=2). A K-strip of `tiles` issues
 * ceil(tiles / WL_WEIGHT_DMA_CHUNK_TILES) DMAs instead of `tiles`. Validate on HW
 * before raising the default — too large may re-trigger the v84 MIG read hang. */
#ifndef WL_WEIGHT_DMA_CHUNK_TILES
#define WL_WEIGHT_DMA_CHUNK_TILES 1
#endif

/* Optional SRAM-resident tile buffers for use_dma=2 cosim.
 *
 * On FPGA, DTCM is DMA-accessible, so stack-allocated a_tile/c_tile work fine.
 * In cosim, the DMA TLM master port cannot reach CPU-internal DTCM.  Call
 * weight_loader_set_tile_bufs() with SRAM-resident pointers before invoking
 * systolic_wl_fc() so the DMA source/destination addresses are reachable.
 * NULL (default) means use stack-allocated buffers (FPGA path).
 */
static int8_t  *wl__a_tile_sram = (int8_t  *)0;  /* 1 KB: DMA src for Phase B */
static int32_t *wl__c_tile_sram = (int32_t *)0;  /* 4 KB: DMA dst for Phase C */
/* R3 resident-input: optional persistent buffer holding the WHOLE packed input
 * (all K-tiles) for M=1. When set, systolic_wl_fc packs the input ONCE per call
 * instead of re-packing every K-tile for every N-tile (pack depends on tk, not
 * tj). loadB then DMAs a_all + tk*32. Must be DMA-reachable (SRAM) on FPGA, and
 * >= ceil(K/32)*32 bytes (max K=3072 -> 3072 B). NULL = per-tile pack (no hoist). */
static int8_t  *wl__a_all_sram  = (int8_t  *)0;

/* =========================================================================
 * wl__copy_words — scalar word-copy, avoids newlib memcpy vector path
 *
 * Copies `bytes` bytes (must be a multiple of 4) from src to dst using
 * plain lw/sw instructions.  Both pointers must be 4-byte aligned.
 * ========================================================================= */

static inline void wl__copy_words(void *dst, const void *src, uint32_t bytes)
{
    uint32_t       *d = (uint32_t *)dst;
    const uint32_t *s = (const uint32_t *)src;
    uint32_t        n = bytes >> 2;   /* bytes / 4 */
    uint32_t        i;
    for (i = 0; i < n; i++) {
        d[i] = s[i];
    }
}

/* =========================================================================
 * weight_loader_init
 *
 * Must be called once before any weight_tile_prefetch() / systolic_wl_fc().
 *
 * @param sram_stage_0  Address of ping-pong staging buffer 0 (≥ 1024 B,
 *                      4-byte aligned).
 * @param sram_stage_1  Address of ping-pong staging buffer 1 (≥ 1024 B,
 *                      4-byte aligned).
 * @param use_dma       2 = full DMA pipeline: DDR→WEIGHT_SRAM (K-strip),
 *                          DTCM→INPUT_BUF, OUTPUT_BUF→DTCM (real HW only).
 *                      1 = DMA for DDR→staging only; CPU fills WEIGHT_SRAM
 *                          and writes INPUT_BUF (partial HW / bring-up).
 *                      0 = scalar word-copy fallback (simulation / bring-up).
 * ========================================================================= */

static inline void weight_loader_init(uint32_t sram_stage_0,
                                       uint32_t sram_stage_1,
                                       int use_dma)
{
    wl__stage[0] = sram_stage_0;
    wl__stage[1] = sram_stage_1;
    wl__use_dma  = use_dma;

    /* Zero the descriptor template */
    wl__desc_buf->src_addr   = 0u;
    wl__desc_buf->dst_addr   = 0u;
    wl__desc_buf->len_flags  = 0u;
    wl__desc_buf->next_desc  = 0u;
    wl__desc_buf->poll_addr  = 0u;
    wl__desc_buf->poll_mask  = 0u;
    wl__desc_buf->poll_value = 0u;
    wl__desc_buf->_reserved  = 0u;
    wl__use_irq = 0;
}

/*
 * weight_loader_enable_irq() — opt in to PLIC interrupt-driven tile completion.
 *
 * Call after weight_loader_init() and after systolic_plic_init() has been
 * called once at startup.  When enabled, systolic_wl_fc() uses
 * systolic_start_with_irq() + systolic_wait_irq() instead of the polling
 * loop.  Has no effect when use_dma=2 (DMA already handles completion).
 */
static inline void weight_loader_enable_irq(void) {
    wl__use_irq = 1;
}

/*
 * weight_loader_set_desc_buf — redirect DMA descriptor to a caller-provided
 * buffer.  Must be 32-byte aligned.  Use when the default static descriptor
 * (DTCM) is unreachable by the DMA master — e.g. in cosim where the DMA TLM
 * master port cannot access CPU-internal DTCM.  Pass NULL to restore default.
 */
static inline void weight_loader_set_desc_buf(wl_dma_desc_t *buf) {
    wl__desc_buf = (buf != (wl_dma_desc_t *)0) ? buf : &wl__desc_default_;
}

/*
 * weight_loader_set_desc_chain_buf — redirect the WL_DMA_DIRECT_OUTPUT batched
 * (M>1) drain's descriptor-chain array to a caller-provided buffer.  Must be
 * 32-byte aligned and hold SYSTOLIC_N (=32) wl_dma_desc_t entries (1024 B).
 * Required wherever the default static (DTCM) is unreachable by the DMA master
 * — e.g. cosim, or the FPGA batched path.  Pass NULL to restore the default
 * static.  Only consulted when -DWL_DMA_DIRECT_OUTPUT is built and rows>1.
 */
static inline void weight_loader_set_desc_chain_buf(wl_dma_desc_t *buf) {
    wl__desc_chain = (buf != (wl_dma_desc_t *)0) ? buf : &wl__desc_chain_default_[0];
}

/*
 * weight_loader_set_tile_bufs — redirect DMA tile buffers to caller-provided
 * SRAM-resident memory.  Required in cosim where the DMA TLM master cannot
 * reach CPU-internal DTCM (where stack-allocated a_tile/c_tile would live).
 * Pass NULL for either argument to restore the default stack-allocated path.
 *
 * @param a_buf  ≥ 1024-byte buffer (SYSTOLIC_N × SYSTOLIC_N INT8), 4-byte aligned.
 *               Used as DMA source for Phase B (input tile → IFMAP_SRAM).
 * @param c_buf  ≥ 4096-byte buffer (SYSTOLIC_N × SYSTOLIC_N INT32), 4-byte aligned.
 *               Used as DMA destination for Phase C (OUTPUT_SRAM → result tile).
 */
static inline void weight_loader_set_tile_bufs(int8_t *a_buf, int32_t *c_buf) {
    wl__a_tile_sram = a_buf;
    wl__c_tile_sram = c_buf;
}

/* R3 resident-input: register the persistent whole-input pack buffer (a_all).
 * Pass a DMA-reachable (SRAM) buffer >= ceil(K_max/32)*32 bytes to enable the
 * pack hoist for M=1; NULL restores per-tile packing. See wl__a_all_sram. */
static inline void weight_loader_set_aall_buf(int8_t *a_all_buf) {
    wl__a_all_sram = a_all_buf;
}

/* =========================================================================
 * weight_tile_prefetch
 *
 * Initiate a transfer of `bytes` bytes from `src_addr` to `sram_dst`.
 * Both addresses must be 4-byte aligned.  `bytes` must be a multiple of 4.
 *
 * DMA path  : Programs the descriptor and asserts CTRL.start.  Returns
 *             immediately — transfer runs in hardware background.
 *             Call weight_tile_wait() before reading sram_dst.
 *
 * Scalar path : Executes wl__copy_words() synchronously (blocking).
 *               weight_tile_wait() is then a no-op.
 *
 * PRECONDITION: previous DMA transfer (if any) must be complete.
 * ========================================================================= */

static inline void weight_tile_prefetch(uint32_t src_addr,
                                         uint32_t sram_dst,
                                         uint32_t bytes)
{
    if (wl__use_dma) {
        /* 4-byte beats: beat_width field = 2 → bits [26:24] = 0x02 */
        wl__desc_buf->src_addr  = src_addr;
        wl__desc_buf->dst_addr  = sram_dst;
        wl__desc_buf->len_flags = (bytes & 0x00FFFFFFu) | (2u << 24);
        wl__desc_buf->next_desc = 0u;
        wl__desc_buf->poll_addr = 0u;

        mmio_write32(WL_DMA_DESC_ADDR, (uint32_t)(uintptr_t)wl__desc_buf);
        mmio_write32(WL_DMA_CTRL, WL_DMA_CTRL_ENABLE | WL_DMA_CTRL_START);
        /* Returns immediately — DMA runs concurrently with caller */
    } else {
        wl__copy_words((void *)(uintptr_t)sram_dst,
                       (const void *)(uintptr_t)src_addr,
                       bytes);
    }
}

/* =========================================================================
 * weight_tile_wait
 *
 * Block until the current DMA transfer completes.
 * Scalar fallback: no-op (transfer already done).
 *
 * Does NOT W1C-clear the done bit — the next start automatically overwrites
 * the DMA state.  If an error is detected, execution halts via an infinite
 * loop (visible in waveform as a stall at this PC; replace with error handler
 * as needed).
 * ========================================================================= */

/* FPGA timing-margin knob: busy-loop after each completed DMA to add spacing
 * between back-to-back DMA/systolic operations.  On v84 (incomplete setup-timing
 * closure) sustained DMA traffic glitches after ~8 tiles; extra spacing makes it
 * reliable.  Default 0 → no effect on cosim/other tests; the v84 payload sets it. */
#ifndef WL_DMA_SETTLE_CYCLES
#define WL_DMA_SETTLE_CYCLES 0u
#endif

/* Spin-diagnostic print cadence: print STATUS/CUR_DESC/XFER_REMAIN every
 * (mask+1) polls.  Default 0xFFFFF (~1M, near-silent for fast HW).  Cosim/debug
 * builds define WL_SPIN_PRINT_MASK to a small value (e.g. 0xFFF) so a stalled
 * DMA is visible within seconds instead of millions of polls. */
#ifndef WL_SPIN_PRINT_MASK
#define WL_SPIN_PRINT_MASK 0xFFFFFu
#endif

static inline void weight_tile_wait(void)
{
    if (wl__use_dma) {
        uint32_t status;
        /* Spin-count diagnostic (v57): every 1M reads, print STATUS, CUR_DESC,
         * XFER_REMAIN.  These reveal where the DMA is stuck:
         *   CUR_DESC stuck at descriptor base → hung at sFetchDesc0/1 (descriptor
         *     read failing — likely SRAM access from DMA's TLUL master broken)
         *   CUR_DESC valid, XFER_REMAIN at initial value → hung at sXferReadReq
         *     (source SRAM read failing) or first sXferWriteReq (weight_sram
         *     write hangs)
         *   CUR_DESC valid, XFER_REMAIN decreasing → DMA progressing; weight_sram
         *     writes work but maybe not completing
         *   CUR_DESC valid, XFER_REMAIN=0 → done; bug is in DONE assertion
         */
        unsigned long spin = 0;
        do {
            status = mmio_read32(WL_DMA_STATUS);
            if ((++spin & WL_SPIN_PRINT_MASK) == 0u) {
                uint32_t cur_desc    = mmio_read32(WL_DMA_BASE + 0x0Cu);
                uint32_t xfer_remain = mmio_read32(WL_DMA_BASE + 0x10u);
                printf("[DMA spin=%lu STATUS=0x%08x CUR_DESC=0x%08x XFER_REMAIN=0x%08x]\n",
                       spin, (unsigned)status, (unsigned)cur_desc, (unsigned)xfer_remain);
#ifdef WL_DMA_STALL_DUMP
                /* On a stuck DMA, snapshot its CSRs + the hung descriptor's
                 * src/dst to DTCM so a debug-host can read WHERE it hung without
                 * touching the (wedged) DMA CSR via JTAG.  WL_DMA_STALL_DUMP =
                 * base DTCM addr (6 words). src/dst identify the DMA type:
                 *   src 0xC.. = DDR4 K-strip fill; dst 0x32.. = input load;
                 *   src 0x33.. = result drain. */
                if (spin >= 0x300000u) {
                    volatile uint32_t *d = (volatile uint32_t *)(WL_DMA_STALL_DUMP);
                    d[0] = 0x444D4153u;            /* 'DMAS' */
                    d[1] = status;
                    d[2] = cur_desc;
                    d[3] = xfer_remain;
                    d[4] = wl__desc_buf->src_addr;
                    d[5] = wl__desc_buf->dst_addr;
                }
#endif
            }
        } while (!(status & WL_DMA_STATUS_DONE));

        /* Spin forever on DMA error — makes the issue visible in simulation */
        if (status & WL_DMA_STATUS_ERR) {
            for (;;) { (void)mmio_read32(WL_DMA_STATUS); }
        }

#if WL_DMA_SETTLE_CYCLES > 0u
        /* Settle delay (FPGA timing margin) — see WL_DMA_SETTLE_CYCLES. */
        for (volatile uint32_t s = 0; s < (uint32_t)(WL_DMA_SETTLE_CYCLES); ++s) {
        }
#endif
    }
}

/* =========================================================================
 * wl_pack_tiled  — convert row-major B[K][N] to tiled layout
 *
 * Call once (host-side or in init) before passing ddr_base to fc_layer_t.
 *
 * @param src  Source: B[K][N] INT8 row-major (B[k*N + n])
 * @param dst  Destination: tiled layout buffer, K*N bytes
 * @param K    Accumulation depth (multiple of 32)
 * @param N    Output width (multiple of 32)
 *
 * Output layout:
 *   tile(tk, tj) at dst[(tj * tiles_k + tk) * 1024]
 *   where tiles_k = K/32, each tile is 32×32 row-major INT8.
 * ========================================================================= */

static inline void wl_pack_tiled(const int8_t *src, int8_t *dst, int K, int N)
{
    int tiles_k = K / SYSTOLIC_N;
    int tiles_n = N / SYSTOLIC_N;
    int tj, tk, ki, ni;

    for (tj = 0; tj < tiles_n; tj++) {
        for (tk = 0; tk < tiles_k; tk++) {
            int8_t *tile_dst = dst +
                (tj * tiles_k + tk) * SYSTOLIC_N * SYSTOLIC_N;
            for (ki = 0; ki < SYSTOLIC_N; ki++) {
                for (ni = 0; ni < SYSTOLIC_N; ni++) {
                    tile_dst[ki * SYSTOLIC_N + ni] =
                        src[(tk * SYSTOLIC_N + ki) * N + (tj * SYSTOLIC_N + ni)];
                }
            }
        }
    }
}

/* =========================================================================
 * Internal: pack one 32×32 input tile from A[M][K] row-major.
 *
 * M=1 (GPT-2 token inference):
 *   Broadcast A[0][kk..kk+31] across all 32 INPUT_BUF rows so that
 *   c_tile[row][n] == c_tile[0][n] for all rows.  Only row 0 is consumed.
 *
 * M>1 (batch inference):
 *   Copy 32-row slice A[ti*32..ti*32+31][kk..kk+31]; zero-pad if row >= M.
 * ========================================================================= */

static inline void wl__pack_input(const int8_t *a, int8_t *a_tile,
                                   int M, int K,
                                   int ti, int tk)
{
    int mi, ki;
    int kk = tk * SYSTOLIC_N;
    int ii = ti * SYSTOLIC_N;
    (void)K; /* used only via kk = tk * SYSTOLIC_N */

    if (M == 1) {
        /* Only output row 0 is consumed (wl__accumulate reads c_tile[ni] = row 0),
         * so only a_tile row 0 needs the input; rows 1..31 produce unused outputs.
         * Writing 32 values instead of 1024 cuts the per-tile uncached-SRAM pack
         * traffic 32x (the dominant per-tile cost on v87 — measured 2026-06-04).
         * Rows 1..31 are left as-is (stale/garbage); the Phase-B DMA still ships
         * the full tile and the systolic computes those rows, but they are dropped. */
        for (ki = 0; ki < SYSTOLIC_N; ki++) {
            a_tile[ki] = a[kk + ki];
        }
        (void)mi;
    } else {
        for (mi = 0; mi < SYSTOLIC_N; mi++) {
            int row = ii + mi;
            for (ki = 0; ki < SYSTOLIC_N; ki++) {
                a_tile[mi * SYSTOLIC_N + ki] =
                    (row < M) ? a[row * K + kk + ki] : (int8_t)0;
            }
        }
    }
}

/* =========================================================================
 * Internal: accumulate one 32×32 INT32 result tile into output[M][N].
 *
 * M=1: c_tile row 0 holds the 32 valid output values; add to output[jj..].
 * M>1: each valid row of c_tile added to output[ti*32+mi][tj*32+ni].
 * ========================================================================= */

static inline void wl__accumulate(int32_t *output, const int32_t *c_tile,
                                   int M, int N,
                                   int ti, int tj)
{
    int ni;
    int jj = tj * SYSTOLIC_N;

    if (M == 1) {
        for (ni = 0; ni < SYSTOLIC_N; ni++) {
            output[jj + ni] += c_tile[ni];   /* row 0 of c_tile */
        }
    } else {
        int mi;
        int ii = ti * SYSTOLIC_N;
        for (mi = 0; mi < SYSTOLIC_N; mi++) {
            int row = ii + mi;
            if (row >= M) break;
            for (ni = 0; ni < SYSTOLIC_N; ni++) {
                output[row * N + jj + ni] += c_tile[mi * SYSTOLIC_N + ni];
            }
        }
    }
}

/* =========================================================================
 * wl__dma_fire  (use_dma=2 only)
 *
 * Program descriptor and start DMA.  Non-blocking: returns immediately
 * after CTRL.start is written.  Call weight_tile_wait() to block until done.
 *
 * @param src         Source address (4-byte aligned)
 * @param dst         Destination address (4-byte aligned)
 * @param bytes       Transfer length in bytes (multiple of 4)
 * @param poll_addr   Register address DMA polls before starting; 0 = no poll
 * @param poll_mask   Bit-mask applied to polled register value
 * @param poll_value  Desired value after masking
 * ========================================================================= */

static inline void wl__dma_fire(uint32_t src, uint32_t dst, uint32_t bytes,
                                  uint32_t poll_addr, uint32_t poll_mask,
                                  uint32_t poll_value)
{
    /* Beat width = log2(bytes/beat) in len_flags[26:24]; 2 = 4-byte beats.
     * MEASURED on v87 (2026-06-04): widening to 16-byte beats (xfer_width=4) gave
     * 0% — the weight DMA (fillA) is DDR4-read-LATENCY-bound (the DmaEngine FSM
     * issues one beat at a time with no outstanding/pipelined reads), not
     * beat-count or transfer-size bound (chunk=24 was also 0%). Speeding fillA up
     * needs an RTL change (pipelined/outstanding DMA reads), not a descriptor tweak.
     * Override with -DWL_DMA_XFER_WIDTH if a future bitstream benefits. */
#ifndef WL_DMA_XFER_WIDTH
#  define WL_DMA_XFER_WIDTH 2u
#endif
    wl__desc_buf->src_addr   = src;
    wl__desc_buf->dst_addr   = dst;
    wl__desc_buf->len_flags  = (bytes & 0x00FFFFFFu) | (WL_DMA_XFER_WIDTH << 24)
                        | ((poll_addr != 0u) ? (1u << 29) : 0u);  /* poll_en */
    wl__desc_buf->next_desc  = 0u;
    wl__desc_buf->poll_addr  = poll_addr;
    wl__desc_buf->poll_mask  = poll_mask;
    wl__desc_buf->poll_value = poll_value;
    mmio_write32(WL_DMA_DESC_ADDR, (uint32_t)(uintptr_t)wl__desc_buf);
    mmio_write32(WL_DMA_CTRL, WL_DMA_CTRL_ENABLE | WL_DMA_CTRL_START);
}

#ifdef WL_WEIGHT_STREAM_ENGINE
/* =========================================================================
 * wl__stream_fill  (R6: dedicated DDR4 -> WEIGHT_SRAM streaming engine)
 *
 * Program the weight_stream_engine CSRs (in the systolic CSR space) to copy
 * `len` bytes from DDR4 `src` to WEIGHT_SRAM byte offset `dst_off` as native
 * multi-outstanding 256-bit AXI bursts (32 B/cycle), bypassing the per-beat
 * TL-UL DmaEngine path. Blocks (polling STATUS.done) until complete.
 *
 * Polling STR_STATUS hits the systolic device (not DDR4), so it never contends
 * with the streamer's DDR4 reads (the ddr4_axi_mux gives the streamer the read
 * bus while busy). len must be a multiple of 512 (the engine burst size); a
 * K-strip chunk is tiles*1024, always a multiple. ========================== */
static inline void wl__stream_fill(uint32_t src, uint32_t dst_off, uint32_t len)
{
    mmio_write32(SYSTOLIC_STR_SRC, src);
    mmio_write32(SYSTOLIC_STR_DST, dst_off);
    mmio_write32(SYSTOLIC_STR_LEN, len);
    mmio_write32(SYSTOLIC_STR_CTRL, 1u);                 /* start pulse */
    while (!(mmio_read32(SYSTOLIC_STR_STATUS) & SYSTOLIC_STR_STATUS_DONE)) {
        /* spin until the engine finishes the burst copy */
    }
}
#endif  /* WL_WEIGHT_STREAM_ENGINE */

/* =========================================================================
 * wl__fill_weight_sram  (Phase A replacement for wl__dma_load_weights_systolic)
 *
 * Fill WEIGHT_SRAM (at WEIGHT_SRAM_DATA = 0x31000000) with an entire K-strip:
 *   tiles_k consecutive 1 KB tiles for the current N-tile column.
 *
 * @param src_addr   Source address of the K-strip data (DDR, SRAM, or DTCM).
 *                   Must be 4-byte aligned.  Contents: tiles_k × 1024 bytes,
 *                   tile tk at src_addr + tk * SYSTOLIC_N * SYSTOLIC_N.
 * @param kstrip_bytes  Transfer size = tiles_k * SYSTOLIC_N * SYSTOLIC_N.
 *
 * Mode dispatch:
 *   use_dma=2: DMA src_addr → WEIGHT_SRAM_DATA directly (one burst, blocking).
 *   use_dma=1: DMA src_addr → wl__stage[0] (one tile at a time), then scalar
 *              copy each tile to WEIGHT_SRAM_DATA + tile_offset.
 *   use_dma=0: Scalar wl__copy_words directly from src_addr → WEIGHT_SRAM_DATA.
 *
 * Blocks until WEIGHT_SRAM is fully populated before returning.
 * ========================================================================= */

static inline void wl__fill_weight_sram(uint32_t src_addr, uint32_t kstrip_bytes)
{
    if (wl__use_dma == 2) {
#ifdef WL_WEIGHT_STREAM_ENGINE
        /* R6: one dedicated-engine burst copy of the whole K-strip chunk
         * (DDR4 src -> WEIGHT_SRAM offset 0). The chunk fits WEIGHT_SRAM
         * (<= WEIGHT_SRAM_TILES*1024), so dst offset is 0; the systolic reads
         * tile tkl as a local index. Bypasses the DmaEngine/TL-UL path. */
        wl__stream_fill(src_addr, 0u, kstrip_bytes);
        return;
#endif
        /* DMA: source → WEIGHT_SRAM directly (no staging buffer needed).
         * v84 (2026-05-29): a single large (≥24 KB) DDR4→WEIGHT_SRAM read hangs
         * on the MIG/SmartConnect path (m_axi_rvalid never returns); tile-sized
         * (1 KB) transfers were proven safe there. But this serializes the
         * Phase-A K-strip into one DMA per 32×32 tile — e.g. fc1 = 2304 separate
         * 1 KB transactions per token, and the per-transaction overhead
         * (descriptor + start + completion wait) dominates tokens/sec.
         *
         * The chunk is now configurable via WL_WEIGHT_DMA_CHUNK_TILES (tiles per
         * DMA). Default 1 = the v84-safe behavior (unchanged). v87 (MIG +
         * HReqPass fix) may tolerate larger bursts: a value of N issues
         * ceil(tiles/N) DMAs instead of `tiles`, amortizing the overhead.
         * Validate on HW before raising the default (a too-large burst may
         * re-trigger the MIG read hang). */
        uint32_t chunk_bytes = (uint32_t)(WL_WEIGHT_DMA_CHUNK_TILES) *
                               (uint32_t)(SYSTOLIC_N * SYSTOLIC_N);
        uint32_t off = 0u;
        while (off < kstrip_bytes) {
            uint32_t n = kstrip_bytes - off;
            if (n > chunk_bytes) {
                n = chunk_bytes;
            }
            wl__dma_fire(src_addr + off, WEIGHT_SRAM_DATA + off, n, 0u, 0u, 0u);
            weight_tile_wait();
            off += n;
        }
    } else if (wl__use_dma == 1) {
        /* DMA per tile: source → staging → WEIGHT_SRAM.
         * wl__stage[0] is only 1 KB; copy one tile at a time. */
        uint32_t tile_bytes = (uint32_t)(SYSTOLIC_N * SYSTOLIC_N);
        uint32_t n_tiles    = kstrip_bytes / tile_bytes;
        uint32_t t;
        for (t = 0; t < n_tiles; t++) {
            weight_tile_prefetch(src_addr + t * tile_bytes, wl__stage[0], tile_bytes);
            weight_tile_wait();
            wl__copy_words((void *)(uintptr_t)(WEIGHT_SRAM_DATA + t * tile_bytes),
                           (const void *)(uintptr_t)wl__stage[0],
                           tile_bytes);
        }
    } else {
        /* Scalar: copy directly from source to WEIGHT_SRAM */
        wl__copy_words((void *)(uintptr_t)WEIGHT_SRAM_DATA,
                       (const void *)(uintptr_t)src_addr,
                       kstrip_bytes);
    }
}

/* =========================================================================
 * wl__dma_load_inputs_systolic  (use_dma=2 only)
 *
 * DMA transfer: DTCM a_tile → IFMAP_SRAM_DATA (1024 bytes, Phase B).
 * No hardware poll — weight tile already selected, systolic still idle.
 * Blocks until DMA completion.
 * ========================================================================= */

/* R4 (use_dma=0 / cosim): CPU-write `bytes` (multiple of 4) of packed
 * activations from src into IFMAP_SRAM rows 0.., for the auto-sequence path.
 * Unlike systolic_load_inputs (fixed 1 KB), this is bounded to the chunk so it
 * never over-reads a small a_all buffer. */
static inline void wl__cpu_load_ifmap(const int8_t *src, uint32_t bytes)
{
    const uint32_t *s = (const uint32_t *)((const void *)src);
    volatile uint32_t *d = (volatile uint32_t *)IFMAP_SRAM_DATA;
    for (uint32_t i = 0; i < bytes / 4u; i++) d[i] = s[i];
}

static inline void wl__dma_load_inputs_systolic(uint32_t a_tile_dtcm, uint32_t bytes)
{
    /* `bytes` lets the caller ship only the valid input rows: for M=1 the array
     * consumes only row 0, so 32 B suffices (rows 1..31 of IFMAP stay stale and
     * their outputs are dropped) — 32x less Phase-B traffic than the full tile. */
    wl__dma_fire(a_tile_dtcm,
                 IFMAP_SRAM_DATA,
                 bytes,
                 0u, 0u, 0u);       /* no poll */
    weight_tile_wait();
}

/* =========================================================================
 * wl__dma_read_results_systolic  (use_dma=2 only)
 *
 * DMA transfer: OUTPUT_SRAM_DATA → DTCM c_tile (4096 bytes, Phase C).
 * Hardware polls STATUS.done=1 before the transfer starts, waiting for
 * the systolic computation to complete.  After DMA finishes, the W1C
 * STATUS.done bit is cleared so the systolic returns to ST_IDLE.
 * Blocks until DMA completion.
 * ========================================================================= */

static inline void wl__dma_read_results_systolic(uint32_t c_tile_dtcm, uint32_t bytes)
{
    /* Wait for systolic completion, then DMA OUTPUT_SRAM → c_tile.
     *
     * IRQ path (wl__use_irq=1, preferred): systolic was started with
     * systolic_start_with_irq(); systolic_wait_irq() does WFI until
     * the PLIC fires, then W1C-clears STATUS.done.  CPU is idle during
     * the 132-cycle compute window.
     *
     * Legacy timer path: 32768-iteration busy-wait covers the 132-cycle
     * compute plus worst-case tile drain.  Used when PLIC is not
     * configured or for bring-up.  Much slower than IRQ path. */
#ifdef WL_PROFILE_POLL
    /* Diagnostic: replace the wait with a counting poll. wl__poll_iters_total /
     * wl__poll_calls = MMIO reads until systolic done = a proxy for the actual
     * systolic-op latency. Small => the op is fast and the per-tile cost is
     * IRQ/MMIO/DMA overhead (SW); large => the op itself is slow (HW). */
    {
        extern uint64_t wl__poll_iters_total; extern uint32_t wl__poll_calls;
        wl__poll_iters_total += systolic_poll_done();   /* polls + W1C-clears */
        wl__poll_calls++;
    }
#else
    if (wl__use_irq) {
        systolic_wait_irq();   /* WFI → interrupt → W1C; STATUS.done=0 on return */
    } else {
        for (volatile uint32_t i = 0; i < 32768u; ++i) {} /* legacy timer */
    }
#endif
    /* `bytes` = valid output rows * 32 * 4; for M=1 only row 0 (128 B) is read
     * (wl__accumulate consumes row 0), 32x less Phase-C traffic than the 4 KB tile. */
    wl__dma_fire(OUTPUT_SRAM_DATA,
                 c_tile_dtcm,
                 bytes,
                 0u, 0u, 0u);
    weight_tile_wait();
    if (!wl__use_irq) {
        /* W1C: only needed in timer path; IRQ path already cleared it. */
        mmio_write32(SYSTOLIC_REG_STATUS, SYSTOLIC_STATUS_DONE_W1C);
    }
}

/* =========================================================================
 * wl_requantize_output
 *
 * Convert INT32 systolic accumulation results to INT8 activations for
 * chained fully-connected layers.
 *
 * Formula:
 *   out[i] = clamp(round(in[i] * combined_scale), -128, 127)
 *
 * @param in              INT32 accumulation buffer from systolic_wl_fc() output.
 * @param out             INT8 output buffer (caller-allocated, n elements).
 * @param n               Number of elements to convert.
 * @param combined_scale  Product of input and weight scales divided by the
 *                        desired output activation scale:
 *                          combined_scale = s_input * s_weight / s_out_act
 *
 * Example — chained FC layers:
 *   systolic_wl_fc(&fc1, input, y_int32, M, K, N);
 *   wl_requantize_output(y_int32, y_int8, M * N,
 *                        s_input * fc1.scale / s_act);
 *   systolic_wl_fc(&fc2, y_int8, y2_int32, M, N, N2);
 * ========================================================================= */

static inline void wl_requantize_output(const int32_t *in, int8_t *out,
                                         int n, float combined_scale)
{
    int i;
    for (i = 0; i < n; i++) {
        float   v = (float)in[i] * combined_scale;
        int32_t q = (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        out[i] = (int8_t)q;
    }
}

/* =========================================================================
 * R1: hardware read-out requant (WL_HW_REQUANT) — STAGED, default OFF.
 *
 * OutputSramDrainer can requant INT32 accumulators to INT8 on the os_axi READ
 * path (CSR-gated; OFFSET_REQUANT_MULT=0x030, OFFSET_REQUANT_CFG=0x034 on the
 * systolic CTRL port).  wl_hw_requant_program() arms it with a (mult,shift)
 * pair — the SAME gpt2_quantize_multiplier convention as gpt2_apply_qmul_i32
 * (SRDHM + rounding shift + INT8 clamp) — so the systolic_wl_fc() Phase-C drain
 * reads back INT8 (sign-extended in the INT32 lanes) and the firmware skips its
 * scalar requant pass.  wl_hw_requant_disable() restores the raw-INT32 read.
 *
 * REQUIRES WL_ARRAY_ACCUMULATE: the array accumulates all K-tiles in OUTPUT_SRAM
 * and systolic_wl_fc drains each N-tile exactly ONCE (line ~1140), so requanting
 * that single read is correct even for K-strips chunked across multiple
 * WEIGHT_SRAM fills (e.g. fc2 K=3072).  The non-accumulate path reads each
 * K-tile partial back — requanting those would corrupt the sum — hence the
 * build guard.  Needs a bitstream WITH the R1 drainer (rq CSRs); on older
 * bitstreams the CSR writes hit an undecoded offset (silently ignored) so the
 * drain would still return INT32 and the result would be wrong — keep OFF until
 * the R1 bitstream is flashed.
 * ========================================================================= */
#define SYSTOLIC_REQUANT_MULT  (SYSTOLIC_BASE + 0x030u)  /* Q0.31 multiplier            */
#define SYSTOLIC_REQUANT_CFG   (SYSTOLIC_BASE + 0x034u)  /* [0]=enable [13:8]=signed sh */

#ifdef WL_HW_REQUANT
#  ifndef WL_ARRAY_ACCUMULATE
#    error "WL_HW_REQUANT requires WL_ARRAY_ACCUMULATE (single final drain per N-tile)"
#  endif
static inline void wl_hw_requant_program(int32_t mult, int32_t shift) {
    mmio_write32(SYSTOLIC_REQUANT_MULT, (uint32_t)mult);
    mmio_write32(SYSTOLIC_REQUANT_CFG, 1u | (((uint32_t)shift & 0x3Fu) << 8));
}
static inline void wl_hw_requant_disable(void) {
    mmio_write32(SYSTOLIC_REQUANT_CFG, 0u);
}
#else
static inline void wl_hw_requant_program(int32_t mult, int32_t shift) {
    (void)mult; (void)shift;   /* staged no-op until the R1 bitstream is flashed */
}
static inline void wl_hw_requant_disable(void) { }
#endif

/* =========================================================================
 * R1+bias (Phase A, WL_HW_REQUANT_BIAS) — per-column bias seed for BIASED matmuls.
 *
 * The OutputSramDrainer seeds its FIRST-K-tile accumulator with a per-output-column
 * INT32 bias (CSR regfile: OFFSET_BIAS_DATA=0x038 auto-inc load, OFFSET_BIAS_CFG=
 * 0x03C [0]=bias_en [1]=reset-idx, on the systolic CTRL port), so the read-out
 * requant computes the bit-exact sat8((acc+bias)*mult>>shift) — letting BIASED
 * matmuls use R1 instead of the scalar bias-add + requant fallback.  Bias is
 * per-column and OUTPUT_SRAM holds one 32-col N-tile, so systolic_wl_fc reloads the
 * regfile per N-tile (inner tj loop) from wl__pending_bias.  Requires WL_HW_REQUANT
 * and a v102+ bitstream with the drainer bias regfile.  M=1 / WL_ARRAY_ACCUMULATE
 * only (same as R1).  Default OFF -> the macro keeps the SW bias path (byte-id). */
#if defined(WL_HW_REQUANT) && defined(WL_HW_REQUANT_BIAS)
#define SYSTOLIC_BIAS_DATA (SYSTOLIC_BASE + 0x038u)  /* W: bias_mem[idx++] = wdata (INT32)  */
#define SYSTOLIC_BIAS_CFG  (SYSTOLIC_BASE + 0x03Cu)  /* W [0]=bias_en [1]=reset write index */

/* Per-N-tile bias pointer: set around the matmul, consumed by systolic_wl_fc which
 * slices +tj*SYSTOLIC_N per N-tile.  NULL = unbiased matmul (bias_en stays off). */
static const int32_t *wl__pending_bias = (const int32_t *)0;

/* Load ONE N-tile's per-column bias into the drainer regfile and arm bias_en.
 * Order: reset write index (CFG bit1), stream n INT32 columns (auto-inc), enable. */
static inline void wl__hw_bias_load_tile(const int32_t *bias, int n) {
    int i;
    mmio_write32(SYSTOLIC_BIAS_CFG, 0x2u);             /* reset write idx, bias_en=0 */
    for (i = 0; i < n; i++)
        mmio_write32(SYSTOLIC_BIAS_DATA, (uint32_t)bias[i]);
    mmio_write32(SYSTOLIC_BIAS_CFG, 0x1u);             /* bias_en=1 (idx-reset bit clear) */
}
static inline void wl_hw_bias_set(const int32_t *bias) { wl__pending_bias = bias; }
static inline void wl_hw_bias_disable(void) {
    wl__pending_bias = (const int32_t *)0;
    mmio_write32(SYSTOLIC_BIAS_CFG, 0u);               /* bias_en=0 */
}
#endif

/* =========================================================================
 * systolic_wl_fc
 *
 * Tiled fully-connected layer with double-buffered weight prefetch.
 *
 *   output[M][N] += input[M][K] × B[K][N]     (INT8 × INT8 → INT32)
 *
 * @param layer   Layer descriptor: ddr_base (tiled layout), K, N, scale.
 * @param input   Activation matrix [M × K], INT8 row-major.
 * @param output  Output buffer     [M × N], INT32 row-major.
 *                MUST be zeroed by caller before this call.
 * @param M       Batch size.  M=1 for autoregressive GPT-2 inference.
 * @param K       Accumulation depth; must equal layer->K, multiple of 32.
 * @param N       Output width;      must equal layer->N, multiple of 32.
 *
 * Naming rationale:
 *   systolic_  = executes on the systolic array (matches systolic_fc_int8 family)
 *   wl_        = weight_loader DMA prefetch + ping-pong staging infrastructure
 *   fc         = fully-connected layer (INT8 inputs → INT32 outputs, tiled K×N)
 *
 * Pipeline (Phase A: weight-stationary, K-strip fill into Weight SRAM):
 *
 *   for tj in [0, tiles_n):          ← N-tiles (output cols)
 *     fill K-strip → WEIGHT_SRAM     one bulk transfer: tiles_k * 1024 bytes
 *     for tk in [0, tiles_k):        ← K-tiles (accumulation)
 *       systolic_set_weight_tile(tk) MMIO: no data movement — selects tile in SRAM
 *       for ti in [0, tiles_m):      ← M-tiles (batch rows)
 *         pack input tile
 *         load inputs → INPUT_BUF    [DMA mode 2 / CPU MMIO mode 0/1]
 *         systolic_start()
 *         read OUTPUT_BUF → c_tile   [DMA mode 2 (polls done) / CPU poll+read]
 *         accumulate into output
 *
 * The double-buffer weight ping-pong from the previous design is eliminated:
 * the K-strip fill happens once per tj, and weight_loader_init() staging buffers
 * are only used in use_dma=1 mode (DDR→staging→WEIGHT_SRAM, one tile at a time).
 *
 * Stack usage: 1024 (a_tile INT8) + 4096 (c_tile INT32) = 5 KB.
 * Ensure stack_size_bytes ≥ 8192 in the BUILD target.
 * ========================================================================= */

/* Optional fine-grained progress marker for hardware bring-up.  Define
 * WL_DBG_MARK to a writable (DTCM) address before including this header to
 * trace systolic_wl_fc's inner loop; undefined → compiles to nothing, so all
 * other tests are unaffected. */
#ifdef WL_DBG_MARK
#define WL_MARK(v) (*(volatile uint32_t *)(WL_DBG_MARK) = (uint32_t)(v))
#else
#define WL_MARK(v) ((void)0)
#endif

#ifdef WL_PROFILE_SUBSTEP
/* Per-substep cycle profiler (mcycle CSR ~1-cyc reads). Globals defined by the
 * binary (e.g. gpt2_inference_hardware.c). Localizes the per-tile overhead:
 * fillA=Phase-A weight DMA, pack=input pack to SRAM, loadB=Phase-B input DMA,
 * compC=start+completion-wait+Phase-C output DMA, acc=accumulate. */
static inline uint32_t wl__rdc(void) {
    uint32_t c; __asm__ volatile("csrr %0, mcycle" : "=r"(c)); return c;
}
extern uint64_t wl__ps_fillA, wl__ps_pack, wl__ps_loadB, wl__ps_compC, wl__ps_acc, wl__ps_mm;
#define WL_PS(acc, stmt) do { uint32_t _t = wl__rdc(); stmt; (acc) += (uint32_t)(wl__rdc() - _t); } while (0)
#else
#define WL_PS(acc, stmt) do { stmt; } while (0)
#endif

static inline void systolic_wl_fc(const fc_layer_t *layer,
                                   const int8_t     *input,
                                   int32_t          *output,
                                   int M, int K, int N)
{
    int tiles_k = K / SYSTOLIC_N;
    int tiles_n = N / SYSTOLIC_N;
    int tiles_m = (M + SYSTOLIC_N - 1) / SYSTOLIC_N;
    int tj, tk, ti;

    /* Stack buffers — used on FPGA (DTCM is DMA-accessible).
     * In cosim, wl__a_tile_sram / wl__c_tile_sram point to SRAM instead. */
    int8_t  a_tile_stack[SYSTOLIC_N * SYSTOLIC_N];   /* 1 KB */
    int32_t c_tile_stack[SYSTOLIC_N * SYSTOLIC_N];   /* 4 KB */
    int8_t  *a_tile = wl__a_tile_sram ? wl__a_tile_sram : a_tile_stack;
    int32_t *c_tile = wl__c_tile_sram ? wl__c_tile_sram : c_tile_stack;
#ifdef WL_PROFILE_SUBSTEP
    uint32_t _mt = wl__rdc();   /* total time in this matmul (incl. unwrapped glue) */
#endif

#ifdef WL_ARRAY_ACCUMULATE
    /* R3: array K-tile accumulate. The OutputSramDrainer sums each K-tile's result
     * for ALL output rows (Phase-1 drainer fix: in-SRAM RMW, not row-0-only), so the
     * CPU never read-adds and we drain ONCE per N-tile.  Enabled for M<=SYSTOLIC_N
     * (tiles_m==1): BATCHED PREFILL streams up to 32 token-rows through one
     * weight-load (full-diagonal feed = all 32 rows, accumulate-carry per K-tile).
     * M>SYSTOLIC_N (tiles_m>1) still needs M-tiling -> per-tile drain+CPU-acc. */
    const int wl__accum_mode = (tiles_m == 1);
#else
    const int wl__accum_mode = 0;
#endif

    /* R3 resident-input: for M=1 the packed input tile depends only on tk (not
     * tj), so pack the WHOLE input ONCE here instead of re-packing it for every
     * one of the tiles_n N-tiles (was the dominant cost after R6+R3 accumulate).
     * Needs the caller-provided DMA-reachable a_all buffer; NULL => per-tile
     * pack (unchanged). The inner loop reads a_all + tk*32 directly. */
    const int wl__pack_hoist = (M == 1 && wl__a_all_sram != (int8_t *)0);
    if (wl__pack_hoist) {
        int tkp;
        for (tkp = 0; tkp < tiles_k; tkp++) {
            WL_PS(wl__ps_pack, wl__pack_input(input, wl__a_all_sram + tkp * SYSTOLIC_N,
                                              M, K, 0, tkp));
        }
    }

    /* R4: controller K-tile auto-sequence (M=1). One start walks up to
     * WL_AUTOSEQ_CHUNK K-tiles in HW (the drainer accumulates) and raises ONE
     * IRQ, replacing the per-K-tile set-tile/loadB/start/wait loop. Requires the
     * resident packed input (a_all). WL_AUTOSEQ_CHUNK MUST equal the RTL
     * systolic_pkg::MAX_KTILES_M1 (the ifmap packs that many vectors per pass).
     * Defined unconditionally so the wl__ifmap_resident expression below compiles
     * even when WL_AUTO_SEQUENCE is off (wl__auto_seq is then 0). */
#ifndef WL_AUTOSEQ_CHUNK
#  define WL_AUTOSEQ_CHUNK 32
#endif
#ifdef WL_AUTO_SEQUENCE
    const int wl__auto_seq = (M == 1 && wl__a_all_sram != (int8_t *)0);
#else
    const int wl__auto_seq = 0;
#endif

    /* R4 loadB hoist (M=1 auto-seq, single chunk): the activation is identical
     * across ALL N-tiles of a matmul, so when the whole K-strip fits one ifmap
     * pass (tiles_k <= WL_AUTOSEQ_CHUNK) load it into IFMAP ONCE here and skip
     * the per-N-tile reload — the LM head otherwise reloads it tiles_n (~1571)×.
     * IFMAP BRAM persists across computes (only loadB writes it). Multi-chunk
     * K-strips keep the per-(tj,chunk) load (the chunk's activation changes). */
    const int wl__ifmap_resident = wl__auto_seq && (tiles_k <= WL_AUTOSEQ_CHUNK);
    if (wl__ifmap_resident) {
        if (wl__use_dma == 2) {
            WL_PS(wl__ps_loadB, wl__dma_load_inputs_systolic(
                (uint32_t)(uintptr_t)wl__a_all_sram, (uint32_t)(tiles_k * SYSTOLIC_N)));
        } else {
            WL_PS(wl__ps_loadB, wl__cpu_load_ifmap(
                wl__a_all_sram, (uint32_t)(tiles_k * SYSTOLIC_N)));
        }
    }

#ifdef WL_WEIGHT_STREAM_ENGINE
    /* Readback-overlap state (M=1, resident ifmap): a per-N-tile output drain DMA
     * (DmaEngine, OUTPUT_SRAM->output) is left IN FLIGHT to overlap the NEXT
     * N-tile's weight stream (the dedicated streamer — a different engine on
     * different memories).  The wait — and, for a DTCM output, the c_tile->odst
     * copy — are deferred to just before that N-tile's first start_autoseq (which
     * overwrites OUTPUT_SRAM) and to a final wait after the loop.  Hides the
     * per-N-tile drain DMA (~121K tiny 128-B transfers serialized with fillA). */
    int      wl__rb_pending = 0;
    int      wl__rb_direct  = 0;        /* 1: DMA wrote `output`; 0: wrote c_tile (copy deferred) */
    int32_t *wl__rb_odst    = (int32_t *)0;
#endif

    for (tj = 0; tj < tiles_n; tj++) {

        /* ---- K-strip base for this N-tile -------------------------------- */
        /* K-strip for tj: tiles (0,tj)..(tiles_k-1, tj) — contiguous in the  */
        /* "outer-N inner-K" tiled layout produced by wl_pack_tiled().         */
        uint32_t kstrip_base = layer->ddr_base +
            (uint32_t)(tj * tiles_k * SYSTOLIC_N * SYSTOLIC_N);

#if defined(WL_HW_REQUANT) && defined(WL_HW_REQUANT_BIAS)
        /* R1+bias: (re)load THIS N-tile's per-column bias seed before its first
         * compute (the drainer seeds it on the first K-tile, accum=0).  Unbiased
         * matmuls leave wl__pending_bias NULL -> bias_en stays off (plain R1). */
        if (wl__pending_bias)
            wl__hw_bias_load_tile(wl__pending_bias + tj * SYSTOLIC_N, SYSTOLIC_N);
#endif

        if (wl__auto_seq) {
            /* R4 auto-sequence (M=1): the controller walks all K-tiles of this
             * N-tile in HW (drainer accumulates) and raises ONE IRQ per chunk.
             * Per chunk: fillA + ONE Phase-B DMA + one start + one wait — no
             * per-K-tile CPU loop or per-tile IRQ.  A K-strip longer than one
             * ifmap pass (WL_AUTOSEQ_CHUNK) is split into chunks whose partial
             * sums carry in the drainer via the accumulate-carry bit. */
            int tk_base;
            for (tk_base = 0; tk_base < tiles_k; tk_base += WL_AUTOSEQ_CHUNK) {
                int chunk = tiles_k - tk_base;
                if (chunk > WL_AUTOSEQ_CHUNK) chunk = WL_AUTOSEQ_CHUNK;

                WL_MARK(0x47840000u | ((uint32_t)tj << 8) | 0x01u);
                WL_PS(wl__ps_fillA, wl__fill_weight_sram(
                    kstrip_base + (uint32_t)(tk_base * SYSTOLIC_N * SYSTOLIC_N),
                    (uint32_t)(chunk * SYSTOLIC_N * SYSTOLIC_N)));
                WL_MARK(0x47840000u | ((uint32_t)tj << 8) | 0x02u);

                /* ONE Phase-B load of this chunk's packed activations (a_all
                 * holds one 32-B vector per K-tile) → ifmap rows 0..chunk-1.
                 * DMA on FPGA; bounded CPU write in cosim (use_dma=0).
                 * Skipped entirely when the ifmap was made resident above
                 * (single-chunk: loaded once before the N-tile loop). */
                if (!wl__ifmap_resident) {
                    if (wl__use_dma == 2) {
                        WL_PS(wl__ps_loadB, wl__dma_load_inputs_systolic(
                            (uint32_t)(uintptr_t)(wl__a_all_sram + tk_base * SYSTOLIC_N),
                            (uint32_t)(chunk * SYSTOLIC_N)));
                    } else {
                        WL_PS(wl__ps_loadB, wl__cpu_load_ifmap(
                            wl__a_all_sram + tk_base * SYSTOLIC_N,
                            (uint32_t)(chunk * SYSTOLIC_N)));
                    }
                }

#ifdef WL_WEIGHT_STREAM_ENGINE
                /* Drain the previous N-tile's overlapped readback before this start
                 * overwrites OUTPUT_SRAM.  The drain DMA ran concurrently with the
                 * fillA above (different engine), so the wait is usually short; for
                 * a DTCM output the deferred c_tile->odst copy is done here too.
                 * Only the first chunk overwrites; pending is clear afterward. */
                if (tk_base == 0 && wl__rb_pending) {
                    weight_tile_wait();
                    if (!wl__rb_direct)
                        for (int nn = 0; nn < SYSTOLIC_N; nn++)
                            wl__rb_odst[nn] = c_tile[nn];
                    wl__rb_pending = 0;
                }
#endif
                systolic_set_num_ktiles((uint32_t)chunk);
                /* accum-carry on chunks 2..n so partial sums persist across
                 * chunks into this N-tile's single drain (chunk 1 overwrites). */
                systolic_start_autoseq(tk_base != 0, wl__use_irq);
                if (wl__use_irq) WL_PS(wl__ps_compC, systolic_wait_irq());
                else             WL_PS(wl__ps_compC, systolic_poll_done());
            }
        } else {

        /* The K-strip may have more tiles than the on-chip weight SRAM holds
         * (WEIGHT_SRAM_TILES). Process it in chunks that fit: fill the SRAM
         * with up to WEIGHT_SRAM_TILES tiles, run those K-tiles, then refill
         * for the next chunk. K <= WEIGHT_SRAM_TILES*32 collapses to a single
         * chunk — byte-identical to the pre-chunking path. The systolic
         * accumulates each K-tile's partial product into `output`, so the
         * chunk boundary does not affect the result. */
        int tk_base;
        for (tk_base = 0; tk_base < tiles_k; tk_base += (int)WEIGHT_SRAM_TILES) {
            int chunk = tiles_k - tk_base;
            if (chunk > (int)WEIGHT_SRAM_TILES) chunk = (int)WEIGHT_SRAM_TILES;
            int tkl;

            /* ---- Fill this chunk into on-chip Weight SRAM (tiles 0..chunk-1) */
            WL_MARK(0x47840000u | ((uint32_t)tj << 8) | 0x01u); /* before K-strip */
            WL_PS(wl__ps_fillA, wl__fill_weight_sram(
                kstrip_base + (uint32_t)(tk_base * SYSTOLIC_N * SYSTOLIC_N),
                (uint32_t)(chunk * SYSTOLIC_N * SYSTOLIC_N)));
            WL_MARK(0x47840000u | ((uint32_t)tj << 8) | 0x02u); /* after K-strip */

            for (tkl = 0; tkl < chunk; tkl++) {

                tk = tk_base + tkl;   /* global K-tile index (input addressing) */

                /* ---- Select active tile: SRAM-local index, one CSR write -- */
                systolic_set_weight_tile((uint16_t)tkl);

                /* ---- Inner M-tiles: reuse same weight tile ----------------- */
                for (ti = 0; ti < tiles_m; ti++) {
                    /* Valid M-rows in this M-tile. For M=1 only row 0 is real, so
                     * the Phase-B/Phase-C DMAs ship just that row (32x less DMA
                     * traffic than the full 32-row tile; rows 1..31 are dropped). */
                    int valid_m = M - ti * SYSTOLIC_N;
                    if (valid_m > SYSTOLIC_N) valid_m = SYSTOLIC_N;
                    if (valid_m < 1)          valid_m = 1;

                    /* Activation tile source. R3 hoist (M=1): already packed in
                     * a_all at tk*32, so skip the per-tile pack. Else pack now. */
                    int8_t *a_src;
                    WL_MARK(0x47850000u | ((uint32_t)tj << 8) | ((uint32_t)tk << 2) | 0x0u);
                    if (wl__pack_hoist) {
                        a_src = wl__a_all_sram + (int)tk * SYSTOLIC_N;
                    } else {
                        WL_PS(wl__ps_pack, wl__pack_input(input, a_tile, M, K, ti, tk));
                        a_src = a_tile;
                    }

                    if (wl__use_dma == 2) {
                        WL_MARK(0x47850000u | ((uint32_t)tj << 8) | ((uint32_t)tk << 2) | 0x1u);
                        WL_PS(wl__ps_loadB, wl__dma_load_inputs_systolic(
                            (uint32_t)(uintptr_t)a_src, (uint32_t)(valid_m * SYSTOLIC_N)));
                    } else {
                        systolic_load_inputs(a_src);
                    }

                    if (wl__accum_mode) {
                        /* R3: array accumulates this K-tile into the drainer; no
                         * per-tile drain, no CPU acc. accum=0 only on the very
                         * first K-tile of this N-tile (tk==0). Just wait for done. */
                        systolic_start_accumulate(tk != 0, wl__use_irq);
                        if (wl__use_irq) systolic_wait_irq(); else systolic_poll_done();
                    } else {
                        if (wl__use_irq) {
                            systolic_start_with_irq();
                        } else {
                            systolic_start();
                        }

                        if (wl__use_dma == 2) {
                            WL_MARK(0x47850000u | ((uint32_t)tj << 8) | ((uint32_t)tk << 2) | 0x2u);
                            WL_PS(wl__ps_compC, wl__dma_read_results_systolic(
                                (uint32_t)(uintptr_t)c_tile, (uint32_t)(valid_m * SYSTOLIC_N * 4)));
                        } else if (wl__use_irq) {
                            systolic_wait_irq();
                            systolic_read_results(c_tile);
                        } else {
                            systolic_poll_done();
                            systolic_read_results(c_tile);
                        }

                        WL_MARK(0x47850000u | ((uint32_t)tj << 8) | ((uint32_t)tk << 2) | 0x3u);
                        WL_PS(wl__ps_acc, wl__accumulate(output, c_tile, M, N, ti, tj));
                    }
                }
            }
        }
        }  /* end: else (non-auto-seq per-K-tile path) */
        if (wl__accum_mode || wl__auto_seq) {
            /* R3/R4: the drainer summed all K-tiles for this N-tile (Phase-1: ALL
             * rows). Drain the accumulated result and copy to output; assign (not +=)
             * — the array already did the K accumulation. tiles_m==1 here, so the
             * batched case is up to SYSTOLIC_N token-rows. */
            int rows = (M < SYSTOLIC_N) ? M : SYSTOLIC_N;   /* mc rows (1 for decode) */
            if (rows <= 1) {
                /* M=1 fast path (decode / LM head). If `output` is SRAM-resident
                 * (DMA-reachable: 0x20000000..0x20100000) drain OUTPUT_SRAM STRAIGHT
                 * into it and skip the per-N-tile CPU copy — that copy is 32 UNCACHED
                 * SRAM reads+writes per N-tile and was the bulk of the matmul "glue"
                 * (esp. the LM head: 1571 N-tiles/decode, output = logits @0x20000000).
                 * DTCM outputs fall back to staging+copy. */
                int32_t *odst   = &output[tj * SYSTOLIC_N];
                uint32_t oaddr  = (uint32_t)(uintptr_t)odst;
                int      direct = (wl__use_dma == 2) &&
                                  (oaddr >= 0x20000000u && oaddr < 0x20100000u);
                if (wl__use_dma == 2) {
                    /* Result is resident in OUTPUT_SRAM (the K-loop already waited
                     * for the last accumulate compute, which W1C-cleared done), so
                     * DMA it out — directly into `output` (SRAM) or staged via
                     * c_tile (DTCM output, then a CPU copy). */
                    wl__dma_fire(OUTPUT_SRAM_DATA,
                                 direct ? oaddr : (uint32_t)(uintptr_t)c_tile,
                                 (uint32_t)(SYSTOLIC_N * 4), 0u, 0u, 0u);
#ifdef WL_WEIGHT_STREAM_ENGINE
                    /* Readback-overlap (resident ifmap => no per-N-tile DmaEngine
                     * loadB to collide with the in-flight drain): leave the drain
                     * DMA running so it OVERLAPS the next N-tile's weight stream
                     * (the streamer is a separate engine).  The wait — and, for a
                     * DTCM (non-direct) output, the deferred c_tile->odst CPU copy —
                     * happen at that N-tile's first start (drain above) or the final
                     * post-loop wait.  Hides the ~121K per-N-tile drain DMAs (the
                     * matmul "glue") behind fillA; the copy still costs CPU. */
                    if (wl__ifmap_resident) {
                        wl__rb_pending = 1;
                        wl__rb_direct  = direct;
                        wl__rb_odst    = odst;
                    } else {
                        weight_tile_wait();
                        if (!direct)
                            for (int nn = 0; nn < SYSTOLIC_N; nn++) odst[nn] = c_tile[nn];
                    }
#else
                    weight_tile_wait();
                    if (!direct)
                        for (int nn = 0; nn < SYSTOLIC_N; nn++) odst[nn] = c_tile[nn];
#endif
                } else {
                    systolic_read_results(c_tile);
                    if (!direct)
                        for (int nn = 0; nn < SYSTOLIC_N; nn++) odst[nn] = c_tile[nn];
                }
            } else {
                /* M>1 batched prefill (mc<=SYSTOLIC_N): the drainer holds all mc
                 * K-accumulated rows. Drain them to the staging tile, then strided-copy
                 * to output[m*N + tj*SYSTOLIC_N] (output rows are N-strided, so no
                 * single contiguous direct-DMA; the copy is mc*32 words, amortized
                 * over mc tokens — far cheaper than the mc× weight re-streams it saves). */
#ifdef WL_DMA_DIRECT_OUTPUT
                /* matmul-glue DMA-direct lever: skip the c_tile staging drain AND the
                 * mc*32 uncached-SRAM CPU copy.  Each OUTPUT_SRAM row m is a contiguous
                 * 32-int32 (128-byte) block at OUTPUT_SRAM_DATA + m*SYSTOLIC_N*4, and the
                 * destination output[m*N + tj*SYSTOLIC_N] is also 128 contiguous bytes,
                 * so per row a single contiguous DMA (OUTPUT_SRAM row -> output row)
                 * moves it.  The DmaEngine is contiguous-1D only (no stride/2D), so the
                 * N-strided destination can't be ONE transfer — but the engine DOES
                 * support descriptor CHAINING (next_desc != 0 auto-fetches the next
                 * descriptor), so we build a chain of `rows` descriptors (one per
                 * output row) in wl__desc_chain and fire it with a SINGLE start + a
                 * SINGLE wait.  The engine walks the chain and asserts DONE only at the
                 * last descriptor (next_desc == 0), collapsing the prior `rows` separate
                 * DMA round-trips into one.  Only valid when the whole output sub-block
                 * is DMA-reachable SRAM (0x20000000..0x20100000); a DTCM output (or
                 * use_dma!=2) falls back to the staged copy below. */
                uint32_t obeg = (uint32_t)(uintptr_t)&output[tj * SYSTOLIC_N];
                uint32_t oend = (uint32_t)(uintptr_t)
                    &output[(rows - 1) * N + tj * SYSTOLIC_N + (SYSTOLIC_N - 1)];
                int      direct_b = (wl__use_dma == 2) &&
                                    (obeg >= 0x20000000u) && (oend < 0x20100000u);
                if (direct_b) {
                    /* Build the descriptor chain: row m copies the contiguous
                     * SYSTOLIC_N-int32 OUTPUT_SRAM row to its N-strided output row.
                     * len_flags = SYSTOLIC_N*4 bytes, 4-byte beats (width=2), no
                     * fixed addrs, no poll.  next_desc links to the following entry;
                     * the last (m == rows-1) terminates with next_desc == 0. */
                    for (int m = 0; m < rows; m++) {
                        wl_dma_desc_t *cd = &wl__desc_chain[m];
                        cd->src_addr   = OUTPUT_SRAM_DATA + (uint32_t)(m * SYSTOLIC_N * 4);
                        cd->dst_addr   =
                            (uint32_t)(uintptr_t)&output[m * N + tj * SYSTOLIC_N];
                        cd->len_flags  =
                            ((uint32_t)(SYSTOLIC_N * 4) & 0x00FFFFFFu) | (2u << 24);
                        cd->next_desc  = (m + 1 < rows)
                            ? (uint32_t)(uintptr_t)&wl__desc_chain[m + 1]
                            : 0u;
                        cd->poll_addr  = 0u;
                        cd->poll_mask  = 0u;
                        cd->poll_value = 0u;
                        cd->_reserved  = 0u;
                    }
                    /* One start at the chain head, one wait — the engine walks
                     * next_desc and asserts DONE only after the final descriptor. */
                    mmio_write32(WL_DMA_DESC_ADDR,
                                 (uint32_t)(uintptr_t)&wl__desc_chain[0]);
                    mmio_write32(WL_DMA_CTRL, WL_DMA_CTRL_ENABLE | WL_DMA_CTRL_START);
                    weight_tile_wait();
                } else
#endif
                {
                    if (wl__use_dma == 2) {
                        wl__dma_fire(OUTPUT_SRAM_DATA, (uint32_t)(uintptr_t)c_tile,
                                     (uint32_t)(rows * SYSTOLIC_N * 4), 0u, 0u, 0u);
                        weight_tile_wait();
                    } else {
                        systolic_read_results(c_tile);
                    }
                    for (int m = 0; m < rows; m++) {
                        int32_t *od = &output[m * N + tj * SYSTOLIC_N];
                        for (int nn = 0; nn < SYSTOLIC_N; nn++)
                            od[nn] = c_tile[m * SYSTOLIC_N + nn];
                    }
                }
            }
        }
    }
#ifdef WL_WEIGHT_STREAM_ENGINE
    /* Drain the final N-tile's overlapped readback before returning — the elt
     * (LayerNorm/requant) downstream reads `output`.  Complete its deferred
     * c_tile->odst copy for a DTCM output. */
    if (wl__rb_pending) {
        weight_tile_wait();
        if (!wl__rb_direct)
            for (int nn = 0; nn < SYSTOLIC_N; nn++) wl__rb_odst[nn] = c_tile[nn];
    }
#endif
#ifdef WL_PROFILE_SUBSTEP
    wl__ps_mm += (uint32_t)(wl__rdc() - _mt);
#endif
}
