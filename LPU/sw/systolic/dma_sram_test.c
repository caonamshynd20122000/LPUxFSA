/*
 * dma_sram_test.c — end-to-end DMA engine cosim test.
 *
 * Validates the DmaEngine RTL (via DmaRTLTarget in cosim_gpt2_sim) by moving
 * data entirely through SRAM addresses (0x20200000+).  All test buffers live
 * in the 4 MB main SRAM window so both the CPU and the DMA master can reach
 * them; DTCM-allocated buffers are NOT used because the DMA master in cosim
 * cannot access the CPU-internal DTCM.
 *
 * Two test cases:
 *   Case 1 — M=1, K=32, N=32  (1 systolic tile)
 *     Validates: descriptor fetch, Phase A weight DMA, Phase B ifmap DMA,
 *                systolic START/STATUS poll, Phase C output DMA with poll.
 *
 *   Case 2 — M=1, K=64, N=64  (2×2 tiles, K-accumulation in SW)
 *     Validates: K-strip fill (2 weight tiles), N-loop, K-accumulation.
 *
 * DMA descriptor format (two consecutive 16-byte chunks in memory):
 *   Chunk 0 (Part0, desc_addr+0):
 *     [31:0]   src_addr
 *     [63:32]  dst_addr
 *     [87:64]  xfer_len   (24-bit byte count)
 *     [90:88]  xfer_width (log2 beat bytes; 2 → 4-byte beats)
 *     [91]     src_fixed
 *     [92]     dst_fixed
 *     [93]     poll_en
 *     [95:94]  reserved
 *     [127:96] next_desc  (0 = no chaining)
 *
 *   Chunk 1 (Part1, desc_addr+16):
 *     [31:0]   poll_addr
 *     [63:32]  poll_mask
 *     [95:64]  poll_value
 *     [127:96] padding
 *
 * DMA register map (base = 0x40050000):
 *   +0x00 CTRL     write: [0]=enable, [1]=start, [2]=abort
 *   +0x04 STATUS   read:  [0]=busy, [1]=done, [2]=error, [7:4]=error_code
 *   +0x08 DESC_ADDR write: address of 32-byte descriptor
 *
 * Run:
 *   bazel build //sw/systolic:dma_sram_test
 *   bazel build //tests/verilator_sim:cosim_gpt2_sim
 *   ELF=$(find /data/sonlm6/cache/bazel -name "dma_sram_test.elf" \
 *             -not -path "*sandbox*" | head -1)
 *   bazel-bin/tests/verilator_sim/cosim_gpt2_sim --binary $ELF
 */

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

/* =========================================================================
 * Hardware constants
 * ========================================================================= */

/* DMA engine CSR registers */
#define DMA_BASE        UINT32_C(0x40050000)
#define DMA_CTRL        (DMA_BASE + 0x00u)
#define DMA_STATUS      (DMA_BASE + 0x04u)
#define DMA_DESC_ADDR   (DMA_BASE + 0x08u)

#define DMA_CTRL_GO     UINT32_C(0x03)   /* enable(0) | start(1) */
#define DMA_STATUS_DONE UINT32_C(0x02)   /* bit 1 */
#define DMA_STATUS_ERR  UINT32_C(0x04)   /* bit 2 */

/* Systolic array registers (AXISystolicWrapper) */
#define SYS_BASE        UINT32_C(0x30000000)
#define SYS_CTRL        (SYS_BASE + 0x000u)
#define SYS_STATUS      (SYS_BASE + 0x004u)
#define SYS_WEIGHT_TILE (SYS_BASE + 0x008u)
#define SYS_CTRL_START  UINT32_C(0x04)       /* bit 2 */
#define SYS_STATUS_DONE UINT32_C(0x08)       /* bit 3 */
#define SYS_STATUS_DONE_W1C SYS_STATUS_DONE

/* Systolic SRAM targets */
#define WEIGHT_SRAM_BASE  UINT32_C(0x31000000)
#define IFMAP_SRAM_BASE   UINT32_C(0x32000000)
#define OUTPUT_SRAM_BASE  UINT32_C(0x33000000)

/* Array dimensions */
#define N 32

/* SRAM layout (within the 512 KB main SRAM at 0x20000000).
 *
 * Regions are sized for the worst-case test (case 2: K=64, N=64):
 *   SRAM_WEIGHTS : K2*N2 = 64*64 = 4096 B (0x1000)
 *   SRAM_STAGING : TK*N*N = 2*32*32 = 2048 B (0x0800) — tile-pack scratch
 *   SRAM_INPUTS  : N*N = 32*32 = 1024 B (0x0400)
 *   SRAM_RESULTS : N*N*4 = 32*32*4 = 4096 B (0x1000)
 *   SRAM_ACCUM   : N2*4 = 64*4 = 256 B, padded to 0x0400
 *   SRAM_REFERENCE: N2*4 = 256 B, padded to 0x0400
 * Total: ~13 KB, well within the 512 KB SRAM window.
 * gpt2_linear_dma.c uses 0x20010000; no overlap.
 */
#define SRAM_BASE         UINT32_C(0x20001000)
#define SRAM_DESC         (SRAM_BASE + 0x0000u)  /* 3 × 32 B descriptors  =  96 B */
#define SRAM_WEIGHTS      (SRAM_BASE + 0x0100u)  /* 4 KB  (K2×N2 worst-case)      */
#define SRAM_STAGING      (SRAM_BASE + 0x1100u)  /* 2 KB  tile-pack scratch        */
#define SRAM_INPUTS       (SRAM_BASE + 0x1900u)  /* 1 KB  ifmap tile               */
#define SRAM_RESULTS      (SRAM_BASE + 0x1D00u)  /* 4 KB  result tile              */
#define SRAM_ACCUM        (SRAM_BASE + 0x2D00u)  /* 1 KB  accumulator (case 2)     */
#define SRAM_REFERENCE    (SRAM_BASE + 0x3100u)  /* 1 KB  scalar reference         */

/* =========================================================================
 * MMIO helpers
 * ========================================================================= */

static inline void mmio_write32(uint32_t addr, uint32_t val) {
    *((volatile uint32_t *)addr) = val;
}
static inline uint32_t mmio_read32(uint32_t addr) {
    return *((volatile uint32_t *)addr);
}

/* =========================================================================
 * DMA descriptor helpers
 * ========================================================================= */

/*
 * Build a 32-byte descriptor at 'desc_addr' in SRAM.
 *
 * xfer_width : log2 of beat size in bytes (2 = 4-byte beats).
 * poll_en    : 1 if the DMA should poll (poll_addr, poll_mask, poll_value)
 *              before starting the data transfer.
 */
static void dma_desc_write(uint32_t desc_addr,
                           uint32_t src, uint32_t dst, uint32_t xfer_len,
                           uint32_t xfer_width,
                           uint32_t src_fixed, uint32_t dst_fixed,
                           uint32_t next_desc,
                           uint32_t poll_en,
                           uint32_t poll_addr, uint32_t poll_mask,
                           uint32_t poll_value) {
    /* Part0 (16 bytes at desc_addr) */
    mmio_write32(desc_addr + 0u,  src);
    mmio_write32(desc_addr + 4u,  dst);
    /* xfer_len[23:0] | xfer_width[2:0]<<24 | src_fixed<<27 |
     * dst_fixed<<28 | poll_en<<29 */
    uint32_t word2 = (xfer_len & UINT32_C(0xFFFFFF)) |
                     ((xfer_width & 0x7u) << 24) |
                     ((src_fixed  & 0x1u) << 27) |
                     ((dst_fixed  & 0x1u) << 28) |
                     ((poll_en    & 0x1u) << 29);
    mmio_write32(desc_addr + 8u,  word2);
    mmio_write32(desc_addr + 12u, next_desc);

    /* Part1 (16 bytes at desc_addr+16) */
    mmio_write32(desc_addr + 16u, poll_addr);
    mmio_write32(desc_addr + 20u, poll_mask);
    mmio_write32(desc_addr + 24u, poll_value);
    mmio_write32(desc_addr + 28u, 0u);          /* padding */
}

/* Fire DMA: set DESC_ADDR, then write CTRL=enable+start. */
static void dma_fire(uint32_t desc_addr) {
    mmio_write32(DMA_DESC_ADDR, desc_addr);
    mmio_write32(DMA_CTRL, DMA_CTRL_GO);
}

/* Poll STATUS.done until set; abort on error. */
static int dma_wait(void) {
    uint32_t status;
    int timeout = 10000000;
    do {
        status = mmio_read32(DMA_STATUS);
        if (status & DMA_STATUS_ERR) {
            printf("[FAIL] DMA error: STATUS=0x%08" PRIx32 "\n", status);
            return -1;
        }
        if (--timeout == 0) {
            printf("[FAIL] DMA timeout: STATUS=0x%08" PRIx32 "\n", status);
            return -1;
        }
    } while (!(status & DMA_STATUS_DONE));
    return 0;
}

/* =========================================================================
 * Systolic helpers
 * ========================================================================= */

static void sys_start(uint32_t tile_idx) {
    mmio_write32(SYS_WEIGHT_TILE, tile_idx);
    mmio_write32(SYS_CTRL, SYS_CTRL_START);
}

static int sys_wait(void) {
    int timeout = 10000000;
    while (!(mmio_read32(SYS_STATUS) & SYS_STATUS_DONE)) {
        if (--timeout == 0) {
            printf("[FAIL] Systolic timeout\n");
            return -1;
        }
    }
    mmio_write32(SYS_STATUS, SYS_STATUS_DONE_W1C);
    return 0;
}

/* =========================================================================
 * Reference (scalar) computation
 * ========================================================================= */

/*
 * Compute C[m_row][n_col] += A[m_row][k] * B[k][n_col]  for one K-tile.
 * A = int8, B = int8, C = int32.
 * Writes to SRAM_REFERENCE (row-major, 32×32 INT32).
 * accumulate=0 → zeroes C first; accumulate=1 → adds to existing C.
 */
static void scalar_matmul(int8_t  *a,   /* 1×N row (for M=1) */
                           int8_t  *b,   /* N×N tile, row-major */
                           int32_t *c,   /* N×N output, row-major */
                           int      n,
                           int      accumulate) {
    if (!accumulate) {
        for (int j = 0; j < n * n; j++) c[j] = 0;
    }
    for (int i = 0; i < 1; i++) {        /* M=1 */
        for (int j = 0; j < n; j++) {
            int32_t acc = 0;
            for (int k = 0; k < n; k++) {
                acc += (int32_t)(int8_t)a[k] * (int32_t)(int8_t)b[k * n + j];
            }
            c[i * n + j] += acc;
        }
    }
}

/* =========================================================================
 * Test case 1: M=1, K=32, N=32
 * ========================================================================= */

static int test_case1(void) {
    printf("[DMA] case 1 (1×1 tile M=1 K=%d N=%d)... ", N, N);

    /* --- Build test data in SRAM --- */
    volatile int8_t  *const weights = (volatile int8_t  *)SRAM_WEIGHTS;
    volatile int8_t  *const inputs  = (volatile int8_t  *)SRAM_INPUTS;
    volatile int32_t *const results = (volatile int32_t *)SRAM_RESULTS;
    volatile int32_t *const ref     = (volatile int32_t *)SRAM_REFERENCE;

    /* Weight tile 0: w[i][j] = (int8_t)((i * 3 + j * 7 + 1) % 23 - 11) */
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            weights[i * N + j] = (int8_t)((i * 3 + j * 7 + 1) % 23 - 11);
        }
    }
    /* Input row: a[k] = (int8_t)((k * 5 + 3) % 19 - 9) */
    for (int k = 0; k < N; k++) {
        inputs[k] = (int8_t)((k * 5 + 3) % 19 - 9);
    }
    /* Zero-pad remaining rows of ifmap tile */
    for (int k = N; k < N * N; k++) {
        inputs[k] = 0;
    }

    /* --- Scalar reference: ref[0][j] = sum_k (inputs[k] * weights[k][j]) --- */
    /* Build non-volatile copies for scalar computation (small, on stack) */
    int8_t  a_cpu[N];
    int8_t  b_cpu[N * N];
    int32_t c_cpu[N * N];
    for (int k = 0; k < N; k++) {
        a_cpu[k] = inputs[k];
    }
    for (int i = 0; i < N * N; i++) {
        b_cpu[i] = weights[i];
    }
    scalar_matmul(a_cpu, b_cpu, c_cpu, N, 0);
    /* Write reference to SRAM */
    for (int j = 0; j < N; j++) {
        ref[j] = c_cpu[j];
    }

    /* --- DMA: SRAM weights → Weight SRAM (0x31000000) --- */
    dma_desc_write(SRAM_DESC,
                   /*src=*/SRAM_WEIGHTS,     /*dst=*/WEIGHT_SRAM_BASE,
                   /*len=*/N * N,            /*width=*/2,
                   /*src_fixed=*/0,          /*dst_fixed=*/0,
                   /*next=*/0,
                   /*poll_en=*/0, 0, 0, 0);
    dma_fire(SRAM_DESC);
    if (dma_wait() != 0) return -1;

    /* --- DMA: SRAM inputs → Ifmap SRAM (0x32000000) --- */
    dma_desc_write(SRAM_DESC,
                   /*src=*/SRAM_INPUTS,      /*dst=*/IFMAP_SRAM_BASE,
                   /*len=*/N * N,            /*width=*/2,
                   /*src_fixed=*/0,          /*dst_fixed=*/0,
                   /*next=*/0,
                   /*poll_en=*/0, 0, 0, 0);
    dma_fire(SRAM_DESC);
    if (dma_wait() != 0) return -1;

    /* --- Start systolic array (tile 0) --- */
    sys_start(0);

    /* --- DMA: Output SRAM → results, poll systolic STATUS.done first --- */
    dma_desc_write(SRAM_DESC,
                   /*src=*/OUTPUT_SRAM_BASE, /*dst=*/SRAM_RESULTS,
                   /*len=*/N * N * 4u,       /*width=*/2,
                   /*src_fixed=*/0,          /*dst_fixed=*/0,
                   /*next=*/0,
                   /*poll_en=*/1,
                   /*poll_addr=*/SYS_STATUS,
                   /*poll_mask=*/SYS_STATUS_DONE,
                   /*poll_value=*/SYS_STATUS_DONE);
    dma_fire(SRAM_DESC);
    if (dma_wait() != 0) return -1;

    /* Clear STATUS.done (W1C) for subsequent tests */
    if (sys_wait() != 0) {
        /* sys_wait polls STATUS; if already clear from DMA poll just skip */
    }

    /* --- Compare results against reference --- */
    int fail = 0;
    for (int j = 0; j < N; j++) {
        if (results[j] != ref[j]) {
            printf("FAIL @ [0][%d]: got %d expected %d\n",
                   j, (int)results[j], (int)ref[j]);
            fail = 1;
        }
    }
    if (fail) return -1;

    printf("PASS\n");
    return 0;
}

/* =========================================================================
 * Test case 2: M=1, K=64, N=64  (2×2 tiles, SW K-accumulation)
 * ========================================================================= */

#define K2 64
#define N2 64
#define TK 2   /* K-tiles = K/N */
#define TN 2   /* N-tiles = N2/N */

static int test_case2(void) {
    printf("[DMA] case 2 (2×2 tiles M=1 K=%d N=%d)... ", K2, N2);

    volatile int8_t  *const weights = (volatile int8_t  *)SRAM_WEIGHTS;
    volatile int8_t  *const inputs  = (volatile int8_t  *)SRAM_INPUTS;
    volatile int32_t *const results = (volatile int32_t *)SRAM_RESULTS;
    volatile int32_t *const accum   = (volatile int32_t *)SRAM_ACCUM;
    volatile int32_t *const ref     = (volatile int32_t *)SRAM_REFERENCE;

    /* Build weight matrix W[K2][N2] and input row A[K2] in SRAM.
     * Use different patterns from case 1 to catch sign/ordering bugs. */
    for (int i = 0; i < K2; i++) {
        for (int j = 0; j < N2; j++) {
            /* weights is laid out as: tile (tk, tn) at offset (tk*TN + tn)*N*N,
             * then within tile: row k (local) at (k * N + j_local). */
            ((volatile int8_t *)(SRAM_WEIGHTS))[i * N2 + j] =
                (int8_t)((i * 7 + j * 3 + 5) % 17 - 8);
        }
    }
    for (int k = 0; k < K2; k++) {
        inputs[k] = (int8_t)((k * 11 + 2) % 13 - 6);
    }

    /* Scalar reference: ref[0][j] = sum_{k=0}^{K2-1} A[k]*W[k][j] */
    int8_t  a_cpu[K2];
    int8_t  b_cpu[K2 * N2];
    int32_t c_cpu[N2];
    for (int k = 0; k < K2; k++) a_cpu[k] = inputs[k];
    for (int i = 0; i < K2 * N2; i++) b_cpu[i] = weights[i];
    for (int j = 0; j < N2; j++) c_cpu[j] = 0;
    for (int j = 0; j < N2; j++) {
        int32_t acc = 0;
        for (int k = 0; k < K2; k++) {
            acc += (int32_t)(int8_t)a_cpu[k] * (int32_t)(int8_t)b_cpu[k * N2 + j];
        }
        c_cpu[j] = acc;
    }
    for (int j = 0; j < N2; j++) ref[j] = c_cpu[j];

    /* Accumulator buffer: zero it */
    for (int j = 0; j < N2; j++) accum[j] = 0;

    /* ---- N-tile loop ---- */
    for (int tn = 0; tn < TN; tn++) {

        /* The full K-strip for this N-tile occupies TK consecutive 1 KB tiles.
         * Layout of SRAM_WEIGHTS: row-major K2 × N2 = 64 × 64 bytes.
         * For N-tile tn (columns [tn*N .. tn*N+N-1]):
         *   Each 32×32 K-tile (tk) for this N-tile is NOT contiguous in memory
         *   (it's column-strided).  For simplicity, we pack each tile into a
         *   small on-stack staging buffer and DMA from there.
         *
         * Staging: pack weight tile (tk, tn) into SRAM_WEIGHTS + 2*N*N
         *   (use spare space after the base weight data). */
        const uint32_t staging_base = SRAM_STAGING;

        for (int tk = 0; tk < TK; tk++) {
            /* Pack tile (tk, tn): rows [tk*N .. tk*N+N-1], cols [tn*N .. tn*N+N-1] */
            for (int ri = 0; ri < N; ri++) {
                for (int rj = 0; rj < N; rj++) {
                    int global_k = tk * N + ri;
                    int global_n = tn * N + rj;
                    ((volatile int8_t *)(staging_base))[tk * N * N + ri * N + rj] =
                        weights[global_k * N2 + global_n];
                }
            }
        }

        /* DMA both K-tiles (2 KB) from staging → Weight SRAM */
        dma_desc_write(SRAM_DESC,
                       staging_base, WEIGHT_SRAM_BASE,
                       TK * N * N,  2, 0, 0, 0,
                       0, 0, 0, 0);
        dma_fire(SRAM_DESC);
        if (dma_wait() != 0) return -1;

        /* ---- K-tile loop ---- */
        for (int tk = 0; tk < TK; tk++) {

            /* Pack input tile (tk): rows [0..0], K-slice [tk*N .. tk*N+N-1].
             * Use a_cpu (stack copy) — NOT inputs (which aliases SRAM_INPUTS and
             * is zero-padded below, destroying A[N..K2-1] before tk+1 can read it.) */
            for (int k = 0; k < N; k++) {
                ((volatile int8_t *)(SRAM_INPUTS))[k] = a_cpu[tk * N + k];
            }
            /* Zero-pad remaining rows */
            for (int k = N; k < N * N; k++) {
                ((volatile int8_t *)(SRAM_INPUTS))[k] = 0;
            }

            /* DMA inputs → Ifmap SRAM */
            dma_desc_write(SRAM_DESC,
                           SRAM_INPUTS, IFMAP_SRAM_BASE,
                           N * N, 2, 0, 0, 0,
                           0, 0, 0, 0);
            dma_fire(SRAM_DESC);
            if (dma_wait() != 0) return -1;

            /* Start systolic (tile tk selects which K-tile within Weight SRAM) */
            sys_start((uint32_t)tk);

            /* DMA Output SRAM → results, polling STATUS.done */
            dma_desc_write(SRAM_DESC,
                           OUTPUT_SRAM_BASE, SRAM_RESULTS,
                           N * N * 4u, 2, 0, 0, 0,
                           1,
                           SYS_STATUS, SYS_STATUS_DONE, SYS_STATUS_DONE);
            dma_fire(SRAM_DESC);
            if (dma_wait() != 0) return -1;

            /* Clear STATUS.done */
            if (!(mmio_read32(SYS_STATUS) & SYS_STATUS_DONE)) {
                /* already cleared by DMA poll completing */
            } else {
                mmio_write32(SYS_STATUS, SYS_STATUS_DONE_W1C);
            }

            /* Software K-accumulation: accum[tn*N .. tn*N+N-1] += results[0..N-1] */
            for (int j = 0; j < N; j++) {
                accum[tn * N + j] += results[j];
            }
        }
    }

    /* Compare accumulator against reference */
    int fail = 0;
    for (int j = 0; j < N2; j++) {
        if (accum[j] != ref[j]) {
            if (!fail) {
                printf("FAIL @ j=%d: got %d expected %d\n",
                       j, (int)accum[j], (int)ref[j]);
            }
            fail = 1;
        }
    }
    if (fail) return -1;

    printf("PASS\n");
    return 0;
}

/* =========================================================================
 * main
 * ========================================================================= */

int main(void) {
    printf("[DMA] dma_sram_test starting\n");

    int rc = 0;
    rc |= test_case1();
    rc |= test_case2();

    if (rc == 0) {
        printf("[DMA] all cases PASS\n");
    } else {
        printf("[DMA] FAIL\n");
    }
    return rc;
}
