/*
 * Bare-metal driver for the AXISystolicWrapper (32×32 INT8 systolic array).
 *
 * Memory map (from CrossbarConfig):
 *   SYSTOLIC_BASE = 0x3000_0000  (AXISystolicWrapper)
 *     BASE + 0x000  CTRL        RW  [2]=start (self-clearing), [3]=intr_en, [4]=sw_reset
 *     BASE + 0x004  STATUS      RO  [2:0]=state, [3]=done (W1C), [4]=busy
 *     BASE + 0x008  WEIGHT_TILE RW  [15:0]=tile_idx for WeightSramFetcher streaming
 *     BASE + 0x800  INPUT_BUF   WO  32×32 INT8 row-major (1024 bytes)
 *     BASE + 0xC00  OUTPUT_BUF  RO  32×32 INT32 row-major (4096 bytes)
 *
 *   WEIGHT_SRAM_BASE = 0x3100_0000  (WeightSramFetcher — separate crossbar device)
 *     64 KB on-chip weight SRAM: tile t at WEIGHT_SRAM_BASE + t * 1024
 *     DMA fills K-strip (tiles_k * 1024 bytes) before setting WEIGHT_TILE CSR.
 *
 * Usage (single 32×32 compute with Weight SRAM):
 *   // 1. DMA or CPU writes tile into WEIGHT_SRAM at WEIGHT_SRAM_BASE + tile * 1024
 *   systolic_set_weight_tile(tile_idx); // select tile to stream
 *   systolic_load_inputs(a);            // write 32×32 INT8 activation matrix
 *   systolic_sw_reset();                // (optional) clear FSM
 *   systolic_start();
 *   systolic_poll_done();               // or use IRQ
 *   systolic_read_results(c);           // read 32×32 INT32 result C = A × B
 *
 * Tiled FC (arbitrary M, K, N — multiples of 32):
 *   systolic_wl_fc()  in weight_loader.h (handles K-strip DMA + tile_idx loop)
 *
 * Compatibility: systolic_load_weights() / systolic_fc_int8() still present
 * for legacy use; they write directly to INPUT_BUF and call systolic_start().
 * NOTE: systolic_load_weights() now writes to WEIGHT_SRAM_BASE (not WEIGHT_BUF)
 * to stay consistent with Phase A RTL (WEIGHT_BUF removed from AXISystolicWrapper).
 *
 * All functions are inline — no object file needed; include this header only.
 */

#pragma once

#include <stdint.h>

/* =========================================================================
 * Hardware constants
 * ========================================================================= */

#define SYSTOLIC_BASE         UINT32_C(0x30000000)

#define SYSTOLIC_REG_CTRL     (SYSTOLIC_BASE + 0x000u)
#define SYSTOLIC_REG_STATUS   (SYSTOLIC_BASE + 0x004u)
#define SYSTOLIC_WEIGHT_TILE  (SYSTOLIC_BASE + 0x008u)  /* tile_idx CSR (Phase A) */
/* R6 weight_stream_engine CSRs (DDR4->WEIGHT_SRAM burst copy) */
#define SYSTOLIC_STR_SRC      (SYSTOLIC_BASE + 0x010u)  /* DDR4 byte address       */
#define SYSTOLIC_STR_DST      (SYSTOLIC_BASE + 0x014u)  /* WEIGHT_SRAM byte offset */
#define SYSTOLIC_STR_LEN      (SYSTOLIC_BASE + 0x018u)  /* bytes (mult. of 512)    */
#define SYSTOLIC_STR_CTRL     (SYSTOLIC_BASE + 0x01Cu)  /* W bit0 = start          */
#define SYSTOLIC_STR_STATUS   (SYSTOLIC_BASE + 0x020u)  /* R bit0=busy bit1=done bit2=err */
#define SYSTOLIC_STR_STATUS_BUSY  0x1u
#define SYSTOLIC_STR_STATUS_DONE  0x2u
#define SYSTOLIC_STR_STATUS_ERR   0x4u
#define SYSTOLIC_NUM_KTILES   (SYSTOLIC_BASE + 0x028u)  /* R4: K-tile count for auto-sequence */
#define SYSTOLIC_INPUT_BUF    (SYSTOLIC_BASE + 0x800u)
#define SYSTOLIC_OUTPUT_BUF   (SYSTOLIC_BASE + 0xC00u)

/* Weight SRAM base (Phase A: WeightSramFetcher — separate crossbar device "weight_sram")
 * Tile t occupies: WEIGHT_SRAM_BASE + t * SYSTOLIC_N * SYSTOLIC_N (1024 bytes). */
#define WEIGHT_SRAM_BASE      UINT32_C(0x31000000)
#define WEIGHT_SRAM_DATA      WEIGHT_SRAM_BASE  /* flat byte-addressed write window */
/* On-chip weight SRAM capacity (systolic_pkg WEIGHT_SRAM_NUM_TILES). A K-strip
 * with more than this many 32x32 tiles (K > WEIGHT_SRAM_TILES*32) must be filled
 * and consumed in chunks — see systolic_wl_fc().
 * MUST equal systolic_pkg::WEIGHT_SRAM_NUM_TILES (32 since R4/v93 — halved from 64
 * to free BRAM for array-region routing; matches the auto-seq chunk = 32). */
#define WEIGHT_SRAM_TILES     UINT32_C(32)

/* Ifmap SRAM base (Phase B: IfmapSramFeeder — separate crossbar device "ifmap_sram")
 * 1 KB window: row r, col c at IFMAP_SRAM_BASE + r * SYSTOLIC_N + c. */
#define IFMAP_SRAM_BASE       UINT32_C(0x32000000)
#define IFMAP_SRAM_DATA       IFMAP_SRAM_BASE  /* flat byte-addressed write window */

/* Output SRAM base (Phase C: OutputSramDrainer — separate crossbar device "output_sram")
 * 4 KB window: row m, col j at OUTPUT_SRAM_BASE + (m * SYSTOLIC_N + j) * 4.
 * SYSTOLIC_OUTPUT_BUF (0x30000C00) reads now return SLVERR — use OUTPUT_SRAM_BASE. */
#define OUTPUT_SRAM_BASE      UINT32_C(0x33000000)
#define OUTPUT_SRAM_DATA      OUTPUT_SRAM_BASE  /* flat word-addressed read window */

/* CTRL bit positions */
#define SYSTOLIC_CTRL_START     (1u << 2)
#define SYSTOLIC_CTRL_INTR_EN   (1u << 3)
#define SYSTOLIC_CTRL_SW_RESET  (1u << 4)
#define SYSTOLIC_CTRL_ACCUMULATE (1u << 5)  /* R3: drainer K-tile accumulate (held) */
#define SYSTOLIC_CTRL_AUTOSEQ   (1u << 6)   /* R4: controller K-tile auto-sequence (held) */

/* STATUS bit positions */
#define SYSTOLIC_STATUS_DONE    (1u << 3)
#define SYSTOLIC_STATUS_BUSY    (1u << 4)
#define SYSTOLIC_STATUS_DONE_W1C SYSTOLIC_STATUS_DONE

/* Array dimensions */
#define SYSTOLIC_N 32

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
 * Control register operations
 * ========================================================================= */

/* Issue a synchronous software reset.  Clears FSM and status; buffers persist. */
static inline void systolic_sw_reset(void) {
    mmio_write32(SYSTOLIC_REG_CTRL, SYSTOLIC_CTRL_SW_RESET);
    /* The self-clearing bit is consumed on the next clock edge; one MMIO read
     * is sufficient fence on in-order RV32 with a synchronous AXI interconnect. */
    (void)mmio_read32(SYSTOLIC_REG_STATUS);
}

/* Enable interrupt.  irq_o asserts level-high when STATUS.done becomes 1. */
static inline void systolic_enable_irq(void) {
    mmio_write32(SYSTOLIC_REG_CTRL, SYSTOLIC_CTRL_INTR_EN);
}

/* Disable interrupt. */
static inline void systolic_disable_irq(void) {
    mmio_write32(SYSTOLIC_REG_CTRL, 0u);
}

/* =========================================================================
 * PLIC (Platform-Level Interrupt Controller) — systolic IRQ support
 *
 * systolic_irq_o is wired to ext_intrs[0] in lpu_soc.sv, which maps to
 * PLIC source 1 (source 0 is reserved as "no interrupt" in the RISC-V spec).
 *
 * PLIC base: 0x0C000000 (64 MB region; see CrossbarConfig.scala).
 * Register layout mirrors Plic.scala:
 *   PRIORITY(n) = BASE + n*4        source n priority (write ≥1 to unmask)
 *   PENDING     = BASE + 0x001000   read-only; bit n set when source n fires
 *   LE          = BASE + 0x001080   level/edge select (0=level, 1=edge per src)
 *   ENABLE      = BASE + 0x002000   M-mode context 0 enable bitmap
 *   THRESHOLD   = BASE + 0x200000   M-mode context 0 priority threshold
 *   CLAIM       = BASE + 0x200004   read=claim highest pending; write=complete
 * ========================================================================= */

#define PLIC_BASE              UINT32_C(0x0C000000)
#define PLIC_PRIORITY(n)       (PLIC_BASE + (uint32_t)(n) * 4u)
#define PLIC_PENDING           (PLIC_BASE + 0x001000u)
#define PLIC_LE                (PLIC_BASE + 0x001080u)
#define PLIC_ENABLE            (PLIC_BASE + 0x002000u)
#define PLIC_THRESHOLD         (PLIC_BASE + 0x200000u)
#define PLIC_CLAIM             (PLIC_BASE + 0x200004u)

#define PLIC_SYSTOLIC_SRC      1u   /* systolic_irq_o → ext_intrs[0] → source 1 */

/* RISC-V CSR helpers (inline asm; csr argument must be a string literal) */
#define SYSTOLIC_CSR_SET(csr, mask) \
    __asm__ volatile("csrs " csr ", %0" :: "r"((uint32_t)(mask)))
#define SYSTOLIC_CSR_CLEAR(csr, mask) \
    __asm__ volatile("csrc " csr ", %0" :: "r"((uint32_t)(mask)))
#define SYSTOLIC_WFI() \
    __asm__ volatile("wfi")

#define MSTATUS_MIE  0x8u    /* mstatus[3]: machine global interrupt enable */
#define MIE_MEIE     0x800u  /* mie[11]: machine external interrupt enable */

/*
 * systolic_plic_init() — one-time PLIC configuration for systolic interrupt.
 *
 * Call once at startup, before the first systolic_wait_irq().  Safe to call
 * multiple times (idempotent register writes).
 *
 * Configures:
 *   - PLIC source 1 priority = 1 (above default threshold 0)
 *   - Level-triggered mode (matches systolic irq_o level-high assertion)
 *   - M-mode context 0 enable bitmap: source 1 enabled
 *   - Threshold = 0 (accept any active interrupt)
 *   - mie.MEIE = 1 (PLIC → core external interrupt path open)
 *
 * Does NOT set mstatus.MIE — systolic_wait_irq() controls that locally
 * around each WFI to avoid unexpected interruptions.
 */
static inline void systolic_plic_init(void) {
    mmio_write32(PLIC_PRIORITY(PLIC_SYSTOLIC_SRC), 1u);   /* priority = 1 */
    mmio_write32(PLIC_LE,        0u);                      /* level-triggered */
    mmio_write32(PLIC_ENABLE,    1u << PLIC_SYSTOLIC_SRC); /* enable source 1 */
    mmio_write32(PLIC_THRESHOLD, 0u);                      /* threshold = 0   */
    SYSTOLIC_CSR_SET("mie", MIE_MEIE);                     /* open PLIC path  */
}

/*
 * systolic_wait_irq() — wait for systolic completion using PLIC + WFI.
 *
 * Use instead of systolic_poll_done() when SYSTOLIC_CTRL_INTR_EN is set.
 * Requires systolic_plic_init() to have been called once at startup.
 *
 * Saves ~130 MMIO polling reads per tile by sleeping the core until the
 * PLIC fires.  Latency penalty: ~10 cycles PLIC claim overhead vs. 0 for
 * polling, negligible compared to 132 cycles of compute.
 *
 * Protocol:
 *   1. Enable mstatus.MIE (global IRQ enable — scoped to this function)
 *   2. WFI — core sleeps; wakes on any pending M-mode interrupt
 *   3. Disable mstatus.MIE before touching shared state
 *   4. Claim PLIC: read CLAIM → clears pending for source 1
 *   5. W1C-clear STATUS.done on systolic wrapper
 *   6. Complete PLIC claim: write CLAIM → re-arms level gateway
 */
static inline void systolic_wait_irq(void) {
    SYSTOLIC_CSR_SET("mstatus", MSTATUS_MIE);   /* enable global IRQ */
    SYSTOLIC_WFI();                              /* sleep until PLIC fires */
    SYSTOLIC_CSR_CLEAR("mstatus", MSTATUS_MIE); /* disable before claim */
    uint32_t claim_id = mmio_read32(PLIC_CLAIM);
    mmio_write32(SYSTOLIC_REG_STATUS, SYSTOLIC_STATUS_DONE_W1C);
    if (claim_id != 0u) {
        mmio_write32(PLIC_CLAIM, claim_id);     /* complete → re-arm gateway */
    }
}

/* Set the tile index for WeightSramFetcher streaming (Phase A).
 *
 * Must be called before systolic_start() for each K-tile compute.
 * Selects which 1 KB tile in the on-chip Weight SRAM the hardware will stream
 * into the PE weight registers during ST_LOAD_WEIGHTS.
 *
 * tile_idx: 0 .. (WEIGHT_SRAM_TILES - 1).  For a K-strip loaded at
 *           WEIGHT_SRAM_BASE, tile tk is at WEIGHT_SRAM_BASE + tk * 1024,
 *           so systolic_set_weight_tile(tk) selects that tile.
 */
static inline void systolic_set_weight_tile(uint16_t tile_idx) {
    mmio_write32(SYSTOLIC_WEIGHT_TILE, (uint32_t)tile_idx);
}

/* Trigger computation.  Must be called after setting tile_idx and loading inputs. */
static inline void systolic_start(void) {
    mmio_write32(SYSTOLIC_REG_CTRL, SYSTOLIC_CTRL_START);
}

/* Trigger computation with interrupt enabled (atomic START + INTR_EN).
 * Use with systolic_wait_irq() instead of systolic_start() + systolic_poll_done(). */
static inline void systolic_start_with_irq(void) {
    mmio_write32(SYSTOLIC_REG_CTRL, SYSTOLIC_CTRL_START | SYSTOLIC_CTRL_INTR_EN);
}

/* R3: trigger a compute that ACCUMULATES into the OutputSramDrainer (accum=1) or
 * overwrites it (accum=0, the first K-tile). use_irq selects IRQ vs poll completion.
 * The CTRL accumulate bit is a held level — the drainer reads it when it captures
 * the result row, which is after the compute the same start kicked off. */
static inline void systolic_start_accumulate(int accum, int use_irq) {
    uint32_t ctrl = SYSTOLIC_CTRL_START
                  | (use_irq ? SYSTOLIC_CTRL_INTR_EN : 0u)
                  | (accum   ? SYSTOLIC_CTRL_ACCUMULATE : 0u);
    mmio_write32(SYSTOLIC_REG_CTRL, ctrl);
}

/* R4: set the number of K-tiles the controller auto-sequences per start. */
static inline void systolic_set_num_ktiles(uint32_t n) {
    mmio_write32(SYSTOLIC_NUM_KTILES, n);
}

/* R4: start an auto-sequenced K-strip (M=1).  The controller walks num_ktiles
 * K-tiles itself (selecting WEIGHT_SRAM tile + ifmap K-tile per step, drainer
 * accumulating) and raises ONE done/IRQ at the end.  Set num_ktiles via
 * systolic_set_num_ktiles() first.  accum_carry=1 forces tile 0 to accumulate
 * too (for chunks 2..n of a K-strip that spans more than one ifmap pass);
 * chunk 1 uses accum_carry=0 so tile 0 overwrites. */
static inline void systolic_start_autoseq(int accum_carry, int use_irq) {
    uint32_t ctrl = SYSTOLIC_CTRL_START | SYSTOLIC_CTRL_AUTOSEQ
                  | (use_irq     ? SYSTOLIC_CTRL_INTR_EN    : 0u)
                  | (accum_carry ? SYSTOLIC_CTRL_ACCUMULATE : 0u);
    mmio_write32(SYSTOLIC_REG_CTRL, ctrl);
}

/* Poll STATUS until done bit is set, then W1C-clear it.
 * Returns number of poll iterations (useful for benchmarking). */
static inline uint32_t systolic_poll_done(void) {
    uint32_t iters = 0;
    uint32_t status;
    do {
        status = mmio_read32(SYSTOLIC_REG_STATUS);
        iters++;
    } while (!(status & SYSTOLIC_STATUS_DONE));
    /* W1C clear */
    mmio_write32(SYSTOLIC_REG_STATUS, SYSTOLIC_STATUS_DONE_W1C);
    return iters;
}

/* =========================================================================
 * Buffer load/read operations
 * ========================================================================= */

/*
 * Write a 32×32 INT8 weight matrix into Weight SRAM tile 0, then select tile 0.
 *
 * weights: row-major INT8 array, shape [SYSTOLIC_N][SYSTOLIC_N].
 *          weights[row * SYSTOLIC_N + col] = B[row][col].
 *
 * Phase A: writes to WEIGHT_SRAM_BASE (tile 0 in WeightSramFetcher SRAM).
 * Automatically sets WEIGHT_TILE CSR = 0 so the hardware streams tile 0.
 * For multi-tile workloads use weight_loader.h / systolic_wl_fc() instead.
 */
static inline void systolic_load_weights(const int8_t *weights) {
    const uint32_t *src = (const uint32_t *)((const void *)weights);
    volatile uint32_t *dst = (volatile uint32_t *)WEIGHT_SRAM_DATA;
    /* 32*32 = 1024 bytes = 256 32-bit words */
    for (int i = 0; i < (SYSTOLIC_N * SYSTOLIC_N) / 4; i++) {
        dst[i] = src[i];
    }
    systolic_set_weight_tile(0u);
}

/*
 * Write a 32×32 INT8 activation matrix into the Ifmap SRAM (Phase B).
 *
 * inputs: row-major INT8 array, shape [SYSTOLIC_N][SYSTOLIC_N].
 *         inputs[row * SYSTOLIC_N + col] = A[row][col].
 *
 * Phase B: writes to IFMAP_SRAM_DATA (IfmapSramFeeder at 0x32000000).
 * SYSTOLIC_INPUT_BUF (0x30000800) writes are silently ignored by the wrapper.
 */
static inline void systolic_load_inputs(const int8_t *inputs) {
    const uint32_t *src = (const uint32_t *)((const void *)inputs);
    volatile uint32_t *dst = (volatile uint32_t *)IFMAP_SRAM_DATA;
    /* 32*32 = 1024 bytes = 256 32-bit words */
    for (int i = 0; i < (SYSTOLIC_N * SYSTOLIC_N) / 4; i++) {
        dst[i] = src[i];
    }
}

/*
 * Read the 32×32 INT32 result matrix from OutputSramDrainer (Phase C).
 *
 * results: row-major INT32 array, shape [SYSTOLIC_N][SYSTOLIC_N].
 *          results[row * SYSTOLIC_N + col] = C[row][col].
 *
 * Phase C: reads from OUTPUT_SRAM_BASE (0x33000000).
 * SYSTOLIC_OUTPUT_BUF (0x30000C00) now returns SLVERR — do not use.
 *
 * Must be called after systolic_poll_done() (or after IRQ).
 */
static inline void systolic_read_results(int32_t *results) {
    volatile int32_t *src = (volatile int32_t *)OUTPUT_SRAM_DATA;
    for (int i = 0; i < SYSTOLIC_N * SYSTOLIC_N; i++) {
        results[i] = src[i];
    }
}

/*
 * Convenience: read a single result element C[row][col] from OutputSramDrainer.
 */
static inline int32_t systolic_read_result(int row, int col) {
    volatile int32_t *src = (volatile int32_t *)OUTPUT_SRAM_DATA;
    return src[row * SYSTOLIC_N + col];
}

/*
 * Read and dequantise: INT32 accumulator → float32, then optionally requantise
 * back to INT8 for chained layers.
 *
 * systolic_dequant_results()
 *   Reads the 32×32 INT32 tile from OutputSramDrainer, scales each element by
 *   (scale_a * scale_b), and writes the result as float32.
 *
 *   out_fp32 : row-major float32 array [SYSTOLIC_N][SYSTOLIC_N]
 *   scale_a  : quantisation scale of input activations  (fp32 ≈ int8 * scale_a)
 *   scale_b  : quantisation scale of weight matrix      (fp32 ≈ int8 * scale_b)
 *
 *   Accumulated value: C_int32 = sum_k(A_int8[k] * B_int8[k])
 *   Float result:      C_fp32  = C_int32 * scale_a * scale_b
 *
 * Must be called after systolic_poll_done().  Reads are direct MMIO word reads.
 */
static inline void systolic_dequant_results(float *out_fp32,
                                             float  scale_a,
                                             float  scale_b) {
    volatile int32_t *src   = (volatile int32_t *)OUTPUT_SRAM_DATA;
    float             joint = scale_a * scale_b;
    for (int i = 0; i < SYSTOLIC_N * SYSTOLIC_N; i++) {
        out_fp32[i] = (float)src[i] * joint;
    }
}

/*
 * systolic_requant_results()
 *   Reads INT32 tile, dequantises to float, then re-quantises to INT8 with the
 *   supplied output scale.  Suitable for feeding results directly into the next
 *   INT8 layer without an intermediate float buffer.
 *
 *   out_int8 : row-major INT8 array [SYSTOLIC_N][SYSTOLIC_N]  (output)
 *   scale_a  : input activation scale
 *   scale_b  : weight scale
 *   scale_out: output activation scale for re-quantisation
 *              (int8_out ≈ fp32_val / scale_out, clamped to [-128, 127])
 *
 * Must be called after systolic_poll_done().
 */
static inline void systolic_requant_results(int8_t *out_int8,
                                             float   scale_a,
                                             float   scale_b,
                                             float   scale_out) {
    volatile int32_t *src   = (volatile int32_t *)OUTPUT_SRAM_DATA;
    float             joint = scale_a * scale_b;
    float             inv   = (scale_out > 0.0f) ? 1.0f / scale_out : 0.0f;
    for (int i = 0; i < SYSTOLIC_N * SYSTOLIC_N; i++) {
        float  fp  = (float)src[i] * joint * inv;
        int    q   = (int)(fp + (fp >= 0.0f ? 0.5f : -0.5f));  /* round-half-away */
        out_int8[i] = (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
    }
}

/* =========================================================================
 * All-in-one 32×32 compute
 * ========================================================================= */

/*
 * Compute C = A × B for 32×32 INT8 matrices, returning INT32 results.
 *
 * a[32][32], b[32][32] row-major INT8 input.
 * c[32][32] row-major INT32 output (C = A × B; raw accumulation, no bias/scale).
 */
static inline void systolic_matmul_32x32(const int8_t *a,
                                          const int8_t *b,
                                          int32_t      *c) {
    systolic_load_weights(b);
    systolic_load_inputs(a);
    systolic_start();
    systolic_poll_done();
    systolic_read_results(c);
}

/* =========================================================================
 * Tiled fully-connected: C[1][N] = A[1][K] × B[K][N]
 *
 * Computes a single-batch (batch=1) fully-connected layer:
 *   c[n] = sum_k( a[k] * b[k][n] )  for n=0..N-1
 *
 * K and N must both be multiples of 32.
 *
 * Tiling strategy (weight-stationary):
 *   For each N-tile (32 cols of B at a time):
 *     For each K-tile (32 rows of B / cols of A):
 *       - Load 32×32 tile of B into hardware WEIGHT_BUF.
 *       - Load single A row (1×32) broadcast across all 32 INPUT_BUF rows.
 *       - Compute — hardware returns C_tile[1][32] = A_tile × B_tile.
 *       - Accumulate result row into c[nn..nn+31].
 *
 * Note: The hardware computes a 32×32 matrix multiply each invocation.
 * For batch=1 (single activation vector), all 32 INPUT_BUF rows carry the
 * same 32-element slice of A so that output_buf[0][j] == output_buf[m][j]
 * for all m.  We only consume output_buf[0][j].
 * ========================================================================= */

/*
 * systolic_fc_int8 — tiled INT8 FC for single-batch inference.
 *
 * @param K         Accumulation depth (cols of A / rows of B); multiple of 32.
 * @param N         Output width (cols of B); multiple of 32.
 * @param a         Activation vector [K], INT8.
 * @param b         Weight matrix [K][N], INT8, row-major.
 * @param c         Output accumulation [N], INT32 (caller must zero before call
 *                  if accumulating across calls; this function initialises to 0).
 *
 * After return, c[n] = sum_k( a[k] * b[k][n] ).  No quantisation/bias applied.
 */
static inline void systolic_fc_int8(int K, int N,
                                    const int8_t *a,
                                    const int8_t *b,
                                    int32_t      *c) {
    /* Temporaries on the stack — 32×32 INT8 + 32×32 INT32 = 1024 + 4096 bytes */
    int8_t  a_tile[SYSTOLIC_N * SYSTOLIC_N];
    int8_t  b_tile[SYSTOLIC_N * SYSTOLIC_N];
    int32_t c_tile[SYSTOLIC_N * SYSTOLIC_N];

    /* Zero output accumulator */
    for (int n = 0; n < N; n++) c[n] = 0;

    for (int nn = 0; nn < N; nn += SYSTOLIC_N) {
        for (int kk = 0; kk < K; kk += SYSTOLIC_N) {

            /* Pack B tile: B[kk..kk+31][nn..nn+31] into row-major b_tile[32][32].
             * B is stored as B[K][N] row-major: B[k][n] = b[k*N + n]. */
            for (int ki = 0; ki < SYSTOLIC_N; ki++) {
                for (int ni = 0; ni < SYSTOLIC_N; ni++) {
                    b_tile[ki * SYSTOLIC_N + ni] = b[(kk + ki) * N + (nn + ni)];
                }
            }

            /* Broadcast the 32-element A slice across all 32 INPUT rows.
             * A[1][K] slice: a[kk..kk+31].  All rows of a_tile are identical
             * so every output row gives the same result: c_tile[m][j] = c[nn+j]. */
            for (int mi = 0; mi < SYSTOLIC_N; mi++) {
                for (int ki = 0; ki < SYSTOLIC_N; ki++) {
                    a_tile[mi * SYSTOLIC_N + ki] = a[kk + ki];
                }
            }

            /* Invoke hardware and read result row 0 */
            systolic_matmul_32x32(a_tile, b_tile, c_tile);

            /* Accumulate row 0 of result into output (all rows are identical) */
            for (int ni = 0; ni < SYSTOLIC_N; ni++) {
                c[nn + ni] += c_tile[ni];   /* row 0, col ni */
            }
        }
    }
}
