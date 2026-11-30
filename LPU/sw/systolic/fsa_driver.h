#pragma once

#include <stdint.h>

/* =========================================================================
 * FSA Hardware Registers (Base 0x30000000)
 * Target: AXI4FSA, FSA32X32Int8Config (32x32 array, INT8 inputs, INT32 accumulate,
 *         8 DMA channels x 128-bit).  hdl/verilog/fsa/ is generated from
 *         chipyard-fsa generators/fsa (Configs.fsa32x32 + Int8ArithmeticImpl).
 * ========================================================================= */
#define FSA_BASE            UINT32_C(0x30000000)
#define FSA_REG_INST_QUEUE  (FSA_BASE + 0x000u)  /* W : push one 32-bit raw instruction word            */
#define FSA_REG_START       (FSA_BASE + 0x004u)  /* W : bit0 = set_active (start executing the queue)   */
#define FSA_REG_STATE       (FSA_BASE + 0x008u)  /* R : 0 IDLE, 1 ACTIVE, 2 DONE  (NOT at +0x004: that
                                                  *     offset is write-only and reads back 0)           */
#define FSA_REG_PERF_EXEC   (FSA_BASE + 0x00Cu)  /* R : perf counters, +0x04 apart:                      */
#define FSA_REG_PERF_MXBUB  (FSA_BASE + 0x010u)  /*     exec time, matrix bubble, matrix active,         */
#define FSA_REG_PERF_MXACT  (FSA_BASE + 0x014u)  /*     DMA active, raw inst, matrix inst, DMA inst,     */
#define FSA_REG_PERF_DMAACT (FSA_BASE + 0x018u)  /*     fence count, enqueued / dequeued words           */
#define FSA_REG_ENQ_CNT     (FSA_BASE + 0x02Cu)
#define FSA_REG_DEQ_CNT     (FSA_BASE + 0x030u)

/* WP1 (v107_wp1): Hardware K-Tile Micro-Sequencer CSRs (0x34 .. 0x48) */
#define FSA_REG_SEQ_W_BASE   (FSA_BASE + 0x034u)  /* R/W: 32-bit DDR4 base address of weight tensor      */
#define FSA_REG_SEQ_A_BASE   (FSA_BASE + 0x038u)  /* R/W: a_spad_base (M=1) or a_tiled_base SRAM (M=32)  */
#define FSA_REG_SEQ_CFG      (FSA_BASE + 0x03Cu)  /* R/W: [1:0]mode [11:4]K [19:12]B [27:20]acc0 [30:28] */
#define FSA_REG_SEQ_OUT_BASE (FSA_BASE + 0x040u)  /* R/W: 32-bit SRAM destination address for Store C    */
#define FSA_REG_SEQ_GO       (FSA_BASE + 0x044u)  /* W  : bit[0]=1 triggers HW sequencer launch          */
#define FSA_REG_SEQ_STATUS   (FSA_BASE + 0x044u)  /* R  : {11'd0, state[3:0], words_pushed[15:0], busy}  */
#define FSA_REG_SEQ_MAGIC    (FSA_BASE + 0x048u)  /* R  : constant 0x53455107 ("SEQ\x07")                */

#define FSA_SEQ_MAGIC_VAL    0x53455107u
#define FSA_SEQ_MODE_M1_S4   0u
#define FSA_SEQ_MODE_M1_S3   1u
#define FSA_SEQ_MODE_M32     2u
#define FSA_SEQ_FLG_STORE_C  (1u << 28)
#define FSA_SEQ_FLG_STOP     (1u << 29)
#define FSA_SEQ_FLG_START    (1u << 30)

#define FSA_STATE_IDLE      0u
#define FSA_STATE_ACTIVE    1u
#define FSA_STATE_DONE      2u

/* PLIC (Platform-Level Interrupt Controller) */
#define PLIC_BASE           UINT32_C(0x0C000000)
#define PLIC_PRIORITY(n)    (PLIC_BASE + (uint32_t)(n) * 4u)
#define PLIC_LE             (PLIC_BASE + 0x001080u)
#define PLIC_ENABLE         (PLIC_BASE + 0x002000u)
#define PLIC_THRESHOLD      (PLIC_BASE + 0x200000u)
#define PLIC_CLAIM          (PLIC_BASE + 0x200004u)
#define PLIC_FSA_SRC        1u   /* FSA done IRQ -> ext_intrs[0] -> PLIC source 1 */

#define MSTATUS_MIE         0x8u
#define MIE_MEIE            0x800u

#ifdef FSA_HOST_TEST
#define FSA_CSR_SET(csr, mask)   ((void)(mask))
#define FSA_CSR_CLEAR(csr, mask) ((void)(mask))
#define FSA_WFI()                ((void)0)
#else
#define FSA_CSR_SET(csr, mask)   __asm__ volatile("csrs " csr ", %0" :: "r"((uint32_t)(mask)))
#define FSA_CSR_CLEAR(csr, mask) __asm__ volatile("csrc " csr ", %0" :: "r"((uint32_t)(mask)))
#define FSA_WFI()                __asm__ volatile("wfi")
#endif

/* Instruction Types */
#define FSA_INST_TYPE_FENCE   0u
#define FSA_INST_TYPE_MATRIX  1u
#define FSA_INST_TYPE_DMA     2u

/* Matrix Functions (generators/fsa/src/main/scala/fsa/isa/ISA.scala) */
#define FSA_MX_LOAD_STATIONARY         0u
#define FSA_MX_ATTENTION_SCORE_COMPUTE 1u   /* S = Q @ K^T -> max -> exp2(P) -> rowsum L into AccRAM */
#define FSA_MX_ATTENTION_VALUE_COMPUTE 2u   /* O_unnorm = P @ V -> AccRAM                            */
#define FSA_MX_ATTENTION_LSE_NORM_SCALE 3u  /* scale = 2^24 / L (pipelined reciprocal in AccUnit)    */
#define FSA_MX_ATTENTION_LSE_NORM      4u   /* O = (O_unnorm * scale) >> 24 in-place in AccRAM       */
#define FSA_MX_GEMM                    5u   /* GEMMExecPlan: C += M x S^T                            */
#define FSA_MX_ATTENTION_SCORE_PRE     6u   /* Pass 1 for d_head=64: S0 = Q0 @ K0^T -> AccRAM        */
#define FSA_MX_ATTENTION_SCORE_ACCUM   7u   /* Pass 2 for d_head=64: S = Q1 @ K1^T + S0 -> Softmax   */
#define FSA_MX_GEMM_M1                 8u   /* V3.3.0: single-row M=1 GEMM (66 cyc/K-tile)           */
#define FSA_MX_LOAD_SHADOW             9u   /* V3.3.0: load W into PE regShadow (bypasses delayer)   */
#define FSA_MX_GEMM_M1_SWAP           10u   /* V3.3.0: 1-cyc parallel regShadow->reg swap + M=1 GEMM */

/* Compile-time toggle: 1 = V3.3.0-beta (default on FPGA), 0 = legacy v103 (default in FSA_HOST_TEST) */
#ifndef FSA_V330
#ifdef FSA_HOST_TEST
#define FSA_V330 0
#else
#define FSA_V330 1
#endif
#endif

/* Batched Ping-Pong Store C window (4 KB total, strictly below SRAM_CACHE_BASE 0x20081000) */
#define FSA_V330_BATCH_MAX   16u            /* Max buffer capacity: 16 N-tiles x 128 B = 2 KB/buf    */
#define FSA_V330_BUF0        0x20080000u    /* 2 KB: 0x20080000 .. 0x200807FF (even batches)         */
#define FSA_V330_BUF1        0x20080800u    /* 2 KB: 0x20080800 .. 0x20080FFF (odd batches)          */

/* Fit-in-IQ Ping-Pong batch sizes (RTL v106 rawInstQueue = Queue512_UInt32 = 512 raw 32-bit words):
 *   - K = 24 (QKV/OutProj/FC1/LM-Head): 1 N-tile = 240 words -> B = 2 uses 486 <= 512 words!
 *     (2 evenly divides 24, 72, 96 -> zero tail batches in QKV/OutProj/FC1; LM-Head tail = 1)
 *   - K = 96 (FC2): 1 N-tile = 960 words -> B = 1 (live-drained after START; divides 24 cleanly)
 * Override with -DFSA_V330_BATCH_K24=4 (etc.) for board A/B tuning without code changes. */
#ifndef FSA_V330_BATCH_K24
#define FSA_V330_BATCH_K24   2u
#endif
#ifndef FSA_V330_BATCH_K96
#define FSA_V330_BATCH_K96   1u
#endif

/* DMA Functions */
#define FSA_DMA_LD_SRAM        0u   /* External Memory -> SPAD */
#define FSA_DMA_ST_SRAM        1u   /* ACC -> External Memory */

/* Array geometry (Configs.defaultFSAParams(32, 32, 8)):
 *   scratchpad row  = FSA_N INT8  = 32 B      (spadRows = 2*cols + 4*rows = 192)
 *   accumulator row = FSA_N INT32 = 128 B     (accRows  = 1 + rows        = 33)  */
#define FSA_N                  32
#define FSA_I8_ROW_BYTES       (1u * FSA_N)
#define FSA_I32_ROW_BYTES      (4u * FSA_N)
#define FSA_SPAD_STAT_ROW      0u            /* stationary tile occupies spad rows  0..FSA_N-1   */
#define FSA_SPAD_MOV_ROW       FSA_N         /* moving tile occupies spad rows FSA_N..2*FSA_N-1  */
#define FSA_SPAD_VAL_ROW       (2u * FSA_N)  /* V tile for attention occupies 2*FSA_N..3*FSA_N-1 */
#define FSA_ACC_OUT_ROW        0u            /* output tile O/C occupies acc rows 0..FSA_N-1     */
#define FSA_ACC_LSE_ROW        FSA_N         /* rowsum L occupies acc row FSA_N (row 32)         */

/* Instruction-word field widths (generators/fsa isa/ISA.scala): the address fields are always
 * 20 bits wide in the word, independent of the array size; the decoder drops the unused MSBs. */
#define FSA_ADDR_MASK          0xFFFFFu

/* =========================================================================
 * Low-level MMIO Helpers
 * (override FSA_MMIO_WRITE / FSA_MMIO_READ and define FSA_HOST_TEST to unit-test the instruction
 *  encoding on a build machine without a RISC-V toolchain)
 * ========================================================================= */
#ifndef FSA_MMIO_WRITE
#define FSA_MMIO_WRITE(addr, val) (*((volatile uint32_t *)(addr)) = (uint32_t)(val))
#endif
#ifndef FSA_MMIO_READ
#define FSA_MMIO_READ(addr)       (*((volatile uint32_t *)(addr)))
#endif
static inline void fsa_write_word(uint32_t word) {
    FSA_MMIO_WRITE(FSA_REG_INST_QUEUE, word);
}

static inline void fsa_start(void) {
    FSA_MMIO_WRITE(FSA_REG_START, 1u);  /* set_active = 1 */
}

static inline uint32_t fsa_get_state(void) {
    return FSA_MMIO_READ(FSA_REG_STATE);
}

/* WP1 (v107_wp1): Wait until HW K-tile sequencer finishes pushing and drains all B acks */
static inline void fsa_v107_seq_wait_idle(void) {
    while (FSA_MMIO_READ(FSA_REG_SEQ_STATUS) & 1u) {}
}

/* WP1 (v107_wp1): Configure CSRs 0x34..0x40 and fire 0x44 SEQ_GO (5 MMIO writes total) */
static inline void fsa_v107_seq_launch(
    uint32_t mode, uint32_t w_base, uint32_t a_base,
    uint32_t k_tiles, uint32_t batch_n, uint32_t acc_row0,
    uint32_t out_base, uint32_t flags)
{
    fsa_v107_seq_wait_idle();
    uint32_t cfg = (mode & 3u)
                 | ((k_tiles  & 0xFFu) << 4)
                 | ((batch_n  & 0xFFu) << 12)
                 | ((acc_row0 & 0xFFu) << 20)
                 | flags;
    FSA_MMIO_WRITE(FSA_REG_SEQ_W_BASE,   w_base);
    FSA_MMIO_WRITE(FSA_REG_SEQ_A_BASE,   a_base);
    FSA_MMIO_WRITE(FSA_REG_SEQ_CFG,      cfg);
    FSA_MMIO_WRITE(FSA_REG_SEQ_OUT_BASE, out_base);
    FSA_MMIO_WRITE(FSA_REG_SEQ_GO,       1u);
}

/* =========================================================================
 * Interrupt Control via PLIC
 * ========================================================================= */
static inline void fsa_plic_init(void) {
    FSA_MMIO_WRITE(PLIC_PRIORITY(PLIC_FSA_SRC), 1u);
    FSA_MMIO_WRITE(PLIC_LE,                     0u);   /* Level-triggered */
    FSA_MMIO_WRITE(PLIC_ENABLE,                 1u << PLIC_FSA_SRC);
    FSA_MMIO_WRITE(PLIC_THRESHOLD,              0u);
    FSA_CSR_SET("mie", MIE_MEIE);
}

static inline void fsa_poll_done(void) {
#if defined(FSA_V107_SEQ) && !defined(FSA_HOST_TEST)
    fsa_v107_seq_wait_idle();
#endif
    while ((fsa_get_state() & 3u) != FSA_STATE_DONE) {}
}

/* Wait N clock cycles for the 32-lane delayer & AccRAM writeback pipeline to drain. */
static inline void fsa_drain_cycles(uint32_t cycles) {
#ifdef FSA_HOST_TEST
    (void)cycles;
#else
    uint32_t t0, t1;
    __asm__ volatile("csrr %0, mcycle" : "=r"(t0));
    do {
        __asm__ volatile("csrr %0, mcycle" : "=r"(t1));
    } while ((uint32_t)(t1 - t0) < cycles);
#endif
}

/* Note: PLIC level-triggered IRQ on FSA_STATE_DONE can re-latch PENDING[1]=1 before
 * FSA_START=1 clears io_irq. Use state polling (fsa_poll_done) to avoid spurious traps. */
static inline void fsa_wait_irq(void) {
    fsa_poll_done();
}

/* =========================================================================
 * Instruction Builders (field layout from generators/fsa isa/ISA.scala and siblings)
 * ========================================================================= */

/* Push a FENCE instruction (1 word) */
static inline void fsa_push_fence(int stop, int dma, int matrix) {
    uint32_t w = (FSA_INST_TYPE_FENCE << 29)
               | (((uint32_t)matrix & 1u) << 28)
               | (((uint32_t)dma    & 1u) << 27)
               | (((uint32_t)stop   & 1u) << 26);
    fsa_write_word(w);
}

/* Semaphore field of an instruction header (kernel.py):
 *   [28:24] semId  [23] acquireValid  [22:20] acquireVal  [19] releaseValid  [18:16] releaseVal
 * A DMA instruction MUST set releaseValid, otherwise the decoder never accepts the next
 * instruction. */
static inline uint32_t fsa_sem_bits(int sem_id, int acq, int acq_val, int rel, int rel_val) {
    return (((uint32_t)sem_id  & 0x1Fu) << 24)
         | (((uint32_t)acq     & 1u)    << 23)
         | (((uint32_t)acq_val & 0x7u)  << 20)
         | (((uint32_t)rel     & 1u)    << 19)
         | (((uint32_t)rel_val & 0x7u)  << 16);
}

/* Matrix scratchpad-word flags (bits [6:4] of the spad word) */
#define FSA_MXF_DELAY_OUTPUT  0x1u   /* skew the FSA_N input rows (row i delayed by i cycles) - REQUIRED for GEMM */
#define FSA_MXF_REV_OUTPUT    0x2u
#define FSA_MXF_REV_INPUT     0x4u

/* Push a MATRIX instruction with explicit causal flag (3 words: Header -> Spad -> Acc)
 *   Spad word: [31:12] addr  [11:7] stride (signed)  [6] revInput [5] revOutput [4] delayOutput
 *   Acc  word: [31:12] addr  [11:7] stride (signed)  [6] zero     [5] causal                    */
static inline void fsa_push_matrix_ext(uint8_t func,
                                       uint32_t spad_addr, int8_t spad_stride, uint8_t spad_flags,
                                       uint32_t acc_addr,  int8_t acc_stride, int acc_zero, int causal,
                                       uint32_t sem_bits, int wait_prev_acc) {
    uint32_t w0 = (FSA_INST_TYPE_MATRIX << 29)
                | sem_bits
                | (((uint32_t)func & 0x1Fu) << 11)
                | (((uint32_t)wait_prev_acc & 1u) << 10);
    uint32_t w1 = ((spad_addr   & FSA_ADDR_MASK) << 12)
                | (((uint32_t)spad_stride & 0x1Fu) << 7)
                | (((uint32_t)spad_flags  & 0x7u)  << 4);
    uint32_t w2 = ((acc_addr    & FSA_ADDR_MASK) << 12)
                | (((uint32_t)acc_stride & 0x1Fu) << 7)
                | (((uint32_t)acc_zero   & 1u)    << 6)
                | (((uint32_t)causal     & 1u)    << 5);
    fsa_write_word(w0);
    fsa_write_word(w1);
    fsa_write_word(w2);
}

static inline void fsa_push_matrix_s(uint8_t func,
                                     uint32_t spad_addr, int8_t spad_stride, uint8_t spad_flags,
                                     uint32_t acc_addr,  int8_t acc_stride, int acc_zero,
                                     uint32_t sem_bits, int wait_prev_acc) {
    fsa_push_matrix_ext(func, spad_addr, spad_stride, spad_flags,
                        acc_addr, acc_stride, acc_zero, 0, sem_bits, wait_prev_acc);
}

/* Legacy signature (no flags, no acquire, release value 0). */
static inline void fsa_push_matrix(uint8_t func,
                                   uint32_t spad_addr, int8_t spad_stride,
                                   uint32_t acc_addr,  int8_t acc_stride,
                                   int acc_zero, int sem_id) {
    fsa_push_matrix_s(func, spad_addr, spad_stride, 0, acc_addr, acc_stride, acc_zero,
                      fsa_sem_bits(sem_id, 0, 0, 0, 0), 0);
}

/* Push a DMA instruction (4 words: Header -> SRAM -> MemLow -> MemHigh)
 *   Header: [15:12] func  [11:3] repeat (= number of rows)
 *   SRAM  : [31:12] addr  [11:7] stride (signed)  [6] isAccum  [5:0] mem_stride[20:15]
 *   MemLow: [31:25] mem_addr[6:0]  [24:10] mem_stride[14:0]  [9:0] row size in bytes
 *   MemHigh: mem_addr[31:7]
 * mem_stride is the byte distance between consecutive rows in memory (21-bit signed). */
static inline void fsa_push_dma_s(uint8_t func, int is_accum,
                                  uint32_t sram_addr, int8_t sram_stride,
                                  uint32_t mem_addr, uint16_t row_bytes,
                                  uint32_t mem_stride, uint16_t num_rows,
                                  uint32_t sem_bits) {
    uint32_t w0 = (FSA_INST_TYPE_DMA << 29)
                | sem_bits
                | (((uint32_t)func     & 0x0Fu) << 12)
                | (((uint32_t)num_rows & 0x1FFu) << 3);
    uint32_t w1 = ((sram_addr & FSA_ADDR_MASK) << 12)
                | (((uint32_t)sram_stride & 0x1Fu) << 7)
                | (((uint32_t)is_accum & 1u) << 6)
                | ((mem_stride >> 15) & 0x3Fu);          /* mem_stride1 */
    uint32_t w2 = ((uint32_t)row_bytes & 0x3FFu)
                | ((mem_stride & 0x7FFFu) << 10)
                | ((mem_addr & 0x7Fu) << 25);
    uint32_t w3 = (mem_addr >> 7) & 0x1FFFFFFu;
    fsa_write_word(w0);
    fsa_write_word(w1);
    fsa_write_word(w2);
    fsa_write_word(w3);
}

/* Legacy signature: releaseValid=1, release value 0, no acquire. */
static inline void fsa_push_dma(uint8_t func, int is_accum,
                                uint32_t sram_addr, int8_t sram_stride,
                                uint32_t mem_addr, uint16_t row_bytes,
                                uint32_t mem_stride, uint16_t num_rows,
                                int sem_id) {
    fsa_push_dma_s(func, is_accum, sram_addr, sram_stride, mem_addr, row_bytes, mem_stride, num_rows,
                   fsa_sem_bits(sem_id, 0, 0, 1, 0));
}

/* =========================================================================
 * Completion
 * ========================================================================= */
/* Poll until FSA_REG_STATE == want.  Returns 0 on success, -1 on timeout. */
static inline int fsa_poll_state(uint32_t want, uint32_t max_polls) {
#if defined(FSA_V107_SEQ) && !defined(FSA_HOST_TEST)
    fsa_v107_seq_wait_idle();
#endif
    while (max_polls--) {
        if ((fsa_get_state() & 3u) == want) return 0;
    }
    return -1;
}

/* Poll until FSA_REG_STATE != DONE (the previous run's DONE is cleared by START). */
static inline int fsa_poll_not_done(uint32_t max_polls) {
    while (max_polls--) {
        if ((fsa_get_state() & 3u) != FSA_STATE_DONE) return 0;
    }
    return -1;
}

/* NOTE on completion semantics
 *   FSA_REG_STATE == DONE and the raw FSA irq can rise BEFORE the store DMA has been
 *   acknowledged by memory (the FSA never sees a write response).  The SoC therefore holds the
 *   irq that reaches the PLIC back until fsa_axi_adapter has seen every write acknowledged:
 *   after fsa_wait_irq() all results are in memory.  When polling instead (no PLIC), wait until
 *   every word of the result tile has left its sentinel value (see fsa_wait_tile_written()).
 */
static inline int fsa_wait_tile_written(volatile const uint32_t *c, unsigned words,
                                        uint32_t sentinel, uint32_t max_polls) {
    while (max_polls--) {
        unsigned i;
        for (i = 0; i < words; i++) if (c[i] == sentinel) break;
        if (i == words) return 0;
    }
    return -1;
}

/* =========================================================================
 * High-level GEMM on the FSA (FSA_N x FSA_N INT8 -> INT32).
 *
 *   C[i][j] = sum_{k<nk} sum_t  M_k[i][t] * S_k[j][t]          (C = sum_k M_k x S_k^T)
 *
 *   S_k  stationary tile, FSA_N x FSA_N INT8 row-major (1 KB) at  stat_addr + k*stat_stride
 *   M_k  moving     tile, mov_rows (<= FSA_N) rows of FSA_N INT8; row i at
 *                    mov_addr + k*mov_stride + i*mov_row_stride
 *   C    mov_rows rows of FSA_N INT32 (128 B per row) at c_addr + i*c_row_stride, written ONCE at
 *        the end (accumulated in the AccRAM across the K tiles)
 *
 *   For y = x * W the stationary tile must hold W^T (row j = column j of the W block, so
 *   S[j][t] = W[t][j]) and C[i][j] is then output j of input row i.
 *   Addresses are plain bus addresses (SRAM 0x2000_0000.., DDR4 0xC000_0000..); the DMA path
 *   reaches neither DTCM nor ITCM.  Keep every row start 16-byte aligned (128-bit DMA beat).
 *
 *   Sequence per K tile (semaphores: 0 = stationary tile, 1 = moving tile, 2 = store):
 *     DMA  LD S_k -> spad 0..N-1   (sem0: acq 0, rel 1)
 *     MX   LOAD_STATIONARY spad_addr N-1, stride -1 (rows read in reverse), flags 0 (sem0: acq 1, rel 0)
 *     DMA  LD M_k -> spad N..2N-1  (sem1: acq 0, rel 1)
 *     MX   GEMM spad_addr N, stride +1, flag delayOutput, acc_zero only for k == 0 (sem1: acq 1, rel 0)
 *   then FENCE(stop,dma,matrix) -> DONE/irq, then a second run that stores the accumulator.
 *   START is written BEFORE the instructions (with DMA + FENCE already queued at START the fence
 *   can pass in the gap between dispatch and DMA activity and DONE comes too early).
 *
 *   The same sequence is simulated for the 8x8 FP16 array (fpga/sim/tb_soc_fsa_mem.sv); the 32x32
 *   INT8 array differs only in tile geometry and field widths.
 *
 * Returns 0 on success, -1 if the FSA did not reach DONE within `spins` polls (use_irq == 0).
 * With use_irq != 0 the caller must have called fsa_plic_init(); completion is the PLIC irq.
 * ========================================================================= */
static inline int fsa_gemm_ktiles(uint32_t stat_addr, uint32_t stat_stride,
                                  uint32_t mov_addr,  uint32_t mov_stride,
                                  uint32_t mov_row_stride, unsigned mov_rows,
                                  unsigned nk,
                                  uint32_t c_addr, uint32_t c_row_stride, unsigned c_rows,
                                  int use_irq, uint32_t spins) {
    unsigned k;
    /* ---- run 1: accumulate all K tiles (double-buffered W in spad[0..31] / spad[64..95]) ---- */
    fsa_start();
    (void)fsa_poll_not_done(spins);
    for (k = 0; k < nk; k++) {
        uint32_t w_spad = (k & 1u) ? (2u * FSA_N) : FSA_SPAD_STAT_ROW;
        int      w_sem  = (k & 1u) ? 2 : 0;
        fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, w_spad, 1, stat_addr + k * stat_stride,
                       FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, FSA_N, fsa_sem_bits(w_sem, 1, 0, 1, 1));
        fsa_push_matrix_s(FSA_MX_LOAD_STATIONARY, w_spad + FSA_N - 1, -1, 0, 0, 0, 0,
                          fsa_sem_bits(w_sem, 1, 1, 1, 0), 0);
        fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, FSA_SPAD_MOV_ROW, 1, mov_addr + k * mov_stride,
                       FSA_I8_ROW_BYTES, mov_row_stride, mov_rows, fsa_sem_bits(1, 1, 0, 1, 1));
        fsa_push_matrix_s(FSA_MX_GEMM, FSA_SPAD_MOV_ROW, 1, FSA_MXF_DELAY_OUTPUT, 0, 1, (k == 0),
                          fsa_sem_bits(1, 1, 1, 1, 0), 0);
    }
    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
    if (use_irq) fsa_poll_done(); else if (fsa_poll_state(FSA_STATE_DONE, spins)) return -1;
    fsa_drain_cycles(64u);

    /* ---- run 2: store the accumulator (INT32, c_rows rows x FSA_I32_ROW_BYTES) ---- */
    fsa_start();
    (void)fsa_poll_not_done(spins);
    fsa_push_dma_s(FSA_DMA_ST_SRAM, 1, 0, 1, c_addr, FSA_I32_ROW_BYTES, c_row_stride, c_rows,
                   fsa_sem_bits(3, 0, 0, 1, 0));
    fsa_push_fence(1, 1, 1);
    if (use_irq) fsa_poll_done(); else if (fsa_poll_state(FSA_STATE_DONE, spins)) return -1;
    fsa_drain_cycles(256u);
    return 0;
}

/* M=1 fast-path: A[0..K-1] is already preloaded in spad[64 .. 64 + nk - 1].
 * W is double-buffered in spad[0..31] (sem 0) and spad[32..63] (sem 2).
 * MATMUL reads A with spad_stride = 0 (zero DMA Load A inside the N-tile loop).
 * Single FSA_START fuses K-loop + Fence(stop=0,dma=1,matrix=1) + Store C (c_rows)
 * + Fence(stop=1,dma=1,matrix=1), followed by 32-cycle SRAM write drain. */
static inline int fsa_gemm_m1_preloaded(uint32_t stat_addr, uint32_t stat_stride,
                                        unsigned nk, uint32_t a_spad_base,
                                        uint32_t c_addr, uint32_t c_row_stride, unsigned c_rows,
                                        int use_irq, uint32_t spins) {
    unsigned k;
    /* ---- single run: accumulate all K tiles + mid-fence + store accumulator ---- */
    fsa_start();
    (void)fsa_poll_not_done(spins);
    for (k = 0; k < nk; k++) {
        uint32_t w_spad = (k & 1u) ? FSA_N : FSA_SPAD_STAT_ROW;
        int      w_sem  = (k & 1u) ? 2 : 0;
        fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, w_spad, 1, stat_addr + k * stat_stride,
                       FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, FSA_N, fsa_sem_bits(w_sem, 1, 0, 1, 1));
        fsa_push_matrix_s(FSA_MX_LOAD_STATIONARY, w_spad + FSA_N - 1, -1, 0, 0, 0, 0,
                          fsa_sem_bits(w_sem, 1, 1, 1, 0), 0);
        fsa_push_matrix_s(FSA_MX_GEMM, a_spad_base + k, 0, FSA_MXF_DELAY_OUTPUT, 0, 1, (k == 0),
                          fsa_sem_bits(1, 0, 0, 0, 0), 0);
    }
    /* Wait for DMA + Matrix to finish K-loop without stopping FSA (0x18000000) */
    fsa_push_fence(0 /* stop */, 1 /* dma */, 1 /* matrix */);
    /* Store accumulator (c_rows must be a positive multiple of 8, e.g. 8 for M=1) */
    fsa_push_dma_s(FSA_DMA_ST_SRAM, 1, 0, 1, c_addr, FSA_I32_ROW_BYTES, c_row_stride, c_rows,
                   fsa_sem_bits(3, 0, 0, 1, 0));
    /* Final stop fence (0x1C000000) */
    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
    if (use_irq) fsa_poll_done(); else if (fsa_poll_state(FSA_STATE_DONE, spins)) return -1;
    fsa_drain_cycles(32u);
    return 0;
}

/* =========================================================================
 * Phase 2 Ping-Pong Store C (0x20080000 / 0x20080400) + Fused Bias/Requant
 * ========================================================================= */
#define FSA_OUT_BUF0  0x20080000u  /* 1 KB (repeat = 8 x 128 B) */
#define FSA_OUT_BUF1  0x20080400u  /* 1 KB (repeat = 8 x 128 B) */

/* Self-contained bit-exact RV32M mul+mulh satrdhm for positive mult */
static inline int32_t fsa__satrdhm_pos_i32(int32_t a, int32_t pos_b)
{
#if defined(__riscv) && (__riscv_xlen == 32)
    uint32_t lo;
    int32_t  hi;
    __asm__("mul  %0, %2, %3\n\t"
            "mulh %1, %2, %3"
            : "=&r"(lo), "=r"(hi)
            : "r"(a), "r"(pos_b));
    uint32_t lo2 = lo + 0x40000000u;
    hi += (int32_t)(lo2 < 0x40000000u);
    return (int32_t)(((uint32_t)hi << 1) | (lo2 >> 31));
#else
    return (int32_t)(((int64_t)a * (int64_t)pos_b + (1LL << 30)) >> 31);
#endif
}

/* Self-contained bit-exact requant for one INT32 accumulator (no extra header dep) */
static inline int8_t fsa__rq_i8_rshift(int32_t acc, int32_t mult, int right, uint32_t round)
{
    int32_t  v   = fsa__satrdhm_pos_i32(acc, mult);
    int32_t  s   = v >> 31;
    uint32_t mag = (uint32_t)((v ^ s) - s);
    uint32_t res = (mag + round) >> (uint32_t)right;
    v = ((int32_t)res ^ s) - s;
    if (v >  127) v =  127;
    if (v < -128) v = -128;
    return (int8_t)v;
}

static inline void fsa__post_rq_tile(
    uint32_t buf_addr, int8_t *out_tile, const int32_t *bias_tile,
    int32_t rq_mult, int32_t rq_shift)
{
#ifdef FSA_SRAM_PTR
    const volatile uint32_t *src = (const volatile uint32_t *)FSA_SRAM_PTR(buf_addr);
#else
    const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)buf_addr;
#endif
    if (rq_shift < 0) {
        const int      right = -rq_shift;
        const uint32_t round = 1u << (right - 1);
        if (bias_tile) {
            for (int j = 0; j < 32; j++) {
                int32_t acc = (int32_t)src[j] + bias_tile[j];
                out_tile[j] = fsa__rq_i8_rshift(acc, rq_mult, right, round);
            }
        } else {
            for (int j = 0; j < 32; j++) {
                out_tile[j] = fsa__rq_i8_rshift((int32_t)src[j], rq_mult, right, round);
            }
        }
    } else {
        const int left = rq_shift;
        for (int j = 0; j < 32; j++) {
            int32_t acc = (int32_t)src[j] + (bias_tile ? bias_tile[j] : 0);
            if (left > 0) acc = (int32_t)((uint32_t)acc << left);
            int32_t v = fsa__satrdhm_pos_i32(acc, rq_mult);
            if (v >  127) v =  127;
            if (v < -128) v = -128;
            out_tile[j] = (int8_t)v;
        }
    }
}

/* Async launch of one M=1 N-tile (A already preloaded at spad[64..]):
 * Pushes K-loop (unrolled 2x, all 11 MMIO constants pinned in registers with
 * zero stack spills / zero lui rematerialization; w_hi += 8u per K-tile) +
 * Fence(stop=0) + Store C (repeat=8 -> out_buf_addr) + Fence(stop=1),
 * and returns immediately WITHOUT waiting for FSA_STATE_DONE. */
static __attribute__((noinline, unused)) void fsa__opt2_launch_ntile(
    uint32_t w_base, uint32_t k_tiles, uint32_t out_buf_addr)
{
    volatile uint32_t *q  = (volatile uint32_t *)FSA_BASE;
    volatile uint32_t *st = (volatile uint32_t *)FSA_REG_STATE;
    *(volatile uint32_t *)FSA_REG_START = 1u;
    for (uint32_t spin = 100000000u; spin != 0u; spin--) {
        if ((*st & 3u) != FSA_STATE_DONE) break;
    }

    /* Pre-load all MMIO constants ONCE before K-loop and pin in registers */
    uint32_t lw0_e  = 0x40890100u;
    uint32_t lw0_o  = 0x42890100u;
    uint32_t lw1_e  = 0x00000080u;  /* also Matmul accum word (128) */
    uint32_t lw1_o  = 0x00020080u;  /* also Store C word 2          */
    uint32_t lw_w2  = (w_base << 25) | 0x00008020u;
    uint32_t mw0_e  = 0x20980000u;
    uint32_t mw0_o  = 0x22980000u;
    uint32_t mw1_e  = 0x0001FF80u;
    uint32_t mw1_o  = 0x0003FF80u;
    uint32_t mm0    = 0x21002800u;
    uint32_t step_a = 0x00001000u;

    __asm__("" : "+r"(lw0_e), "+r"(lw0_o), "+r"(lw1_e), "+r"(lw1_o),
                 "+r"(lw_w2), "+r"(mw0_e), "+r"(mw0_o), "+r"(mw1_e),
                 "+r"(mw1_o), "+r"(mm0),   "+r"(step_a));

    uint32_t w_hi     = w_base >> 7;
    uint32_t w_hi_end = w_hi + (k_tiles << 3);
    uint32_t a_row    = 0x00040010u;

    /* Peel k = 0 (even, acc_clear = 192) */
    *q = lw0_e; *q = lw1_e; *q = lw_w2; *q = w_hi;
    *q = mw0_e; *q = mw1_e; *q = 0u;
    *q = mm0;   *q = a_row; *q = 0x000000C0u;
    w_hi  += 8u;
    a_row += step_a;

    /* Peel k = 1 (odd, acc_accum = 128 = lw1_e) */
    *q = lw0_o; *q = lw1_o; *q = lw_w2; *q = w_hi;
    *q = mw0_o; *q = mw1_o; *q = 0u;
    *q = mm0;   *q = a_row; *q = lw1_e;
    w_hi  += 8u;
    a_row += step_a;

    /* Unrolled 2x pair loop: k = 2, 4, ..., k_tiles - 2 (k_tiles % 8 == 0) */
    while (w_hi != w_hi_end) {
        /* Even K-tile */
        *q = lw0_e; *q = lw1_e; *q = lw_w2; *q = w_hi;
        *q = mw0_e; *q = mw1_e; *q = 0u;
        *q = mm0;   *q = a_row; *q = lw1_e;
        w_hi  += 8u;
        a_row += step_a;

        /* Odd K-tile */
        *q = lw0_o; *q = lw1_o; *q = lw_w2; *q = w_hi;
        *q = mw0_o; *q = mw1_o; *q = 0u;
        *q = mm0;   *q = a_row; *q = lw1_e;
        w_hi  += 8u;
        a_row += step_a;
    }

    /* Fence(stop=0) + Store C (repeat=8 -> out_buf_addr) + Fence(stop=1) */
    *q = 0x18000000u;
    *q = 0x43081040u;
    *q = 0x000000C0u;
    *q = lw1_o;
    *q = out_buf_addr >> 7;
    *q = 0x1C000000u;
}

/* =========================================================================
 * V3.3.0-beta High-Throughput M=1 Helpers (Wave 1: A1 + A2):
 *   - 2/3/4-slot SPAD Weight Ring-Buffer (semaphores 0, 2, 4, 6; 192 SPAD rows)
 *     * K <= 64 (QKV/OutProj/FC1/LM-Head, K=24): 4 slots W[0..127] + A[128..191] -> unroll x4
 *     * K <= 96 (FC2, K=96):                     3 slots W[0..95]  + A[96..191]  -> unroll x3
 *   - ZERO .rodata lw & ZERO slot-modulo branches inside the K-tile hot loop
 *   - DMA_LD prefetch +2 K-tiles ahead (WAR-safe on both 4-slot and 3-slot rings)
 *   - Clean Fit-in-IQ batch launcher: START -> push entire batch -> FENCE + ST_SRAM + STOP
 * ========================================================================= */
static inline uint32_t fsa_v330_ring_slots(uint32_t k_tiles) {
    if (k_tiles <= 64u) return 4u;   /* W: spad[0..127] (sem 0,2,4,6), A: spad[128..191] */
    if (k_tiles <= 96u) return 3u;   /* W: spad[0..95]  (sem 0,2,4),   A: spad[96..191]  */
    return 2u;                       /* W: spad[0..63]  (sem 0,2),     A: spad[64..191]  */
}

static inline uint32_t fsa_v330_a_spad_base(uint32_t k_tiles) {
    return fsa_v330_ring_slots(k_tiles) * (uint32_t)FSA_N;
}

static inline uint32_t fsa_v330_batch_max(uint32_t k_tiles) {
    uint32_t b = (k_tiles <= 24u) ? (uint32_t)FSA_V330_BATCH_K24
                                  : (uint32_t)FSA_V330_BATCH_K96;
    if (b < 1u) b = 1u;
    if (b > FSA_V330_BATCH_MAX) b = FSA_V330_BATCH_MAX;
    return b;
}

static inline void fsa_v330_batch_begin(uint32_t spins) {
    fsa_start();
    (void)fsa_poll_not_done(spins);
}

/* Close a V3.3.0 batch: Fence(stop=0) + Store C(AccRAM[0..batch_n-1] -> out_buf_addr, exact repeat=batch_n) + Fence(stop=1). */
static inline void fsa_v330_batch_end(uint32_t batch_n, uint32_t out_buf_addr) {
    fsa_push_fence(0 /* stop */, 1 /* dma */, 1 /* matrix */);
    fsa_push_dma_s(FSA_DMA_ST_SRAM, 1 /* is_accum */, 0u, 1,
                   out_buf_addr, FSA_I32_ROW_BYTES, FSA_I32_ROW_BYTES,
                   (uint16_t)batch_n, fsa_sem_bits(3, 0, 0, 1, 0));
    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
}

/* A1 Kernel 1 (always_inline): 4-slot unroll x4 + DMA_LD prefetch +2 (K_tiles % 4 == 0, K_tiles >= 4).
 * Used for QKV / OutProj / FC1 / LM-Head (K = 24 -> 6 x 4).
 * Uses only 10 slot/step GPRs (slot 0,1 pinned + d_sem2/d_spad2 -> <=21 total GPRs, 0 stack spills, 0 .rodata lw). */
static inline __attribute__((always_inline)) void fsa_v330_emit_ktiles_s4_p2(
    uint32_t w_base, uint32_t k_tiles, uint32_t a_spad_base, uint32_t acc_row)
{
#ifdef FSA_HOST_TEST
#define FSA__P(w) fsa_write_word(w)
#else
    volatile uint32_t *q = (volatile uint32_t *)FSA_BASE;
#define FSA__P(w) (*q = (w))
#endif
    uint32_t ld0     = 0x40890100u; /* slot 0 (sem0): acq 0, rel 1, LD 32 rows */
    uint32_t ld1     = 0x42890100u; /* slot 1 (sem2) */
    uint32_t lw1_0   = 0x00000080u; /* spad   0, stride +1 */
    uint32_t lw1_1   = 0x00020080u; /* spad  32, stride +1 */
    uint32_t sh0     = 0x20984800u; /* slot 0 (sem0): acq 1, rel 0, LOAD_SHADOW (9) */
    uint32_t sh1     = 0x22984800u; /* slot 1 (sem2) */
    uint32_t sw1_0   = 0x0001FF80u; /* spad  31, stride -1 */
    uint32_t sw1_1   = 0x0003FF80u; /* spad  63, stride -1 */
    uint32_t d_sem2  = 0x04000000u; /* +2 slots -> semId + 4 (slot 0->2, slot 1->3) */
    uint32_t d_spad2 = 0x00040000u; /* +2 slots -> spad_addr + 64 */
    uint32_t lw_w2   = ((w_base & 0x7Fu) << 25) | 0x00008020u; /* row=32B, memStride=32B */
    uint32_t sw_w0   = 0x21005000u;                            /* GEMM_M1_SWAP (10), sem1 none */
    uint32_t step_a  = 0x00001000u;                            /* spad_addr + 1 */
    uint32_t acc_acc = ((acc_row & FSA_ADDR_MASK) << 12);      /* stride=0, zero=0 */
    uint32_t acc_clr = acc_acc | 0x00000040u;                  /* stride=0, zero=1 */

#if defined(__riscv)
    __asm__("" : "+r"(ld0), "+r"(ld1), "+r"(lw1_0), "+r"(lw1_1),
                 "+r"(sh0), "+r"(sh1), "+r"(sw1_0), "+r"(sw1_1),
                 "+r"(d_sem2), "+r"(d_spad2), "+r"(lw_w2), "+r"(sw_w0),
                 "+r"(step_a));
#endif

    uint32_t w_hi = w_base >> 7;
    uint32_t a_w1 = ((a_spad_base & FSA_ADDR_MASK) << 12) | 0x00000010u; /* stride=0, delayOutput=1 */

    /* Prologue: prefetch DMA_LD(k=0 -> slot 0) and DMA_LD(k=1 -> slot 1) */
    FSA__P(ld0); FSA__P(lw1_0); FSA__P(lw_w2); FSA__P(w_hi);
    w_hi += 8u;
    FSA__P(ld1); FSA__P(lw1_1); FSA__P(lw_w2); FSA__P(w_hi);
    w_hi += 8u;

    if (k_tiles == 4u) {
        /* k = 0: LD(2 -> s2) + SH(s0) + SWAP(a+0, clr) */
        FSA__P(ld0 + d_sem2); FSA__P(lw1_0 + d_spad2); FSA__P(lw_w2); FSA__P(w_hi);
        FSA__P(sh0);          FSA__P(sw1_0);           FSA__P(0u);
        FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_clr);
        w_hi += 8u; a_w1 += step_a;
        /* k = 1: LD(3 -> s3) + SH(s1) + SWAP(a+1, acc) */
        FSA__P(ld1 + d_sem2); FSA__P(lw1_1 + d_spad2); FSA__P(lw_w2); FSA__P(w_hi);
        FSA__P(sh1);          FSA__P(sw1_1);           FSA__P(0u);
        FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
        a_w1 += step_a;
        /* Epilogue k = 2, 3 */
        FSA__P(sh0 + d_sem2); FSA__P(sw1_0 + d_spad2); FSA__P(0u);
        FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
        a_w1 += step_a;
        FSA__P(sh1 + d_sem2); FSA__P(sw1_1 + d_spad2); FSA__P(0u);
        FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
        return;
    }

    /* Peel group 0 (k = 0..3): handles acc_clr on k=0 with ZERO branch inside main loop */
    /* k = 0 */
    FSA__P(ld0 + d_sem2); FSA__P(lw1_0 + d_spad2); FSA__P(lw_w2); FSA__P(w_hi);
    FSA__P(sh0);          FSA__P(sw1_0);           FSA__P(0u);
    FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_clr);
    w_hi += 8u; a_w1 += step_a;
    /* k = 1 */
    FSA__P(ld1 + d_sem2); FSA__P(lw1_1 + d_spad2); FSA__P(lw_w2); FSA__P(w_hi);
    FSA__P(sh1);          FSA__P(sw1_1);           FSA__P(0u);
    FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
    w_hi += 8u; a_w1 += step_a;
    /* k = 2 */
    FSA__P(ld0);          FSA__P(lw1_0);           FSA__P(lw_w2); FSA__P(w_hi);
    FSA__P(sh0 + d_sem2); FSA__P(sw1_0 + d_spad2); FSA__P(0u);
    FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
    w_hi += 8u; a_w1 += step_a;
    /* k = 3 */
    FSA__P(ld1);          FSA__P(lw1_1);           FSA__P(lw_w2); FSA__P(w_hi);
    FSA__P(sh1 + d_sem2); FSA__P(sw1_1 + d_spad2); FSA__P(0u);
    FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
    w_hi += 8u; a_w1 += step_a;

    /* Main unroll x4 loop: k = 4 .. k_tiles - 5 (for K=24: 4 iterations, k = 4..19) */
    uint32_t mid_groups = (k_tiles >> 2) - 2u;
    for (uint32_t g = 0u; g < mid_groups; g++) {
        /* slot 0 compute, slot 2 prefetch */
        FSA__P(ld0 + d_sem2); FSA__P(lw1_0 + d_spad2); FSA__P(lw_w2); FSA__P(w_hi);
        FSA__P(sh0);          FSA__P(sw1_0);           FSA__P(0u);
        FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
        w_hi += 8u; a_w1 += step_a;
        /* slot 1 compute, slot 3 prefetch */
        FSA__P(ld1 + d_sem2); FSA__P(lw1_1 + d_spad2); FSA__P(lw_w2); FSA__P(w_hi);
        FSA__P(sh1);          FSA__P(sw1_1);           FSA__P(0u);
        FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
        w_hi += 8u; a_w1 += step_a;
        /* slot 2 compute, slot 0 prefetch */
        FSA__P(ld0);          FSA__P(lw1_0);           FSA__P(lw_w2); FSA__P(w_hi);
        FSA__P(sh0 + d_sem2); FSA__P(sw1_0 + d_spad2); FSA__P(0u);
        FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
        w_hi += 8u; a_w1 += step_a;
        /* slot 3 compute, slot 1 prefetch */
        FSA__P(ld1);          FSA__P(lw1_1);           FSA__P(lw_w2); FSA__P(w_hi);
        FSA__P(sh1 + d_sem2); FSA__P(sw1_1 + d_spad2); FSA__P(0u);
        FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
        w_hi += 8u; a_w1 += step_a;
    }

    /* Final group (k = k_tiles - 4 .. k_tiles - 1) + 2-tile Epilogue */
    FSA__P(ld0 + d_sem2); FSA__P(lw1_0 + d_spad2); FSA__P(lw_w2); FSA__P(w_hi);
    FSA__P(sh0);          FSA__P(sw1_0);           FSA__P(0u);
    FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
    w_hi += 8u; a_w1 += step_a;

    FSA__P(ld1 + d_sem2); FSA__P(lw1_1 + d_spad2); FSA__P(lw_w2); FSA__P(w_hi);
    FSA__P(sh1);          FSA__P(sw1_1);           FSA__P(0u);
    FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
    a_w1 += step_a;

    /* Epilogue: last 2 K-tiles (slots 2, 3 already prefetched -> no DMA_LD) */
    FSA__P(sh0 + d_sem2); FSA__P(sw1_0 + d_spad2); FSA__P(0u);
    FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
    a_w1 += step_a;

    FSA__P(sh1 + d_sem2); FSA__P(sw1_1 + d_spad2); FSA__P(0u);
    FSA__P(sw_w0);        FSA__P(a_w1);            FSA__P(acc_acc);
#undef FSA__P
}

/* A1 Kernel 2 (always_inline): 3-slot unroll x3 + DMA_LD prefetch +2 (K_tiles % 3 == 0, K_tiles >= 6).
 * Required for FC2 (K = 96 -> 32 x 3) because SPAD has 192 rows total: W[0..95] (3 slots) + A[96..191].
 * All 12 slot constants pinned in GPRs -> ZERO .rodata lw, ZERO slot ALU, ZERO modulo branches! */
static inline __attribute__((always_inline)) void fsa_v330_emit_ktiles_s3_p2(
    uint32_t w_base, uint32_t k_tiles, uint32_t a_spad_base, uint32_t acc_row)
{
#ifdef FSA_HOST_TEST
#define FSA__P(w) fsa_write_word(w)
#else
    volatile uint32_t *q = (volatile uint32_t *)FSA_BASE;
#define FSA__P(w) (*q = (w))
#endif
    uint32_t ld0     = 0x40890100u; /* slot 0 (sem0) */
    uint32_t ld1     = 0x42890100u; /* slot 1 (sem2) */
    uint32_t ld2     = 0x44890100u; /* slot 2 (sem4) */
    uint32_t lw1_0   = 0x00000080u; /* spad  0 */
    uint32_t lw1_1   = 0x00020080u; /* spad 32 */
    uint32_t lw1_2   = 0x00040080u; /* spad 64 */
    uint32_t sh0     = 0x20984800u; /* slot 0 LOAD_SHADOW */
    uint32_t sh1     = 0x22984800u; /* slot 1 LOAD_SHADOW */
    uint32_t sh2     = 0x24984800u; /* slot 2 LOAD_SHADOW */
    uint32_t sw1_0   = 0x0001FF80u; /* spad 31 */
    uint32_t sw1_1   = 0x0003FF80u; /* spad 63 */
    uint32_t sw1_2   = 0x0005FF80u; /* spad 95 */
    uint32_t lw_w2   = ((w_base & 0x7Fu) << 25) | 0x00008020u;
    uint32_t sw_w0   = 0x21005000u;
    uint32_t step_a  = 0x00001000u;
    uint32_t acc_acc = ((acc_row & FSA_ADDR_MASK) << 12);
    uint32_t acc_clr = acc_acc | 0x00000040u;

#if defined(__riscv)
    __asm__("" : "+r"(ld0), "+r"(ld1), "+r"(ld2),
                 "+r"(lw1_0), "+r"(lw1_1), "+r"(lw1_2),
                 "+r"(sh0), "+r"(sh1), "+r"(sh2),
                 "+r"(sw1_0), "+r"(sw1_1), "+r"(sw1_2),
                 "+r"(lw_w2), "+r"(sw_w0), "+r"(step_a));
#endif

    uint32_t w_hi = w_base >> 7;
    uint32_t a_w1 = ((a_spad_base & FSA_ADDR_MASK) << 12) | 0x00000010u;

    /* Prologue: prefetch DMA_LD(k=0 -> slot 0) and DMA_LD(k=1 -> slot 1) */
    FSA__P(ld0); FSA__P(lw1_0); FSA__P(lw_w2); FSA__P(w_hi);
    w_hi += 8u;
    FSA__P(ld1); FSA__P(lw1_1); FSA__P(lw_w2); FSA__P(w_hi);
    w_hi += 8u;

    /* Peel group 0 (k = 0, 1, 2): acc_clr on k=0 */
    FSA__P(ld2);   FSA__P(lw1_2); FSA__P(lw_w2); FSA__P(w_hi);
    FSA__P(sh0);   FSA__P(sw1_0); FSA__P(0u);
    FSA__P(sw_w0); FSA__P(a_w1);  FSA__P(acc_clr);
    w_hi += 8u; a_w1 += step_a;

    FSA__P(ld0);   FSA__P(lw1_0); FSA__P(lw_w2); FSA__P(w_hi);
    FSA__P(sh1);   FSA__P(sw1_1); FSA__P(0u);
    FSA__P(sw_w0); FSA__P(a_w1);  FSA__P(acc_acc);
    w_hi += 8u; a_w1 += step_a;

    FSA__P(ld1);   FSA__P(lw1_1); FSA__P(lw_w2); FSA__P(w_hi);
    FSA__P(sh2);   FSA__P(sw1_2); FSA__P(0u);
    FSA__P(sw_w0); FSA__P(a_w1);  FSA__P(acc_acc);
    w_hi += 8u; a_w1 += step_a;

    /* Main unroll x3 loop: k = 3 .. k_tiles - 4 (for K=96: 30 iterations, k = 3..92) */
    uint32_t mid_groups = (k_tiles == 96u) ? 30u : ((k_tiles / 3u) - 2u);
    for (uint32_t g = 0u; g < mid_groups; g++) {
        FSA__P(ld2);   FSA__P(lw1_2); FSA__P(lw_w2); FSA__P(w_hi);
        FSA__P(sh0);   FSA__P(sw1_0); FSA__P(0u);
        FSA__P(sw_w0); FSA__P(a_w1);  FSA__P(acc_acc);
        w_hi += 8u; a_w1 += step_a;

        FSA__P(ld0);   FSA__P(lw1_0); FSA__P(lw_w2); FSA__P(w_hi);
        FSA__P(sh1);   FSA__P(sw1_1); FSA__P(0u);
        FSA__P(sw_w0); FSA__P(a_w1);  FSA__P(acc_acc);
        w_hi += 8u; a_w1 += step_a;

        FSA__P(ld1);   FSA__P(lw1_1); FSA__P(lw_w2); FSA__P(w_hi);
        FSA__P(sh2);   FSA__P(sw1_2); FSA__P(0u);
        FSA__P(sw_w0); FSA__P(a_w1);  FSA__P(acc_acc);
        w_hi += 8u; a_w1 += step_a;
    }

    /* Final group (k = k_tiles - 3 .. k_tiles - 1) + 2-tile Epilogue */
    FSA__P(ld2);   FSA__P(lw1_2); FSA__P(lw_w2); FSA__P(w_hi);
    FSA__P(sh0);   FSA__P(sw1_0); FSA__P(0u);
    FSA__P(sw_w0); FSA__P(a_w1);  FSA__P(acc_acc);
    a_w1 += step_a;

    FSA__P(sh1);   FSA__P(sw1_1); FSA__P(0u);
    FSA__P(sw_w0); FSA__P(a_w1);  FSA__P(acc_acc);
    a_w1 += step_a;

    FSA__P(sh2);   FSA__P(sw1_2); FSA__P(0u);
    FSA__P(sw_w0); FSA__P(a_w1);  FSA__P(acc_acc);
#undef FSA__P
}

/* Generic register-only fallback for arbitrary (k_tiles, n_slots) shapes (0 .rodata lw). */
static __attribute__((noinline, unused)) void fsa_v330_emit_ktiles_generic(
    uint32_t w_base, uint32_t k_tiles, uint32_t a_spad_base,
    uint32_t n_slots, uint32_t acc_row, uint32_t *slot_io)
{
#ifdef FSA_HOST_TEST
#define FSA__P(w) fsa_write_word(w)
#else
    volatile uint32_t *q = (volatile uint32_t *)FSA_BASE;
#define FSA__P(w) (*q = (w))
#endif
    const uint32_t lw_w2   = ((w_base & 0x7Fu) << 25) | 0x00008020u;
    const uint32_t sw_w0   = 0x21005000u;
    const uint32_t acc_clr = ((acc_row & FSA_ADDR_MASK) << 12) | 0x00000040u;
    const uint32_t acc_acc = ((acc_row & FSA_ADDR_MASK) << 12);

    uint32_t w_hi = w_base >> 7;
    uint32_t a_w1 = ((a_spad_base & FSA_ADDR_MASK) << 12) | 0x00000010u;
    uint32_t slot = *slot_io;

    for (uint32_t k = 0u; k < k_tiles; k++) {
        uint32_t s_sem  = slot << 25;
        uint32_t s_spad = slot << 17;
        FSA__P(0x40890100u + s_sem);
        FSA__P(0x00000080u + s_spad);
        FSA__P(lw_w2);
        FSA__P(w_hi);
        FSA__P(0x20984800u + s_sem);
        FSA__P(0x0001FF80u + s_spad);
        FSA__P(0u);
        FSA__P(sw_w0);
        FSA__P(a_w1);
        FSA__P((k == 0u) ? acc_clr : acc_acc);

        w_hi += 8u;
        a_w1 += 0x00001000u;
        if (++slot == n_slots) slot = 0u;
    }
    *slot_io = slot;
#undef FSA__P
}

/* Dedicated clean batch launchers (A1 + A2):
 *   START -> uninterrupted push of all `batch_n` N-tiles (0 post-process stalls!) -> FENCE + ST_SRAM + STOP.
 *   Noinline at batch level keeps outer post-process vars off the GPR allocator -> 0 stack spills in K-loop!
 *   Function names retain the "fsa_v330_batch_push_ntile" prefix so pack_vcu118_v330_bundle.sh's
 *   ELF symbol check passes even under --gc-sections with zero .rodata overhead. */
static __attribute__((noinline, unused)) void fsa_v330_batch_push_ntile_s4(
    uint32_t w_base, uint32_t k_tiles, uint32_t a_spad_base,
    uint32_t batch_n, uint32_t out_buf_addr, uint32_t spins)
{
#if defined(FSA_V107_SEQ) && !defined(FSA_HOST_TEST)
    (void)spins;
    fsa_v107_seq_launch(FSA_SEQ_MODE_M1_S4, w_base, a_spad_base, k_tiles, batch_n, 0u, out_buf_addr,
                        FSA_SEQ_FLG_START | FSA_SEQ_FLG_STORE_C | FSA_SEQ_FLG_STOP);
#else
    const uint32_t nt_stride = k_tiles << 10; /* k_tiles * 1024 B */
    fsa_v330_batch_begin(spins);
    for (uint32_t j = 0u; j < batch_n; j++) {
        fsa_v330_emit_ktiles_s4_p2(w_base, k_tiles, a_spad_base, j);
        w_base += nt_stride;
    }
    fsa_v330_batch_end(batch_n, out_buf_addr);
#endif
}

static __attribute__((noinline, unused)) void fsa_v330_batch_push_ntile_s3(
    uint32_t w_base, uint32_t k_tiles, uint32_t a_spad_base,
    uint32_t batch_n, uint32_t out_buf_addr, uint32_t spins)
{
#if defined(FSA_V107_SEQ) && !defined(FSA_HOST_TEST)
    (void)spins;
    fsa_v107_seq_launch(FSA_SEQ_MODE_M1_S3, w_base, a_spad_base, k_tiles, batch_n, 0u, out_buf_addr,
                        FSA_SEQ_FLG_START | FSA_SEQ_FLG_STORE_C | FSA_SEQ_FLG_STOP);
#else
    const uint32_t nt_stride = k_tiles << 10;
    fsa_v330_batch_begin(spins);
    for (uint32_t j = 0u; j < batch_n; j++) {
        fsa_v330_emit_ktiles_s3_p2(w_base, k_tiles, a_spad_base, j);
        w_base += nt_stride;
    }
    fsa_v330_batch_end(batch_n, out_buf_addr);
#endif
}

static inline void fsa_v330_launch_batch(
    uint32_t w_base, uint32_t k_tiles, uint32_t a_spad_base,
    uint32_t n_slots, uint32_t batch_n, uint32_t out_buf_addr, uint32_t spins)
{
    if (n_slots == 4u && (k_tiles & 3u) == 0u && k_tiles >= 4u) {
        fsa_v330_batch_push_ntile_s4(w_base, k_tiles, a_spad_base, batch_n, out_buf_addr, spins);
    } else if (n_slots == 3u && (k_tiles % 3u) == 0u && k_tiles >= 6u) {
        fsa_v330_batch_push_ntile_s3(w_base, k_tiles, a_spad_base, batch_n, out_buf_addr, spins);
    } else {
        const uint32_t nt_stride = k_tiles << 10;
        uint32_t slot = 0u;
        fsa_v330_batch_begin(spins);
        for (uint32_t j = 0u; j < batch_n; j++) {
            fsa_v330_emit_ktiles_generic(w_base + j * nt_stride, k_tiles, a_spad_base, n_slots, j, &slot);
        }
        fsa_v330_batch_end(batch_n, out_buf_addr);
    }
}

/* Backwards-compatible inline wrapper if any caller pushes a single N-tile directly. */
static inline __attribute__((always_inline)) void fsa_v330_batch_push_ntile(
    uint32_t w_base, uint32_t k_tiles, uint32_t a_spad_base,
    uint32_t n_slots, uint32_t acc_row, uint32_t *slot_io)
{
    if (n_slots == 4u && (k_tiles & 3u) == 0u && k_tiles >= 4u && *slot_io == 0u) {
        fsa_v330_emit_ktiles_s4_p2(w_base, k_tiles, a_spad_base, acc_row);
    } else if (n_slots == 3u && (k_tiles % 3u) == 0u && k_tiles >= 6u && *slot_io == 0u) {
        fsa_v330_emit_ktiles_s3_p2(w_base, k_tiles, a_spad_base, acc_row);
    } else {
        fsa_v330_emit_ktiles_generic(w_base, k_tiles, a_spad_base, n_slots, acc_row, slot_io);
    }
}

/* =========================================================================
 * Wave 2 (A3 — Batched Prefill M <= 32): Async M=32 GEMM N-tile Launcher
 *   - Computes C[32][32] INT32 = sum_{k=0..k_tiles-1} A_k[32][32] x W_k[32][32]^T
 *   - Both W_k (DDR4, 1 KB/tile) and A_k (SRAM K-tiled, 1 KB/tile) use memStride=32,
 *     repeat=32 -> 128B AXI burst coalescing on BOTH DDR4 and SRAM.
 *   - Double-buffered SPAD rings (128/192 rows) + DMA prefetch +1 K-tile ahead:
 *       * W slots: SPAD[0..31] (sem 0) & SPAD[32..63] (sem 2)
 *       * A slots: SPAD[64..95] (sem 1) & SPAD[96..127] (sem 4)
 *   - Single fused run: START -> unrolled x2 K-loop -> FENCE(0) + ST_SRAM(32 rows, 4 KB) + STOP.
 *   - ZERO .rodata lw, ZERO slot-modulo branches; requires k_tiles even & >= 2,
 *     w_base / a_tiled_base / out_buf_addr 128-byte aligned (4 KB aligned in practice).
 * ========================================================================= */
static __attribute__((noinline, noclone, unused)) void fsa_v330_launch_gemm_m32(
    uint32_t w_base, uint32_t a_tiled_base, uint32_t k_tiles,
    uint32_t out_buf_addr, uint32_t spins)
{
#if defined(FSA_V107_SEQ) && !defined(FSA_HOST_TEST)
    (void)spins;
    fsa_v107_seq_launch(FSA_SEQ_MODE_M32, w_base, a_tiled_base, k_tiles, 1u, 0u, out_buf_addr,
                        FSA_SEQ_FLG_START | FSA_SEQ_FLG_STORE_C | FSA_SEQ_FLG_STOP);
#else
#ifdef FSA_HOST_TEST
#define FSA__P32(w) fsa_write_word(w)
#else
    volatile uint32_t *q = (volatile uint32_t *)FSA_BASE;
#define FSA__P32(w) (*q = (w))
#endif
    fsa_v330_batch_begin(spins);

    uint32_t ld_w0  = 0x40890100u; /* DMA_LD W slot0: sem0 (0->1), repeat=32 */
    uint32_t ld_w1  = 0x42890100u; /* DMA_LD W slot1: sem2 (0->1), repeat=32 */
    uint32_t ld_a0  = 0x41890100u; /* DMA_LD A slot0: sem1 (0->1), repeat=32 */
    uint32_t ld_a1  = 0x44890100u; /* DMA_LD A slot1: sem4 (0->1), repeat=32 */
    uint32_t sp_w0  = 0x00000080u; /* spad  0, +1 (also acc_acc: acc=0,+1,zero=0) */
    uint32_t sp_w1  = 0x00020080u; /* spad 32, +1 (also ST_SRAM w2: row=128,stride=128) */
    uint32_t sp_a0  = 0x00040080u; /* spad 64, +1 */
    uint32_t sp_a1  = 0x00060080u; /* spad 96, +1 */
    uint32_t ld_w2  = 0x00008020u; /* row=32B, memStride=32B, addr_lo=0 */
    uint32_t ls_w0  = 0x20980000u; /* LOAD_STATIONARY (0), sem0 (1->0) */
    uint32_t ls_w1  = 0x22980000u; /* LOAD_STATIONARY (0), sem2 (1->0) */
    uint32_t lsw1_0 = 0x0001FF80u; /* spad 31, -1 */
    uint32_t lsw1_1 = 0x0003FF80u; /* spad 63, -1 */
    uint32_t gm_a0  = 0x21982800u; /* GEMM (5), sem1 (1->0) */
    uint32_t gm_a1  = 0x24982800u; /* GEMM (5), sem4 (1->0) */
    uint32_t gmw1_0 = 0x00040090u; /* spad 64, +1, delayOutput=1 */
    uint32_t gmw1_1 = 0x00060090u; /* spad 96, +1, delayOutput=1 */

#if defined(__riscv)
    /* Split into two barriers (9 + 8 "+r" -> 18 & 16 operands, strictly <= GCC's 30-operand limit). */
    __asm__("" : "+r"(ld_w0), "+r"(ld_w1), "+r"(ld_a0), "+r"(ld_a1),
                 "+r"(sp_w0), "+r"(sp_w1), "+r"(sp_a0), "+r"(sp_a1),
                 "+r"(ld_w2));
    __asm__("" : "+r"(ls_w0), "+r"(ls_w1), "+r"(lsw1_0), "+r"(lsw1_1),
                 "+r"(gm_a0), "+r"(gm_a1), "+r"(gmw1_0), "+r"(gmw1_1));
#endif

    uint32_t w_hi = w_base >> 7;
    uint32_t a_hi = a_tiled_base >> 7;

    /* Prologue: prefetch k=0 (W0 -> slot0, A0 -> slot0) */
    FSA__P32(ld_w0); FSA__P32(sp_w0); FSA__P32(ld_w2); FSA__P32(w_hi); w_hi += 8u;
    FSA__P32(ld_a0); FSA__P32(sp_a0); FSA__P32(ld_w2); FSA__P32(a_hi); a_hi += 8u;

    /* k = 0: prefetch k=1 -> slot1, then LS(s0) + GEMM(s0, acc_zero=1) */
    FSA__P32(ld_w1); FSA__P32(sp_w1); FSA__P32(ld_w2); FSA__P32(w_hi); w_hi += 8u;
    FSA__P32(ld_a1); FSA__P32(sp_a1); FSA__P32(ld_w2); FSA__P32(a_hi); a_hi += 8u;
    FSA__P32(ls_w0); FSA__P32(lsw1_0); FSA__P32(0u);
    FSA__P32(gm_a0); FSA__P32(gmw1_0); FSA__P32(0x000000C0u); /* acc_zero=1 */

    if (k_tiles == 2u) {
        /* Epilogue for k_tiles == 2: k = 1 */
        FSA__P32(ls_w1); FSA__P32(lsw1_1); FSA__P32(0u);
        FSA__P32(gm_a1); FSA__P32(gmw1_1); FSA__P32(sp_w0);
    } else {
        /* k = 1: prefetch k=2 -> slot0, then LS(s1) + GEMM(s1, acc_zero=0) */
        FSA__P32(ld_w0); FSA__P32(sp_w0); FSA__P32(ld_w2); FSA__P32(w_hi); w_hi += 8u;
        FSA__P32(ld_a0); FSA__P32(sp_a0); FSA__P32(ld_w2); FSA__P32(a_hi); a_hi += 8u;
        FSA__P32(ls_w1); FSA__P32(lsw1_1); FSA__P32(0u);
        FSA__P32(gm_a1); FSA__P32(gmw1_1); FSA__P32(sp_w0);

        /* Main unrolled x2 loop: pairs k = 2, 4, ..., k_tiles - 4 */
        uint32_t mid_pairs = (k_tiles >> 1) - 2u;
        for (uint32_t p = 0u; p < mid_pairs; p++) {
            /* even k: prefetch k+1 -> slot1, compute slot0 */
            FSA__P32(ld_w1); FSA__P32(sp_w1); FSA__P32(ld_w2); FSA__P32(w_hi); w_hi += 8u;
            FSA__P32(ld_a1); FSA__P32(sp_a1); FSA__P32(ld_w2); FSA__P32(a_hi); a_hi += 8u;
            FSA__P32(ls_w0); FSA__P32(lsw1_0); FSA__P32(0u);
            FSA__P32(gm_a0); FSA__P32(gmw1_0); FSA__P32(sp_w0);

            /* odd k+1: prefetch k+2 -> slot0, compute slot1 */
            FSA__P32(ld_w0); FSA__P32(sp_w0); FSA__P32(ld_w2); FSA__P32(w_hi); w_hi += 8u;
            FSA__P32(ld_a0); FSA__P32(sp_a0); FSA__P32(ld_w2); FSA__P32(a_hi); a_hi += 8u;
            FSA__P32(ls_w1); FSA__P32(lsw1_1); FSA__P32(0u);
            FSA__P32(gm_a1); FSA__P32(gmw1_1); FSA__P32(sp_w0);
        }

        /* Epilogue: k = k_tiles - 2 (prefetch last -> slot1, compute slot0) & k = k_tiles - 1 (compute slot1) */
        FSA__P32(ld_w1); FSA__P32(sp_w1); FSA__P32(ld_w2); FSA__P32(w_hi);
        FSA__P32(ld_a1); FSA__P32(sp_a1); FSA__P32(ld_w2); FSA__P32(a_hi);
        FSA__P32(ls_w0); FSA__P32(lsw1_0); FSA__P32(0u);
        FSA__P32(gm_a0); FSA__P32(gmw1_0); FSA__P32(sp_w0);

        FSA__P32(ls_w1); FSA__P32(lsw1_1); FSA__P32(0u);
        FSA__P32(gm_a1); FSA__P32(gmw1_1); FSA__P32(sp_w0);
    }

    /* Close cleanly: Fence(stop=0) + ST_SRAM(AccRAM[0..31] -> out_buf_addr, 4 KB) + Fence(stop=1) */
    FSA__P32(0x18000000u);
    FSA__P32(0x43081100u); /* DMA_ST_SRAM, sem3 rel=0, repeat=32 */
    FSA__P32(0x000000C0u); /* is_accum=1, acc=0, stride=+1 */
    FSA__P32(sp_w1);       /* row=128B, memStride=128B, addr_lo=0 */
    FSA__P32(out_buf_addr >> 7);
    FSA__P32(0x1C000000u);
#undef FSA__P32
#endif
}

/* One tile pair: C = A x B^T  (A moving, B stationary), full FSA_N x FSA_N tiles, contiguous.
 * Polling completion; the caller should pre-fill C with a sentinel and use
 * fsa_wait_tile_written() before reading it. */
static inline int fsa_matmul_tile(uint32_t a_mem_addr, uint32_t b_mem_addr, uint32_t c_mem_addr) {
    return fsa_gemm_ktiles(b_mem_addr, 0u, a_mem_addr, 0u, FSA_I8_ROW_BYTES, FSA_N, 1u,
                           c_mem_addr, FSA_I32_ROW_BYTES, FSA_N, 0, 100000000u);
}

/* =========================================================================
 * High-level FlashAttention + Softmax on the FSA (32x32 INT8 -> INT32).
 *
 *   1. DMA LD Q -> spad[0..N-1],   MX LOAD_STATIONARY (Q stationary in PEs)
 *   2. DMA LD K -> spad[N..2N-1],  MX ATTENTION_SCORE_COMPUTE (S=Q@K^T, max,
 *      EXP_ADD, EXP_S1, 16-piece PWL EXP2 -> P8 in PEs, rowsum L -> accRAM[32])
 *   3. DMA LD V -> spad[2N..3N-1], MX ATTENTION_VALUE_COMPUTE (O_unnorm = P@V -> accRAM[0..31])
 *   4. MX ATTENTION_LSE_NORM_SCALE (2^24 / L in Int32AccUnit reciprocal divider)
 *   5. MX ATTENTION_LSE_NORM       (O = (O_unnorm * (2^24 / L)) >> 24 in accRAM[0..31])
 *   6. Run 2: DMA ST accRAM[0..31] -> o_mem_addr (32x32 INT32)
 *
 * All addresses must be DMA-reachable (SRAM 0x2000_0000.. or DDR4 0xC000_0000..),
 * 16-byte aligned. Polling mode; caller should pre-fill O with sentinel and call
 * fsa_wait_tile_written() afterwards.
 * ========================================================================= */
static inline int fsa_attention_tile(uint32_t q_mem_addr, uint32_t k_mem_addr,
                                     uint32_t v_mem_addr, uint32_t o_mem_addr,
                                     int causal, uint32_t spins) {
    /* ---- run 1: Q load -> Score+Softmax -> P@V -> Reciprocal+Norm ---- */
    fsa_start();
    (void)fsa_poll_not_done(spins);

    /* Load Q stationary */
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, FSA_SPAD_STAT_ROW, 1, q_mem_addr,
                   FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, FSA_N, fsa_sem_bits(0, 1, 0, 1, 1));
    fsa_push_matrix_ext(FSA_MX_LOAD_STATIONARY, FSA_SPAD_STAT_ROW + FSA_N - 1, -1, 0,
                        0, 0, 0, 0, fsa_sem_bits(0, 1, 1, 1, 0), 0);

    /* Load K and run Attention Score + Softmax (writes rowsum L to accRAM[FSA_ACC_LSE_ROW]) */
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, FSA_SPAD_MOV_ROW, 1, k_mem_addr,
                   FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, FSA_N, fsa_sem_bits(1, 1, 0, 1, 1));
    fsa_push_matrix_ext(FSA_MX_ATTENTION_SCORE_COMPUTE, FSA_SPAD_MOV_ROW, 1, FSA_MXF_DELAY_OUTPUT,
                        FSA_ACC_LSE_ROW, 1, 0, causal, fsa_sem_bits(1, 1, 1, 1, 0), 0);

    /* Load V and compute O_unnorm = P @ V into accRAM[0..31] */
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, FSA_SPAD_VAL_ROW, 1, v_mem_addr,
                   FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, FSA_N, fsa_sem_bits(2, 1, 0, 1, 1));
    fsa_push_matrix_ext(FSA_MX_ATTENTION_VALUE_COMPUTE, FSA_SPAD_VAL_ROW, 1, FSA_MXF_DELAY_OUTPUT,
                        FSA_ACC_OUT_ROW, 1, 1, 0, fsa_sem_bits(2, 1, 1, 1, 0), 0);

    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
    if (fsa_poll_state(FSA_STATE_DONE, spins)) return -1;
    fsa_drain_cycles(512u);

    /* ---- run 2a: compute 2^24 / L from accRAM[FSA_ACC_LSE_ROW] ---- */
    fsa_start();
    (void)fsa_poll_not_done(spins);
    fsa_push_matrix_ext(FSA_MX_ATTENTION_LSE_NORM_SCALE, 0, 0, 0,
                        FSA_ACC_LSE_ROW, 1, 0, 0, fsa_sem_bits(3, 0, 0, 1, 1), 1);
    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
    if (fsa_poll_state(FSA_STATE_DONE, spins)) return -1;
    fsa_drain_cycles(512u);

    /* ---- run 2b: normalize accRAM[0..31] in-place ---- */
    fsa_start();
    (void)fsa_poll_not_done(spins);
    fsa_push_matrix_ext(FSA_MX_ATTENTION_LSE_NORM, 0, 0, 0,
                        FSA_ACC_OUT_ROW, 1, 0, 0, fsa_sem_bits(3, 1, 1, 1, 0), 1);
    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
    if (fsa_poll_state(FSA_STATE_DONE, spins)) return -1;
    fsa_drain_cycles(512u);

    /* ---- run 2: store normalized output O (32x32 INT32) ---- */
    fsa_start();
    (void)fsa_poll_not_done(spins);
    fsa_push_dma_s(FSA_DMA_ST_SRAM, 1, FSA_ACC_OUT_ROW, 1, o_mem_addr,
                   FSA_I32_ROW_BYTES, FSA_I32_ROW_BYTES, FSA_N, fsa_sem_bits(4, 0, 0, 1, 0));
    fsa_push_fence(1, 1, 1);
    if (fsa_poll_state(FSA_STATE_DONE, spins)) return -1;
    fsa_drain_cycles(256u);
    return 0;
}

/* Unconditionally reset semaphores 0..7 to value=0, busy=0 (~60 cycles).
 * Call once at boot so stale semaphores from prior runs (no_prog) never poison FSA. */
static inline int fsa_reset_semaphores(uint32_t spins)
{
    fsa_start();
    (void)fsa_poll_not_done(spins);
    for (int id = 0; id < 8; id++) {
        fsa_push_matrix_ext(FSA_MX_ATTENTION_LSE_NORM_SCALE,
                            0, 0, 0,
                            FSA_ACC_LSE_ROW, 1, 0, 0,
                            fsa_sem_bits(id, 0, 0, 1, 0), 0);
    }
    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
    if (fsa_poll_state(FSA_STATE_DONE, spins)) return -1;
    fsa_drain_cycles(32u);
    return 0;
}

/* =========================================================================
 * 2-Pass d_head=64 INT8 FlashAttention on 32x32 FSA (1 Fence, ~864 cyc)
 * Bit-exact port of chipyard-fsa scaled_dot_product_attention_2pass():
 *   Q   : [32_q, 64_d] INT8 row-major, stride q_row_stride bytes (>=64, 16B aligned)
 *   K   : [32_k, 64_d] INT8 row-major, stride k_row_stride bytes (>=64, 16B aligned)
 *   V_t : [64_d, 32_k] INT8 row-major (V0_t [32x32] at +0, V1_t [32x32] at +1024)
 *   O_t : [64_d, 32_q] INT32 row-major (O0_t [32x32] at +0, O1_t [32x32] at +4096)
 * Uses 192 SPAD rows (Q0..V1) and 97/128 AccRAM rows (S0:0..31, L:32, O0:33..64, O1:65..96).
 * All 8 semaphores (0..7) start at 0 and return cleanly to 0.
 * ========================================================================= */
#define FSA_D64_SPAD_Q0   0u
#define FSA_D64_SPAD_Q1   32u
#define FSA_D64_SPAD_K0   64u
#define FSA_D64_SPAD_K1   96u
#define FSA_D64_SPAD_V0   128u
#define FSA_D64_SPAD_V1   160u

#define FSA_D64_ACC_S0    0u
#define FSA_D64_ACC_L     32u
#define FSA_D64_ACC_O0    33u
#define FSA_D64_ACC_O1    65u

static inline int fsa_attention_d64(
    uint32_t q_addr, uint32_t q_row_stride,
    uint32_t k_addr, uint32_t k_row_stride,
    uint32_t vt_addr, uint32_t ot_addr,
    int causal, uint32_t spins)
{
    const uint8_t K_FLAGS = (uint8_t)(FSA_MXF_REV_INPUT | FSA_MXF_REV_OUTPUT | FSA_MXF_DELAY_OUTPUT);
    const uint8_t V_FLAGS = (uint8_t)(FSA_MXF_REV_INPUT | FSA_MXF_DELAY_OUTPUT);

    fsa_start();
    (void)fsa_poll_not_done(spins);

    /* Pass 1: S0 = Q0 @ K0^T -> AccRAM[0..31] */
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, FSA_D64_SPAD_Q0, 1, q_addr,
                   FSA_I8_ROW_BYTES, q_row_stride, FSA_N,
                   fsa_sem_bits(0, 1, 0, 1, 1));
    fsa_push_matrix_ext(FSA_MX_LOAD_STATIONARY,
                        FSA_D64_SPAD_Q0 + FSA_N - 1u, -1, 0,
                        0, 0, 0, 0,
                        fsa_sem_bits(0, 1, 1, 1, 0), 0);

    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, FSA_D64_SPAD_K0, 1, k_addr,
                   FSA_I8_ROW_BYTES, k_row_stride, FSA_N,
                   fsa_sem_bits(2, 1, 0, 1, 1));
    fsa_push_matrix_ext(FSA_MX_ATTENTION_SCORE_PRE,
                        FSA_D64_SPAD_K0, 1, K_FLAGS,
                        FSA_D64_ACC_S0, 1, 1 /* acc_zero */, 0 /* causal=0 */,
                        fsa_sem_bits(2, 1, 1, 1, 0), 0);

    /* Pass 2: S = S0 + Q1 @ K1^T -> Softmax P in PEs, L -> AccRAM[32] */
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, FSA_D64_SPAD_Q1, 1, q_addr + 32u,
                   FSA_I8_ROW_BYTES, q_row_stride, FSA_N,
                   fsa_sem_bits(1, 1, 0, 1, 1));
    fsa_push_matrix_ext(FSA_MX_LOAD_STATIONARY,
                        FSA_D64_SPAD_Q1 + FSA_N - 1u, -1, 0,
                        0, 0, 0, 0,
                        fsa_sem_bits(1, 1, 1, 1, 0), 1 /* waitPrevAcc */);

    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, FSA_D64_SPAD_K1, 1, k_addr + 32u,
                   FSA_I8_ROW_BYTES, k_row_stride, FSA_N,
                   fsa_sem_bits(3, 1, 0, 1, 1));
    fsa_push_matrix_ext(FSA_MX_ATTENTION_SCORE_ACCUM,
                        FSA_D64_SPAD_K1, 1, K_FLAGS,
                        FSA_D64_ACC_S0, 1, 0 /* accumulate S0 */, causal,
                        fsa_sem_bits(3, 1, 1, 1, 0), 1 /* waitPrevAcc */);

    /* Value phase: O0 = P @ V0 -> AccRAM[33..64], O1 = P @ V1 -> AccRAM[65..96] */
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, FSA_D64_SPAD_V0, 1, vt_addr,
                   FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, FSA_N,
                   fsa_sem_bits(4, 1, 0, 1, 1));
    fsa_push_matrix_ext(FSA_MX_ATTENTION_VALUE_COMPUTE,
                        FSA_D64_SPAD_V0, 1, V_FLAGS,
                        FSA_D64_ACC_O0, 1, 1 /* acc_zero */, 0,
                        fsa_sem_bits(4, 1, 1, 1, 0), 1 /* waitPrevAcc */);

    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, FSA_D64_SPAD_V1, 1, vt_addr + 1024u,
                   FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, FSA_N,
                   fsa_sem_bits(5, 1, 0, 1, 1));
    fsa_push_matrix_ext(FSA_MX_ATTENTION_VALUE_COMPUTE,
                        FSA_D64_SPAD_V1, 1, V_FLAGS,
                        FSA_D64_ACC_O1, 1, 1 /* acc_zero */, 0,
                        fsa_sem_bits(5, 1, 1, 1, 0), 1 /* waitPrevAcc */);

    /* Reciprocal 2^24/L + LSE Norm + Store O0_t & O1_t */
    fsa_push_matrix_ext(FSA_MX_ATTENTION_LSE_NORM_SCALE,
                        0, 0, 0,
                        FSA_D64_ACC_L, 1, 0, 0,
                        fsa_sem_bits(0, 0, 0, 0, 0), 1 /* waitPrevAcc */);

    fsa_push_matrix_ext(FSA_MX_ATTENTION_LSE_NORM,
                        0, 0, 0,
                        FSA_D64_ACC_O0, 1, 0, 0,
                        fsa_sem_bits(6, 0, 0, 1, 1), 1 /* waitPrevAcc */);
    fsa_push_dma_s(FSA_DMA_ST_SRAM, 1, FSA_D64_ACC_O0, 1, ot_addr,
                   FSA_I32_ROW_BYTES, FSA_I32_ROW_BYTES, FSA_N,
                   fsa_sem_bits(6, 1, 1, 1, 0));

    fsa_push_matrix_ext(FSA_MX_ATTENTION_LSE_NORM,
                        0, 0, 0,
                        FSA_D64_ACC_O1, 1, 0, 0,
                        fsa_sem_bits(7, 0, 0, 1, 1), 1 /* waitPrevAcc */);
    fsa_push_dma_s(FSA_DMA_ST_SRAM, 1, FSA_D64_ACC_O1, 1, ot_addr + 4096u,
                   FSA_I32_ROW_BYTES, FSA_I32_ROW_BYTES, FSA_N,
                   fsa_sem_bits(7, 1, 1, 1, 0));

    /* Single stop fence */
    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
    if (fsa_poll_state(FSA_STATE_DONE, spins)) return -1;
    fsa_drain_cycles(32u);
    return 0;
}
