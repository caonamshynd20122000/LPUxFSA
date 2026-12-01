/*
 * fsa_epilogue.h -- MMIO Driver for [Beta] - Hephaestus (v108_beta_hephaestus)
 * 4-Lane Parallel FP32 Hardware Epilogue & LayerNorm Engine (fsa_epilogue_engine.sv).
 *
 * MMIO Window (via i_axi_sys_demux Branch 1 -- accessible concurrently while
 * i_fsa_sequencer Branch 0 is busy pumping K-tiles into AXI4FSA):
 *   0x3000_0100 .. 0x3000_017F : Scalar CSRs (MAGIC, CTRL, STATUS, SRC/DST, DIM, ...)
 *   0x3000_0180 .. 0x3000_01FC : EPI_ROW_MAX[0..31]   (per-row FP32 max_abs)
 *   0x3000_0200 .. 0x3000_027C : EPI_ROW_GAIN[0..31]  (per-row FP32 gain)
 *   0x3000_0280 .. 0x3000_02FC : EPI_ROW_DST[0..31]   (per-row 16B-aligned SRAM dst)
 *   0x3000_1000 .. 0x3000_1FFF : Direct 4 KB Param BRAM Window (RW when idle)
 *
 * Data Plane:
 *   All DMA pointers (SRC_A, SRC_B, SRC_C, DST, LN_SCRATCH, ROW_DST[]) MUST lie in
 *   On-Chip SRAM (0x2000_0000 .. 0x200F_FFFF) and be 16-byte aligned (addr[3:0] == 0).
 */
#pragma once

#include <stdint.h>

/* =========================================================================
 * MMIO Register Map
 * ========================================================================= */
#define EPI_BASE               0x30000100u
#define EPI_PARAM_WIN_BASE     0x30001000u

#define EPI_REG_MAGIC          (EPI_BASE + 0x00u)  /* RO  : 0x45504908 ("EPI\x08")             */
#define EPI_REG_CTRL           (EPI_BASE + 0x04u)  /* RW  : [0]=START(W1P), [14:1]=flags       */
#define EPI_REG_STATUS         (EPI_BASE + 0x08u)  /* RO  : {BEATS[15:0],8'0,FSM[3:0],0,E,D,B} */
#define EPI_REG_SRC_A          (EPI_BASE + 0x0Cu)  /* RW  : SRAM base A (INT32 or FP32)        */
#define EPI_REG_SRC_B          (EPI_BASE + 0x10u)  /* RW  : SRAM base B (bias or ln_gamma_i16) */
#define EPI_REG_SRC_C          (EPI_BASE + 0x14u)  /* RW  : SRAM base C (res_old or ln_beta)   */
#define EPI_REG_DST            (EPI_BASE + 0x18u)  /* RW  : SRAM dest base (linear or K-tiled) */
#define EPI_REG_DIM            (EPI_BASE + 0x1Cu)  /* RW  : [15:0]LEN [23:16]ROWS [31:24]R0    */
#define EPI_REG_STRIDE         (EPI_BASE + 0x20u)  /* RW  : [15:0]SRC_STRIDE [31:16]DST_STRIDE */
#define EPI_REG_GAIN           (EPI_BASE + 0x24u)  /* RW  : FP32 gain / inv_scale / inv_d      */
#define EPI_REG_BGAIN          (EPI_BASE + 0x28u)  /* RW  : FP32 bgain / inv_256               */
#define EPI_REG_MAX_ABS        (EPI_BASE + 0x2Cu)  /* RW  : FP32 global max_abs                */
#define EPI_REG_OUT_SCALE      (EPI_BASE + 0x30u)  /* RO  : FP32 sc = max_abs/127 (Mode 4)     */
#define EPI_REG_PERF_CYC       (EPI_BASE + 0x34u)  /* RO  : Hardware cycle count (START->DONE) */
#define EPI_REG_SUM_F32        (EPI_BASE + 0x38u)  /* RW  : FP32 Sum(x)                        */
#define EPI_REG_SUMSQ_F32      (EPI_BASE + 0x3Cu)  /* RW  : FP32 Sum(x^2)                      */
#define EPI_REG_LN_SCRATCH     (EPI_BASE + 0x40u)  /* RW  : SRAM 3 KB temp for Mode 4 AutoReq  */
#define EPI_REG_ERR_FLAGS      (EPI_BASE + 0x44u)  /* RW1C: [0]OOB [1]WR_BUSY [2]DIM [3]AXI    */

#define EPI_REG_ROW_MAX(r)     (EPI_BASE + 0x80u  + ((uint32_t)(r) << 2))
#define EPI_REG_ROW_GAIN(r)    (EPI_BASE + 0x100u + ((uint32_t)(r) << 2))
#define EPI_REG_ROW_DST(r)     (EPI_BASE + 0x180u + ((uint32_t)(r) << 2))

#define EPI_MAGIC_VAL          0x45504908u

/* =========================================================================
 * EPI_CTRL Bitfields
 * ========================================================================= */
#define EPI_CTRL_START           (1u << 0)
#define EPI_MODE_DEQUANT_BIAS    (0u << 1)
#define EPI_MODE_GELU            (1u << 1)
#define EPI_MODE_RESIDUAL        (2u << 1)
#define EPI_MODE_REQUANT         (3u << 1)
#define EPI_MODE_LAYERNORM       (4u << 1)
#define EPI_CTRL_USE_BIAS        (1u << 4)
#define EPI_CTRL_OUT_I8_KTILED   (1u << 5)
#define EPI_CTRL_ACCUM_MAXABS    (1u << 6)
#define EPI_CTRL_AUTO_REQUANT    (1u << 7)
#define EPI_CTRL_BIAS_PRELOAD    (1u << 8)
#define EPI_CTRL_BIAS_IS_FP32    (1u << 9)
#define EPI_CTRL_CALC_LN_STATS   (1u << 10)
#define EPI_CTRL_LN_USE_PRESTAT  (1u << 11)
#define EPI_CTRL_PER_ROW_GAIN    (1u << 12)
#define EPI_CTRL_USE_ROW_DST     (1u << 13)
#define EPI_CTRL_OUT_I8_DIRECT   (1u << 14)

/* =========================================================================
 * EPI_STATUS & EPI_ERR_FLAGS Bitfields
 * ========================================================================= */
#define EPI_STATUS_BUSY          (1u << 0)
#define EPI_STATUS_DONE          (1u << 1)
#define EPI_STATUS_ERR           (1u << 2)

#define EPI_ERR_ADDR_OOB         (1u << 0)
#define EPI_ERR_WR_WHILE_BUSY    (1u << 1)
#define EPI_ERR_BAD_DIM          (1u << 2)
#define EPI_ERR_AXI_RESP         (1u << 3)

#define EPI_POLL_SPINS           20000000u

/* =========================================================================
 * Low-Level MMIO & Strict-Aliasing-Safe FP32 Bitcast Primitives
 * ========================================================================= */
static inline void epi_mmio_write(uint32_t addr, uint32_t val) {
    *(volatile uint32_t *)(uintptr_t)addr = val;
}

static inline uint32_t epi_mmio_read(uint32_t addr) {
    return *(const volatile uint32_t *)(uintptr_t)addr;
}

static inline uint32_t epi_f32_to_u32(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}

static inline float epi_u32_to_f32(uint32_t u) {
    union { uint32_t u; float f; } v;
    v.u = u;
    return v.f;
}

static inline void epi_write_f32(uint32_t addr, float f) {
    epi_mmio_write(addr, epi_f32_to_u32(f));
}

static inline float epi_read_f32(uint32_t addr) {
    return epi_u32_to_f32(epi_mmio_read(addr));
}

static inline uint32_t epi_pack_dim(uint32_t len, uint32_t rows, uint32_t row_start) {
    return (len & 0xFFFFu) | ((rows & 0xFFu) << 16) | ((row_start & 0xFFu) << 24);
}

static inline uint32_t epi_pack_stride(uint32_t src_stride, uint32_t dst_stride) {
    return (src_stride & 0xFFFFu) | ((dst_stride & 0xFFFFu) << 16);
}

static inline int epi_is_sram_addr(uint32_t addr) {
    return (addr >> 20) == 0x200u;
}

/* =========================================================================
 * Synchronization & Error Reporting
 * ========================================================================= */
static volatile uint32_t g_epi_last_err = 0u;

static inline void epi_start(uint32_t ctrl_flags) {
    __asm__ volatile("fence rw, rw" ::: "memory");
    epi_mmio_write(EPI_REG_CTRL, ctrl_flags | EPI_CTRL_START);
}

/* Poll until EPI_STATUS.BUSY == 0. Returns 0 on clean completion, -1 on HW error/timeout. */
static inline int epi_wait_done(void) {
    for (uint32_t sp = 0u; sp < EPI_POLL_SPINS; sp++) {
        uint32_t st = epi_mmio_read(EPI_REG_STATUS);
        if ((st & EPI_STATUS_BUSY) == 0u) {
            if (st & EPI_STATUS_ERR) {
                g_epi_last_err = epi_mmio_read(EPI_REG_ERR_FLAGS);
                epi_mmio_write(EPI_REG_ERR_FLAGS, 0xFu);
                return -1;
            }
            __asm__ volatile("fence rw, rw" ::: "memory");
            return 0;
        }
    }
    g_epi_last_err = 0x80000000u | epi_mmio_read(EPI_REG_STATUS);
    return -1;
}

static inline int epi_probe_magic(void) {
    if (epi_mmio_read(EPI_REG_MAGIC) != EPI_MAGIC_VAL) return -1;
    epi_mmio_write(EPI_REG_ERR_FLAGS, 0xFu);
    g_epi_last_err = 0u;
    return 0;
}

/* Zero-copy if bptr is already in SRAM; otherwise word-copy count INT32s into stg_sram. */
static inline uint32_t epi_stage_bias_sram(const int32_t *bptr, uint32_t count, uint32_t stg_sram) {
    uint32_t addr = (uint32_t)(uintptr_t)bptr;
    if (epi_is_sram_addr(addr)) return addr;
    volatile uint32_t *dst = (volatile uint32_t *)(uintptr_t)stg_sram;
    const uint32_t *src = (const uint32_t *)bptr;
    for (uint32_t i = 0u; i < count; i++) dst[i] = src[i];
    return stg_sram;
}

/* =========================================================================
 * High-Level Async Launch Helpers (caller invokes epi_wait_done() when needed)
 * ========================================================================= */

/* Mode 3: Linear or K-tiled FP32 -> INT8 (RMM ties-away) requantization (ROWS = 1). */
static inline void epi_launch_requant_1d(
    uint32_t src_f32_sram, uint32_t dst_i8_sram, uint32_t len,
    float inv_scale, int ktiled, uint32_t row_start)
{
    epi_mmio_write(EPI_REG_SRC_A,  src_f32_sram);
    epi_mmio_write(EPI_REG_DST,    dst_i8_sram);
    epi_mmio_write(EPI_REG_DIM,    epi_pack_dim(len, 1u, row_start));
    epi_mmio_write(EPI_REG_STRIDE, 0u);
    epi_write_f32(EPI_REG_GAIN,    inv_scale);
    epi_start(EPI_MODE_REQUANT | (ktiled ? EPI_CTRL_OUT_I8_KTILED : 0u));
}

/* Mode 4: Single-row LayerNorm + Auto-Requant (Decode M=1, uses pre-stats in EPI_SUM/SUMSQ). */
static inline void epi_launch_ln_m1_prestat(
    uint32_t src_res_sram, uint32_t dst_i8_sram, uint32_t scratch_sram,
    uint32_t gamma_sram, uint32_t beta_sram, uint32_t len)
{
    epi_mmio_write(EPI_REG_SRC_A,      src_res_sram);
    epi_mmio_write(EPI_REG_SRC_B,      gamma_sram);
    epi_mmio_write(EPI_REG_SRC_C,      beta_sram);
    epi_mmio_write(EPI_REG_DST,        dst_i8_sram);
    epi_mmio_write(EPI_REG_LN_SCRATCH, scratch_sram);
    epi_mmio_write(EPI_REG_DIM,        epi_pack_dim(len, 1u, 0u));
    epi_mmio_write(EPI_REG_STRIDE,     0u);
    epi_write_f32(EPI_REG_GAIN,        1.0f / (float)len);
    epi_write_f32(EPI_REG_BGAIN,       1.0f / 256.0f);
    epi_start(EPI_MODE_LAYERNORM | EPI_CTRL_AUTO_REQUANT | EPI_CTRL_BIAS_PRELOAD |
              EPI_CTRL_LN_USE_PRESTAT);
}

/* Mode 4: Batched 2-Pass LayerNorm + Auto-Requant (Prefill M=1..32, K-tiled or linear). */
static inline void epi_launch_ln_batched(
    uint32_t src_res_sram, uint32_t src_row_stride,
    uint32_t dst_i8_sram, uint32_t dst_row_stride, uint32_t scratch_sram,
    uint32_t gamma_sram, uint32_t beta_sram,
    uint32_t len, uint32_t rows, int ktiled)
{
    epi_mmio_write(EPI_REG_SRC_A,      src_res_sram);
    epi_mmio_write(EPI_REG_SRC_B,      gamma_sram);
    epi_mmio_write(EPI_REG_SRC_C,      beta_sram);
    epi_mmio_write(EPI_REG_DST,        dst_i8_sram);
    epi_mmio_write(EPI_REG_LN_SCRATCH, scratch_sram);
    epi_mmio_write(EPI_REG_DIM,        epi_pack_dim(len, rows, 0u));
    epi_mmio_write(EPI_REG_STRIDE,     epi_pack_stride(src_row_stride, dst_row_stride));
    epi_write_f32(EPI_REG_GAIN,        1.0f / (float)len);
    epi_write_f32(EPI_REG_BGAIN,       1.0f / 256.0f);
    epi_start(EPI_MODE_LAYERNORM | EPI_CTRL_AUTO_REQUANT | EPI_CTRL_BIAS_PRELOAD |
              (ktiled ? EPI_CTRL_OUT_I8_KTILED : 0u));
}
