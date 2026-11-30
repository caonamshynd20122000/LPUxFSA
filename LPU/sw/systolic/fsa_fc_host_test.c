/*
 * fsa_fc_host_test.c -- host-side test of fsa_wl_fc() (fsa_fc.h) against a software model of the
 * FSA 32x32 INT8 array.
 *
 * The firmware is compiled unchanged; MMIO and SRAM accesses are redirected to an emulator that
 *   - decodes the instruction words written to FSA_REG_INST_QUEUE (fence / matrix / DMA) with the field
 *     layout of generators/fsa isa/ISA.scala and siblings (written independently of fsa_driver.h's encoder),
 *   - REJECTS any instruction whose parameters differ from the recipe of fsa_gemm_ktiles()
 *     (LOAD_STATIONARY spad 31 stride -1 flags 0, GEMM spad 32 stride +1 flags delayOutput, DMA rows of
 *     32 B in / 128 B out, START before the instructions, releaseValid on every instruction),
 *   - and applies the semantics   C[i][j] (+)= sum_t M[i][t] * S[j][t]   with M = spad rows 32..63,
 *     S = spad rows 0..31 as stored.  The scratchpad starts filled with noise, so moving rows that the
 *     DMA did not write (M < 32) would corrupt the result if the firmware depended on them being zero.
 * It then compares the firmware output with a dense INT8 matmul and the C packer with fpga/scripts/pack_fsa_weights.py.
 *
 *   python3 fpga/scripts/pack_fsa_weights.py --emit-test DIR M K N [seed]
 *   gcc -O1 -Wall -Wextra -o fsa_fc_host_test fsa_fc_host_test.c && ./fsa_fc_host_test DIR M K N
 *
 * What this does NOT cover: the RTL (the 32x32 INT8 SoC simulation is a separate job) and the timing of
 * the real system, and the DMA-completion race that the SoC's irq gate handles in hardware.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define SRAM_BASE 0x20000000u
#define SRAM_SIZE 0x00100000u
#define DDR_BASE  0xC0000000u
#define DDR_SIZE  0x04000000u   /* 64 MiB */

#define N32   32
#define SPAD_ROWS 192
#define ACC_ROWS  33

static uint8_t *sram, *ddr;
static unsigned fsa_state;                       /* 0 idle, 1 active, 2 done */
static int8_t   spad[SPAD_ROWS][N32];
static int8_t   stat_tile[N32][N32];
static int32_t  acc[ACC_ROWS][N32];
static uint32_t iw[4];
static int      inw, ineed;
static unsigned long n_dma_ld, n_dma_st, n_ldstat, n_gemm, n_fence, n_words;
static int emu_errors;

static void fail(const char *msg, uint32_t a, uint32_t b) {
    if (emu_errors < 10) fprintf(stderr, "EMULATOR REJECT: %s (0x%08x, 0x%08x)\n", msg, a, b);
    emu_errors++;
}

static uint8_t *mem_ptr(uint32_t addr, uint32_t len) {
    if (addr >= SRAM_BASE && (uint64_t)addr - SRAM_BASE + len <= SRAM_SIZE) return sram + (addr - SRAM_BASE);
    if (addr >= DDR_BASE  && (uint64_t)addr - DDR_BASE  + len <= DDR_SIZE)  return ddr  + (addr - DDR_BASE);
    fprintf(stderr, "EMULATOR: access outside SRAM/DDR: 0x%08x len %u\n", addr, len);
    exit(2);
}
static volatile void *emu_sram_ptr(uint32_t addr) { return mem_ptr(addr, 4); }

static int sext5(uint32_t v) { return (v & 0x10) ? (int)v - 32 : (int)v; }

/* ISA.scala layout.  DMA: word0 header, word1 sram, word2 mem[31:0], word3 mem[63:32]. */
static void exec_dma(const uint32_t *w) {
    unsigned func = (w[0] >> 12) & 0xF, rows = (w[0] >> 3) & 0x1FF;
    unsigned sram_addr = (w[1] >> 12) & 0xFFFFF; int sstride = sext5((w[1] >> 7) & 0x1F);
    unsigned is_acc = (w[1] >> 6) & 1;
    uint64_t mem = ((uint64_t)w[3] << 32) | w[2];                 /* 64-bit memory word */
    uint32_t size = (uint32_t)(mem & 0x3FF), stride2 = (uint32_t)((mem >> 10) & 0x7FFF);
    uint32_t mem_addr = (uint32_t)(mem >> 25);                    /* addr field: 39 bits, we use 32 */
    uint32_t stride1 = w[1] & 0x3F;
    uint32_t mem_stride = (stride1 << 15) | stride2;              /* 21-bit signed, positive here */

    if (!(w[0] & (1u << 19))) fail("DMA without releaseValid (the FSA decoder would stall)", w[0], 0);
    if (rows < 1 || rows > N32 || sstride != 1) fail("DMA rows/stride outside the recipe", rows, (uint32_t)sstride);
    if (mem_addr & 15u) fail("DMA memory address not 16-byte aligned (128-bit beat)", mem_addr, 0);
    if (func == 0) {                                   /* LOAD: memory -> scratchpad */
        n_dma_ld++;
        if (is_acc || size != N32) fail("LOAD DMA row size is not 32 B", size, is_acc);
        if (sram_addr == 0) {                          /* stationary tile: full contiguous 32x32 */
            if (rows != N32 || mem_stride != N32) fail("stationary LOAD must be 32 rows, stride 32", rows, mem_stride);
        } else if (sram_addr == N32) {                 /* moving tile */
        } else fail("LOAD DMA spad row not in the recipe", sram_addr, 0);
        for (unsigned r = 0; r < rows; r++) {
            const uint8_t *p = mem_ptr(mem_addr + r * mem_stride, N32);
            memcpy(spad[sram_addr + r], p, N32);
        }
    } else if (func == 1) {                            /* STORE: accumulator -> memory */
        n_dma_st++;
        if (!is_acc || size != 4 * N32 || sram_addr != 0) fail("STORE DMA must be accumulator rows of 128 B from row 0", size, sram_addr);
        if (mem_stride != 4 * N32) fail("STORE DMA stride must be 128 B", mem_stride, 0);
        for (unsigned r = 0; r < rows; r++) memcpy(mem_ptr(mem_addr + r * mem_stride, 4 * N32), acc[r], 4 * N32);
    } else fail("unknown DMA function", func, 0);
}

static void exec_matrix(const uint32_t *w) {
    unsigned func = (w[0] >> 11) & 0x1F;
    unsigned spad_addr = (w[1] >> 12) & 0xFFFFF; int stride = sext5((w[1] >> 7) & 0x1F); unsigned flags = (w[1] >> 4) & 7;
    unsigned acc_addr = (w[2] >> 12) & 0xFFFFF; int acc_stride = sext5((w[2] >> 7) & 0x1F); unsigned acc_zero = (w[2] >> 6) & 1;
    if (!(w[0] & (1u << 19))) fail("matrix instruction without releaseValid (semaphore chain broken)", w[0], 0);
    if (func == 0) {                                   /* LOAD_STATIONARY */
        n_ldstat++;
        if (spad_addr != N32 - 1 || stride != -1 || flags != 0) fail("LOAD_STATIONARY differs from the recipe", spad_addr, (uint32_t)stride);
        memcpy(stat_tile, spad, sizeof stat_tile);     /* S = scratchpad rows 0..31 as stored */
    } else if (func == 5) {                            /* GEMM */
        n_gemm++;
        if (spad_addr != N32 || stride != 1 || flags != 1) fail("GEMM needs spad 32, stride +1, flags delayOutput(=1)", spad_addr, flags);
        if (acc_addr != 0 || acc_stride != 1) fail("GEMM accumulator address/stride not in the recipe", acc_addr, (uint32_t)acc_stride);
        if (acc_zero) memset(acc, 0, sizeof acc);
        for (int i = 0; i < N32; i++)
            for (int j = 0; j < N32; j++) {
                int32_t s = 0;
                for (int t = 0; t < N32; t++) s += (int32_t)spad[N32 + i][t] * (int32_t)stat_tile[j][t];
                acc[i][j] += s;
            }
    } else fail("unknown matrix function", func, 0);
}

static void feed_word(uint32_t w) {
    n_words++;
    if (inw == 0) {
        unsigned type = w >> 29;
        ineed = (type == 0) ? 1 : (type == 1) ? 3 : (type == 2) ? 4 : 0;
        if (!ineed) { fail("bad instruction type", type, w); return; }
    }
    iw[inw++] = w;
    if (inw == ineed) {
        unsigned type = iw[0] >> 29;
        if (fsa_state != 1) fail("instruction pushed before START (recipe: START first)", fsa_state, iw[0]);
        if (type == 0) { n_fence++; if ((iw[0] >> 26) & 1) fsa_state = 2; }
        else if (type == 1) exec_matrix(iw);
        else exec_dma(iw);
        inw = 0;
    }
}

static int dump_words;   /* FSA_DUMP=1: print every write to the FSA ("W <addr> <word>"), same format as the SoC testbench */

static void emu_mmio_write(uint32_t addr, uint32_t val) {
    if (dump_words && (addr == 0x30000000u || addr == 0x30000004u)) printf("W %08x %08x\n", addr, val);
    if (addr == 0x30000000u) feed_word(val);
    else if (addr == 0x30000004u) { if (val & 1) fsa_state = 1; }
    else if (addr >= 0x0C000000u && addr < 0x0C400000u) { /* PLIC: ignored on the host */ }
    else { fprintf(stderr, "EMULATOR: unexpected MMIO write 0x%08x\n", addr); exit(2); }
}
static uint32_t emu_mmio_read(uint32_t addr) {
    if (addr == 0x30000008u) return fsa_state;
    if (addr >= 0x0C000000u && addr < 0x0C400000u) return 0;
    fprintf(stderr, "EMULATOR: unexpected MMIO read 0x%08x\n", addr); exit(2);
}

#define FSA_HOST_TEST 1
#define FSA_MMIO_WRITE(addr, val) emu_mmio_write((uint32_t)(addr), (uint32_t)(val))
#define FSA_MMIO_READ(addr)       emu_mmio_read((uint32_t)(addr))
#define FSA_SRAM_PTR(addr)        emu_sram_ptr((uint32_t)(addr))
#include "fsa_fc.h"

/* ---------------- test ---------------- */
static int8_t *load(const char *dir, const char *name, size_t n) {
    char path[512]; snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(2); }
    int8_t *b = malloc(n); if (fread(b, 1, n, f) != n) { fprintf(stderr, "short read %s\n", path); exit(2); }
    fclose(f); return b;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s DIR M K N\n", argv[0]); return 2; }
    const char *dir = argv[1]; int M = atoi(argv[2]), K = atoi(argv[3]), N = atoi(argv[4]);
    dump_words = getenv("FSA_DUMP") != NULL;
    sram = calloc(1, SRAM_SIZE); ddr = calloc(1, DDR_SIZE);
    for (size_t i = 0; i < sizeof spad; i++) ((int8_t *)spad)[i] = (int8_t)(rand() & 0xFF);   /* noise */
    int8_t *W = load(dir, "W.bin", (size_t)K * N), *x = load(dir, "x.bin", (size_t)M * K);
    int8_t *packed = load(dir, "packed.bin", (size_t)K * N);

    /* the C packer must reproduce the Python packer byte for byte */
    int8_t *cp = malloc((size_t)K * N);
    fsa_pack_tiled(W, cp, K, N);
    int pack_bad = memcmp(cp, packed, (size_t)K * N) != 0;

    const uint32_t wbase = DDR_BASE + 0x1000u;
    memcpy(ddr + 0x1000u, packed, (size_t)K * N);

    fsa_fc_init();
    fc_layer_t layer = { wbase, K, N, 1.0f };
    int32_t *out = malloc((size_t)M * N * sizeof(int32_t));
    for (size_t i = 0; i < (size_t)M * N; i++) out[i] = 0x5A5A5A5A;       /* must be fully assigned */
    systolic_wl_fc(&layer, x, out, M, K, N);

    int bad = 0;
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int64_t ref = 0;
            for (int k = 0; k < K; k++) ref += (int64_t)x[(size_t)m * K + k] * W[(size_t)k * N + n];
            if (ref != out[(size_t)m * N + n]) {
                if (bad < 5) fprintf(stderr, "  m=%d n=%d: got %d expected %lld\n", m, n, out[(size_t)m * N + n], (long long)ref);
                bad++;
            }
        }
    printf("M=%d K=%d N=%d  words=%lu dma_ld=%lu ldstat=%lu gemm=%lu dma_st=%lu fence=%lu  status=%d pack_mismatch=%d emulator_rejects=%d  mismatches=%d/%d  %s\n",
           M, K, N, n_words, n_dma_ld, n_ldstat, n_gemm, n_dma_st, n_fence, fsa_fc_status, pack_bad, emu_errors, bad, M * N,
           (bad == 0 && emu_errors == 0 && fsa_fc_status == 0 && !pack_bad) ? "PASS" : "FAIL");
    return (bad == 0 && emu_errors == 0 && fsa_fc_status == 0 && !pack_bad) ? 0 : 1;
}
