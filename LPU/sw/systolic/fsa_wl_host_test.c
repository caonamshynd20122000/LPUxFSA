/*
 * fsa_wl_host_test.c -- host-side test of systolic_wl_fc() (weight_loader.h) against a software model of the FSA.
 *
 * The firmware is compiled unchanged; MMIO and SRAM accesses are redirected to an emulator that
 *   - decodes the instruction words written to FSA_REG_INST_QUEUE (fence / matrix / DMA),
 *   - REJECTS any instruction whose parameters differ from the recipe verified on the whole-SoC simulation
 *     (fpga/sim/tb_soc_fsa_mem.sv): LOAD_STATIONARY spad 7 stride -1 flags 0, GEMM spad 8 stride +1 flags
 *     delayOutput, DMA rows of 16 B / 32 B, ...
 *   - and applies the verified semantics   C[i][j] (+)= sum_t M[i][t] * S[j][t]   with M = spad rows 8..15,
 *     S = spad rows 0..7 as stored.
 * It then compares the firmware output with a dense INT8 matmul.
 *
 *   python3 pack_fsa_weights.py --emit-test DIR K N [seed]
 *   gcc -O1 -Wall -Wextra -o fsa_wl_host_test fsa_wl_host_test.c && ./fsa_wl_host_test DIR K N
 *
 * What this does NOT cover: the RTL (covered by the SoC simulation) and the timing of the real system.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

/* ---------------- emulator state ---------------- */
#define SRAM_BASE 0x20000000u
#define SRAM_SIZE 0x00100000u
#define DDR_BASE  0xC0000000u
#define DDR_SIZE  0x04000000u   /* 64 MiB */

static uint8_t *sram, *ddr;
static unsigned fsa_state;                       /* 0 idle, 1 active, 2 done */
static float spad[48][8];
static float stat_tile[8][8];
static float acc[8][8];
static uint32_t iw[4];
static int      inw, ineed;
static unsigned long n_dma_ld, n_dma_st, n_ldstat, n_gemm, n_fence, n_words;
static int emu_errors;

static void fail(const char *msg, uint32_t a, uint32_t b) {
    fprintf(stderr, "EMULATOR REJECT: %s (0x%08x, 0x%08x)\n", msg, a, b);
    emu_errors++;
}

static uint8_t *mem_ptr(uint32_t addr, uint32_t len) {
    if (addr >= SRAM_BASE && (uint64_t)addr - SRAM_BASE + len <= SRAM_SIZE) return sram + (addr - SRAM_BASE);
    if (addr >= DDR_BASE  && (uint64_t)addr - DDR_BASE  + len <= DDR_SIZE)  return ddr  + (addr - DDR_BASE);
    fprintf(stderr, "EMULATOR: access outside SRAM/DDR: 0x%08x len %u\n", addr, len);
    exit(2);
}
static volatile void *emu_sram_ptr(uint32_t addr) { return mem_ptr(addr, 4); }

static float fp16_to_float(uint16_t h) {
    int s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v;
    if (e == 0)       v = ldexpf((float)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else              v = ldexpf((float)(m | 0x400), e - 25);
    return s ? -v : v;
}

static int sext5(uint32_t v) { return (v & 0x10) ? (int)v - 32 : (int)v; }

static void exec_dma(const uint32_t *w) {
    unsigned func = (w[0] >> 12) & 0xF, rows = (w[0] >> 3) & 0x1FF;
    unsigned sram_addr = (w[1] >> 12) & 0x3F; int sstride = sext5((w[1] >> 7) & 0x1F);
    unsigned is_acc = (w[1] >> 6) & 1;
    uint32_t stride1 = w[1] & 0x3F;
    uint32_t row_bytes = w[2] & 0x3FF, stride2 = (w[2] >> 10) & 0x7FFF, lo = (w[2] >> 25) & 0x7F;
    uint32_t mem_addr = ((w[3] & 0x1FFFFFFu) << 7) | lo;
    uint32_t mem_stride = (stride1 << 15) | stride2;
    if (!(w[0] & (1u << 19))) fail("DMA without releaseValid (the FSA decoder would stall)", w[0], 0);
    if (rows != 8 || sstride != 1) fail("DMA rows/stride differ from the verified recipe", rows, (uint32_t)sstride);
    if (func == 0) {                                   /* LOAD: memory -> scratchpad */
        n_dma_ld++;
        if (is_acc || row_bytes != 16 || mem_stride != 16) fail("LOAD DMA parameters not verified", row_bytes, mem_stride);
        if (sram_addr != 0 && sram_addr != 8) fail("LOAD DMA spad address not in the verified recipe", sram_addr, 0);
        for (unsigned r = 0; r < rows; r++) {
            const uint8_t *p = mem_ptr(mem_addr + r * mem_stride, 16);
            for (int c = 0; c < 8; c++) spad[sram_addr + r][c] = fp16_to_float((uint16_t)(p[2 * c] | (p[2 * c + 1] << 8)));
        }
    } else if (func == 1) {                            /* STORE: accumulator -> memory */
        n_dma_st++;
        if (!is_acc || row_bytes != 32 || mem_stride != 32 || sram_addr != 0) fail("STORE DMA parameters not verified", row_bytes, mem_stride);
        for (unsigned r = 0; r < rows; r++) {
            uint8_t *p = mem_ptr(mem_addr + r * mem_stride, 32);
            memcpy(p, acc[r], 32);
        }
    } else fail("unknown DMA function", func, 0);
}

static void exec_matrix(const uint32_t *w) {
    unsigned func = (w[0] >> 11) & 0x1F;
    unsigned spad_addr = (w[1] >> 12) & 0x3F; int stride = sext5((w[1] >> 7) & 0x1F); unsigned flags = (w[1] >> 4) & 7;
    unsigned acc_addr = (w[2] >> 12) & 0xF; int acc_stride = sext5((w[2] >> 7) & 0x1F); unsigned acc_zero = (w[2] >> 6) & 1;
    if (!(w[0] & (1u << 19))) fail("matrix instruction without releaseValid (semaphore chain broken)", w[0], 0);
    if (func == 0) {                                   /* LOAD_STATIONARY */
        n_ldstat++;
        if (spad_addr != 7 || stride != -1 || flags != 0) fail("LOAD_STATIONARY parameters differ from the verified recipe", spad_addr, (uint32_t)stride);
        memcpy(stat_tile, spad, sizeof stat_tile);     /* S = scratchpad rows 0..7 as stored */
    } else if (func == 5) {                            /* GEMM */
        n_gemm++;
        if (spad_addr != 8 || stride != 1 || flags != 1) fail("GEMM needs spad 8, stride +1, flags delayOutput(=1)", spad_addr, flags);
        if (acc_addr != 0 || acc_stride != 1) fail("GEMM accumulator address/stride not verified", acc_addr, (uint32_t)acc_stride);
        if (acc_zero) memset(acc, 0, sizeof acc);
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++) {
                float s = 0.0f;
                for (int t = 0; t < 8; t++) s += spad[8 + i][t] * stat_tile[j][t];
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
        if (type == 0) { n_fence++; if ((iw[0] >> 26) & 1) fsa_state = 2; }
        else if (type == 1) exec_matrix(iw);
        else exec_dma(iw);
        inw = 0;
    }
}

static void emu_mmio_write(uint32_t addr, uint32_t val) {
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
#include "weight_loader.h"

/* ---------------- test ---------------- */
static int8_t *load(const char *dir, const char *name, size_t n) {
    char path[512]; snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(2); }
    int8_t *b = malloc(n); if (fread(b, 1, n, f) != n) { fprintf(stderr, "short read %s\n", path); exit(2); }
    fclose(f); return b;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s DIR K N\n", argv[0]); return 2; }
    const char *dir = argv[1]; int K = atoi(argv[2]), N = atoi(argv[3]);
    sram = calloc(1, SRAM_SIZE); ddr = calloc(1, DDR_SIZE);
    int8_t *W = load(dir, "W.bin", (size_t)K * N), *x = load(dir, "x.bin", (size_t)K);
    int8_t *packed = load(dir, "packed.bin", (size_t)K * N * 2);

    const uint32_t wbase = DDR_BASE + 0x1000u;
    memcpy(ddr + 0x1000u, packed, (size_t)K * N * 2);
    memset(sram + (FSA_SRAM_CTILE_ADDR - SRAM_BASE), 0xEF, 256);        /* poison the result tile */

    fc_layer_t layer = { wbase, K, N, 1.0f };
    int32_t *out = calloc((size_t)N, sizeof(int32_t));
    systolic_wl_fc(&layer, x, out, 1, K, N);

    int bad = 0;
    for (int n = 0; n < N; n++) {
        int64_t ref = 0;
        for (int k = 0; k < K; k++) ref += (int64_t)x[k] * W[(size_t)k * N + n];
        if (ref != out[n]) { if (bad < 5) fprintf(stderr, "  n=%d: got %d expected %lld\n", n, out[n], (long long)ref); bad++; }
    }
    printf("K=%d N=%d  words=%lu dma_ld=%lu ldstat=%lu gemm=%lu dma_st=%lu fence=%lu  emulator_rejects=%d  mismatches=%d/%d  %s\n",
           K, N, n_words, n_dma_ld, n_ldstat, n_gemm, n_dma_st, n_fence, emu_errors, bad, N,
           (bad == 0 && emu_errors == 0) ? "PASS" : "FAIL");
    return (bad == 0 && emu_errors == 0) ? 0 : 1;
}
