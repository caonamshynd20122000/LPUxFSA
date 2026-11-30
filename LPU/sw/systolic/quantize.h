/*
 * quantize.h — INT8 symmetric quantization utilities for the LPU systolic array.
 *
 * CONTENTS
 * --------
 *   1. qmatrix_t              — quantised-matrix descriptor (cross-platform)
 *   2. quantize_symmetric     — float32 → INT8, per-tensor symmetric
 *   3. dequantize_row         — INT8 row → float32 (debugging / validation)
 *   4. quantize_gpt2_weights  — HOST ONLY: batch-convert float32 .npy weight
 *                               files to .qmat binary format (POSIX only)
 *
 * QUANTISATION CONVENTION
 * -----------------------
 *   fp32_val ≈ int8_val * scale       (zero_point = 0, symmetric)
 *   scale    = max(|fp32_vals|) / 127.0
 *
 * PLATFORM SPLIT
 * --------------
 *   Items 1–3 compile on both host (gcc/clang) and bare-metal RISC-V
 *   (-march=rv32imf…).  Item 4 and the .qmat file format are wrapped in
 *   #ifndef __riscv and excluded from RISC-V builds.
 *
 * COMPATIBILITY WITH systolic_driver.h
 * --------------------------------------
 *   systolic_fc_int8(K, N, a, b->data, c)
 *     b->rows == K  (accumulation depth, cols of A)
 *     b->cols == N  (output width, cols of B; must be multiple of 32)
 *
 * COMPILE CHECKS
 * ---------------
 *   Host (scalar path + item 4):
 *     gcc -std=c99 -Wall -Wextra -c -x c /dev/null \
 *         -include sw/systolic/quantize.h -o /dev/null
 *
 *   RISC-V (items 1–3 only; item 4 excluded by preprocessor):
 *     riscv32-unknown-elf-gcc -std=c99 -Wall \
 *         -march=rv32imf_zve32x_zicsr_zifencei \
 *         -c -x c /dev/null -include sw/systolic/quantize.h -o /dev/null
 */

#pragma once

#include <stdint.h>
#include <stddef.h>   /* size_t (bare-metal RISC-V does not pull it via stdint.h) */

/* Host-only headers: excluded on bare-metal RISC-V (__riscv is defined
 * by the RISC-V toolchain for any -march=rv32… target).               */
#ifndef __riscv
#  include <stdio.h>
#  include <stdlib.h>
#  include <string.h>
#  include <dirent.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#endif

/* =========================================================================
 * 1.  qmatrix_t — quantised matrix descriptor
 * =========================================================================
 *
 * data[]     : caller-allocated flat row-major INT8 array, rows*cols bytes.
 * scale      : dequant factor   fp32 ≈ int8_val * scale
 * zero_point : always 0 for symmetric quantisation
 * rows       : K — accumulation depth  (== rows of weight matrix B)
 * cols       : N — output width        (== cols of weight matrix B)
 *
 * Usage with systolic_driver.h:
 *   int8_t buf[K * N];
 *   qmatrix_t qB = { .data = buf };
 *   quantize_symmetric(fp32_weights, &qB, K, N);
 *   int32_t result[N];
 *   systolic_fc_int8(K, N, a_vec, qB.data, result);
 */
typedef struct {
    int8_t  *data;        /* [rows * cols] INT8, row-major            */
    float    scale;       /* fp32 ≈ int8_val * scale                  */
    int8_t   zero_point;  /* always 0 (symmetric quantisation)        */
    int      rows;        /* K — accumulation depth                   */
    int      cols;        /* N — output width                         */
} qmatrix_t;

/* =========================================================================
 * 2.  quantize_symmetric
 *
 * Symmetric per-tensor INT8 quantisation (zero_point = 0):
 *   scale        = max(|fp32[i]|) / 127.0f
 *   out->data[i] = clamp(round(fp32[i] / scale), -128, 127)
 *
 * The caller must pre-allocate out->data[rows * cols] before calling.
 * out->scale, out->zero_point, out->rows, out->cols are written here.
 * ========================================================================= */
static inline void quantize_symmetric(const float *fp32, qmatrix_t *out,
                                       int rows, int cols)
{
    int n = rows * cols;
    int i;
    float absmax = 0.0f;

    for (i = 0; i < n; i++) {
        float v = fp32[i] < 0.0f ? -fp32[i] : fp32[i];
        if (v > absmax) absmax = v;
    }

    out->scale      = (absmax > 0.0f) ? absmax / 127.0f : 1.0f / 127.0f;
    out->zero_point = 0;
    out->rows       = rows;
    out->cols       = cols;

    for (i = 0; i < n; i++) {
        float q = fp32[i] / out->scale;
        /* Round-to-nearest, then clamp to [-128, 127] */
        int32_t qi = (int32_t)(q >= 0.0f ? q + 0.5f : q - 0.5f);
        if (qi >  127) qi =  127;
        if (qi < -128) qi = -128;
        out->data[i] = (int8_t)qi;
    }
}

/* =========================================================================
 * 3.  dequantize_row
 *
 * Convert one row of a qmatrix_t back to float32 (for debugging /
 * quantisation error analysis).
 *
 *   out[j] = (float)m->data[row * m->cols + j] * m->scale
 *
 * The caller must supply out[m->cols].
 * ========================================================================= */
static inline void dequantize_row(const qmatrix_t *m, int row, float *out)
{
    const int8_t *src = m->data + (size_t)row * (size_t)m->cols;
    int j;
    for (j = 0; j < m->cols; j++)
        out[j] = (float)src[j] * m->scale;
}

/* =========================================================================
 * 4.  HOST-ONLY: .qmat file format + quantize_gpt2_weights
 *
 * Excluded on RISC-V targets via #ifndef __riscv.
 * ========================================================================= */
#ifndef __riscv

/* ---- On-disk .qmat format -----------------------------------------------
 *
 *   Bytes   Field
 *    0– 3   magic      = 0x514D4154  ('QMAT', little-endian)
 *    4– 7   rows       uint32 LE
 *    8–11   cols       uint32 LE
 *   12–15   scale      float32 LE
 *   16      zero_point int8  (always 0 for symmetric)
 *   17–19   _pad       (zero-filled)
 *   20…     data       rows*cols INT8 bytes, row-major
 *
 * Load example (Python):
 *   import struct, numpy as np
 *   hdr = struct.unpack('<IIIfb3x', open('layer_00.qmat','rb').read(20))
 *   magic, rows, cols, scale, zp = hdr
 *   w = np.frombuffer(open('layer_00.qmat','rb').read()[20:], dtype=np.int8)
 *   w = w.reshape(rows, cols)
 *
 * Load example (C):
 *   FILE *f = fopen("layer_00.qmat", "rb");
 *   qmatrix_file_header_t h;
 *   fread(&h, sizeof(h), 1, f);
 *   assert(h.magic == QMATRIX_MAGIC);
 *   int8_t *data = malloc(h.rows * h.cols);
 *   fread(data, 1, h.rows * h.cols, f);
 *   fclose(f);
 * ------------------------------------------------------------------------ */

typedef struct {
    uint32_t magic;
    uint32_t rows;
    uint32_t cols;
    float    scale;
    int8_t   zero_point;
    uint8_t  _pad[3];     /* total: 20 bytes */
} qmatrix_file_header_t;

#define QMATRIX_MAGIC UINT32_C(0x514D4154)  /* 'QMAT' */

/* ---- qm__load_npy_f32 (internal helper) ----------------------------------
 *
 * Minimal .npy reader for 2D (and 1D) float32 C-order arrays.
 * Supports numpy format versions 1.0 and 2.0.
 * Rejects arrays that are not dtype '<f4' or are Fortran-order.
 *
 * Returns a malloc'd float[] on success (caller must free), NULL on error.
 * Sets *out_rows and *out_cols on success; for 1D arrays out_cols = 1.
 * ------------------------------------------------------------------------ */
static inline float *qm__load_npy_f32(const char *path,
                                        int *out_rows, int *out_cols)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;

    /* Magic string '\x93NUMPY' */
    unsigned char magic[6];
    if (fread(magic, 1, 6, f) != 6 ||
        magic[0] != 0x93 || memcmp(magic + 1, "NUMPY", 5) != 0) {
        fclose(f);
        return NULL;
    }

    /* Version (major, minor) */
    uint8_t major = 0, minor = 0;
    if (fread(&major, 1, 1, f) != 1 || fread(&minor, 1, 1, f) != 1) {
        fclose(f);
        return NULL;
    }
    (void)minor;

    /* Header length: uint16 LE for v1.0, uint32 LE for v2.0+ */
    uint32_t hlen = 0;
    if (major == 1) {
        uint16_t hl16 = 0;
        if (fread(&hl16, 2, 1, f) != 1) { fclose(f); return NULL; }
        hlen = (uint32_t)hl16;
    } else {
        if (fread(&hlen, 4, 1, f) != 1) { fclose(f); return NULL; }
    }

    /* Read header dict string */
    char *hdr = (char *)malloc(hlen + 1u);
    if (!hdr) { fclose(f); return NULL; }
    if (fread(hdr, 1, hlen, f) != hlen) { free(hdr); fclose(f); return NULL; }
    hdr[hlen] = '\0';

    /* dtype must be float32 little-endian */
    if (strstr(hdr, "'<f4'") == NULL && strstr(hdr, "\"<f4\"") == NULL) {
        free(hdr); fclose(f); return NULL;
    }

    /* Must be C-order */
    if (strstr(hdr, "False") == NULL) {
        free(hdr); fclose(f); return NULL;
    }

    /* Parse shape tuple: find 'shape' key → first '(' → scan integers */
    int rows = 0, cols = 1;
    {
        char *sp = strstr(hdr, "'shape'");
        if (!sp) sp = strstr(hdr, "\"shape\"");
        if (!sp) { free(hdr); fclose(f); return NULL; }

        char *paren = strchr(sp, '(');
        if (!paren) { free(hdr); fclose(f); return NULL; }

        /* Try 2D: (M, N) */
        if (sscanf(paren + 1, "%d, %d", &rows, &cols) < 2) {
            /* Fall back to 1D: (N,) */
            cols = 1;
            if (sscanf(paren + 1, "%d", &rows) < 1) {
                free(hdr); fclose(f); return NULL;
            }
        }
    }
    free(hdr);

    if (rows <= 0 || cols <= 0) { fclose(f); return NULL; }

    /* Read raw float32 data */
    size_t n_elem = (size_t)rows * (size_t)cols;
    float *data = (float *)malloc(n_elem * sizeof(float));
    if (!data) { fclose(f); return NULL; }

    if (fread(data, sizeof(float), n_elem, f) != n_elem) {
        free(data); fclose(f); return NULL;
    }

    fclose(f);
    *out_rows = rows;
    *out_cols = cols;
    return data;
}

/* ---- quantize_gpt2_weights -----------------------------------------------
 *
 * Read every *.npy float32 weight file from model_dir, quantize each to INT8
 * symmetric with quantize_symmetric(), and write a .qmat binary to output_dir.
 *
 * Intended input: float32 weight .npy files exported from Python, e.g.:
 *   np.save("layer_00_attn_c_proj.npy", model.transformer.h[0].attn.c_proj.weight)
 *
 * Non-float32 .npy files are silently skipped (shapes printed to stderr).
 * Returns 0 on success, 1 on fatal error (cannot open model_dir).
 *
 * Example:
 *   quantize_gpt2_weights("/data/sonlm6/models/gpt2-npy",
 *                          "/data/sonlm6/models/gpt2-qmat");
 * ------------------------------------------------------------------------ */
static inline int quantize_gpt2_weights(const char *model_dir,
                                          const char *output_dir)
{
    DIR *dir = opendir(model_dir);
    if (!dir) {
        fprintf(stderr, "quantize_gpt2_weights: cannot open %s\n", model_dir);
        return 1;
    }

    mkdir(output_dir, 0755);  /* create output dir; ignore error if exists */

    int count = 0;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        const char *name = ent->d_name;
        size_t nlen = strlen(name);

        /* Skip non-.npy files */
        if (nlen < 5 || strcmp(name + nlen - 4, ".npy") != 0) continue;

        /* Build input path */
        char inpath[4096];
        snprintf(inpath, sizeof(inpath), "%s/%s", model_dir, name);

        /* Load float32 .npy */
        int rows = 0, cols = 0;
        float *fp32 = qm__load_npy_f32(inpath, &rows, &cols);
        if (!fp32) {
            fprintf(stderr, "  skip %-50s (not float32 or parse error)\n", name);
            continue;
        }

        /* Quantize */
        int8_t *int8_data = (int8_t *)malloc((size_t)rows * (size_t)cols);
        if (!int8_data) { free(fp32); closedir(dir); return 1; }

        qmatrix_t qm;
        qm.data = int8_data;
        quantize_symmetric(fp32, &qm, rows, cols);
        free(fp32);

        /* Output path: replace .npy extension with .qmat */
        char stem[4096];
        snprintf(stem, sizeof(stem), "%.*s", (int)(nlen - 4), name);
        char outpath[4096];
        snprintf(outpath, sizeof(outpath), "%s/%s.qmat", output_dir, stem);

        /* Write .qmat file */
        FILE *fout = fopen(outpath, "wb");
        if (!fout) {
            fprintf(stderr, "  cannot write %s\n", outpath);
            free(int8_data);
            continue;
        }

        qmatrix_file_header_t hdr;
        hdr.magic         = QMATRIX_MAGIC;
        hdr.rows          = (uint32_t)rows;
        hdr.cols          = (uint32_t)cols;
        hdr.scale         = qm.scale;
        hdr.zero_point    = 0;
        hdr._pad[0]       = 0;
        hdr._pad[1]       = 0;
        hdr._pad[2]       = 0;

        fwrite(&hdr, sizeof(hdr), 1, fout);
        fwrite(int8_data, 1, (size_t)rows * (size_t)cols, fout);
        fclose(fout);
        free(int8_data);

        printf("  [%4d × %4d]  scale=%.6f  %s.qmat\n",
               rows, cols, qm.scale, stem);
        count++;
    }

    closedir(dir);
    printf("[quantize_gpt2_weights] quantized %d weight matrices → %s/\n",
           count, output_dir);
    return 0;
}

#endif /* !__riscv */
