/*
 * gpt2_tokenizer_test.c — bare-metal tests for gpt2_tokenizer.h
 *
 * Tests:
 *   1. Decode single known tokens (15496→"Hello", 11→",", 995→" world")
 *   2. Decode token sequence → concatenated string
 *   3. Boundary tokens (0→"!", 50256→"<|endoftext|>")
 *   4. Error paths (invalid token_id, null buf, zero buf_len)
 *
 * Target: core_mini_highmem_axi_sim
 */

#include <stdio.h>
#include <string.h>

#define GPT2_TOKENIZER_IMPL
#include "gpt2_tokenizer.h"

static int g_pass = 0;
static int g_fail = 0;

#define EXPECT_STR(label, got, want) do {                       \
    if (strcmp((got), (want)) == 0) {                           \
        printf("  PASS  %s: \"%s\"\n", (label), (got));         \
        g_pass++;                                               \
    } else {                                                    \
        printf("  FAIL  %s: got \"%s\", want \"%s\"\n",         \
               (label), (got), (want));                         \
        g_fail++;                                               \
    }                                                           \
} while (0)

#define EXPECT_INT(label, got, want) do {                       \
    if ((got) == (want)) {                                      \
        printf("  PASS  %s: %d\n", (label), (int)(got));        \
        g_pass++;                                               \
    } else {                                                    \
        printf("  FAIL  %s: got %d, want %d\n",                 \
               (label), (int)(got), (int)(want));               \
        g_fail++;                                               \
    }                                                           \
} while (0)


/* ── Test 1: single-token decode ────────────────────────────────────────── */
static void test1_single_tokens(void) {
    char buf[64];
    printf("Test 1: single-token decode\n");

    gpt2_decode_token(15496, buf, sizeof(buf));
    EXPECT_STR("token 15496", buf, "Hello");

    gpt2_decode_token(11, buf, sizeof(buf));
    EXPECT_STR("token 11", buf, ",");

    gpt2_decode_token(995, buf, sizeof(buf));
    EXPECT_STR("token 995", buf, " world");

    gpt2_decode_token(0, buf, sizeof(buf));
    EXPECT_STR("token 0", buf, "!");

    gpt2_decode_token(198, buf, sizeof(buf));
    EXPECT_STR("token 198", buf, "\n");

    gpt2_decode_token(50256, buf, sizeof(buf));
    EXPECT_STR("token 50256", buf, "<|endoftext|>");
}


/* ── Test 2: multi-token sequence ────────────────────────────────────────── */
static void test2_sequence(void) {
    char buf[128];
    printf("Test 2: token sequence decode\n");

    /* "Hello, world" = tokens [15496, 11, 995] */
    const int ids[] = {15496, 11, 995};
    int r = gpt2_decode_tokens(ids, 3, buf, sizeof(buf));
    EXPECT_STR("Hello, world", buf, "Hello, world");
    EXPECT_INT("return value", r, 12);  /* strlen("Hello, world") */
}


/* ── Test 3: return-value correctness ────────────────────────────────────── */
static void test3_return_values(void) {
    char buf[64];
    printf("Test 3: return-value correctness\n");

    int r = gpt2_decode_token(15496, buf, sizeof(buf));
    EXPECT_INT("Hello len", r, 5);

    r = gpt2_decode_token(11, buf, sizeof(buf));
    EXPECT_INT(", len", r, 1);

    r = gpt2_decode_token(50256, buf, sizeof(buf));
    EXPECT_INT("<|endoftext|> len", r, 13);
}


/* ── Test 4: error paths ─────────────────────────────────────────────────── */
static void test4_error_paths(void) {
    char buf[64];
    printf("Test 4: error paths\n");

    EXPECT_INT("token -1",     gpt2_decode_token(-1, buf, sizeof(buf)), -1);
    EXPECT_INT("token 99999",  gpt2_decode_token(99999, buf, sizeof(buf)), -1);
    EXPECT_INT("null buf",     gpt2_decode_token(15496, NULL, 64), -1);
    EXPECT_INT("buf_len 0",    gpt2_decode_token(15496, buf, 0), -1);

    /* Truncation: buf_len=3 → "He\0", returns 2 */
    int r = gpt2_decode_token(15496, buf, 3);
    EXPECT_INT("truncated len", r, 2);
    EXPECT_STR("truncated str", buf, "He");
}


int main(void) {
    printf("=== gpt2_tokenizer_test ===\n");
    test1_single_tokens();
    test2_sequence();
    test3_return_values();
    test4_error_paths();

    printf("\n--- Results: %d PASS, %d FAIL ---\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("ALL TESTS PASSED\n");
    return g_fail;
}
