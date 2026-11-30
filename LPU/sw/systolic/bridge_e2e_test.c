#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include "sw/systolic/systolic_driver.h"
#include "sw/systolic/weight_loader.h"

// Test dimensions for a 32x32 tile
#define M 1
#define K 32
#define N 32

// Base addresses are defined in systolic_driver.h

static inline uint64_t rdcycle64() {
    uint32_t lo, hi0, hi1;
    __asm__ __volatile__ (
        "1: rdcycleh %0\n"
        "   rdcycle  %1\n"
        "   rdcycleh %2\n"
        "   bne      %0, %2, 1b"
        : "=&r"(hi0), "=&r"(lo), "=&r"(hi1)
    );
    return ((uint64_t)hi0 << 32) | lo;
}

int main() {
    printf("--- E2E Test: TLUL Bridge Burst Aggregation (M1) ---\n");
    
    int8_t a[SYSTOLIC_N * SYSTOLIC_N];
    int8_t b[SYSTOLIC_N * SYSTOLIC_N];
    int32_t c[SYSTOLIC_N * SYSTOLIC_N];
    
    // Identity-like pattern
    for (int i = 0; i < SYSTOLIC_N * SYSTOLIC_N; i++) {
        a[i] = (i / SYSTOLIC_N == i % SYSTOLIC_N) ? 1 : 0;
        b[i] = i % 7 - 3;
    }

    printf("Step 1: Measuring Weight Load (256 words)...\n");
    fflush(stdout);
    uint64_t t0 = rdcycle64();
    systolic_load_weights(b);
    uint64_t t1 = rdcycle64();
    printf("Cycles: %llu\n", t1 - t0);

    printf("Step 2: Measuring Input Load (256 words)...\n");
    fflush(stdout);
    uint64_t t2 = rdcycle64();
    systolic_load_inputs(a);
    uint64_t t3 = rdcycle64();
    printf("Cycles: %llu\n", t3 - t2);

    printf("Step 3: Running Matmul...\n");
    systolic_start();
    systolic_poll_done();
    systolic_read_results(c);
    
    // Verify one element
    printf("C[0][0] = %ld (expected %d)\n", (long)c[0], b[0]);
    
    if ((t1 - t0) < 1500 && (t3 - t2) < 1500) {
        printf("PASS: Burst aggregation detected (M1 active)\n");
    } else {
        printf("FAIL: High overhead detected (W:%llu I:%llu)\n", t1-t0, t3-t2);
    }

    printf("E2E Test Finished.\n");
    return 0;
}
