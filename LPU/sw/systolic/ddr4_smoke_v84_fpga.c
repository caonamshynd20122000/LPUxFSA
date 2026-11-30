/*
 * ddr4_smoke_v84_fpga.c -- minimal PL-DDR4 smoke test for v84.
 *
 * Runs from ITCM on ZCU102 and reports only over UART.  Do not inspect its
 * DTCM markers with XSDB; direct DTCM reads can wedge DAP on this image.
 */

#include <stdint.h>
#include <stdio.h>

#include "weight_loader.h"

#define DDR4_BASE       0xC0000000u
#define SRAM_BASE       0x2001A000u
#define DESC_ADDR       0x2001B000u
#define WORDS           16u
#define BYTES           (WORDS * 4u)
#define DMA_TIMEOUT     10000000u

static wl_dma_desc_t * const dma_desc = (wl_dma_desc_t *)DESC_ADDR;

static void fill_ddr4_pattern(void)
{
    uint32_t i;
    for (i = 0; i < WORDS; i++) {
        mmio_write32(DDR4_BASE + i * 4u, 0xD8400000u + i);
    }
}

static int check_words(uint32_t base, uint32_t expected_base)
{
    uint32_t i;
    int errors = 0;
    for (i = 0; i < WORDS; i++) {
        uint32_t got = mmio_read32(base + i * 4u);
        uint32_t exp = expected_base + i;
        if (got != exp) {
            printf("  mismatch[%lu] @0x%08lx got=0x%08lx exp=0x%08lx\n",
                   (unsigned long)i,
                   (unsigned long)(base + i * 4u),
                   (unsigned long)got,
                   (unsigned long)exp);
            errors++;
        }
    }
    return errors;
}

static int dma_copy_ddr4_to_sram(void)
{
    uint32_t i;
    uint32_t status;

    for (i = 0; i < WORDS; i++) {
        mmio_write32(SRAM_BASE + i * 4u, 0xAAAAAAAAu);
    }

    dma_desc->src_addr   = DDR4_BASE;
    dma_desc->dst_addr   = SRAM_BASE;
    dma_desc->len_flags  = BYTES | (2u << 24); /* 4-byte beats */
    dma_desc->next_desc  = 0u;
    dma_desc->poll_addr  = 0u;
    dma_desc->poll_mask  = 0u;
    dma_desc->poll_value = 0u;
    dma_desc->_reserved  = 0u;

    printf("DMA copy DDR4 0x%08lx -> SRAM 0x%08lx (%lu bytes)\n",
           (unsigned long)DDR4_BASE,
           (unsigned long)SRAM_BASE,
           (unsigned long)BYTES);

    mmio_write32(WL_DMA_DESC_ADDR, DESC_ADDR);
    mmio_write32(WL_DMA_CTRL, WL_DMA_CTRL_ENABLE | WL_DMA_CTRL_START);

    for (i = 0; i < DMA_TIMEOUT; i++) {
        status = mmio_read32(WL_DMA_STATUS);
        if (status & WL_DMA_STATUS_DONE) {
            printf("DMA done status=0x%08lx poll=%lu\n",
                   (unsigned long)status, (unsigned long)i);
            if (status & WL_DMA_STATUS_ERR) {
                return 1;
            }
            return 0;
        }
    }

    status = mmio_read32(WL_DMA_STATUS);
    printf("DMA timeout status=0x%08lx\n", (unsigned long)status);
    return 1;
}

int main(void)
{
    int errors;

    printf("=== v84 PL-DDR4 smoke ===\n");

    printf("CPU write/read DDR4 @0x%08lx\n", (unsigned long)DDR4_BASE);
    fill_ddr4_pattern();
    errors = check_words(DDR4_BASE, 0xD8400000u);
    if (errors) {
        printf("CPU DDR4 check FAIL errors=%d\n", errors);
        printf("=== V84 DDR4 SMOKE FAIL ===\n");
        return 1;
    }
    printf("CPU DDR4 check PASS\n");

    if (dma_copy_ddr4_to_sram()) {
        printf("DMA DDR4->SRAM copy FAIL\n");
        printf("=== V84 DDR4 SMOKE FAIL ===\n");
        return 1;
    }

    errors = check_words(SRAM_BASE, 0xD8400000u);
    if (errors) {
        printf("DMA copy verify FAIL errors=%d\n", errors);
        printf("=== V84 DDR4 SMOKE FAIL ===\n");
        return 1;
    }

    printf("DMA copy verify PASS\n");
    printf("=== V84 DDR4 SMOKE PASS ===\n");
    return 0;
}
