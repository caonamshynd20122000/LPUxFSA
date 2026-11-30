/*
 * sram_isolation_test.c -- minimal CPU<->SRAM write/read isolation test WITH a
 * trap handler, so a memory FAULT is recorded (not silently restarted).
 *
 * crt0 leaves mtvec=0; without a handler a faulting load/store vectors to _start
 * and re-runs main (mark looks "stuck at 0xA0").  This version installs a handler
 * that records mcause/mepc/mtval to DTCM and halts, so we can tell hang vs fault.
 *
 * DTCM scratch (debug-host 0x4001_0Fxx):
 *   0x40010F000 mark: A0 start, A1 after 1st store, A5 after fence,
 *                     A2 after 1st load, A3 after 2nd store+load,
 *                     B0|i during the 256-read loop, A4 full success
 *   0x40010F004 rb1  (read back from SRAM 0x20032800; expect 0x12345678)
 *   0x40010F008 rb2  (sum of 256 SRAM reads / 2nd location)
 *   0x40010F010 trap magic 'TRAP' if a trap fired
 *   0x40010F014 mcause   0x40010F018 mepc   0x40010F01C mtval
 */
#include <stdint.h>

#define MARK (*(volatile uint32_t *)0x0010F000u)
#define RB1  (*(volatile uint32_t *)0x0010F004u)
#define RB2  (*(volatile uint32_t *)0x0010F008u)

__attribute__((naked, aligned(4)))
static void trap_handler(void)
{
    __asm__ volatile(
        "li   t0, 0x0010F010\n"
        "li   t1, 0x54524150\n"   /* 'TRAP' */
        "sw   t1, 0(t0)\n"
        "csrr t1, mcause\n  sw t1, 4(t0)\n"
        "csrr t1, mepc\n    sw t1, 8(t0)\n"
        "csrr t1, mtval\n   sw t1, 12(t0)\n"
        "1: wfi\n j 1b\n");
}

int main(void)
{
    volatile uint32_t *sram_desc = (volatile uint32_t *)0x20032800u;
    volatile uint32_t *sram_base = (volatile uint32_t *)0x20000000u;

    *(volatile uint32_t *)0x0010F010u = 0u;   /* clear trap magic */
    __asm__ volatile("csrw mtvec, %0" :: "r"((uint32_t)(uintptr_t)trap_handler));

    MARK = 0x000000A0u;          /* alive, DTCM works (core-local) */

    /* Test SRAM base (0x20000000) first */
    *sram_base = 0xCAFE0001u;    /* CPU STORE to SRAM base */
    MARK = 0x000000A6u;
    __asm__ volatile("fence" ::: "memory");
    MARK = 0x000000A7u;
    RB2 = *sram_base;            /* CPU LOAD from SRAM base */
    MARK = 0x000000A8u;

    /* Now test SRAM at 0x20032800 */
    *sram_desc = 0x12345678u;    /* CPU STORE to SRAM */
    MARK = 0x000000A1u;

    __asm__ volatile("fence" ::: "memory");
    MARK = 0x000000A5u;

    RB1 = *sram_desc;            /* CPU LOAD from SRAM */
    MARK = 0x000000A2u;

    *sram_base = 0xCAFE0002u;
    RB2 = *sram_base;
    MARK = 0x000000A3u;

    {
        volatile uint32_t acc = 0;
        for (uint32_t i = 0; i < 256u; i++) {
            acc += sram_base[i & 0x3ffu];
            MARK = 0x000000B0u | (i & 0xFFu);
        }
        RB2 = acc;
    }
    MARK = 0x000000A4u;          /* full success */

    for (;;) { __asm__ volatile("wfi"); }
    return 0;
}
