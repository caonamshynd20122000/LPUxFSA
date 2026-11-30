/* Newlib syscall stubs for ROM-targeted bare-metal binaries.
 *
 * _write() routes to the NPU hardware UART at 0x40000000 so printf()
 * works on real FPGA hardware without the HTIF semihosting protocol
 * (which blocks indefinitely waiting for a simulation host).
 *
 * Use this as a dep alongside //fpga:rom_boot_crt0 + a ROM linker script.
 * Do NOT combine with //toolchain/crt:crt_semihosting.
 */

#include <errno.h>
#include <sys/stat.h>
#include <stdint.h>

/* NPU OpenTitan UART0 at 0x40000000.  Register offsets per OpenTitan UART spec. */
#define UART_BASE           0x40000000UL
#define UART_CTRL_OFFSET    0x10
#define UART_STATUS_OFFSET  0x14
#define UART_WDATA_OFFSET   0x1c

#define UART_STATUS_TXFULL  (1u << 0)

/* Clock table to read actual main-clock frequency (same as fpga/sw/clk.c). */
#define CLK_TABLE_BASE      0x40001000UL
#define CLK_TABLE_MAGIC     0x434C4B54u   /* "CLKT" */
#define CLK_REG_MAGIC       0x0
#define CLK_REG_MAIN        0x4

#define REG32(a) (*(volatile uint32_t *)(uintptr_t)(a))

static void uart_hw_init(void) {
    /* Read actual FCLK from the hardware clock table; fall back to 100 MHz. */
    uint32_t freq_mhz = 100;
    if (REG32(CLK_TABLE_BASE + CLK_REG_MAGIC) == CLK_TABLE_MAGIC)
        freq_mhz = REG32(CLK_TABLE_BASE + CLK_REG_MAIN);

    /* NCO = (115200 << 20) / (freq_mhz * 1_000_000).  Cast via uint64_t to
     * avoid 32-bit overflow before the division. */
    uint64_t nco = ((uint64_t)115200u << 20) / ((uint64_t)freq_mhz * 1000000u);
    /* CTRL[31:16] = NCO, CTRL[1] = RX enable, CTRL[0] = TX enable */
    REG32(UART_BASE + UART_CTRL_OFFSET) = (uint32_t)((nco << 16) | 3u);
}

static void uart_hw_putc(char c) {
    while (REG32(UART_BASE + UART_STATUS_OFFSET) & UART_STATUS_TXFULL) {}
    REG32(UART_BASE + UART_WDATA_OFFSET) = (uint32_t)(unsigned char)c;
}

/* ── newlib syscall stubs ─────────────────────────────────────────────────── */

int _write(int file, char *ptr, int len) {
    static int initialized = 0;
    (void)file;
    if (!initialized) {
        uart_hw_init();
        initialized = 1;
    }
    for (int i = 0; i < len; i++)
        uart_hw_putc(ptr[i]);
    return len;
}

int _read(int file, char *ptr, int len) {
    (void)file; (void)ptr; (void)len;
    errno = ENOSYS;
    return -1;
}

int _close(int file) {
    (void)file;
    errno = ENOSYS;
    return -1;
}

int _lseek(int file, int ptr, int dir) {
    (void)file; (void)ptr; (void)dir;
    errno = ENOSYS;
    return -1;
}

int _fstat(int file, struct stat *st) {
    (void)file; (void)st;
    errno = ENOSYS;
    return -1;
}

int _isatty(int file) {
    (void)file;
    return 1;
}

void _exit(int status) {
    (void)status;
    while (1) { asm volatile("nop"); }
}

int _kill(int pid, int sig) {
    (void)pid; (void)sig;
    errno = ENOSYS;
    return -1;
}

int _getpid(void) { return 1; }

/* No heap — _sbrk always fails.  printf uses stack buffers, no malloc needed. */
void *_sbrk(int bytes) {
    (void)bytes;
    errno = ENOMEM;
    return (void *)-1;
}
