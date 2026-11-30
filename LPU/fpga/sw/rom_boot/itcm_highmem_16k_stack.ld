/* ITCM-loaded linker script with 16 KB stack for SPI-loadable bare-metal.
 * Same as rom_highmem_16k_stack.ld but .text loads at ITCM 0x0 instead of ROM.
 * Use with //fpga:rom_boot_crt0 (crt0.S) which expects _stack_top.
 *
 * Suitable for binaries loaded via SPI (zcu102_loader) into ITCM.
 * The autoboot will fire and core boots from BootAddr param (typically ROM),
 * so this binary needs a way to be reached — either ROM jumps to ITCM 0x0,
 * or pcStartReg gets set to 0 somehow.
 */

MEMORY {
    ITCM(rx) : ORIGIN = 0x00000000, LENGTH = 64K
    DTCM(rw) : ORIGIN = 0x00100000, LENGTH = 1M
}

ENTRY(_start)

SECTIONS {
    .text : {
        *(._init)
        *(.text)
        *(.text.*)
    } > ITCM

    .rodata : ALIGN(4) {
        *(.rodata)
        *(.rodata.*)
        *(.srodata)
        *(.srodata.*)
        . = ALIGN(4);
    } > ITCM

    . = ALIGN(4);
    _data_load = LOADADDR(.data);
    .data : ALIGN(4) {
        _data_start = .;
        *(.data)
        *(.data.*)
        *(.sdata)
        *(.sdata.*)
        . = ALIGN(4);
        _data_end = .;
    } > DTCM AT > ITCM

    .bss : ALIGN(4) {
        _bss_start = .;
        *(.bss)
        *(.bss.*)
        *(.sbss)
        *(.sbss.*)
        . = ALIGN(4);
        _bss_end = .;
    } > DTCM

    .stack : {
        . = ALIGN(16);
        . += 16384;
        _stack_top = .;
    } > DTCM

    /* Stub heap anchors so _sbrk() stubs link cleanly. */
    __heap_start__ = .;
    __heap_end__   = .;
}
