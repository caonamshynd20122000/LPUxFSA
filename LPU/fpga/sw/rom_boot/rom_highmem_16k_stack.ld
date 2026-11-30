/* ROM-highmem linker script with 16 KB stack for large bare-metal tests.
 * Same as rom_highmem.ld but .stack is 16384 bytes instead of 1024.
 * Use with //fpga:rom_boot_crt0 (crt0.S) which expects _stack_top.
 */

MEMORY {
    ROM(rx)  : ORIGIN = 0x10000000, LENGTH = 32K
    DTCM(rw) : ORIGIN = 0x00100000, LENGTH = 1M
}

ENTRY(_start)

SECTIONS {
    .text : {
        *(._init)
        *(.text)
        *(.text.*)
    } > ROM

    .rodata : ALIGN(4) {
        *(.rodata)
        *(.rodata.*)
        *(.srodata)
        *(.srodata.*)
        . = ALIGN(4);
    } > ROM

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
    } > DTCM AT > ROM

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
