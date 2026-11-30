/* Linker script for ROM-resident code: text at 0x10000000, data in DTCM HIGHMEM */
MEMORY {
    ROM(rx):  ORIGIN = 0x10000000, LENGTH = 32K
    DTCM(rw): ORIGIN = 0x00100000, LENGTH = 64K
}

STACK_SIZE = DEFINED(__stack_size__) ? __stack_size__ : 0x1000;
__stack_size = STACK_SIZE;
__stack_shift = 12;
__boot_hart = 0;
HEAP_SIZE = DEFINED(__heap_size__) ? __heap_size__ : 0x100;

ENTRY(_start)

SECTIONS {
    . = ORIGIN(ROM);
    .text : ALIGN(16) {
        *(._init)
        *(.text)
        *(.text.*)
        . = ALIGN(16);
    } > ROM

    .init.array : ALIGN(16) {
      __init_array_start = .;
      __init_array_start__ = .;
      *(.init_array)
      *(.init_array.*)
      . = ALIGN(16);
      __init_array_end = .;
      __init_array_end__ = .;
    } > ROM

    .fini.array : ALIGN(16) {
      __fini_array_start = .;
      __fini_array_start__ = .;
      *(.fini_array)
      *(.fini_array.*)
      . = ALIGN(16);
      __fini_array_end = .;
      __fini_array_end__ = .;
    } > ROM

    .rodata : ALIGN(16) {
      *(.srodata)
      *(.srodata.*)
      *(.rodata)
      *(.rodata.*)
      . = ALIGN(16);
    } > ROM

    .tdata : {
        PROVIDE_HIDDEN (__tdata_start = .);
        *(.tdata .tdata.*)
        PROVIDE_HIDDEN (__tdata_end = .);
    } > DTCM
    PROVIDE (__tdata_size = SIZEOF (.tdata));

    .tbss (NOLOAD) : {
        PROVIDE_HIDDEN (__tbss_start = .);
        *(.tbss .tbss.*)
        PROVIDE_HIDDEN (__tbss_end = .);
    } > DTCM

    .data : ALIGN(16) {
      __data_start__ = .;
      _global_pointer = . + 0x800;
      __global_pointer$ = . + 0x800;
      *(.sdata)
      *(.sdata.*)
      *(.data)
      *(.data.*)
      . = ALIGN(4);
      _ret = .;
      . += 4;
      . = ALIGN(16);
      __data_end__ = .;
    } > DTCM

    . = ORIGIN(DTCM);
    .bss : ALIGN(16) {
      __bss_start__ = .;
      __bss_start = .;
      *(.sbss)
      *(.sbss.*)
      *(.bss)
      *(.bss.*)
      __bss_end__ = .;
      __bss_end = .;
    } > DTCM

    .heap : ALIGN(16) {
      __heap_start__ = .;
      . += HEAP_SIZE;
      __heap_end__ = .;
    } > DTCM

    .stack : ALIGN(16) {
      __stack_start__ = .;
      . += STACK_SIZE;
      __stack_end__ = .;
    } > DTCM
}
