package(default_visibility = ["//visibility:public"])

load("//rules:lpu_v2.bzl", "lpu_v2_binary")

# Dual-Mode 32x32 INT8 GEMM + Softmax/FlashAttention FPGA bring-up test (VCU118).
lpu_v2_binary(
    name = "fsa_dualmode_test_fpga",
    srcs = ["fsa_dualmode_test_fpga.c"],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        "//sw/systolic:fsa_fc",
        "//fpga:rom_gloss",
    ],
)
