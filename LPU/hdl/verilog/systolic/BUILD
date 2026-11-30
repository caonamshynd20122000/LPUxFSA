# BUILD file for hdl/verilog/systolic/
# Provides verilog_library targets, Verilator lint, and cocotb simulation.
# For the stand-alone Make-based cocotb sim, use: cd sim && make

load("@rules_hdl//verilator:defs.bzl", "verilator_cc_library")
load("@rules_hdl//verilog:providers.bzl", "verilog_library")
load("//rules:coco_tb.bzl", "cocotb_test_suite", "verilator_cocotb_model")
load("//tests/cocotb:build_defs.bzl", "VERILATOR_BUILD_ARGS")

# ---------------------------------------------------------------------------
# RTL libraries (dependency-ordered)
# ---------------------------------------------------------------------------

verilog_library(
    name = "systolic_pkg",
    srcs = ["rtl/systolic_pkg.sv"],
    visibility = ["//visibility:public"],
)

verilog_library(
    name = "pe",
    srcs = ["rtl/pe.sv"],
    deps = [":systolic_pkg"],
    visibility = ["//visibility:public"],
)

verilog_library(
    name = "systolic_array_32x32",
    srcs = ["rtl/systolic_array_32x32.sv"],
    deps = [
        ":systolic_pkg",
        ":pe",
    ],
    visibility = ["//visibility:public"],
)

verilog_library(
    name = "systolic_controller",
    srcs = ["rtl/systolic_controller.sv"],
    deps = [":systolic_pkg"],
    visibility = ["//visibility:public"],
)

verilog_library(
    name = "weight_sram_fetcher",
    srcs = ["rtl/weight_sram_fetcher.sv"],
    deps = [":systolic_pkg"],
    visibility = ["//visibility:public"],
)

verilog_library(
    name = "ifmap_sram_feeder",
    srcs = ["rtl/ifmap_sram_feeder.sv"],
    deps = [":systolic_pkg"],
    visibility = ["//visibility:public"],
)

verilog_library(
    name = "output_sram_drainer",
    srcs = ["rtl/output_sram_drainer.sv"],
    deps = [":systolic_pkg"],
    visibility = ["//visibility:public"],
)

verilog_library(
    name = "weight_stream_engine",
    srcs = ["rtl/weight_stream_engine.sv"],
    visibility = ["//visibility:public"],
)

verilog_library(
    name = "axi_systolic_wrapper",
    srcs = ["rtl/axi_systolic_wrapper.sv"],
    deps = [
        ":systolic_pkg",
        ":systolic_array_32x32",
        ":systolic_controller",
        ":weight_sram_fetcher",
        ":ifmap_sram_feeder",
        ":output_sram_drainer",
        ":weight_stream_engine",
    ],
    visibility = ["//visibility:public"],
)

verilog_library(
    name = "tlul_to_axi4_bridge",
    srcs = ["rtl/tlul_to_axi4_bridge.sv"],
    visibility = ["//visibility:public"],
)

exports_files(
    srcs = [
        "systolic.core",
        "rtl/systolic_pkg.sv",
        "rtl/weight_sram_fetcher.sv",
        "rtl/ifmap_sram_feeder.sv",
        "rtl/output_sram_drainer.sv",
        "rtl/pe.sv",
        "rtl/systolic_array_32x32.sv",
        "rtl/systolic_controller.sv",
        "rtl/weight_stream_engine.sv",
        "rtl/axi_systolic_wrapper.sv",
        "rtl/tlul_to_axi4_bridge.sv",
    ],
    visibility = ["//visibility:public"],
)

# ---------------------------------------------------------------------------
# Verilator lint check  (tagged manual; run with: bazel build :systolic_lint)
# ---------------------------------------------------------------------------

# Eight systolic RTL files (tlul_to_axi4_bridge is standalone).
_SYSTOLIC_RTL = [
    "rtl/systolic_pkg.sv",
    "rtl/weight_sram_fetcher.sv",
    "rtl/ifmap_sram_feeder.sv",
    "rtl/output_sram_drainer.sv",
    "rtl/pe.sv",
    "rtl/systolic_array_32x32.sv",
    "rtl/systolic_controller.sv",
    "rtl/weight_stream_engine.sv",
    "rtl/axi_systolic_wrapper.sv",
]

genrule(
    name = "systolic_lint",
    srcs = _SYSTOLIC_RTL,
    outs = ["lint.stamp"],
    cmd = """
        verilator --lint-only -Wall \
            +incdir+$$(dirname $(location rtl/systolic_pkg.sv)) \
            $(location rtl/systolic_pkg.sv) \
            $(location rtl/weight_sram_fetcher.sv) \
            $(location rtl/ifmap_sram_feeder.sv) \
            $(location rtl/output_sram_drainer.sv) \
            $(location rtl/pe.sv) \
            $(location rtl/systolic_array_32x32.sv) \
            $(location rtl/systolic_controller.sv) \
            $(location rtl/weight_stream_engine.sv) \
            $(location rtl/axi_systolic_wrapper.sv) && \
        touch "$@"
    """,
    tags = ["manual"],
)

# ---------------------------------------------------------------------------
# Merged single-file SV for verilator_cocotb_model (which takes one file)
# Files are concatenated in dependency order; `include lines stripped because
# each file's content is inlined.  Include guards prevent double-definitions.
# ---------------------------------------------------------------------------

genrule(
    name = "axi_systolic_wrapper_merged",
    srcs = _SYSTOLIC_RTL,
    outs = ["AXISystolicWrapper_all.sv"],
    cmd = "grep -hv '^`include' " +
          "$(location rtl/systolic_pkg.sv) " +
          "$(location rtl/weight_sram_fetcher.sv) " +
          "$(location rtl/ifmap_sram_feeder.sv) " +
          "$(location rtl/output_sram_drainer.sv) " +
          "$(location rtl/pe.sv) " +
          "$(location rtl/systolic_array_32x32.sv) " +
          "$(location rtl/systolic_controller.sv) " +
          "$(location rtl/weight_stream_engine.sv) " +
          "$(location rtl/axi_systolic_wrapper.sv) " +
          "> $@",
)

# ---------------------------------------------------------------------------
# Verilator SystemC cc_library for co-simulation (used by cosim_gpt2_sim)
# No --pins-bv so ports map to native C int types (uint8_t/uint32_t/etc.)
# ---------------------------------------------------------------------------

_SYSTOLIC_COSIM_VOPTS = [
    "-Wno-UNOPTFLAT",
    "-Wno-WIDTHEXPAND",
    "-Wno-WIDTHTRUNC",
    "-Wno-WIDTH",
    "-Wno-CASEINCOMPLETE",
    "-Wno-MULTIDRIVEN",
    "-Wno-UNSIGNED",
]

verilog_library(
    name = "axi_systolic_wrapper_merged_sv",
    srcs = [":axi_systolic_wrapper_merged"],
    visibility = ["//visibility:public"],
)

verilator_cc_library(
    name = "axi_systolic_wrapper_rtl_cc",
    module = ":axi_systolic_wrapper_merged_sv",
    module_top = "AXISystolicWrapper",
    vopts = _SYSTOLIC_COSIM_VOPTS,
    systemc = False,
    visibility = ["//visibility:public"],
)

# ---------------------------------------------------------------------------
# Verilator model for cocotb
# ---------------------------------------------------------------------------

verilator_cocotb_model(
    name = "axi_systolic_wrapper_model",
    hdl_toplevel = "AXISystolicWrapper",
    verilog_source = ":axi_systolic_wrapper_merged",
    cflags = VERILATOR_BUILD_ARGS,
)

# ---------------------------------------------------------------------------
# Merged RTL for system-level E2E testing (Bridge + Wrapper)
genrule(
    name = "systolic_system_top_merged",
    srcs = _SYSTOLIC_RTL + ["rtl/tlul_to_axi4_bridge.sv", "sim/systolic_system_top.sv"],
    outs = ["systolic_system_top_all.sv"],
    cmd = "grep -hv '^`include' " +
          "$(location rtl/systolic_pkg.sv) " +
          "$(location rtl/weight_sram_fetcher.sv) " +
          "$(location rtl/ifmap_sram_feeder.sv) " +
          "$(location rtl/output_sram_drainer.sv) " +
          "$(location rtl/pe.sv) " +
          "$(location rtl/systolic_array_32x32.sv) " +
          "$(location rtl/systolic_controller.sv) " +
          "$(location rtl/axi_systolic_wrapper.sv) " +
          "$(location rtl/tlul_to_axi4_bridge.sv) " +
          "$(location sim/systolic_system_top.sv) " +
          "> $@",
)

verilator_cocotb_model(
    name = "systolic_system_e2e_model",
    hdl_toplevel = "systolic_system_top",
    verilog_source = ":systolic_system_top_merged",
    cflags = VERILATOR_BUILD_ARGS + ["--public-flat-rw", "-Wno-fatal"],
    trace = True,
)

# cocotb system-level E2E test suite
cocotb_test_suite(
    name = "systolic_system_e2e_cocotb",
    testcases = ["test_system_matmul_e2e"],
    testcases_vname = "SYSTEM_E2E_TESTCASES",
    simulators = ["verilator"],
    verilator_model = ":systolic_system_e2e_model",
    tests_kwargs = {
        "hdl_toplevel": "systolic_system_top",
        "test_module": ["sim/tb_systolic_system_e2e.py"],
        "size": "large",
    },
)

# cocotb test suite
# ---------------------------------------------------------------------------

# BEGIN_TESTCASES_FOR_axi_systolic_wrapper_cocotb
SYSTOLIC_TESTCASES = [
    "test_weight_stationary_identity",
    "test_weight_stationary_matmul",
    "test_interrupt",
    "test_sw_reset",
    "test_auto_sequence_matmul",
    "test_auto_sequence_multichunk",
]
# END_TESTCASES_FOR_axi_systolic_wrapper_cocotb

cocotb_test_suite(
    name = "axi_systolic_wrapper_cocotb",
    testcases = SYSTOLIC_TESTCASES,
    testcases_vname = "SYSTOLIC_TESTCASES",
    simulators = ["verilator"],
    verilator_model = ":axi_systolic_wrapper_model",
    tests_kwargs = {
        "hdl_toplevel": "AXISystolicWrapper",
        "test_module": ["sim/tb_systolic_cocotb.py"],
        "size": "large",
    },
)
