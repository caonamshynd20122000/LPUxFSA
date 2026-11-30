# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "rvv_opt",
    hdrs = ["rvv_opt.h"],
    target_compatible_with = ["//platforms/cpu:lpu_v2"],
)

# Header-only RVV-accelerated INT8 kernels for GPT-2 non-matmul operations:
# LayerNorm, GELU (LUT), Softmax (LUT), residual add.
#
# The header has two code paths selected at preprocessing time:
#   #ifdef __riscv_vector  — RVV intrinsics (vle8, vsadd, vluxei8, vredmax, ...)
#   #else                  — scalar C fallback
#
# Compile checks:
#   1. Scalar-only (host gcc, __riscv_vector not defined — RVV blocks excluded entirely):
#        gcc -std=c99 -Wall -Wextra -c -x c /dev/null \
#            -include sw/opt/vector_kernels.h -o /dev/null
#      NOTE: this does NOT validate the RVV intrinsics; it only checks the scalar paths.
#
#   2. RVV intrinsics (RISC-V cross-compiler, __riscv_vector defined):
#        riscv32-unknown-elf-gcc -std=c99 -Wall \
#            -march=rv32imf_zve32x_zicsr_zifencei \
#            -c -x c /dev/null -include sw/opt/vector_kernels.h -o /dev/null
#      Or equivalently: bazel build //sw/opt:vk_test  (uses the LPU toolchain)
cc_library(
    name = "vector_kernels",
    hdrs = ["vector_kernels.h"],
    target_compatible_with = ["//platforms/cpu:lpu_v2"],
    visibility = ["//visibility:public"],
)

# Standalone golden comparison test for vector_kernels.h.
# Compiled with -march=rv32imf_zve32x_zicsr_zifencei (both code paths compiled).
# Run on the RVV-enabled sim to exercise the RVV path at runtime:
#   bazel build //sw/opt:vk_test
#   rvv_core_mini_highmem_axi_sim --binary vk_test.elf
load("//rules:lpu_v2.bzl", "lpu_v2_binary")

lpu_v2_binary(
    name = "vk_test",
    srcs = ["vk_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 32,
    stack_size_bytes = 8192,
    deps = [":vector_kernels"],
)
