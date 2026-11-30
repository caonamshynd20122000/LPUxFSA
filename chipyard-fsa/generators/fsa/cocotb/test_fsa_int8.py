# # # import os
# # # import sys
# # # import cocotb
# # # from cocotb.clock import Clock
# # # from cocotb.triggers import RisingEdge, ClockCycles
# # # import numpy as np

# # # # Add the 'fsa' package directory to sys.path
# # # FSA_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
# # # if FSA_PYTHON_DIR not in sys.path:
# # #     sys.path.insert(0, FSA_PYTHON_DIR)

# # # import fsa as F
# # # from fsa.config import init
# # # from fsa.tensor import MTile

# # # # ==============================================================================
# # # # Standalone GEMM Kernel Definition
# # # # ==============================================================================
# # # @F.kernel
# # # def standalone_gemm(A: MTile, B: MTile, C: MTile, rows: int, cols: int) -> MTile:
# # #     """Performs matrix multiplication D = A @ B on the 32x32 FSA core."""
# # #     acc_dtype = F.int32 if F.get_config().e_type in (F.int8, "int8") else F.fp32
# # #     D_t: MTile = F.alloc_mem((cols, rows), acc_dtype)

# # #     A_tile = F.alloc_spad((cols, rows))
# # #     B_tile = F.alloc_spad((rows, cols))
# # #     D_tile = F.alloc_accumulator((cols, rows))

# # #     sem_a = F.Semaphore(id=0, n=2)
# # #     sem_b = F.Semaphore(id=1, n=2)

# # #     # Invert stationary matrix A along dim 0 to cancel systolic skew
# # #     A_tile_rev = A_tile.reverse(dim=0)

# # #     # 1. Load stationary matrix A into SPAD, then preload PE registers
# # #     F.load_tile(A, A_tile, sem_a)
# # #     F.mx_load_stationary(A_tile_rev, sem_a, aq=True, rl=True)

# # #     # 2. Load moving matrix B into SPAD
# # #     F.load_tile(B, B_tile, sem_b)

# # #     # 3. Trigger Standalone GEMM execution
# # #     F.mx_gemm(B_tile, D_tile, sem_b)

# # #     # 4. Enforce hardware barrier: wait for Matrix compute completion
# # #     F.fence(mx=True, dma=True, stop=False)

# # #     # 5. Store accumulated result D back to DRAM
# # #     F.store_tile(D_tile, D_t, sem=None)
# # #     F.fence(mx=True, dma=True, stop=True)
# # #     return D_t

# # # # ==============================================================================
# # # # 1. BFM: AXI-Lite Master to Drive FSA Configuration Registers
# # # # ==============================================================================
# # # class AXILiteMaster:
# # #     def __init__(self, dut):
# # #         self.dut = dut

# # #     async def write_reg(self, addr: int, data: int):
# # #         await RisingEdge(self.dut.clock)
# # #         self.dut.auto_config_in_aw_valid.value = 1
# # #         self.dut.auto_config_in_aw_bits_addr.value = addr
# # #         self.dut.auto_config_in_aw_bits_id.value = 0
# # #         self.dut.auto_config_in_w_valid.value = 1
# # #         self.dut.auto_config_in_w_bits_data.value = data
# # #         self.dut.auto_config_in_w_bits_strb.value = 0xF
# # #         self.dut.auto_config_in_b_ready.value = 1

# # #         while True:
# # #             await RisingEdge(self.dut.clock)
# # #             if self.dut.auto_config_in_aw_ready.value and self.dut.auto_config_in_w_ready.value:
# # #                 break
        
# # #         self.dut.auto_config_in_aw_valid.value = 0
# # #         self.dut.auto_config_in_w_valid.value = 0

# # #         while True:
# # #             await RisingEdge(self.dut.clock)
# # #             if self.dut.auto_config_in_b_valid.value:
# # #                 break
# # #         self.dut.auto_config_in_b_ready.value = 0

# # #     async def read_reg(self, addr: int) -> int:
# # #         await RisingEdge(self.dut.clock)
# # #         self.dut.auto_config_in_ar_valid.value = 1
# # #         self.dut.auto_config_in_ar_bits_addr.value = addr
# # #         self.dut.auto_config_in_ar_bits_id.value = 0
# # #         self.dut.auto_config_in_ar_bits_size.value = 2
# # #         self.dut.auto_config_in_r_ready.value = 1

# # #         while True:
# # #             await RisingEdge(self.dut.clock)
# # #             if self.dut.auto_config_in_ar_ready.value:
# # #                 break
# # #         self.dut.auto_config_in_ar_valid.value = 0

# # #         while True:
# # #             await RisingEdge(self.dut.clock)
# # #             if self.dut.auto_config_in_r_valid.value:
# # #                 val = int(self.dut.auto_config_in_r_bits_data.value)
# # #                 break
# # #         self.dut.auto_config_in_r_ready.value = 0
# # #         return val

# # # # ==============================================================================
# # # # 2. BFM: Simulated Multi-Channel AXI4 DRAM (8x 128-bit Channels)
# # # # ==============================================================================
# # # class MultiChannelAxiRAM:
# # #     def __init__(self, dut, n_channels=8):
# # #         self.dut = dut
# # #         self.n_channels = n_channels
# # #         self.mem = bytearray(0x400000)  # 4 MB virtual RAM buffer
# # #         self.total_bytes_written = 0

# # #     def reset_counter(self):
# # #         self.total_bytes_written = 0

# # #     def write_mem(self, addr: int, data_bytes: bytes):
# # #         offset = addr - 0x80000000
# # #         self.mem[offset : offset + len(data_bytes)] = data_bytes

# # #     def read_mem(self, addr: int, size: int) -> bytes:
# # #         offset = addr - 0x80000000
# # #         return bytes(self.mem[offset : offset + size])

# # #     async def channel_read_handler(self, ch: int):
# # #         ar_valid = getattr(self.dut, f"auto_dma_out_{ch}_ar_valid")
# # #         ar_ready = getattr(self.dut, f"auto_dma_out_{ch}_ar_ready")
# # #         ar_addr  = getattr(self.dut, f"auto_dma_out_{ch}_ar_bits_addr")
# # #         ar_len   = getattr(self.dut, f"auto_dma_out_{ch}_ar_bits_len")
# # #         r_valid  = getattr(self.dut, f"auto_dma_out_{ch}_r_valid")
# # #         r_ready  = getattr(self.dut, f"auto_dma_out_{ch}_r_ready")
# # #         r_data   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_data")
# # #         r_last   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_last")
# # #         r_resp   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_resp")
# # #         r_id     = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_id")

# # #         ar_ready.value = 1
# # #         r_valid.value = 0
# # #         r_resp.value = 0
# # #         r_id.value = 0

# # #         while True:
# # #             await RisingEdge(self.dut.clock)
# # #             if ar_valid.value and ar_ready.value:
# # #                 addr = int(ar_addr.value)
# # #                 length = int(ar_len.value) + 1
# # #                 ar_ready.value = 0

# # #                 for beat in range(length):
# # #                     offset = (addr + beat * 16) - 0x80000000
# # #                     chunk = self.mem[offset : offset + 16]
# # #                     r_data.value = int.from_bytes(chunk, byteorder='little')
# # #                     r_valid.value = 1
# # #                     r_last.value = 1 if beat == length - 1 else 0
# # #                     r_id.value = 0

# # #                     while True:
# # #                         await RisingEdge(self.dut.clock)
# # #                         if r_ready.value:
# # #                             break

# # #                 r_valid.value = 0
# # #                 r_last.value = 0
# # #                 ar_ready.value = 1

# # #     async def channel_write_handler(self, ch: int):
# # #         aw_valid = getattr(self.dut, f"auto_dma_out_{ch}_aw_valid")
# # #         aw_ready = getattr(self.dut, f"auto_dma_out_{ch}_aw_ready")
# # #         aw_addr  = getattr(self.dut, f"auto_dma_out_{ch}_aw_bits_addr")
# # #         aw_len   = getattr(self.dut, f"auto_dma_out_{ch}_aw_bits_len")
# # #         w_valid  = getattr(self.dut, f"auto_dma_out_{ch}_w_valid")
# # #         w_ready  = getattr(self.dut, f"auto_dma_out_{ch}_w_ready")
# # #         w_data   = getattr(self.dut, f"auto_dma_out_{ch}_w_bits_data")
# # #         w_last   = getattr(self.dut, f"auto_dma_out_{ch}_w_bits_last")
# # #         b_id     = getattr(self.dut, f"auto_dma_out_{ch}_b_bits_id")
# # #         b_resp   = getattr(self.dut, f"auto_dma_out_{ch}_b_bits_resp")

# # #         aw_ready.value = 1
# # #         w_ready.value = 1
# # #         b_id.value = 0
# # #         b_resp.value = 0

# # #         aw_queue = []
# # #         cur_addr = None
# # #         cur_length = 0
# # #         cur_beat = 0

# # #         while True:
# # #             await RisingEdge(self.dut.clock)
# # #             if aw_valid.value and aw_ready.value:
# # #                 addr = int(aw_addr.value)
# # #                 length = int(aw_len.value) + 1
# # #                 aw_queue.append((addr, length))

# # #             if w_valid.value and w_ready.value:
# # #                 if cur_addr is None and len(aw_queue) > 0:
# # #                     cur_addr, cur_length = aw_queue.pop(0)
# # #                     cur_beat = 0

# # #                 if cur_addr is not None:
# # #                     offset = (cur_addr + cur_beat * 16) - 0x80000000
# # #                     val = int(w_data.value)
# # #                     self.mem[offset : offset + 16] = val.to_bytes(16, byteorder='little')
# # #                     self.total_bytes_written += 16
# # #                     cur_beat += 1

# # #                     if w_last.value or cur_beat >= cur_length:
# # #                         cur_addr = None

# # #     def start(self):
# # #         for ch in range(self.n_channels):
# # #             cocotb.start_soon(self.channel_read_handler(ch))
# # #             cocotb.start_soon(self.channel_write_handler(ch))

# # #     async def wait_writes_complete(self, expected_bytes=4096, timeout_cycles=1500):
# # #         for _ in range(timeout_cycles):
# # #             if self.total_bytes_written >= expected_bytes:
# # #                 return True
# # #             await ClockCycles(self.dut.clock, 1)
# # #         return False

# # # # ==============================================================================
# # # # Helper Runner: Reuses precompiled kernel and verifies bit-exact execution
# # # # ==============================================================================
# # # async def execute_and_verify(dut, axi_master, ram, kernel, ui32_lst, A_tile, B_tile, A_np: np.ndarray, B_np: np.ndarray, test_name=""):
# # #     dut._log.info(f"\n{'='*70}\n[EXECUTE WORKLOAD] {test_name}\n{'='*70}")

# # #     # 1. Reset Hardware DUT
# # #     dut.reset.value = 1
# # #     dut.auto_config_in_aw_valid.value = 0
# # #     dut.auto_config_in_w_valid.value = 0
# # #     dut.auto_config_in_b_ready.value = 0
# # #     dut.auto_config_in_ar_valid.value = 0
# # #     dut.auto_config_in_r_ready.value = 0
# # #     await ClockCycles(dut.clock, 10)
# # #     dut.reset.value = 0
# # #     await ClockCycles(dut.clock, 10)

# # #     # 2. Standard Mathematical Ground Truth: D = A @ B
# # #     expected_D = (A_np.astype(np.int32) @ B_np.astype(np.int32))

# # #     # 3. Update RAM buffers:
# # #     # A is loaded as-is.
# # #     # B has its contracted dimension inverted (B[::-1, :]) to cancel systolic hardware contraction reversal,
# # #     # and then transposed (.T) as required by the moving matrix format.
# # #     ram.reset_counter()
# # #     ram.write_mem(A_tile.data_ptr, A_np.tobytes())
# # #     ram.write_mem(B_tile.data_ptr, B_np[::-1, :].T.tobytes())
    
# # #     out_ptr = kernel.output.data_ptr
# # #     ram.write_mem(out_ptr, b'\x00' * 4096)

# # #     # 4. Trigger set_active
# # #     await axi_master.write_reg(0x04, 1)

# # #     # 5. Dispatch instructions
# # #     for w in ui32_lst[:-1]:
# # #         await axi_master.write_reg(0x00, int(w))
# # #     await ClockCycles(dut.clock, 10)
# # #     await axi_master.write_reg(0x00, int(ui32_lst[-1]))

# # #     # 6. Poll status register
# # #     timeout = 1000
# # #     state_done = False
# # #     for i in range(timeout):
# # #         await ClockCycles(dut.clock, 50)
# # #         state = await axi_master.read_reg(0x08)
# # #         if state == 2:
# # #             state_done = True
# # #             break
# # #     assert state_done, f"[{test_name} FAILED] Hardware stalled!"

# # #     # 7. Wait for DMA writes
# # #     writes_completed = await ram.wait_writes_complete(expected_bytes=4096, timeout_cycles=1000)
# # #     assert writes_completed, f"[{test_name} FAILED] Incomplete DMA write! ({ram.total_bytes_written}/4096 bytes)"

# # #     # 8. Read raw 32x32 output buffer directly from memory
# # #     result_bytes = ram.read_mem(out_ptr, 32 * 32 * 4)
# # #     D_raw = np.frombuffer(result_bytes, dtype=np.int32).reshape((32, 32))
    
# # #     # 9. Natural hardware matrix output
# # #     D_hw = D_raw.T

# # #     dut._log.info(f"Top-Left 4x4 Output:\n{D_hw[:4, :4]}")
# # #     dut._log.info(f"Top-Left 4x4 Expected:\n{expected_D[:4, :4]}")
# # #     dut._log.info(f"Dynamic range: [Min: {np.min(D_hw)}, Max: {np.max(D_hw)}]")

# # #     diff = np.abs(D_hw.astype(np.int64) - expected_D.astype(np.int64))
# # #     mismatches = np.count_nonzero(diff)

# # #     if mismatches > 0:
# # #         max_idx = np.unravel_index(np.argmax(diff), diff.shape)
# # #         dut._log.error(f"[{test_name} FAILED] {mismatches}/1024 elements mismatched! Max diff: {np.max(diff)}")
# # #         dut._log.error(f"Worst error at {max_idx}: HW={D_hw[max_idx]}, Expected={expected_D[max_idx]}")
# # #         assert False, f"{test_name} failed with {mismatches} mismatches."
# # #     else:
# # #         dut._log.info(f"--> [{test_name} PASSED] 100% BIT-EXACT MATCH!\n")

# # # # ==============================================================================
# # # # 3. Main Test Suite: 4 Difficult Workloads
# # # # ==============================================================================
# # # @cocotb.test()
# # # async def test_fsa_advanced_workloads(dut):
# # #     """Run 4 Advanced & Extreme Workloads on 32x32 INT8 FSA."""
# # #     config_json = "/data/namcv10/chipyard-fsa/sims/verilator/generated-src/chipyard.harness.TestHarness.FSA32X32Int8Config/chipyard.harness.TestHarness.FSA32X32Int8Config.FSAConfig.json"
# # #     try:
# # #         init(config_json)
# # #     except AssertionError:
# # #         pass

# # #     cocotb.start_soon(Clock(dut.clock, 10, unit="ns").start())

# # #     axi_master = AXILiteMaster(dut)
# # #     ram = MultiChannelAxiRAM(dut, n_channels=8)
# # #     ram.start()

# # #     # 0. ONE-TIME COMPILATION & ALLOCATION
# # #     A_holder = F.from_numpy(np.zeros((32, 32), dtype=np.int8))
# # #     B_holder = F.from_numpy(np.zeros((32, 32), dtype=np.int8))
# # #     kernel = standalone_gemm(A_holder, B_holder, None, 32, 32)
# # #     ui32_lst = [elem for inst in kernel.instructions for elem in inst.to_ui32_list()]
# # #     dut._log.info(f"[COCOTB INIT] Successfully compiled GEMM kernel ({len(ui32_lst)} words). Buffers locked.")

# # #     # --------------------------------------------------------------------------
# # #     # WORKLOAD 1: Identity Matrix Test
# # #     # --------------------------------------------------------------------------
# # #     np.random.seed(101)
# # #     A1 = np.random.randint(-50, 50, size=(32, 32), dtype=np.int8)
# # #     B1 = np.eye(32, dtype=np.int8)
# # #     await execute_and_verify(dut, axi_master, ram, kernel, ui32_lst, A_holder, B_holder, A1, B1, test_name="WORKLOAD 1: Identity & Skew Integrity")

# # #     # --------------------------------------------------------------------------
# # #     # WORKLOAD 2: Max Dynamic Range & Bit-Toggling Stress
# # #     # --------------------------------------------------------------------------
# # #     np.random.seed(202)
# # #     A2 = np.random.randint(-128, 128, size=(32, 32), dtype=np.int8)
# # #     B2 = np.random.randint(-128, 128, size=(32, 32), dtype=np.int8)

# # #     # Theoretical Corner Cases:
# # #     A2[0, :] = -128
# # #     B2[:, 0] = -128
# # #     A2[1, :] = 127
# # #     B2[:, 1] = -128
# # #     checkerboard = np.array([127, -128] * 16, dtype=np.int8)
# # #     A2[2, :] = checkerboard
# # #     B2[:, 2] = checkerboard

# # #     await execute_and_verify(dut, axi_master, ram, kernel, ui32_lst, A_holder, B_holder, A2, B2, test_name="WORKLOAD 2: Extreme Range & Bit-Toggling")

# # #     # --------------------------------------------------------------------------
# # #     # WORKLOAD 3: Quantized Attention Causal Mask
# # #     # --------------------------------------------------------------------------
# # #     np.random.seed(303)
# # #     A3 = np.clip(np.random.normal(0, 20, (32, 32)), -128, 127).astype(np.int8)
# # #     B3 = np.clip(np.random.normal(0, 20, (32, 32)), -128, 127).astype(np.int8)
# # #     mask = np.triu(np.ones((32, 32), dtype=bool), k=1)
# # #     B3[mask] = -128

# # #     await execute_and_verify(dut, axi_master, ram, kernel, ui32_lst, A_holder, B_holder, A3, B3, test_name="WORKLOAD 3: Quantized Attention Causal Mask")

# # #     # --------------------------------------------------------------------------
# # #     # WORKLOAD 4: Random Full-Range Dense Stress
# # #     # --------------------------------------------------------------------------
# # #     np.random.seed(404)
# # #     A4 = np.random.randint(-128, 128, size=(32, 32), dtype=np.int8)
# # #     B4 = np.random.randint(-128, 128, size=(32, 32), dtype=np.int8)
# # #     await execute_and_verify(dut, axi_master, ram, kernel, ui32_lst, A_holder, B_holder, A4, B4, test_name="WORKLOAD 4: Random Full-Range Dense Stress")

# # #     dut._log.info("\n" + "#"*70)
# # #     dut._log.info("## CONGRATULATIONS! ALL 4 ADVANCED WORKLOADS PASSED 100% BIT-EXACT! ##")
# # #     dut._log.info("#"*70 + "\n")

# # import os
# # import sys
# # import cocotb
# # from cocotb.clock import Clock
# # from cocotb.triggers import RisingEdge, ClockCycles
# # import numpy as np

# # # ==============================================================================
# # # 1. BFM: AXI-Lite Master to Drive Configuration & Instruction FIFO
# # # ==============================================================================
# # class AXILiteMaster:
# #     """Bus Functional Model for the 32-bit AXI4-Lite Slave Interface."""
# #     def __init__(self, dut):
# #         self.dut = dut

# #     async def write_reg(self, addr: int, data: int):
# #         await RisingEdge(self.dut.clock)
# #         self.dut.auto_config_in_aw_valid.value = 1
# #         self.dut.auto_config_in_aw_bits_addr.value = addr
# #         self.dut.auto_config_in_aw_bits_id.value = 0
# #         self.dut.auto_config_in_w_valid.value = 1
# #         self.dut.auto_config_in_w_bits_data.value = data
# #         self.dut.auto_config_in_w_bits_strb.value = 0xF
# #         self.dut.auto_config_in_b_ready.value = 1

# #         while True:
# #             await RisingEdge(self.dut.clock)
# #             if self.dut.auto_config_in_aw_ready.value and self.dut.auto_config_in_w_ready.value:
# #                 break
# #         self.dut.auto_config_in_aw_valid.value = 0
# #         self.dut.auto_config_in_w_valid.value = 0

# #         while True:
# #             await RisingEdge(self.dut.clock)
# #             if self.dut.auto_config_in_b_valid.value:
# #                 break
# #         self.dut.auto_config_in_b_ready.value = 0

# #     async def read_reg(self, addr: int) -> int:
# #         await RisingEdge(self.dut.clock)
# #         self.dut.auto_config_in_ar_valid.value = 1
# #         self.dut.auto_config_in_ar_bits_addr.value = addr
# #         self.dut.auto_config_in_ar_bits_id.value = 0
# #         self.dut.auto_config_in_ar_bits_size.value = 2
# #         self.dut.auto_config_in_r_ready.value = 1

# #         while True:
# #             await RisingEdge(self.dut.clock)
# #             if self.dut.auto_config_in_ar_ready.value:
# #                 break
# #         self.dut.auto_config_in_ar_valid.value = 0

# #         while True:
# #             await RisingEdge(self.dut.clock)
# #             if self.dut.auto_config_in_r_valid.value:
# #                 val = int(self.dut.auto_config_in_r_bits_data.value)
# #                 break
# #         self.dut.auto_config_in_r_ready.value = 0
# #         return val

# # # ==============================================================================
# # # 2. BFM: Simulated Multi-Channel AXI4 DRAM (8x 128-bit Channels)
# # # ==============================================================================
# # class MultiChannelAxiRAM:
# #     """Simulates DDR backing memory responding to 8 parallel 128-bit AXI4 channels."""
# #     def __init__(self, dut, n_channels=8):
# #         self.dut = dut
# #         self.n_channels = n_channels
# #         self.mem = bytearray(0x800000)  # 8 MB Virtual DRAM buffer
# #         self.total_bytes_written = 0

# #     def reset_counter(self):
# #         self.total_bytes_written = 0

# #     def write_mem(self, addr: int, data_bytes: bytes):
# #         offset = addr - 0x80000000
# #         self.mem[offset : offset + len(data_bytes)] = data_bytes

# #     def read_mem(self, addr: int, size: int) -> bytes:
# #         offset = addr - 0x80000000
# #         return bytes(self.mem[offset : offset + size])

# #     async def channel_read_handler(self, ch: int):
# #         ar_valid = getattr(self.dut, f"auto_dma_out_{ch}_ar_valid")
# #         ar_ready = getattr(self.dut, f"auto_dma_out_{ch}_ar_ready")
# #         ar_addr  = getattr(self.dut, f"auto_dma_out_{ch}_ar_bits_addr")
# #         ar_len   = getattr(self.dut, f"auto_dma_out_{ch}_ar_bits_len")
# #         r_valid  = getattr(self.dut, f"auto_dma_out_{ch}_r_valid")
# #         r_ready  = getattr(self.dut, f"auto_dma_out_{ch}_r_ready")
# #         r_data   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_data")
# #         r_last   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_last")
# #         r_resp   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_resp")
# #         r_id     = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_id")

# #         ar_ready.value = 1
# #         r_valid.value = 0
# #         r_resp.value = 0
# #         r_id.value = 0

# #         while True:
# #             await RisingEdge(self.dut.clock)
# #             if ar_valid.value and ar_ready.value:
# #                 addr = int(ar_addr.value)
# #                 length = int(ar_len.value) + 1
# #                 ar_ready.value = 0

# #                 for beat in range(length):
# #                     offset = (addr + beat * 16) - 0x80000000
# #                     chunk = self.mem[offset : offset + 16]
# #                     r_data.value = int.from_bytes(chunk, byteorder='little')
# #                     r_valid.value = 1
# #                     r_last.value = 1 if beat == length - 1 else 0
# #                     r_id.value = 0

# #                     while True:
# #                         await RisingEdge(self.dut.clock)
# #                         if r_ready.value:
# #                             break

# #                 r_valid.value = 0
# #                 r_last.value = 0
# #                 ar_ready.value = 1

# #     async def channel_write_handler(self, ch: int):
# #         aw_valid = getattr(self.dut, f"auto_dma_out_{ch}_aw_valid")
# #         aw_ready = getattr(self.dut, f"auto_dma_out_{ch}_aw_ready")
# #         aw_addr  = getattr(self.dut, f"auto_dma_out_{ch}_aw_bits_addr")
# #         aw_len   = getattr(self.dut, f"auto_dma_out_{ch}_aw_bits_len")
# #         w_valid  = getattr(self.dut, f"auto_dma_out_{ch}_w_valid")
# #         w_ready  = getattr(self.dut, f"auto_dma_out_{ch}_w_ready")
# #         w_data   = getattr(self.dut, f"auto_dma_out_{ch}_w_bits_data")
# #         w_last   = getattr(self.dut, f"auto_dma_out_{ch}_w_bits_last")
# #         b_id     = getattr(self.dut, f"auto_dma_out_{ch}_b_bits_id")
# #         b_resp   = getattr(self.dut, f"auto_dma_out_{ch}_b_bits_resp")

# #         aw_ready.value = 1
# #         w_ready.value = 1
# #         b_id.value = 0
# #         b_resp.value = 0

# #         aw_queue = []
# #         cur_addr = None
# #         cur_length = 0
# #         cur_beat = 0

# #         while True:
# #             await RisingEdge(self.dut.clock)
# #             if aw_valid.value and aw_ready.value:
# #                 addr = int(aw_addr.value)
# #                 length = int(aw_len.value) + 1
# #                 aw_queue.append((addr, length))

# #             if w_valid.value and w_ready.value:
# #                 if cur_addr is None and len(aw_queue) > 0:
# #                     cur_addr, cur_length = aw_queue.pop(0)
# #                     cur_beat = 0

# #                 if cur_addr is not None:
# #                     offset = (cur_addr + cur_beat * 16) - 0x80000000
# #                     val = int(w_data.value)
# #                     self.mem[offset : offset + 16] = val.to_bytes(16, byteorder='little')
# #                     self.total_bytes_written += 16
# #                     cur_beat += 1

# #                     if w_last.value or cur_beat >= cur_length:
# #                         cur_addr = None

# #     def start(self):
# #         for ch in range(self.n_channels):
# #             cocotb.start_soon(self.channel_read_handler(ch))
# #             cocotb.start_soon(self.channel_write_handler(ch))

# #     async def wait_writes_complete(self, expected_bytes, timeout_cycles=2000):
# #         for _ in range(timeout_cycles):
# #             if self.total_bytes_written >= expected_bytes:
# #                 return True
# #             await ClockCycles(self.dut.clock, 1)
# #         return False

# # # ==============================================================================
# # # 3. Exact 20-Word Binary Instruction Builder for a 32x32 Tile Execution
# # # ==============================================================================
# # def build_golden_tile_instructions(a_dram_addr: int, b_dram_addr: int, d_dram_addr: int) -> list:
# #     """
# #     Constructs the exact 20 32-bit hardware instruction words for 1 tile execution.
# #     - Word 3 of DMA instructions contains the DRAM byte address shifted right by 7 bits.
# #     """
# #     w3_a = (a_dram_addr >> 7) & 0x1FFFFFF
# #     w3_b = (b_dram_addr >> 7) & 0x1FFFFFF
# #     w3_d = (d_dram_addr >> 7) & 0x1FFFFFF

# #     return [
# #         # Instruction 0: DMA Load Stationary Tile A (1024 bytes) into SPAD offset 0
# #         0x40890100, 0x00000080, 0x00008020, w3_a,
# #         # Instruction 1: Matrix Load Stationary A into PE registers
# #         0x20980000, 0x0001FF80, 0x00000000,
# #         # Instruction 2: DMA Load Moving Tile B (1024 bytes) into SPAD offset 32
# #         0x41890100, 0x00020080, 0x00008020, w3_b,
# #         # Instruction 3: Matrix GEMM (func = 5, acc_zero = 1)
# #         0x21982800, 0x000200D0, 0x000000C0,
# #         # Instruction 4: Fence Barrier
# #         0x18000000,
# #         # Instruction 5: DMA Store Result Tile D (4096 bytes) to DRAM
# #         0x40001100, 0x000000C0, 0x00020080, w3_d,
# #         # Instruction 6: Terminal Fence Stop
# #         0x1C000000
# #     ]

# # # ==============================================================================
# # # 4. Main Test: 4-Tile GPT-2 Attention Score (64x64) Verification
# # # ==============================================================================
# # @cocotb.test()
# # async def test_fsa_cpu_driven_tiled_gemm(dut):
# #     """Host CPU orchestrates 4-tile GPT-2 Attention Score (S = Q @ K.T) execution."""

# #     cocotb.start_soon(Clock(dut.clock, 10, unit="ns").start())

# #     axi_master = AXILiteMaster(dut)
# #     ram = MultiChannelAxiRAM(dut, n_channels=8)
# #     ram.start()

# #     # 1. Define DRAM physical memory layout
# #     ADDR_Q0     = 0x80000000  # Q tile 0 (32x32 = 1024 bytes)
# #     ADDR_Q1     = 0x80000400  # Q tile 1 (32x32 = 1024 bytes)
# #     ADDR_K0     = 0x80000800  # K tile 0 (32x32 = 1024 bytes)
# #     ADDR_K1     = 0x80000C00  # K tile 1 (32x32 = 1024 bytes)
# #     ADDR_D_BASE = 0x80010000  # Output region for 4 tiles (4 x 4096 = 16384 bytes)

# #     # 2. Generate random test matrices: Q (64x32), K (64x32)
# #     np.random.seed(2026)
# #     Q_np = np.random.randint(-15, 15, size=(64, 32), dtype=np.int8)
# #     K_np = np.random.randint(-15, 15, size=(64, 32), dtype=np.int8)

# #     # Exact mathematical ground truth: S = Q @ K.T (64x64 result)
# #     expected_S = (Q_np.astype(np.int32) @ K_np.T.astype(np.int32))

# #     # Split into 32x32 sub-blocks
# #     Q0_np, Q1_np = Q_np[0:32, :], Q_np[32:64, :]
# #     K0_np, K1_np = K_np[0:32, :], K_np[32:64, :]

# #     # DRAM Preparation:
# #     # Q tiles are stationary and written as-is.
# #     # For moving matrix K in attention (S = Q @ K.T), each K tile is stored with columns flipped (K[:, ::-1])
# #     # to cancel the systolic hardware contraction reversal.
# #     ram.write_mem(ADDR_Q0, Q0_np.tobytes())
# #     ram.write_mem(ADDR_Q1, Q1_np.tobytes())
# #     ram.write_mem(ADDR_K0, (K0_np.T)[::-1, :].T.tobytes())
# #     ram.write_mem(ADDR_K1, (K1_np.T)[::-1, :].T.tobytes())

# #     q_addrs = [ADDR_Q0, ADDR_Q1]
# #     k_addrs = [ADDR_K0, ADDR_K1]

# #     dut._log.info("\n" + "="*70)
# #     dut._log.info(">>> [HOST CPU STARTING 4-TILE GPT-2 ATTENTION SCORE (64x64)] <<<")
# #     dut._log.info("="*70)

# #     # 3. Host CPU executes 4 tiles sequentially
# #     for i in range(2):
# #         for j in range(2):
# #             tile_idx = i * 2 + j
# #             dest_addr = ADDR_D_BASE + tile_idx * 4096

# #             dut._log.info(f"\n--- [HOST CPU] Dispatching Tile ({i}, {j}) -> DRAM Dest: 0x{dest_addr:08X} ---")

# #             # Pulse hardware reset for 10 cycles to return FSM to clean IDLE state
# #             dut.reset.value = 1
# #             await ClockCycles(dut.clock, 10)
# #             dut.reset.value = 0
# #             await ClockCycles(dut.clock, 10)

# #             # Build exact 20 binary instruction words for this tile
# #             tile_instructions = build_golden_tile_instructions(q_addrs[i], k_addrs[j], dest_addr)

# #             # Activate accelerator core: set_active = 1
# #             await axi_master.write_reg(0x04, 1)

# #             # Push 20 instruction words into hardware FIFO via AXI-Lite (reg 0x00)
# #             ram.reset_counter()
# #             for w in tile_instructions[:-1]:
# #                 await axi_master.write_reg(0x00, int(w))
# #             await ClockCycles(dut.clock, 10)
# #             await axi_master.write_reg(0x00, int(tile_instructions[-1]))

# #             # Poll status register (0x08) until DONE (state == 2)
# #             state_done = False
# #             for cycle in range(500):
# #                 await ClockCycles(dut.clock, 10)
# #                 state = await axi_master.read_reg(0x08)
# #                 if state == 2:
# #                     dut._log.info(f"--> [TILE ({i}, {j}) COMPLETED] Finished at cycle ~{cycle*10} (State = 2)!")
# #                     state_done = True
# #                     break
# #             assert state_done, f"Tile ({i}, {j}) stalled!"

# #             # Wait for DMA to write 4096 bytes for this tile back to DRAM
# #             writes_ok = await ram.wait_writes_complete(expected_bytes=4096, timeout_cycles=1000)
# #             assert writes_ok, f"Tile ({i}, {j}) incomplete DMA write!"

# #     # 4. Read back and assemble 4 tiles into complete 64x64 Attention Score matrix
# #     dut._log.info("\n" + "="*70)
# #     dut._log.info("[HOST CPU] Reading back all 16,384 bytes from DRAM and verifying...")
# #     result_bytes = ram.read_mem(ADDR_D_BASE, 16384)

# #     S_hw = np.zeros((64, 64), dtype=np.int32)
# #     tile_len = 32 * 32 * 4

# #     for i in range(2):
# #         for j in range(2):
# #             tile_idx = i * 2 + j
# #             offset = tile_idx * tile_len
# #             chunk = result_bytes[offset : offset + tile_len]
# #             tile_raw = np.frombuffer(chunk, dtype=np.int32).reshape((32, 32))
# #             # Natural hardware transpose readout
# #             S_hw[i*32 : (i+1)*32, j*32 : (j+1)*32] = tile_raw.T

# #     dut._log.info("\n--- 64x64 GPT-2 ATTENTION SCORE COMPUTATION RESULT (Top-Left 4x4) ---")
# #     dut._log.info(f"\nHardware Output:\n{S_hw[:4, :4]}")
# #     dut._log.info(f"\nExpected Output:\n{expected_S[:4, :4]}")

# #     diff = np.abs(S_hw.astype(np.int64) - expected_S.astype(np.int64))
# #     mismatches = np.count_nonzero(diff)

# #     if mismatches > 0:
# #         max_idx = np.unravel_index(np.argmax(diff), diff.shape)
# #         dut._log.error(f"[TEST FAILED] Found {mismatches}/4096 mismatches! Max diff: {np.max(diff)}")
# #         dut._log.error(f"Worst error at {max_idx}: HW={S_hw[max_idx]}, Expected={expected_S[max_idx]}")
# #         assert False, f"Test failed with {mismatches} mismatches."
# #     else:
# #         dut._log.info("\n" + "="*70)
# #         dut._log.info("## SUCCESS! 4-TILE GPT-2 ATTENTION SCORE 64x64 MATCHED 100% BIT-EXACT! ##")
# #         dut._log.info("="*70 + "\n")

# import os
# import sys
# import cocotb
# from cocotb.clock import Clock
# from cocotb.triggers import RisingEdge, ClockCycles
# import numpy as np

# # Add the 'fsa' package directory to sys.path
# FSA_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
# if FSA_PYTHON_DIR not in sys.path:
#     sys.path.insert(0, FSA_PYTHON_DIR)

# import fsa as F
# from fsa.config import init
# from fsa.tensor import MTile

# # ==============================================================================
# # 1. Full Fused Attention Kernel Definition (EPFL Native Pipeline with Semaphores)
# # ==============================================================================
# @F.kernel
# def fsa_attention_kernel(Q: MTile, K: MTile, Vt: MTile) -> MTile:
#     """
#     Fused FlashAttention Forward Pass for a 32x32 Tile:
#     - Uses independent Semaphores (ID 0, 1, 2) to satisfy DMA LoadQueue hardware requirements.
#     - Output Ot is allocated as int32 to match accumulator SRAM.
#     """
#     # 1. Allocate DRAM buffer with INT32 (itemsize = 4)
#     acc_dtype = F.int32 if F.get_config().e_type in (F.int8, "int8") else F.fp32
#     Ot = F.alloc_mem((32, 32), acc_dtype)

#     # 2. Allocate SPAD buffers
#     Q_spad = F.alloc_spad((32, 32))
#     K_spad = F.alloc_spad((32, 32))
#     Vt_spad = F.alloc_spad((32, 32))

#     # 3. Allocate Accumulator buffers
#     log_expsum = F.alloc_accumulator((1, 32))
#     Ot_accum = F.alloc_accumulator((32, 32))

#     # 4. Allocate independent hardware semaphores
#     sem_q = F.Semaphore(id=0, n=2)
#     sem_k = F.Semaphore(id=1, n=2)
#     sem_v = F.Semaphore(id=2, n=2)

#     # Step 1: Load Q into SPAD and preload stationary matrix into systolic array
#     F.load_tile(Q, Q_spad, sem_q)
#     Q_rev = Q_spad.reverse(dim=0)
#     F.mx_load_stationary(Q_rev, sem_q, aq=True, rl=True)

#     # Step 2: Load K into SPAD, compute Attention Score (QK^T + online softmax)
#     F.load_tile(K, K_spad, sem_k)
#     F.mx_attn_score(K_spad, log_expsum, accumulate=False, sem=sem_k, causal=False, aq=True, rl=True)

#     # Step 3: Load Vt into SPAD, compute Attention Value (P @ V)
#     F.load_tile(Vt, Vt_spad, sem_v)
#     F.mx_attn_value(Vt_spad, Ot_accum, accumulate=False, sem=sem_v, aq=True, rl=True)

#     # Step 4: Reciprocal and LSE normalization
#     F.mx_reciprocal(log_expsum, sem=None)
#     F.mx_attn_lse_norm(Ot_accum, sem=None)

#     # Step 5: Store final normalized result to DRAM
#     F.fence(mx=True, dma=True, stop=False)
#     F.store_tile(Ot_accum, Ot, sem=None)
#     F.fence(mx=True, dma=True, stop=True)

#     return Ot

# # ==============================================================================
# # 2. BFM: AXI-Lite Master & Multi-Channel AXI4 DRAM
# # ==============================================================================
# class AXILiteMaster:
#     def __init__(self, dut):
#         self.dut = dut

#     async def write_reg(self, addr: int, data: int):
#         await RisingEdge(self.dut.clock)
#         self.dut.auto_config_in_aw_valid.value = 1
#         self.dut.auto_config_in_aw_bits_addr.value = addr
#         self.dut.auto_config_in_aw_bits_id.value = 0
#         self.dut.auto_config_in_w_valid.value = 1
#         self.dut.auto_config_in_w_bits_data.value = data
#         self.dut.auto_config_in_w_bits_strb.value = 0xF
#         self.dut.auto_config_in_b_ready.value = 1

#         while True:
#             await RisingEdge(self.dut.clock)
#             if self.dut.auto_config_in_aw_ready.value and self.dut.auto_config_in_w_ready.value:
#                 break
#         self.dut.auto_config_in_aw_valid.value = 0
#         self.dut.auto_config_in_w_valid.value = 0

#         while True:
#             await RisingEdge(self.dut.clock)
#             if self.dut.auto_config_in_b_valid.value:
#                 break
#         self.dut.auto_config_in_b_ready.value = 0

#     async def read_reg(self, addr: int) -> int:
#         await RisingEdge(self.dut.clock)
#         self.dut.auto_config_in_ar_valid.value = 1
#         self.dut.auto_config_in_ar_bits_addr.value = addr
#         self.dut.auto_config_in_ar_bits_id.value = 0
#         self.dut.auto_config_in_ar_bits_size.value = 2
#         self.dut.auto_config_in_r_ready.value = 1

#         while True:
#             await RisingEdge(self.dut.clock)
#             if self.dut.auto_config_in_ar_ready.value:
#                 break
#         self.dut.auto_config_in_ar_valid.value = 0

#         while True:
#             await RisingEdge(self.dut.clock)
#             if self.dut.auto_config_in_r_valid.value:
#                 val = int(self.dut.auto_config_in_r_bits_data.value)
#                 break
#         self.dut.auto_config_in_r_ready.value = 0
#         return val


# class MonitoredAxiRAM:
#     def __init__(self, dut, n_channels=8):
#         self.dut = dut
#         self.n_channels = n_channels
#         self.mem = bytearray(0x800000)
#         self.total_bytes_written = 0
#         self.total_bytes_read = 0

#     def reset_counter(self):
#         self.total_bytes_written = 0
#         self.total_bytes_read = 0

#     def write_mem(self, addr: int, data_bytes: bytes):
#         offset = addr - 0x80000000
#         self.mem[offset : offset + len(data_bytes)] = data_bytes

#     def read_mem(self, addr: int, size: int) -> bytes:
#         offset = addr - 0x80000000
#         return bytes(self.mem[offset : offset + size])

#     async def channel_read_handler(self, ch: int):
#         ar_valid = getattr(self.dut, f"auto_dma_out_{ch}_ar_valid")
#         ar_ready = getattr(self.dut, f"auto_dma_out_{ch}_ar_ready")
#         ar_addr  = getattr(self.dut, f"auto_dma_out_{ch}_ar_bits_addr")
#         ar_len   = getattr(self.dut, f"auto_dma_out_{ch}_ar_bits_len")
#         r_valid  = getattr(self.dut, f"auto_dma_out_{ch}_r_valid")
#         r_ready  = getattr(self.dut, f"auto_dma_out_{ch}_r_ready")
#         r_data   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_data")
#         r_last   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_last")
#         r_resp   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_resp")
#         r_id     = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_id")

#         ar_ready.value = 1
#         r_valid.value = 0
#         r_resp.value = 0
#         r_id.value = 0

#         while True:
#             await RisingEdge(self.dut.clock)
#             if ar_valid.value and ar_ready.value:
#                 addr = int(ar_addr.value)
#                 length = int(ar_len.value) + 1
#                 ar_ready.value = 0

#                 for beat in range(length):
#                     offset = (addr + beat * 16) - 0x80000000
#                     chunk = self.mem[offset : offset + 16]
#                     r_data.value = int.from_bytes(chunk, byteorder='little')
#                     r_valid.value = 1
#                     r_last.value = 1 if beat == length - 1 else 0
#                     r_id.value = 0
#                     self.total_bytes_read += 16

#                     while True:
#                         await RisingEdge(self.dut.clock)
#                         if r_ready.value:
#                             break

#                 r_valid.value = 0
#                 r_last.value = 0
#                 ar_ready.value = 1

#     async def channel_write_handler(self, ch: int):
#         aw_valid = getattr(self.dut, f"auto_dma_out_{ch}_aw_valid")
#         aw_ready = getattr(self.dut, f"auto_dma_out_{ch}_aw_ready")
#         aw_addr  = getattr(self.dut, f"auto_dma_out_{ch}_aw_bits_addr")
#         aw_len   = getattr(self.dut, f"auto_dma_out_{ch}_aw_bits_len")
#         w_valid  = getattr(self.dut, f"auto_dma_out_{ch}_w_valid")
#         w_ready  = getattr(self.dut, f"auto_dma_out_{ch}_w_ready")
#         w_data   = getattr(self.dut, f"auto_dma_out_{ch}_w_bits_data")
#         w_last   = getattr(self.dut, f"auto_dma_out_{ch}_w_bits_last")
#         b_id     = getattr(self.dut, f"auto_dma_out_{ch}_b_bits_id")
#         b_resp   = getattr(self.dut, f"auto_dma_out_{ch}_b_bits_resp")

#         aw_ready.value = 1
#         w_ready.value = 1
#         b_id.value = 0
#         b_resp.value = 0

#         aw_queue = []
#         cur_addr = None
#         cur_length = 0
#         cur_beat = 0

#         while True:
#             await RisingEdge(self.dut.clock)
#             if aw_valid.value and aw_ready.value:
#                 addr = int(aw_addr.value)
#                 length = int(aw_len.value) + 1
#                 aw_queue.append((addr, length))

#             if w_valid.value and w_ready.value:
#                 if cur_addr is None and len(aw_queue) > 0:
#                     cur_addr, cur_length = aw_queue.pop(0)
#                     cur_beat = 0

#                 if cur_addr is not None:
#                     offset = (cur_addr + cur_beat * 16) - 0x80000000
#                     val = int(w_data.value)
#                     self.mem[offset : offset + 16] = val.to_bytes(16, byteorder='little')
#                     self.total_bytes_written += 16
#                     cur_beat += 1

#                     if w_last.value or cur_beat >= cur_length:
#                         cur_addr = None

#     def start(self):
#         for ch in range(self.n_channels):
#             cocotb.start_soon(self.channel_read_handler(ch))
#             cocotb.start_soon(self.channel_write_handler(ch))

#     async def wait_writes_complete(self, expected_bytes, timeout_cycles=2000):
#         for _ in range(timeout_cycles):
#             if self.total_bytes_written >= expected_bytes:
#                 return True
#             await ClockCycles(self.dut.clock, 1)
#         return False

# # ==============================================================================
# # 3. Main Test: Fused FlashAttention (32x32 Tile) Verification
# # ==============================================================================
# @cocotb.test()
# async def test_fsa_single_tile_attention(dut):
#     """Verify Full FlashAttention Pipeline on 32x32 FSA Core."""
#     config_json = "/data/namcv10/chipyard-fsa/sims/verilator/generated-src/chipyard.harness.TestHarness.FSA32X32Int8Config/chipyard.harness.TestHarness.FSA32X32Int8Config.FSAConfig.json"
#     try:
#         init(config_json)
#     except AssertionError:
#         pass

#     cocotb.start_soon(Clock(dut.clock, 10, unit="ns").start())

#     # Hardware Reset
#     dut.reset.value = 1
#     dut.auto_config_in_aw_valid.value = 0
#     dut.auto_config_in_w_valid.value = 0
#     dut.auto_config_in_b_ready.value = 0
#     dut.auto_config_in_ar_valid.value = 0
#     dut.auto_config_in_r_ready.value = 0

#     axi_master = AXILiteMaster(dut)
#     ram = MonitoredAxiRAM(dut, n_channels=8)
#     ram.start()

#     await ClockCycles(dut.clock, 10)
#     dut.reset.value = 0
#     await ClockCycles(dut.clock, 10)

#     # 1. Generate Input Test Data: Q, K, V (32x32 INT8)
#     np.random.seed(2026)
#     Q_np = np.random.randint(-8, 8, size=(32, 32), dtype=np.int8)
#     K_np = np.random.randint(-8, 8, size=(32, 32), dtype=np.int8)
#     V_np = np.random.randint(-8, 8, size=(32, 32), dtype=np.int8)

#     # Host preparation: V must be transposed in memory
#     Vt_np = V_np.T.copy()

#     # Hardware Memory Registration via FSA Runtime
#     Q_holder = F.from_numpy(Q_np)
#     K_holder = F.from_numpy(K_np)
#     Vt_holder = F.from_numpy(Vt_np)

#     ram.write_mem(Q_holder.data_ptr, Q_np.tobytes())
#     ram.write_mem(K_holder.data_ptr, K_np.tobytes())
#     ram.write_mem(Vt_holder.data_ptr, Vt_np.tobytes())

#     # 2. Compile Fused Attention Kernel into Instruction Stream
#     dut._log.info("\n" + "="*70)
#     dut._log.info(">>> [COCOTB] Compiling Fused FlashAttention Kernel into Bytecode... <<<")
#     dut._log.info("="*70)

#     kernel = fsa_attention_kernel(Q_holder, K_holder, Vt_holder)
#     ui32_lst = [elem for inst in kernel.instructions for elem in inst.to_ui32_list()]

#     dut._log.info(f"Generated {len(kernel.instructions)} instructions, total {len(ui32_lst)} 32-bit words:")
#     for idx, inst in enumerate(kernel.instructions):
#         words = [f"0x{w:08X}" for w in inst.to_ui32_list()]
#         dut._log.info(f"  Inst {idx} [{type(inst).__name__}]: {words}")
#     dut._log.info("="*70 + "\n")

#     # 3. Activate Accelerator (set_active = 1 via register 0x04)
#     await axi_master.write_reg(0x04, 1)

#     # 4. Push Instruction Stream into Hardware FIFO via AXI-Lite (0x00)
#     dut._log.info("[CPU HOST] Dispatching instructions to hardware FIFO...")
#     for w in ui32_lst[:-1]:
#         await axi_master.write_reg(0x00, int(w))
#     await ClockCycles(dut.clock, 10)
#     await axi_master.write_reg(0x00, int(ui32_lst[-1]))

#     # 5. Poll Status Register (0x08)
#     timeout = 1000
#     state_done = False
#     for cycle in range(timeout):
#         await ClockCycles(dut.clock, 20)
#         state = await axi_master.read_reg(0x08)
#         if cycle % 10 == 0:
#             dut._log.info(f"[CPU HOST] Polling cycle {cycle*20}: status = {state} (1: ACTIVE, 2: DONE)")
#         if state == 2:
#             dut._log.info(f"[CPU HOST] SUCCESS: Hardware entered DONE state at ~ {cycle*20} cycles!")
#             state_done = True
#             break
#     assert state_done, "[ERROR] Fused FlashAttention stalled!"

#     # 6. Wait for Output DMA writes to complete (Output Ot = 32x32 elements)
#     out_ptr = kernel.output.data_ptr
#     out_itemsize = kernel.output.dtype.itemsize
#     expected_out_bytes = 32 * 32 * out_itemsize  # 32 * 32 * 4 = 4096 bytes

#     writes_ok = await ram.wait_writes_complete(expected_bytes=expected_out_bytes, timeout_cycles=2000)
#     assert writes_ok, f"[ERROR] Incomplete DMA write! Written {ram.total_bytes_written}/{expected_out_bytes} bytes."

#     # 7. Read Output Tensor from DRAM
#     result_bytes = ram.read_mem(out_ptr, expected_out_bytes)
#     np_dtype = np.int8 if out_itemsize == 1 else np.int32
#     Ot_hw = np.frombuffer(result_bytes, dtype=np_dtype).reshape((32, 32))

#     # Host-side transpose: O = Ot.T (Section 5.3 of the paper)
#     O_hw = Ot_hw.T

#     dut._log.info("\n" + "="*70)
#     dut._log.info(f"--- FUSED FLASHATTENTION OUTPUT (Top-Left 4x4, dtype={np_dtype.__name__}) ---")
#     dut._log.info(f"\nHardware Output:\n{O_hw[:4, :4]}")
#     dut._log.info(f"Dynamic Range: [Min: {np.min(O_hw)}, Max: {np.max(O_hw)}]")
#     dut._log.info("="*70 + "\n")

#     dut._log.info("## [COCOTB PASSED] Fused FlashAttention Hardware Pipeline Executed Successfully! ##\n")

import os
import sys
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ClockCycles
import numpy as np

# ==============================================================================
# 1. GPT-2 Weight Binary Parser based on gpt2_weights.h Offsets
# ==============================================================================
class GPT2WeightLoader:
    """Extracts real GPT-2 124M INT8 weights directly from gpt2_weights.bin."""
    
    # Exact byte offsets from gpt2_weights.h
    OFF_WTE_WEIGHT              = 0x00000000
    OFF_L0_ATTN_C_ATTN_WEIGHT   = 0x02593800  # QKV projection (768 x 2304)
    OFF_L0_ATTN_C_PROJ_WEIGHT   = 0x02745C00  # Attention output projection (768 x 768)
    OFF_L0_MLP_C_FC_WEIGHT      = 0x027D6800  # MLP FC1 (768 x 3072)
    OFF_L0_MLP_C_PROJ_WEIGHT    = 0x02A19800  # MLP FC2 (3072 x 768)

    def __init__(self, bin_path: str):
        if not os.path.exists(bin_path):
            raise FileNotFoundError(f"Cannot find weights binary at: {bin_path}")
        self.bin_path = bin_path

    def load_slice(self, offset: int, shape: tuple, dtype=np.int8) -> np.ndarray:
        """Reads a contiguous block of bytes from the binary file and reshapes it."""
        num_elements = int(np.prod(shape))
        num_bytes = num_elements * np.dtype(dtype).itemsize
        with open(self.bin_path, "rb") as f:
            f.seek(offset)
            data = f.read(num_bytes)
            if len(data) != num_bytes:
                raise ValueError(f"Expected {num_bytes} bytes at offset 0x{offset:X}, got {len(data)}")
        return np.frombuffer(data, dtype=dtype).reshape(shape)

    def get_token_embedding(self, token_id: int = 15496, d_model: int = 768) -> np.ndarray:
        """Extracts the real 768-dim INT8 embedding vector for a given token."""
        offset = self.OFF_WTE_WEIGHT + token_id * d_model
        return self.load_slice(offset, (1, d_model))

    def get_l0_qkv_tile(self, row_tile: int = 0, col_tile: int = 0, tile_size: int = 32) -> np.ndarray:
        """Extracts a 32x32 tile from Layer 0 QKV projection weight matrix (768 x 2304)."""
        full_stride = 2304
        start_row = row_tile * tile_size
        start_col = col_tile * tile_size
        
        tile = np.zeros((tile_size, tile_size), dtype=np.int8)
        with open(self.bin_path, "rb") as f:
            for r in range(tile_size):
                row_offset = self.OFF_L0_ATTN_C_ATTN_WEIGHT + (start_row + r) * full_stride + start_col
                f.seek(row_offset)
                tile[r, :] = np.frombuffer(f.read(tile_size), dtype=np.int8)
        return tile

# ==============================================================================
# 2. BFM: AXI-Lite Master & Multi-Channel AXI4 DRAM
# ==============================================================================
class AXILiteMaster:
    def __init__(self, dut):
        self.dut = dut

    async def write_reg(self, addr: int, data: int):
        await RisingEdge(self.dut.clock)
        self.dut.auto_config_in_aw_valid.value = 1
        self.dut.auto_config_in_aw_bits_addr.value = addr
        self.dut.auto_config_in_aw_bits_id.value = 0
        self.dut.auto_config_in_w_valid.value = 1
        self.dut.auto_config_in_w_bits_data.value = data
        self.dut.auto_config_in_w_bits_strb.value = 0xF
        self.dut.auto_config_in_b_ready.value = 1

        while True:
            await RisingEdge(self.dut.clock)
            if self.dut.auto_config_in_aw_ready.value and self.dut.auto_config_in_w_ready.value:
                break
        self.dut.auto_config_in_aw_valid.value = 0
        self.dut.auto_config_in_w_valid.value = 0

        while True:
            await RisingEdge(self.dut.clock)
            if self.dut.auto_config_in_b_valid.value:
                break
        self.dut.auto_config_in_b_ready.value = 0

    async def read_reg(self, addr: int) -> int:
        await RisingEdge(self.dut.clock)
        self.dut.auto_config_in_ar_valid.value = 1
        self.dut.auto_config_in_ar_bits_addr.value = addr
        self.dut.auto_config_in_ar_bits_id.value = 0
        self.dut.auto_config_in_ar_bits_size.value = 2
        self.dut.auto_config_in_r_ready.value = 1

        while True:
            await RisingEdge(self.dut.clock)
            if self.dut.auto_config_in_ar_ready.value:
                break
        self.dut.auto_config_in_ar_valid.value = 0

        while True:
            await RisingEdge(self.dut.clock)
            if self.dut.auto_config_in_r_valid.value:
                val = int(self.dut.auto_config_in_r_bits_data.value)
                break
        self.dut.auto_config_in_r_ready.value = 0
        return val


class MultiChannelAxiRAM:
    def __init__(self, dut, n_channels=8):
        self.dut = dut
        self.n_channels = n_channels
        self.mem = bytearray(0x800000)
        self.total_bytes_written = 0

    def reset_counter(self):
        self.total_bytes_written = 0

    def write_mem(self, addr: int, data_bytes: bytes):
        offset = addr - 0x80000000
        self.mem[offset : offset + len(data_bytes)] = data_bytes

    def read_mem(self, addr: int, size: int) -> bytes:
        offset = addr - 0x80000000
        return bytes(self.mem[offset : offset + size])

    async def channel_read_handler(self, ch: int):
        ar_valid = getattr(self.dut, f"auto_dma_out_{ch}_ar_valid")
        ar_ready = getattr(self.dut, f"auto_dma_out_{ch}_ar_ready")
        ar_addr  = getattr(self.dut, f"auto_dma_out_{ch}_ar_bits_addr")
        ar_len   = getattr(self.dut, f"auto_dma_out_{ch}_ar_bits_len")
        r_valid  = getattr(self.dut, f"auto_dma_out_{ch}_r_valid")
        r_ready  = getattr(self.dut, f"auto_dma_out_{ch}_r_ready")
        r_data   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_data")
        r_last   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_last")
        r_resp   = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_resp")
        r_id     = getattr(self.dut, f"auto_dma_out_{ch}_r_bits_id")

        ar_ready.value = 1
        r_valid.value = 0
        r_resp.value = 0
        r_id.value = 0

        while True:
            await RisingEdge(self.dut.clock)
            if ar_valid.value and ar_ready.value:
                addr = int(ar_addr.value)
                length = int(ar_len.value) + 1
                ar_ready.value = 0

                for beat in range(length):
                    offset = (addr + beat * 16) - 0x80000000
                    chunk = self.mem[offset : offset + 16]
                    r_data.value = int.from_bytes(chunk, byteorder='little')
                    r_valid.value = 1
                    r_last.value = 1 if beat == length - 1 else 0
                    r_id.value = 0

                    while True:
                        await RisingEdge(self.dut.clock)
                        if r_ready.value:
                            break

                r_valid.value = 0
                r_last.value = 0
                ar_ready.value = 1

    async def channel_write_handler(self, ch: int):
        aw_valid = getattr(self.dut, f"auto_dma_out_{ch}_aw_valid")
        aw_ready = getattr(self.dut, f"auto_dma_out_{ch}_aw_ready")
        aw_addr  = getattr(self.dut, f"auto_dma_out_{ch}_aw_bits_addr")
        aw_len   = getattr(self.dut, f"auto_dma_out_{ch}_aw_bits_len")
        w_valid  = getattr(self.dut, f"auto_dma_out_{ch}_w_valid")
        w_ready  = getattr(self.dut, f"auto_dma_out_{ch}_w_ready")
        w_data   = getattr(self.dut, f"auto_dma_out_{ch}_w_bits_data")
        w_last   = getattr(self.dut, f"auto_dma_out_{ch}_w_bits_last")
        b_id     = getattr(self.dut, f"auto_dma_out_{ch}_b_bits_id")
        b_resp   = getattr(self.dut, f"auto_dma_out_{ch}_b_bits_resp")

        aw_ready.value = 1
        w_ready.value = 1
        b_id.value = 0
        b_resp.value = 0

        aw_queue = []
        cur_addr = None
        cur_length = 0
        cur_beat = 0

        while True:
            await RisingEdge(self.dut.clock)
            if aw_valid.value and aw_ready.value:
                addr = int(aw_addr.value)
                length = int(aw_len.value) + 1
                aw_queue.append((addr, length))

            if w_valid.value and w_ready.value:
                if cur_addr is None and len(aw_queue) > 0:
                    cur_addr, cur_length = aw_queue.pop(0)
                    cur_beat = 0

                if cur_addr is not None:
                    offset = (cur_addr + cur_beat * 16) - 0x80000000
                    val = int(w_data.value)
                    self.mem[offset : offset + 16] = val.to_bytes(16, byteorder='little')
                    self.total_bytes_written += 16
                    cur_beat += 1

                    if w_last.value or cur_beat >= cur_length:
                        cur_addr = None

    def start(self):
        for ch in range(self.n_channels):
            cocotb.start_soon(self.channel_read_handler(ch))
            cocotb.start_soon(self.channel_write_handler(ch))

    async def wait_writes_complete(self, expected_bytes, timeout_cycles=2000):
        for _ in range(timeout_cycles):
            if self.total_bytes_written >= expected_bytes:
                return True
            await ClockCycles(self.dut.clock, 1)
        return False

# ==============================================================================
# 3. Exact 20-Word Binary Instruction Builder for a 32x32 Tile Execution
# ==============================================================================
def build_golden_tile_instructions(a_dram_addr: int, b_dram_addr: int, d_dram_addr: int) -> list:
    """Constructs the verified 20 32-bit hardware instruction words."""
    w3_a = (a_dram_addr >> 7) & 0x1FFFFFF
    w3_b = (b_dram_addr >> 7) & 0x1FFFFFF
    w3_d = (d_dram_addr >> 7) & 0x1FFFFFF

    return [
        # Instruction 0: DMA Load A (1024 bytes) into SPAD offset 0
        0x40890100, 0x00000080, 0x00008020, w3_a,
        # Instruction 1: Matrix Load Stationary A
        0x20980000, 0x0001FF80, 0x00000000,
        # Instruction 2: DMA Load B (1024 bytes) into SPAD offset 32
        0x41890100, 0x00020080, 0x00008020, w3_b,
        # Instruction 3: Matrix GEMM (func = 5, acc_zero = 1)
        0x21982800, 0x000200D0, 0x000000C0,
        # Instruction 4: Fence Barrier
        0x18000000,
        # Instruction 5: DMA Store D (4096 bytes) to DRAM
        0x40001100, 0x000000C0, 0x00020080, w3_d,
        # Instruction 6: Terminal Fence Stop
        0x1C000000
    ]

# ==============================================================================
# 4. Main Test: Execute with Real GPT-2 124M Trained Weights (Strict Check)
# ==============================================================================
@cocotb.test()
async def test_fsa_real_gpt2_weights(dut):
    """Verify FSA 32x32 Core using real GPT-2 124M weights with strict path validation."""

    cocotb.start_soon(Clock(dut.clock, 10, unit="ns").start())

    axi_master = AXILiteMaster(dut)
    ram = MultiChannelAxiRAM(dut, n_channels=8)
    ram.start()

    # Hardware Reset
    dut.reset.value = 1
    await ClockCycles(dut.clock, 10)
    dut.reset.value = 0
    await ClockCycles(dut.clock, 10)

    # 1. Strict Validation: WEIGHTS environment variable must be explicitly defined and valid
    weights_path = os.environ.get("WEIGHTS")
    if not weights_path:
        dut._log.error("\n[STRICT CHECK FAILED] Biến môi trường WEIGHTS chưa được set!")
        dut._log.error("Vui lòng chạy: export WEIGHTS=/đường/dẫn/gpt2_weights.bin trước khi chạy make.")
        assert False, "Environment variable WEIGHTS is not set."

    if not os.path.exists(weights_path):
        dut._log.error(f"\n[STRICT CHECK FAILED] Không tìm thấy file tại đường dẫn: {weights_path}")
        assert False, f"Weights file does not exist: {weights_path}"

    dut._log.info("\n" + "="*70)
    dut._log.info(f">>> [LOADING REAL GPT-2 WEIGHTS] from: {weights_path} <<<")
    dut._log.info("="*70)

    loader = GPT2WeightLoader(weights_path)

    # 2. Extract real data:
    # A_real: Real 768-dim embedding of Token 15496 ("Hello"), tile 0 (first 32 dimensions)
    token_15496_emb = loader.get_token_embedding(token_id=15496)
    act_slice = token_15496_emb[0, :32]  # First 32 channels
    A_real = np.tile(act_slice, (32, 1)).astype(np.int8)

    # B_real: Real Layer 0 QKV projection weight tile [0:32, 0:32]
    B_real = loader.get_l0_qkv_tile(row_tile=0, col_tile=0, tile_size=32)

    dut._log.info(f"Loaded Real Token 15496 Embedding (first 8 values): {act_slice[:8].tolist()}")
    dut._log.info(f"Loaded Real Layer 0 QKV Weight Tile (Top-Left 4x4):\n{B_real[:4, :4]}")
    dut._log.info(f"Weight Tile Dynamic Range: [Min: {np.min(B_real)}, Max: {np.max(B_real)}]")

    # 3. Mathematical Ground Truth for this projection
    expected_D = (A_real.astype(np.int32) @ B_real.astype(np.int32))

    # 4. Write real tensors to simulated DRAM
    ADDR_A = 0x80000000
    ADDR_B = 0x80000400
    ADDR_D = 0x80000800

    ram.write_mem(ADDR_A, A_real.tobytes())
    # B is written transposed with flipped k (B[::-1, :].T) to cancel hardware systolic reversal
    ram.write_mem(ADDR_B, B_real[::-1, :].T.tobytes())
    ram.write_mem(ADDR_D, b'\x00' * 4096)

    # 5. Build and dispatch verified 20 golden instruction words
    tile_instructions = build_golden_tile_instructions(ADDR_A, ADDR_B, ADDR_D)

    # Activate accelerator: set_active = 1
    await axi_master.write_reg(0x04, 1)

    # Push instructions to FIFO
    ram.reset_counter()
    for w in tile_instructions[:-1]:
        await axi_master.write_reg(0x00, int(w))
    await ClockCycles(dut.clock, 10)
    await axi_master.write_reg(0x00, int(tile_instructions[-1]))

    # 6. Poll status register until DONE (State == 2)
    state_done = False
    for cycle in range(500):
        await ClockCycles(dut.clock, 10)
        state = await axi_master.read_reg(0x08)
        if state == 2:
            dut._log.info(f"--> [FSA EXECUTION FINISHED] Completed at cycle ~{cycle*10} (State = 2)!")
            state_done = True
            break
    assert state_done, "Hardware execution stalled!"

    # 7. Wait for DMA write completion
    writes_ok = await ram.wait_writes_complete(expected_bytes=4096, timeout_cycles=1000)
    assert writes_ok, "Incomplete DMA write!"

    # 8. Read result from DRAM and verify
    result_bytes = ram.read_mem(ADDR_D, 4096)
    D_raw = np.frombuffer(result_bytes, dtype=np.int32).reshape((32, 32))
    D_hw = D_raw.T

    dut._log.info("\n" + "="*70)
    dut._log.info("--- REAL GPT-2 LAYER 0 PROJECTION RESULT (Top-Left 4x4) ---")
    dut._log.info(f"\nHardware Output:\n{D_hw[:4, :4]}")
    dut._log.info(f"\nExpected Output:\n{expected_D[:4, :4]}")
    dut._log.info(f"Hardware Dynamic Range: [Min: {np.min(D_hw)}, Max: {np.max(D_hw)}]")
    dut._log.info("="*70 + "\n")

    diff = np.abs(D_hw.astype(np.int64) - expected_D.astype(np.int64))
    mismatches = np.count_nonzero(diff)

    if mismatches > 0:
        max_idx = np.unravel_index(np.argmax(diff), diff.shape)
        dut._log.error(f"[FAILED] Mismatch in {mismatches}/1024 elements! Max diff: {np.max(diff)}")
        dut._log.error(f"Error at {max_idx}: HW={D_hw[max_idx]}, Expected={expected_D[max_idx]}")
        assert False
    else:
        dut._log.info("\n" + "="*70)
        dut._log.info("## 100% BIT-EXACT MATCH WITH REAL GPT-2 124M TRAINED WEIGHTS! ##")
        dut._log.info("="*70 + "\n")