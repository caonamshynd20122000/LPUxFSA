// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

module lpu_soc
    #(parameter MemInitFile = "",
      parameter int ClockFrequencyMhz = 50,
      parameter int SpimClockFrequencyMhz = 100,
      parameter int EnableAutoboot = 0,
      parameter int ItcmSizeKBytes = 8,
      parameter int DtcmSizeKBytes = 32
      ) (

input clk_i,
     input rst_board_i, // Active-low board reset from chip_nexus clkgen_wrapper (rst_no)
     input spi_clk_i,
     input spi_csb_i,
     input spi_mosi_i,
     output logic spi_miso_o,
     output logic spim_sclk_o,
     output logic spim_csb_o,
     output logic spim_mosi_o,
     input spim_miso_i,
     input spim_clk_i,
     input [31:0] boot_addr_i,  // PC reset value (0x0 for ITCM, 0x10000000 for ROM)
     output logic spim_flash_sclk_o,
     output logic spim_flash_csb_o,
     output logic spim_flash_mosi_o,
     input spim_flash_miso_i,
     input spim_flash_clk_i,
     output logic spim_flash_rst_no,
     output [7:0] gpio_o,
     output [7:0] gpio_en_o,
     input [7:0] gpio_i,
     input prim_mubi_pkg::mubi4_t scanmode_i,
     input top_pkg::uart_sideband_i_t[1 : 0] uart_sideband_i,
     output top_pkg::uart_sideband_o_t[1 : 0] uart_sideband_o,
     input scl_i,
     output logic scl_o,
     output logic scl_en_o,
     input sda_i,
     output logic sda_o,
     output logic sda_en_o,
     output logic io_halted,
     output logic io_fault,
     input ddr_clk_i,
     input ddr_rst,
     output        io_ddr_ctrl_axi_aw_valid,
     input         io_ddr_ctrl_axi_aw_ready,
     output [31:0] io_ddr_ctrl_axi_aw_bits_addr,
     output [2:0]  io_ddr_ctrl_axi_aw_bits_prot,
     output [5:0]  io_ddr_ctrl_axi_aw_bits_id,
     output [7:0]  io_ddr_ctrl_axi_aw_bits_len,
     output [2:0]  io_ddr_ctrl_axi_aw_bits_size,
     output [1:0]  io_ddr_ctrl_axi_aw_bits_burst,
     output        io_ddr_ctrl_axi_aw_bits_lock,
     output [3:0]  io_ddr_ctrl_axi_aw_bits_cache,
     output [3:0]  io_ddr_ctrl_axi_aw_bits_qos,
     output [3:0]  io_ddr_ctrl_axi_aw_bits_region,
     output        io_ddr_ctrl_axi_w_valid,
     input         io_ddr_ctrl_axi_w_ready,
     output [31:0] io_ddr_ctrl_axi_w_bits_data,
     output        io_ddr_ctrl_axi_w_bits_last,
     output [3:0]  io_ddr_ctrl_axi_w_bits_strb,
     input         io_ddr_ctrl_axi_b_valid,
     output        io_ddr_ctrl_axi_b_ready,
     input  [5:0]  io_ddr_ctrl_axi_b_bits_id,
     input  [1:0]  io_ddr_ctrl_axi_b_bits_resp,
     output        io_ddr_ctrl_axi_ar_valid,
     input         io_ddr_ctrl_axi_ar_ready,
     output [31:0] io_ddr_ctrl_axi_ar_bits_addr,
     output [2:0]  io_ddr_ctrl_axi_ar_bits_prot,
     output [5:0]  io_ddr_ctrl_axi_ar_bits_id,
     output [7:0]  io_ddr_ctrl_axi_ar_bits_len,
     output [2:0]  io_ddr_ctrl_axi_ar_bits_size,
     output [1:0]  io_ddr_ctrl_axi_ar_bits_burst,
     output        io_ddr_ctrl_axi_ar_bits_lock,
     output [3:0]  io_ddr_ctrl_axi_ar_bits_cache,
     output [3:0]  io_ddr_ctrl_axi_ar_bits_qos,
     output [3:0]  io_ddr_ctrl_axi_ar_bits_region,
     input         io_ddr_ctrl_axi_r_valid,
     output        io_ddr_ctrl_axi_r_ready,
     input  [31:0] io_ddr_ctrl_axi_r_bits_data,
     input  [5:0]  io_ddr_ctrl_axi_r_bits_id,
     input  [1:0]  io_ddr_ctrl_axi_r_bits_resp,
     input         io_ddr_ctrl_axi_r_bits_last,
     output        io_ddr_mem_axi_aw_valid,
     input         io_ddr_mem_axi_aw_ready,
     output [31:0] io_ddr_mem_axi_aw_bits_addr,
     output [2:0]  io_ddr_mem_axi_aw_bits_prot,
     output [0:0]  io_ddr_mem_axi_aw_bits_id,
     output [7:0]  io_ddr_mem_axi_aw_bits_len,
     output [2:0]  io_ddr_mem_axi_aw_bits_size,
     output [1:0]  io_ddr_mem_axi_aw_bits_burst,
     output        io_ddr_mem_axi_aw_bits_lock,
     output [3:0]  io_ddr_mem_axi_aw_bits_cache,
     output [3:0]  io_ddr_mem_axi_aw_bits_qos,
     output [3:0]  io_ddr_mem_axi_aw_bits_region,
     output        io_ddr_mem_axi_w_valid,
     input         io_ddr_mem_axi_w_ready,
     output [255:0] io_ddr_mem_axi_w_bits_data,
     output        io_ddr_mem_axi_w_bits_last,
     output [31:0]  io_ddr_mem_axi_w_bits_strb,
     input         io_ddr_mem_axi_b_valid,
     output        io_ddr_mem_axi_b_ready,
     input  [0:0]  io_ddr_mem_axi_b_bits_id,
     input  [1:0]  io_ddr_mem_axi_b_bits_resp,
     output        io_ddr_mem_axi_ar_valid,
     input         io_ddr_mem_axi_ar_ready,
     output [31:0] io_ddr_mem_axi_ar_bits_addr,
     output [2:0]  io_ddr_mem_axi_ar_bits_prot,
     output [0:0]  io_ddr_mem_axi_ar_bits_id,
     output [7:0]  io_ddr_mem_axi_ar_bits_len,
     output [2:0]  io_ddr_mem_axi_ar_bits_size,
     output [1:0]  io_ddr_mem_axi_ar_bits_burst,
     output        io_ddr_mem_axi_ar_bits_lock,
     output [3:0]  io_ddr_mem_axi_ar_bits_cache,
     output [3:0]  io_ddr_mem_axi_ar_bits_qos,
     output [3:0]  io_ddr_mem_axi_ar_bits_region,
     input         io_ddr_mem_axi_r_valid,
     output        io_ddr_mem_axi_r_ready,
     input  [255:0] io_ddr_mem_axi_r_bits_data,
     input  [0:0]  io_ddr_mem_axi_r_bits_id,
     input  [1:0]  io_ddr_mem_axi_r_bits_resp,
     input         io_ddr_mem_axi_r_bits_last,
     // RV-DM request
     input io_dm_req_valid,
     input [31:0] io_dm_req_bits_address,
     input [31:0] io_dm_req_bits_data,
     input [1:0] io_dm_req_bits_op,
     output io_dm_req_ready,
     // RV-DM response
     input         io_dm_rsp_ready,
     output        io_dm_rsp_valid,
     output [31:0] io_dm_rsp_bits_data,
     output [1:0]  io_dm_rsp_bits_op,
     // DDR4 Memory AXI Interface (Master)
     output        io_ddr4_axi_aw_valid,
     input         io_ddr4_axi_aw_ready,
     output [31:0] io_ddr4_axi_aw_bits_addr,
     output [2:0]  io_ddr4_axi_aw_bits_prot,
     output        io_ddr4_axi_aw_bits_id,
     output [7:0]  io_ddr4_axi_aw_bits_len,
     output [2:0]  io_ddr4_axi_aw_bits_size,
     output [1:0]  io_ddr4_axi_aw_bits_burst,
     output        io_ddr4_axi_aw_bits_lock,
     output [3:0]  io_ddr4_axi_aw_bits_cache,
     output [3:0]  io_ddr4_axi_aw_bits_qos,
     output [3:0]  io_ddr4_axi_aw_bits_region,
     output        io_ddr4_axi_w_valid,
     input         io_ddr4_axi_w_ready,
     output [255:0] io_ddr4_axi_w_bits_data,
     output        io_ddr4_axi_w_bits_last,
     output [31:0]  io_ddr4_axi_w_bits_strb,
     input         io_ddr4_axi_b_valid,
     output        io_ddr4_axi_b_ready,
     input         io_ddr4_axi_b_bits_id,
     input [1:0]   io_ddr4_axi_b_bits_resp,
     output        io_ddr4_axi_ar_valid,
     input         io_ddr4_axi_ar_ready,
     output [31:0] io_ddr4_axi_ar_bits_addr,
     output [2:0]  io_ddr4_axi_ar_bits_prot,
     output        io_ddr4_axi_ar_bits_id,
     output [7:0]  io_ddr4_axi_ar_bits_len,
     output [2:0]  io_ddr4_axi_ar_bits_size,
     output [1:0]  io_ddr4_axi_ar_bits_burst,
     output        io_ddr4_axi_ar_bits_lock,
     output [3:0]  io_ddr4_axi_ar_bits_cache,
     output [3:0]  io_ddr4_axi_ar_bits_qos,
     output [3:0]  io_ddr4_axi_ar_bits_region,
     input         io_ddr4_axi_r_valid,
     output        io_ddr4_axi_r_ready,
     input [255:0] io_ddr4_axi_r_bits_data,
     input         io_ddr4_axi_r_bits_id,
     input [1:0]   io_ddr4_axi_r_bits_resp,
     input         io_ddr4_axi_r_bits_last,
     // Debug Host AXI Interface (Slave)
     input         io_debug_host_axi_aw_valid,
     output        io_debug_host_axi_aw_ready,
     input [31:0]  io_debug_host_axi_aw_bits_addr,
     input [2:0]   io_debug_host_axi_aw_bits_prot,
     input [3:0]   io_debug_host_axi_aw_bits_id,
     input [7:0]   io_debug_host_axi_aw_bits_len,
     input [2:0]   io_debug_host_axi_aw_bits_size,
     input [1:0]   io_debug_host_axi_aw_bits_burst,
     input         io_debug_host_axi_aw_bits_lock,
     input [3:0]   io_debug_host_axi_aw_bits_cache,
     input [3:0]   io_debug_host_axi_aw_bits_qos,
     input [3:0]   io_debug_host_axi_aw_bits_region,
     input         io_debug_host_axi_w_valid,
     output        io_debug_host_axi_w_ready,
     input [31:0]  io_debug_host_axi_w_bits_data,
     input         io_debug_host_axi_w_bits_last,
     input [3:0]   io_debug_host_axi_w_bits_strb,
     output        io_debug_host_axi_b_valid,
     input         io_debug_host_axi_b_ready,
     output [3:0]  io_debug_host_axi_b_bits_id,
     output [1:0]  io_debug_host_axi_b_bits_resp,
     input         io_debug_host_axi_ar_valid,
     output        io_debug_host_axi_ar_ready,
     input [31:0]  io_debug_host_axi_ar_bits_addr,
     input [2:0]   io_debug_host_axi_ar_bits_prot,
     input [3:0]   io_debug_host_axi_ar_bits_id,
     input [7:0]   io_debug_host_axi_ar_bits_len,
     input [2:0]   io_debug_host_axi_ar_bits_size,
     input [1:0]   io_debug_host_axi_ar_bits_burst,
     input         io_debug_host_axi_ar_bits_lock,
     input [3:0]   io_debug_host_axi_ar_bits_cache,
     input [3:0]   io_debug_host_axi_ar_bits_qos,
     input [3:0]   io_debug_host_axi_ar_bits_region,
     output        io_debug_host_axi_r_valid,
     input         io_debug_host_axi_r_ready,
     output [31:0] io_debug_host_axi_r_bits_data,
     output [3:0]  io_debug_host_axi_r_bits_id,
     output [1:0]  io_debug_host_axi_r_bits_resp,
     output        io_debug_host_axi_r_bits_last,
     // Systolic array done interrupt; connect to PLIC when one is available.
     output logic systolic_irq_o,
     // 4 x 64-bit AXI4 Master ports for FSA DDR4 DMA -> ddr4_smc (S01..S04)
     output logic [3:0]        io_fsa_ddr_awvalid,
     input  logic [3:0]        io_fsa_ddr_awready = '0,
     output logic [3:0][3:0]   io_fsa_ddr_awid,
     output logic [3:0][31:0]  io_fsa_ddr_awaddr,
     output logic [3:0][7:0]   io_fsa_ddr_awlen,
     output logic [3:0][2:0]   io_fsa_ddr_awsize,
     output logic [3:0][1:0]   io_fsa_ddr_awburst,
     output logic [3:0]        io_fsa_ddr_wvalid,
     input  logic [3:0]        io_fsa_ddr_wready = '0,
     output logic [3:0][63:0]  io_fsa_ddr_wdata,
     output logic [3:0][7:0]   io_fsa_ddr_wstrb,
     output logic [3:0]        io_fsa_ddr_wlast,
     input  logic [3:0]        io_fsa_ddr_bvalid = '0,
     output logic [3:0]        io_fsa_ddr_bready,
     input  logic [3:0][3:0]   io_fsa_ddr_bid = '0,
     input  logic [3:0][1:0]   io_fsa_ddr_bresp = '0,
     output logic [3:0]        io_fsa_ddr_arvalid,
     input  logic [3:0]        io_fsa_ddr_arready = '0,
     output logic [3:0][3:0]   io_fsa_ddr_arid,
     output logic [3:0][31:0]  io_fsa_ddr_araddr,
     output logic [3:0][7:0]   io_fsa_ddr_arlen,
     output logic [3:0][2:0]   io_fsa_ddr_arsize,
     output logic [3:0][1:0]   io_fsa_ddr_arburst,
     input  logic [3:0]        io_fsa_ddr_rvalid = '0,
     output logic [3:0]        io_fsa_ddr_rready,
     input  logic [3:0][3:0]   io_fsa_ddr_rid = '0,
     input  logic [3:0][63:0]  io_fsa_ddr_rdata = '0,
     input  logic [3:0][1:0]   io_fsa_ddr_rresp = '0,
     input  logic [3:0]        io_fsa_ddr_rlast = '0
     );


  assign spim_flash_rst_no = gpio_o[4];
  // Camera trigger tie off. Use as alternative to I2C trigger.

  // -------------------------------------------------------------------------
  // Reset Handling: rst_board_i arrives already active-low from chip_nexus
  // clkgen_wrapper (rst_no output). Pass through unchanged.
  // -------------------------------------------------------------------------
  logic rst_n;
  assign rst_n = rst_board_i;

  // -------------------------------------------------------------------------
  // Debug Heartbeat: Drive io_halted (LED DS37 / AG14) with a ~0.7Hz signal
  // to confirm the 50MHz clk_i and rst_n are working.
  // -------------------------------------------------------------------------
  logic [25:0] heartbeat_ctr;
  always_ff @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) heartbeat_ctr <= '0;
    else heartbeat_ctr <= heartbeat_ctr + 1'b1;
  end

  logic io_halted_internal;
  assign io_halted = heartbeat_ctr[25]; // Override with heartbeat

  logic spi_internal_miso;
  assign spi_miso_o = spi_internal_miso;
  import tlul_pkg::*;
  import top_pkg::*;

  lpu_tlul_pkg_128::tl_h2d_t tl_lpu_core_i;
  lpu_tlul_pkg_128::tl_d2h_t tl_lpu_core_o;
  lpu_tlul_pkg_128::tl_h2d_t tl_lpu_device_o;
  lpu_tlul_pkg_128::tl_d2h_t tl_lpu_device_i;

  lpu_tlul_pkg_32::tl_h2d_t tl_rom_o_32;
  lpu_tlul_pkg_32::tl_d2h_t tl_rom_i_32;



  tl_h2d_t tl_uart0_o;
  tl_d2h_t tl_uart0_i;

  tl_h2d_t tl_uart1_o;
  tl_d2h_t tl_uart1_i;

  lpu_tlul_pkg_32::tl_h2d_t tl_i2c_h2d;
  lpu_tlul_pkg_32::tl_d2h_t tl_i2c_d2h;

  lpu_tlul_pkg_32::tl_h2d_t tl_clk_table_h2d;
  lpu_tlul_pkg_32::tl_d2h_t tl_clk_table_d2h;

  lpu_tlul_pkg_32::tl_h2d_t tl_autoboot_h2d;
  lpu_tlul_pkg_32::tl_d2h_t tl_autoboot_d2h;

  localparam logic [31:0] CsrBaseAddr = (ItcmSizeKBytes == 8 && DtcmSizeKBytes == 32) ? 32'h00030000 : 32'h00200000;

  if (EnableAutoboot) begin : gen_autoboot
    autoboot #(
      .CsrBaseAddr(CsrBaseAddr)
    ) i_autoboot (
      .clk_i(clk_i),
      .rst_ni(rst_n),
      .tl_o(tl_autoboot_h2d),
      .tl_i(tl_autoboot_d2h)
    );
  end else begin : gen_no_autoboot
    assign tl_autoboot_h2d = '0;
  end

  clk_table #(.MainFreqMhz(ClockFrequencyMhz),
              .SpimFreqMhz(SpimClockFrequencyMhz))
  i_clk_table(
    .clk_i(clk_i),
    .rst_ni(rst_n),
    .tl_i(tl_clk_table_h2d),
    .tl_o(tl_clk_table_d2h),
    .intg_error_o()
  );

  i2c_master_top i_i2c_master (
    .clk_i(clk_i),
    .rst_ni(rst_n),
    .tl_i(tl_i2c_h2d),
    .tl_o(tl_i2c_d2h),
    .scl_i(scl_i),
    .scl_o(scl_o),
    .scl_en_o(scl_en_o),
    .sda_i(sda_i),
    .sda_o(sda_o),
    .sda_en_o(sda_en_o)
  );

  // -------------------------------------------------------------------------
  // Systolic array: TLUL wires (crossbar systolic device → bridge → wrapper)
  //
  // v70: matches the chisel xbar's 128-bit external_devices ports (after
  // setting DeviceConfig width=128 for systolic/ws/if/os in CrossbarConfig.scala
  // to bypass the buggy chisel TlulWidthBridge). The hand-verified SV
  // tlul128_to_axi4_32bit_bridge.sv module handles 128→32 conversion to feed
  // the existing 32-bit AXI4 slave wrappers.
  // -------------------------------------------------------------------------
  typedef struct packed {
    logic [4:0]                 rsvd;
    logic [3:0]                 instr_type;
    logic [6:0]                 cmd_intg;
    logic [6:0]                 data_intg;
  } systolic_a_user_t;

  typedef struct packed {
    logic [6:0]                 rsp_intg;
    logic [6:0]                 data_intg;
  } systolic_d_user_t;

  typedef struct packed {
    logic                       a_valid;
    logic [2:0]                 a_opcode;
    logic [2:0]                 a_param;
    logic [3:0]                 a_size;       // TL_SZW=4 (log2(16 bytes))
    logic [9:0]                 a_source;     // TL_AIW=10
    logic [31:0]                a_address;
    logic [15:0]                a_mask;       // TL_DBW=16
    logic [127:0]               a_data;       // TL_DW=128
    systolic_a_user_t           a_user;
    logic                       d_ready;
  } systolic_tlul_h2d_t;

  typedef struct packed {
    logic                       d_valid;
    logic [2:0]                 d_opcode;
    logic [2:0]                 d_param;
    logic [3:0]                 d_size;
    logic [9:0]                 d_source;
    logic                       d_sink;
    logic [127:0]               d_data;
    systolic_d_user_t           d_user;
    logic                       d_error;
    logic                       a_ready;
  } systolic_tlul_d2h_t;

  systolic_tlul_h2d_t tl_systolic_o, tl_ws_o, tl_if_o, tl_os_o;   // crossbar → bridge (host→device)
  systolic_tlul_d2h_t tl_systolic_i, tl_ws_i, tl_if_i, tl_os_i;   // bridge → crossbar (device→host)

  // v74: ddr4 external TLUL port (was previously chisel-internal AXI). Same
  // struct types as the systolic devices since the chisel xbar emits identical
  // 128-bit TLUL signaling for all width=128 external_devices.
  systolic_tlul_h2d_t tl_ddr4_o;
  systolic_tlul_d2h_t tl_ddr4_i;

  // v65 ILA debug shadow signals — kept for v70 with widened data field
  (* mark_debug = "true" *) logic         dbg_tl_sys_d_valid;
  (* mark_debug = "true" *) logic [127:0] dbg_tl_sys_d_data;
  assign dbg_tl_sys_d_valid  = tl_systolic_i.d_valid;
  assign dbg_tl_sys_d_data   = tl_systolic_i.d_data;

  // AXI4 wires between TlulToAxi4Bridge (master) and AXISystolicWrapper (slave)
  logic        axi_sys_awvalid, axi_sys_awready;
  logic [31:0] axi_sys_awaddr;
  logic [3:0]  axi_sys_awid;
  logic [7:0]  axi_sys_awlen;
  logic [2:0]  axi_sys_awsize;
  logic [1:0]  axi_sys_awburst;
  logic        axi_sys_wvalid,  axi_sys_wready;
  logic [31:0] axi_sys_wdata;
  logic [3:0]  axi_sys_wstrb;
  logic        axi_sys_wlast;
  logic        axi_sys_bvalid,  axi_sys_bready;
  logic [3:0]  axi_sys_bid;
  logic [1:0]  axi_sys_bresp;
  /* v59 ILA-debug attributes: probe the read-channel handshake between
   * i_tlul_axi4_bridge (master) and i_systolic (slave) to find the AR/R
   * hang.  Reads to STATUS register at 0x30000004 hang on real FPGA but
   * pass in cosim TLM — need signal-level capture to diagnose. */
  (* mark_debug = "true" *) logic        axi_sys_arvalid, axi_sys_arready;
  (* mark_debug = "true" *) logic [31:0] axi_sys_araddr;
  (* mark_debug = "true" *) logic [3:0]  axi_sys_arid;
  (* mark_debug = "true" *) logic [7:0]  axi_sys_arlen;
  (* mark_debug = "true" *) logic [2:0]  axi_sys_arsize;
  (* mark_debug = "true" *) logic [1:0]  axi_sys_arburst;
  (* mark_debug = "true" *) logic        axi_sys_rvalid,  axi_sys_rready;
  (* mark_debug = "true" *) logic [31:0] axi_sys_rdata;
  (* mark_debug = "true" *) logic [3:0]  axi_sys_rid;
  (* mark_debug = "true" *) logic        axi_sys_rlast;
  (* mark_debug = "true" *) logic [1:0]  axi_sys_rresp;

  // Weight SRAM AXI wires
  logic        ws_axi_awvalid, ws_axi_awready;
  logic [31:0] ws_axi_awaddr;
  logic [3:0]  ws_axi_awid;
  logic [7:0]  ws_axi_awlen;
  logic [2:0]  ws_axi_awsize;
  logic [1:0]  ws_axi_awburst;
  logic        ws_axi_wvalid,  ws_axi_wready;
  logic [31:0] ws_axi_wdata;
  logic [3:0]  ws_axi_wstrb;
  logic        ws_axi_wlast;
  logic        ws_axi_bvalid,  ws_axi_bready;
  logic [3:0]  ws_axi_bid;
  logic [1:0]  ws_axi_bresp;

  // Ifmap SRAM AXI wires
  logic        if_axi_awvalid, if_axi_awready;
  logic [31:0] if_axi_awaddr;
  logic [3:0]  if_axi_awid;
  logic [7:0]  if_axi_awlen;
  logic [2:0]  if_axi_awsize;
  logic [1:0]  if_axi_awburst;
  logic        if_axi_wvalid,  if_axi_wready;
  logic [31:0] if_axi_wdata;
  logic [3:0]  if_axi_wstrb;
  logic        if_axi_wlast;
  logic        if_axi_bvalid,  if_axi_bready;
  logic [3:0]  if_axi_bid;
  logic [1:0]  if_axi_bresp;

  // Output SRAM AXI wires
  logic        os_axi_arvalid, os_axi_arready;
  logic [31:0] os_axi_araddr;
  logic [3:0]  os_axi_arid;
  logic [7:0]  os_axi_arlen;
  logic [2:0]  os_axi_arsize;
  logic [1:0]  os_axi_arburst;
  logic        os_axi_rvalid,  os_axi_rready;
  logic [31:0] os_axi_rdata;
  logic [3:0]  os_axi_rid;
  logic        os_axi_rlast;
  logic [1:0]  os_axi_rresp;

  // D-channel fields not driven by the flat-port bridge are tied to zero.
  // v70: tl_*_i.d_param and tl_*_i.d_sink are now driven by the new
  // tlul128_to_axi4_32bit_bridge (it has tl_d_param and tl_d_sink outputs).
  // d_user remains driven to 0 here since the bridge doesn't generate
  // TLUL integrity bits (the chisel xbar's PortIntegrity wrapper handles
  // that downstream of these external_devices ports if needed).
  assign tl_systolic_i.d_user  = '0;
  assign tl_ws_i.d_user        = '0;
  // v74: ddr4 tie-off, same reason as the systolic devices (PortIntegrity
  // handled by chisel xbar wrapper if needed).
  assign tl_ddr4_i.d_user      = '0;
  assign tl_if_i.d_user        = '0;
  assign tl_os_i.d_user        = '0;

  // -------------------------------------------------------------------------
  // v70: tlul128_to_axi4_32bit_bridge replaces TlulToAxi4Bridge.
  // The chisel xbar now exposes 128-bit external_devices ports (CrossbarConfig
  // width=128), bypassing the buggy chisel WidthBridge entirely. This SV
  // bridge handles the 128→32 conversion in single-outstanding mode.
  // -------------------------------------------------------------------------
  tlul128_to_axi4_32bit_bridge #(
    .AXI_DATA_W (32),
    .AXI_ADDR_W (32),
    .AXI_ID_W   (4),
    .TL_AIW     (10),
    .TL_SZW     (4),
    .TL_DBW     (16)
  ) i_tlul_axi4_bridge (
    .clk_i          (clk_i),
    .rst_ni         (rst_n),
    .tl_a_valid     (tl_systolic_o.a_valid),
    .tl_a_ready     (tl_systolic_i.a_ready),
    .tl_a_opcode    (tl_systolic_o.a_opcode),
    .tl_a_param     (tl_systolic_o.a_param),
    .tl_a_size      (tl_systolic_o.a_size),
    .tl_a_source    (tl_systolic_o.a_source),
    .tl_a_address   (tl_systolic_o.a_address),
    .tl_a_mask      (tl_systolic_o.a_mask),
    .tl_a_data      (tl_systolic_o.a_data),
    .tl_d_valid     (tl_systolic_i.d_valid),
    .tl_d_ready     (tl_systolic_o.d_ready),
    .tl_d_opcode    (tl_systolic_i.d_opcode),
    .tl_d_param     (tl_systolic_i.d_param),
    .tl_d_size      (tl_systolic_i.d_size),
    .tl_d_source    (tl_systolic_i.d_source),
    .tl_d_sink      (tl_systolic_i.d_sink),
    .tl_d_data      (tl_systolic_i.d_data),
    .tl_d_error     (tl_systolic_i.d_error),
    .m_axi_awvalid  (axi_sys_awvalid),
    .m_axi_awready  (axi_sys_awready),
    .m_axi_awaddr   (axi_sys_awaddr),
    .m_axi_awid     (axi_sys_awid),
    .m_axi_awlen    (axi_sys_awlen),
    .m_axi_awsize   (axi_sys_awsize),
    .m_axi_awburst  (axi_sys_awburst),
    .m_axi_wvalid   (axi_sys_wvalid),
    .m_axi_wready   (axi_sys_wready),
    .m_axi_wdata    (axi_sys_wdata),
    .m_axi_wstrb    (axi_sys_wstrb),
    .m_axi_wlast    (axi_sys_wlast),
    .m_axi_bvalid   (axi_sys_bvalid),
    .m_axi_bready   (axi_sys_bready),
    .m_axi_bid      (axi_sys_bid),
    .m_axi_bresp    (axi_sys_bresp),
    .m_axi_arvalid  (axi_sys_arvalid),
    .m_axi_arready  (axi_sys_arready),
    .m_axi_araddr   (axi_sys_araddr),
    .m_axi_arid     (axi_sys_arid),
    .m_axi_arlen    (axi_sys_arlen),
    .m_axi_arsize   (axi_sys_arsize),
    .m_axi_arburst  (axi_sys_arburst),
    .m_axi_rvalid   (axi_sys_rvalid),
    .m_axi_rready   (axi_sys_rready),
    .m_axi_rdata    (axi_sys_rdata),
    .m_axi_rid      (axi_sys_rid),
    .m_axi_rlast    (axi_sys_rlast),
    .m_axi_rresp    (axi_sys_rresp)
  );

  // Weight SRAM Bridge (v70: tlul128_to_axi4_32bit_bridge)
  tlul128_to_axi4_32bit_bridge #(
    .AXI_DATA_W (32),
    .AXI_ADDR_W (32),
    .AXI_ID_W   (4),
    .TL_AIW     (10),
    .TL_SZW     (4),
    .TL_DBW     (16)
  ) i_tlul_ws_bridge (
    .clk_i          (clk_i),
    .rst_ni         (rst_n),
    .tl_a_valid     (tl_ws_o.a_valid),
    .tl_a_ready     (tl_ws_i.a_ready),
    .tl_a_opcode    (tl_ws_o.a_opcode),
    .tl_a_param     (tl_ws_o.a_param),
    .tl_a_size      (tl_ws_o.a_size),
    .tl_a_source    (tl_ws_o.a_source),
    .tl_a_address   (tl_ws_o.a_address),
    .tl_a_mask      (tl_ws_o.a_mask),
    .tl_a_data      (tl_ws_o.a_data),
    .tl_d_valid     (tl_ws_i.d_valid),
    .tl_d_ready     (tl_ws_o.d_ready),
    .tl_d_opcode    (tl_ws_i.d_opcode),
    .tl_d_param     (tl_ws_i.d_param),
    .tl_d_size      (tl_ws_i.d_size),
    .tl_d_source    (tl_ws_i.d_source),
    .tl_d_sink      (tl_ws_i.d_sink),
    .tl_d_data      (tl_ws_i.d_data),
    .tl_d_error     (tl_ws_i.d_error),
    .m_axi_awvalid  (ws_axi_awvalid),
    .m_axi_awready  (ws_axi_awready),
    .m_axi_awaddr   (ws_axi_awaddr),
    .m_axi_awid     (ws_axi_awid),
    .m_axi_awlen    (ws_axi_awlen),
    .m_axi_awsize   (ws_axi_awsize),
    .m_axi_awburst  (ws_axi_awburst),
    .m_axi_wvalid   (ws_axi_wvalid),
    .m_axi_wready   (ws_axi_wready),
    .m_axi_wdata    (ws_axi_wdata),
    .m_axi_wstrb    (ws_axi_wstrb),
    .m_axi_wlast    (ws_axi_wlast),
    .m_axi_bvalid   (ws_axi_bvalid),
    .m_axi_bready   (ws_axi_bready),
    .m_axi_bid      (ws_axi_bid),
    .m_axi_bresp    (ws_axi_bresp),
    .m_axi_arvalid  (), // Write-only slave
    .m_axi_arready  (1'b1),
    .m_axi_araddr   (),
    .m_axi_arid     (),
    .m_axi_arlen    (),
    .m_axi_arsize   (),
    .m_axi_arburst  (),
    .m_axi_rvalid   (1'b0),
    .m_axi_rready   (),
    .m_axi_rdata    ('0),
    .m_axi_rid      ('0),
    .m_axi_rlast    (1'b0),
    .m_axi_rresp    (2'b0)
  );

  // Ifmap SRAM Bridge (v70: tlul128_to_axi4_32bit_bridge)
  tlul128_to_axi4_32bit_bridge #(
    .AXI_DATA_W (32),
    .AXI_ADDR_W (32),
    .AXI_ID_W   (4),
    .TL_AIW     (10),
    .TL_SZW     (4),
    .TL_DBW     (16)
  ) i_tlul_if_bridge (
    .clk_i          (clk_i),
    .rst_ni         (rst_n),
    .tl_a_valid     (tl_if_o.a_valid),
    .tl_a_ready     (tl_if_i.a_ready),
    .tl_a_opcode    (tl_if_o.a_opcode),
    .tl_a_param     (tl_if_o.a_param),
    .tl_a_size      (tl_if_o.a_size),
    .tl_a_source    (tl_if_o.a_source),
    .tl_a_address   (tl_if_o.a_address),
    .tl_a_mask      (tl_if_o.a_mask),
    .tl_a_data      (tl_if_o.a_data),
    .tl_d_valid     (tl_if_i.d_valid),
    .tl_d_ready     (tl_if_o.d_ready),
    .tl_d_opcode    (tl_if_i.d_opcode),
    .tl_d_param     (tl_if_i.d_param),
    .tl_d_size      (tl_if_i.d_size),
    .tl_d_source    (tl_if_i.d_source),
    .tl_d_sink      (tl_if_i.d_sink),
    .tl_d_data      (tl_if_i.d_data),
    .tl_d_error     (tl_if_i.d_error),
    .m_axi_awvalid  (if_axi_awvalid),
    .m_axi_awready  (if_axi_awready),
    .m_axi_awaddr   (if_axi_awaddr),
    .m_axi_awid     (if_axi_awid),
    .m_axi_awlen    (if_axi_awlen),
    .m_axi_awsize   (if_axi_awsize),
    .m_axi_awburst  (if_axi_awburst),
    .m_axi_wvalid   (if_axi_wvalid),
    .m_axi_wready   (if_axi_wready),
    .m_axi_wdata    (if_axi_wdata),
    .m_axi_wstrb    (if_axi_wstrb),
    .m_axi_wlast    (if_axi_wlast),
    .m_axi_bvalid   (if_axi_bvalid),
    .m_axi_bready   (if_axi_bready),
    .m_axi_bid      (if_axi_bid),
    .m_axi_bresp    (if_axi_bresp),
    .m_axi_arvalid  (),
    .m_axi_arready  (1'b1),
    .m_axi_araddr   (),
    .m_axi_arid     (),
    .m_axi_arlen    (),
    .m_axi_arsize   (),
    .m_axi_arburst  (),
    .m_axi_rvalid   (1'b0),
    .m_axi_rready   (),
    .m_axi_rdata    ('0),
    .m_axi_rid      ('0),
    .m_axi_rlast    (1'b0),
    .m_axi_rresp    (2'b0)
  );

  // Output SRAM Bridge (v70: tlul128_to_axi4_32bit_bridge)
  tlul128_to_axi4_32bit_bridge #(
    .AXI_DATA_W (32),
    .AXI_ADDR_W (32),
    .AXI_ID_W   (4),
    .TL_AIW     (10),
    .TL_SZW     (4),
    .TL_DBW     (16)
  ) i_tlul_os_bridge (
    .clk_i          (clk_i),
    .rst_ni         (rst_n),
    .tl_a_valid     (tl_os_o.a_valid),
    .tl_a_ready     (tl_os_i.a_ready),
    .tl_a_opcode    (tl_os_o.a_opcode),
    .tl_a_param     (tl_os_o.a_param),
    .tl_a_size      (tl_os_o.a_size),
    .tl_a_source    (tl_os_o.a_source),
    .tl_a_address   (tl_os_o.a_address),
    .tl_a_mask      (tl_os_o.a_mask),
    .tl_a_data      (tl_os_o.a_data),
    .tl_d_valid     (tl_os_i.d_valid),
    .tl_d_ready     (tl_os_o.d_ready),
    .tl_d_opcode    (tl_os_i.d_opcode),
    .tl_d_param     (tl_os_i.d_param),
    .tl_d_size      (tl_os_i.d_size),
    .tl_d_source    (tl_os_i.d_source),
    .tl_d_sink      (tl_os_i.d_sink),
    .tl_d_data      (tl_os_i.d_data),
    .tl_d_error     (tl_os_i.d_error),
    .m_axi_awvalid  (), // Read-only slave
    .m_axi_awready  (1'b1),
    .m_axi_awaddr   (),
    .m_axi_awid     (),
    .m_axi_awlen    (),
    .m_axi_awsize   (),
    .m_axi_awburst  (),
    .m_axi_wvalid   (),
    .m_axi_wready   (1'b1),
    .m_axi_wdata    (),
    .m_axi_wstrb    (),
    .m_axi_wlast    (),
    .m_axi_bvalid   (1'b0),
    .m_axi_bready   (),
    .m_axi_bid      ('0),
    .m_axi_bresp    (2'b0),
    .m_axi_arvalid  (os_axi_arvalid),
    .m_axi_arready  (os_axi_arready),
    .m_axi_araddr   (os_axi_araddr),
    .m_axi_arid     (os_axi_arid),
    .m_axi_arlen    (os_axi_arlen),
    .m_axi_arsize   (os_axi_arsize),
    .m_axi_arburst  (os_axi_arburst),
    .m_axi_rvalid   (os_axi_rvalid),
    .m_axi_rready   (os_axi_rready),
    .m_axi_rdata    (os_axi_rdata),
    .m_axi_rid      (os_axi_rid),
    .m_axi_rlast    (os_axi_rlast),
    .m_axi_rresp    (os_axi_rresp)
  );

  // -------------------------------------------------------------------------
  // v74: DDR4 Bridge — 128-bit TLUL → 256-bit AXI4 single-outstanding.
  // Drives the top-level io_ddr4_axi_* AXI master ports directly. Replaces
  // the chisel-internal TlulWidthBridge+TLUL2Axi conversion that hung DMA
  // and sustained CPU reads from PS DDR4 (see project_v73_dma_ddr4_bug_localized
  // memory note). Same single-outstanding pattern as the 4 systolic-family
  // bridges above; differs in AXI data width (256 vs 32) — one AXI beat per
  // TLUL transaction since AXI is wider than TLUL.
  // -------------------------------------------------------------------------
  // Optional AXI signals not driven by the bridge — tie to safe defaults so
  // the top-level io_ddr4_axi_* AXI4 master interface is fully driven.
  //
  // v83: ARCACHE/AWCACHE changed from 4'b0000 (Device-NoBuffer) to 4'b0011
  // (Normal Non-cacheable Bufferable). HPC0_FPD is a cache-coherent port via
  // CCI-400; Device-NoBuffer forces strict-ordered slow-path that can deadlock
  // under low NUM_READ_OUTSTANDING and combined with single-outstanding master.
  // Confirmed via multi-layer ILA (v82) that all three layers — DmaEngine,
  // 256bit_bridge, SmartConnect — are frozen waiting for HPC0's m_axi_rvalid
  // that never comes. See doc/H3_BD_AUDIT_2026-05-25.md and
  // memory/project_v82_proves_hpc0_bug.md.
  assign io_ddr4_axi_aw_bits_prot   = 3'b000;
  assign io_ddr4_axi_aw_bits_lock   = 1'b0;
  assign io_ddr4_axi_aw_bits_cache  = 4'b0011;   // v83: was 4'b0000
  assign io_ddr4_axi_aw_bits_qos    = 4'b0000;
  assign io_ddr4_axi_aw_bits_region = 4'b0000;
  assign io_ddr4_axi_ar_bits_prot   = 3'b000;
  assign io_ddr4_axi_ar_bits_lock   = 1'b0;
  assign io_ddr4_axi_ar_bits_cache  = 4'b0011;   // v83: was 4'b0000
  assign io_ddr4_axi_ar_bits_qos    = 4'b0000;
  assign io_ddr4_axi_ar_bits_region = 4'b0000;

  // 4-bit AXI ID from the bridge; lpu_soc.sv io_ddr4_axi_*_bits_id is
  // 1-bit. Bridge ties internal id to 0, so we drive the 1-bit port with bit[0].
  logic [3:0] ddr4_axi_awid_4b, ddr4_axi_arid_4b;
  logic [3:0] ddr4_axi_bid_4b,  ddr4_axi_rid_4b;
  assign io_ddr4_axi_aw_bits_id = ddr4_axi_awid_4b[0];
  assign io_ddr4_axi_ar_bits_id = ddr4_axi_arid_4b[0];
  assign ddr4_axi_bid_4b = {3'b000, io_ddr4_axi_b_bits_id};
  assign ddr4_axi_rid_4b = {3'b000, io_ddr4_axi_r_bits_id};

  // Bridge -> ddr4_axi_mux M0 AXI signals (declared before first use; xsim rejects use-before-declaration)
  // M0: bridge full AXI
  logic        brg_awvalid, brg_awready, brg_wvalid, brg_wready, brg_wlast;
  logic        brg_bvalid,  brg_bready,  brg_arvalid, brg_arready;
  logic        brg_rvalid,  brg_rready,  brg_rlast;
  logic [3:0]  brg_awid, brg_bid, brg_arid, brg_rid;
  logic [31:0] brg_awaddr, brg_araddr;
  logic [7:0]  brg_awlen, brg_arlen;
  logic [2:0]  brg_awsize, brg_arsize;
  logic [1:0]  brg_awburst, brg_arburst, brg_bresp, brg_rresp;
  logic [255:0] brg_wdata, brg_rdata;
  logic [31:0] brg_wstrb;

  tlul128_to_axi4_256bit_bridge #(
    .AXI_DATA_W (256),
    .AXI_ADDR_W (32),
    .AXI_ID_W   (4),
    .TL_AIW     (10),
    .TL_SZW     (4),
    .TL_DBW     (16)
  ) i_tlul_ddr4_bridge (
    .clk_i          (clk_i),
    .rst_ni         (rst_n),
    .tl_a_valid     (tl_ddr4_o.a_valid),
    .tl_a_ready     (tl_ddr4_i.a_ready),
    .tl_a_opcode    (tl_ddr4_o.a_opcode),
    .tl_a_param     (tl_ddr4_o.a_param),
    .tl_a_size      (tl_ddr4_o.a_size),
    .tl_a_source    (tl_ddr4_o.a_source),
    .tl_a_address   (tl_ddr4_o.a_address),
    .tl_a_mask      (tl_ddr4_o.a_mask),
    .tl_a_data      (tl_ddr4_o.a_data),
    .tl_d_valid     (tl_ddr4_i.d_valid),
    .tl_d_ready     (tl_ddr4_o.d_ready),
    .tl_d_opcode    (tl_ddr4_i.d_opcode),
    .tl_d_param     (tl_ddr4_i.d_param),
    .tl_d_size      (tl_ddr4_i.d_size),
    .tl_d_source    (tl_ddr4_i.d_source),
    .tl_d_sink      (tl_ddr4_i.d_sink),
    .tl_d_data      (tl_ddr4_i.d_data),
    .tl_d_error     (tl_ddr4_i.d_error),
    // R6: bridge AXI master -> ddr4_axi_mux M0 (was direct to io_ddr4_axi).
    .m_axi_awvalid  (brg_awvalid),
    .m_axi_awready  (brg_awready),
    .m_axi_awaddr   (brg_awaddr),
    .m_axi_awid     (brg_awid),
    .m_axi_awlen    (brg_awlen),
    .m_axi_awsize   (brg_awsize),
    .m_axi_awburst  (brg_awburst),
    .m_axi_wvalid   (brg_wvalid),
    .m_axi_wready   (brg_wready),
    .m_axi_wdata    (brg_wdata),
    .m_axi_wstrb    (brg_wstrb),
    .m_axi_wlast    (brg_wlast),
    .m_axi_bvalid   (brg_bvalid),
    .m_axi_bready   (brg_bready),
    .m_axi_bid      (brg_bid),
    .m_axi_bresp    (brg_bresp),
    .m_axi_arvalid  (brg_arvalid),
    .m_axi_arready  (brg_arready),
    .m_axi_araddr   (brg_araddr),
    .m_axi_arid     (brg_arid),
    .m_axi_arlen    (brg_arlen),
    .m_axi_arsize   (brg_arsize),
    .m_axi_arburst  (brg_arburst),
    .m_axi_rvalid   (brg_rvalid),
    .m_axi_rready   (brg_rready),
    .m_axi_rdata    (brg_rdata),
    .m_axi_rid      (brg_rid),
    .m_axi_rlast    (brg_rlast),
    .m_axi_rresp    (brg_rresp)
  );

  // -------------------------------------------------------------------------
  // R6: ddr4_axi_mux — share io_ddr4_axi between the bridge (M0) and the
  // systolic wrapper's weight_stream_engine (M1, read-only).  sel = str_busy.
  // -------------------------------------------------------------------------
  // M1: streamer read-only AXI (from AXISystolicWrapper str_* ports)
  logic        str_arvalid, str_arready, str_rvalid, str_rready, str_rlast;
  logic [3:0]  str_arid;
  logic [31:0] str_araddr;
  logic [7:0]  str_arlen;
  logic [2:0]  str_arsize;
  logic [1:0]  str_arburst, str_rresp;
  logic [255:0] str_rdata;
  logic        str_busy;

  ddr4_axi_mux #(
    .AXI_ADDR_W (32), .AXI_DATA_W (256), .AXI_ID_W (4)
  ) i_ddr4_mux (
    .clk (clk_i), .rst (~rst_n),
    .sel_stream (str_busy),
    // M0 = bridge
    .m0_awid (brg_awid), .m0_awaddr (brg_awaddr), .m0_awlen (brg_awlen),
    .m0_awsize (brg_awsize), .m0_awburst (brg_awburst),
    .m0_awvalid (brg_awvalid), .m0_awready (brg_awready),
    .m0_wdata (brg_wdata), .m0_wstrb (brg_wstrb), .m0_wlast (brg_wlast),
    .m0_wvalid (brg_wvalid), .m0_wready (brg_wready),
    .m0_bid (brg_bid), .m0_bresp (brg_bresp), .m0_bvalid (brg_bvalid), .m0_bready (brg_bready),
    .m0_arid (brg_arid), .m0_araddr (brg_araddr), .m0_arlen (brg_arlen),
    .m0_arsize (brg_arsize), .m0_arburst (brg_arburst),
    .m0_arvalid (brg_arvalid), .m0_arready (brg_arready),
    .m0_rid (brg_rid), .m0_rdata (brg_rdata), .m0_rresp (brg_rresp),
    .m0_rlast (brg_rlast), .m0_rvalid (brg_rvalid), .m0_rready (brg_rready),
    // M1 = streamer (read-only)
    .m1_arid (str_arid), .m1_araddr (str_araddr), .m1_arlen (str_arlen),
    .m1_arsize (str_arsize), .m1_arburst (str_arburst),
    .m1_arvalid (str_arvalid), .m1_arready (str_arready),
    .m1_rdata (str_rdata), .m1_rresp (str_rresp),
    .m1_rlast (str_rlast), .m1_rvalid (str_rvalid), .m1_rready (str_rready),
    // S = io_ddr4_axi (prot/lock/cache/qos/region stay as constants above;
    //     id adapters ddr4_axi_*id_4b unchanged)
    .s_awid (ddr4_axi_awid_4b), .s_awaddr (io_ddr4_axi_aw_bits_addr),
    .s_awlen (io_ddr4_axi_aw_bits_len), .s_awsize (io_ddr4_axi_aw_bits_size),
    .s_awburst (io_ddr4_axi_aw_bits_burst),
    .s_awvalid (io_ddr4_axi_aw_valid), .s_awready (io_ddr4_axi_aw_ready),
    .s_wdata (io_ddr4_axi_w_bits_data), .s_wstrb (io_ddr4_axi_w_bits_strb),
    .s_wlast (io_ddr4_axi_w_bits_last),
    .s_wvalid (io_ddr4_axi_w_valid), .s_wready (io_ddr4_axi_w_ready),
    .s_bid (ddr4_axi_bid_4b), .s_bresp (io_ddr4_axi_b_bits_resp),
    .s_bvalid (io_ddr4_axi_b_valid), .s_bready (io_ddr4_axi_b_ready),
    .s_arid (ddr4_axi_arid_4b), .s_araddr (io_ddr4_axi_ar_bits_addr),
    .s_arlen (io_ddr4_axi_ar_bits_len), .s_arsize (io_ddr4_axi_ar_bits_size),
    .s_arburst (io_ddr4_axi_ar_bits_burst),
    .s_arvalid (io_ddr4_axi_ar_valid), .s_arready (io_ddr4_axi_ar_ready),
    .s_rid (ddr4_axi_rid_4b), .s_rdata (io_ddr4_axi_r_bits_data),
    .s_rresp (io_ddr4_axi_r_bits_resp), .s_rlast (io_ddr4_axi_r_bits_last),
    .s_rvalid (io_ddr4_axi_r_valid), .s_rready (io_ddr4_axi_r_ready)
  );

  // -------------------------------------------------------------------------
  // [Beta] - Hephaestus (v108_beta_hephaestus): axi_sys_{bid,bresp,rid,rresp,rlast}
  // are driven by i_axi_sys_demux (routing Branch 0 -> i_fsa_sequencer -> i_fsa
  // and Branch 1 -> i_fsa_epilogue).
  // -------------------------------------------------------------------------

  // -------------------------------------------------------------------------
  // Safe tie-off for legacy SRAM apertures (0x31M, 0x32M, 0x33M) to avoid bus hang
  // -------------------------------------------------------------------------
  assign ws_axi_awready = 1'b1;
  assign ws_axi_wready  = 1'b1;
  assign ws_axi_bvalid  = ws_axi_wvalid & ws_axi_wlast;
  assign ws_axi_bid     = ws_axi_awid;
  assign ws_axi_bresp   = 2'b00;

  assign if_axi_awready = 1'b1;
  assign if_axi_wready  = 1'b1;
  assign if_axi_bvalid  = if_axi_wvalid & if_axi_wlast;
  assign if_axi_bid     = if_axi_awid;
  assign if_axi_bresp   = 2'b00;

  assign os_axi_arready = 1'b1;
  assign os_axi_rvalid  = os_axi_arvalid;
  assign os_axi_rdata   = 32'h0;
  assign os_axi_rid     = os_axi_arid;
  assign os_axi_rlast   = 1'b1;
  assign os_axi_rresp   = 2'b00;

  // -------------------------------------------------------------------------
  // Dedicated DDR4 streamer is retired; keep DDR4 path exclusively for CPU/DMA
  // -------------------------------------------------------------------------
  assign str_busy       = 1'b0;
  assign str_arid       = '0;
  assign str_araddr     = '0;
  assign str_arlen      = '0;
  assign str_arsize     = '0;
  assign str_arburst    = '0;
  assign str_arvalid    = 1'b0;
  assign str_rready     = 1'b0;

  // -------------------------------------------------------------------------
  // AXI4FSA DMA -> real memory.
  // The four bare AXI4 DMA channels of AXI4FSA go through fsa_axi_adapter (one
  // 32-bit AXI4 master) and axi4_arb2 (shared with the PS debug window) into the
  // Chisel subsystem's `debug_host` port, which reaches SRAM (0x2000_0000),
  // DDR4 (0xC000_0000) and every other device on the crossbar.  Replaces the
  // previous mock responder that returned a counter pattern and dropped writes.
  // -------------------------------------------------------------------------
  logic [7:0]         fsa_dma_arvalid, fsa_dma_arready;
  logic [7:0][31:0]   fsa_dma_araddr;
  logic [7:0][7:0]    fsa_dma_arlen;
  logic [7:0]         fsa_dma_rvalid,  fsa_dma_rready;
  logic [7:0][63:0]   fsa_dma_rdata;   // 64-bit (matches AXI4FSA auto_dma_out_0..7)
  logic [7:0]         fsa_dma_rlast;
  logic [7:0]         fsa_dma_awvalid, fsa_dma_awready;
  logic [7:0][31:0]   fsa_dma_awaddr;
  logic [7:0][7:0]    fsa_dma_awlen;
  logic [7:0]         fsa_dma_wvalid,  fsa_dma_wready;
  logic [7:0][63:0]   fsa_dma_wdata;   // 64-bit (matches AXI4FSA auto_dma_out_0..7)
  logic [7:0]         fsa_dma_wlast;
  logic               fsa_irq_raw;
  logic               fsa_wr_busy;

  // [Beta] - Hephaestus: fsa_wide_dma (Port 0, high prio) + fsa_epilogue (Port 1)
  //   -> i_fsa_sram_arb (axi4_arb2_128) -> Chisel `fsa_sram` (128-bit AXI4)
  logic         fsa_sram_awvalid, fsa_sram_awready, fsa_sram_wvalid, fsa_sram_wready, fsa_sram_wlast, fsa_sram_bvalid, fsa_sram_bready;
  logic         fsa_sram_arvalid, fsa_sram_arready, fsa_sram_rvalid, fsa_sram_rready, fsa_sram_rlast;
  logic [3:0]   fsa_sram_awid, fsa_sram_bid, fsa_sram_arid, fsa_sram_rid;
  logic [31:0]  fsa_sram_awaddr, fsa_sram_araddr;
  logic [7:0]   fsa_sram_awlen, fsa_sram_arlen;
  logic [2:0]   fsa_sram_awsize, fsa_sram_arsize;
  logic [1:0]   fsa_sram_awburst, fsa_sram_arburst, fsa_sram_bresp, fsa_sram_rresp;
  logic [127:0] fsa_sram_wdata, fsa_sram_rdata;
  logic [15:0]  fsa_sram_wstrb;

  logic         wdma_sram_awvalid, wdma_sram_awready, wdma_sram_wvalid, wdma_sram_wready, wdma_sram_wlast, wdma_sram_bvalid, wdma_sram_bready;
  logic         wdma_sram_arvalid, wdma_sram_arready, wdma_sram_rvalid, wdma_sram_rready, wdma_sram_rlast;
  logic [3:0]   wdma_sram_awid, wdma_sram_bid, wdma_sram_arid, wdma_sram_rid;
  logic [31:0]  wdma_sram_awaddr, wdma_sram_araddr;
  logic [7:0]   wdma_sram_awlen, wdma_sram_arlen;
  logic [2:0]   wdma_sram_awsize, wdma_sram_arsize;
  logic [1:0]   wdma_sram_awburst, wdma_sram_arburst, wdma_sram_bresp, wdma_sram_rresp;
  logic [127:0] wdma_sram_wdata, wdma_sram_rdata;
  logic [15:0]  wdma_sram_wstrb;

  logic         epi_sram_awvalid, epi_sram_awready, epi_sram_wvalid, epi_sram_wready, epi_sram_wlast, epi_sram_bvalid, epi_sram_bready;
  logic         epi_sram_arvalid, epi_sram_arready, epi_sram_rvalid, epi_sram_rready, epi_sram_rlast;
  logic [3:0]   epi_sram_awid, epi_sram_bid, epi_sram_arid, epi_sram_rid;
  logic [31:0]  epi_sram_awaddr, epi_sram_araddr;
  logic [7:0]   epi_sram_awlen, epi_sram_arlen;
  logic [2:0]   epi_sram_awsize, epi_sram_arsize;
  logic [1:0]   epi_sram_awburst, epi_sram_arburst, epi_sram_bresp, epi_sram_rresp;
  logic [127:0] epi_sram_wdata, epi_sram_rdata;
  logic [15:0]  epi_sram_wstrb;

  fsa_wide_dma i_fsa_wide_dma (
    .clk             (clk_i),
    .rst_n           (rst_n),
    .f_arvalid       (fsa_dma_arvalid),
    .f_arready       (fsa_dma_arready),
    .f_araddr        (fsa_dma_araddr),
    .f_arlen         (fsa_dma_arlen),
    .f_rvalid        (fsa_dma_rvalid),
    .f_rready        (fsa_dma_rready),
    .f_rdata         (fsa_dma_rdata),
    .f_rlast         (fsa_dma_rlast),
    .f_awvalid       (fsa_dma_awvalid),
    .f_awready       (fsa_dma_awready),
    .f_awaddr        (fsa_dma_awaddr),
    .f_awlen         (fsa_dma_awlen),
    .f_wvalid        (fsa_dma_wvalid),
    .f_wready        (fsa_dma_wready),
    .f_wdata         (fsa_dma_wdata),
    .f_wlast         (fsa_dma_wlast),
    .f_irq_i         (fsa_irq_raw),
    .f_irq_o         (systolic_irq_o),
    .wr_busy_o       (fsa_wr_busy),
    .m_ddr_awvalid   (io_fsa_ddr_awvalid),
    .m_ddr_awready   (io_fsa_ddr_awready),
    .m_ddr_awid      (io_fsa_ddr_awid),
    .m_ddr_awaddr    (io_fsa_ddr_awaddr),
    .m_ddr_awlen     (io_fsa_ddr_awlen),
    .m_ddr_awsize    (io_fsa_ddr_awsize),
    .m_ddr_awburst   (io_fsa_ddr_awburst),
    .m_ddr_wvalid    (io_fsa_ddr_wvalid),
    .m_ddr_wready    (io_fsa_ddr_wready),
    .m_ddr_wdata     (io_fsa_ddr_wdata),
    .m_ddr_wstrb     (io_fsa_ddr_wstrb),
    .m_ddr_wlast     (io_fsa_ddr_wlast),
    .m_ddr_bvalid    (io_fsa_ddr_bvalid),
    .m_ddr_bready    (io_fsa_ddr_bready),
    .m_ddr_bid       (io_fsa_ddr_bid),
    .m_ddr_bresp     (io_fsa_ddr_bresp),
    .m_ddr_arvalid   (io_fsa_ddr_arvalid),
    .m_ddr_arready   (io_fsa_ddr_arready),
    .m_ddr_arid      (io_fsa_ddr_arid),
    .m_ddr_araddr    (io_fsa_ddr_araddr),
    .m_ddr_arlen     (io_fsa_ddr_arlen),
    .m_ddr_arsize    (io_fsa_ddr_arsize),
    .m_ddr_arburst   (io_fsa_ddr_arburst),
    .m_ddr_rvalid    (io_fsa_ddr_rvalid),
    .m_ddr_rready    (io_fsa_ddr_rready),
    .m_ddr_rid       (io_fsa_ddr_rid),
    .m_ddr_rdata     (io_fsa_ddr_rdata),
    .m_ddr_rresp     (io_fsa_ddr_rresp),
    .m_ddr_rlast     (io_fsa_ddr_rlast),
    .m_sram_awvalid  (wdma_sram_awvalid),
    .m_sram_awready  (wdma_sram_awready),
    .m_sram_awid     (wdma_sram_awid),
    .m_sram_awaddr   (wdma_sram_awaddr),
    .m_sram_awlen    (wdma_sram_awlen),
    .m_sram_awsize   (wdma_sram_awsize),
    .m_sram_awburst  (wdma_sram_awburst),
    .m_sram_wvalid   (wdma_sram_wvalid),
    .m_sram_wready   (wdma_sram_wready),
    .m_sram_wdata    (wdma_sram_wdata),
    .m_sram_wstrb    (wdma_sram_wstrb),
    .m_sram_wlast    (wdma_sram_wlast),
    .m_sram_bvalid   (wdma_sram_bvalid),
    .m_sram_bready   (wdma_sram_bready),
    .m_sram_bid      (wdma_sram_bid),
    .m_sram_bresp    (wdma_sram_bresp),
    .m_sram_arvalid  (wdma_sram_arvalid),
    .m_sram_arready  (wdma_sram_arready),
    .m_sram_arid     (wdma_sram_arid),
    .m_sram_araddr   (wdma_sram_araddr),
    .m_sram_arlen    (wdma_sram_arlen),
    .m_sram_arsize   (wdma_sram_arsize),
    .m_sram_arburst  (wdma_sram_arburst),
    .m_sram_rvalid   (wdma_sram_rvalid),
    .m_sram_rready   (wdma_sram_rready),
    .m_sram_rid      (wdma_sram_rid),
    .m_sram_rdata    (wdma_sram_rdata),
    .m_sram_rresp    (wdma_sram_rresp),
    .m_sram_rlast    (wdma_sram_rlast)
  );

  // [Beta] - Hephaestus: 128-bit SRAM Arbiter (Port 0: wide_dma high prio, Port 1: epilogue)
  axi4_arb2_128 #(
    .ADDR_W         (32),
    .DATA_W         (128),
    .ID_W           (4),
    .M0_BURST_QUOTA (8)
  ) i_fsa_sram_arb (
    .clk_i      (clk_i),
    .rst_ni     (rst_n),
    // Master 0: i_fsa_wide_dma (HIGH PRIORITY)
    .m0_awvalid (wdma_sram_awvalid),
    .m0_awready (wdma_sram_awready),
    .m0_awaddr  (wdma_sram_awaddr),
    .m0_awid    (wdma_sram_awid),
    .m0_awlen   (wdma_sram_awlen),
    .m0_awsize  (wdma_sram_awsize),
    .m0_awburst (wdma_sram_awburst),
    .m0_wvalid  (wdma_sram_wvalid),
    .m0_wready  (wdma_sram_wready),
    .m0_wdata   (wdma_sram_wdata),
    .m0_wstrb   (wdma_sram_wstrb),
    .m0_wlast   (wdma_sram_wlast),
    .m0_bvalid  (wdma_sram_bvalid),
    .m0_bready  (wdma_sram_bready),
    .m0_bid     (wdma_sram_bid),
    .m0_bresp   (wdma_sram_bresp),
    .m0_arvalid (wdma_sram_arvalid),
    .m0_arready (wdma_sram_arready),
    .m0_araddr  (wdma_sram_araddr),
    .m0_arid    (wdma_sram_arid),
    .m0_arlen   (wdma_sram_arlen),
    .m0_arsize  (wdma_sram_arsize),
    .m0_arburst (wdma_sram_arburst),
    .m0_rvalid  (wdma_sram_rvalid),
    .m0_rready  (wdma_sram_rready),
    .m0_rdata   (wdma_sram_rdata),
    .m0_rid     (wdma_sram_rid),
    .m0_rresp   (wdma_sram_rresp),
    .m0_rlast   (wdma_sram_rlast),
    // Master 1: i_fsa_epilogue (burst <= 8 beats)
    .m1_awvalid (epi_sram_awvalid),
    .m1_awready (epi_sram_awready),
    .m1_awaddr  (epi_sram_awaddr),
    .m1_awid    (epi_sram_awid),
    .m1_awlen   (epi_sram_awlen),
    .m1_awsize  (epi_sram_awsize),
    .m1_awburst (epi_sram_awburst),
    .m1_wvalid  (epi_sram_wvalid),
    .m1_wready  (epi_sram_wready),
    .m1_wdata   (epi_sram_wdata),
    .m1_wstrb   (epi_sram_wstrb),
    .m1_wlast   (epi_sram_wlast),
    .m1_bvalid  (epi_sram_bvalid),
    .m1_bready  (epi_sram_bready),
    .m1_bid     (epi_sram_bid),
    .m1_bresp   (epi_sram_bresp),
    .m1_arvalid (epi_sram_arvalid),
    .m1_arready (epi_sram_arready),
    .m1_araddr  (epi_sram_araddr),
    .m1_arid    (epi_sram_arid),
    .m1_arlen   (epi_sram_arlen),
    .m1_arsize  (epi_sram_arsize),
    .m1_arburst (epi_sram_arburst),
    .m1_rvalid  (epi_sram_rvalid),
    .m1_rready  (epi_sram_rready),
    .m1_rdata   (epi_sram_rdata),
    .m1_rid     (epi_sram_rid),
    .m1_rresp   (epi_sram_rresp),
    .m1_rlast   (epi_sram_rlast),
    // Slave: i_chisel_subsystem.io_fsa_sram_axi_*
    .s_awvalid  (fsa_sram_awvalid),
    .s_awready  (fsa_sram_awready),
    .s_awaddr   (fsa_sram_awaddr),
    .s_awid     (fsa_sram_awid),
    .s_awlen    (fsa_sram_awlen),
    .s_awsize   (fsa_sram_awsize),
    .s_awburst  (fsa_sram_awburst),
    .s_wvalid   (fsa_sram_wvalid),
    .s_wready   (fsa_sram_wready),
    .s_wdata    (fsa_sram_wdata),
    .s_wstrb    (fsa_sram_wstrb),
    .s_wlast    (fsa_sram_wlast),
    .s_bvalid   (fsa_sram_bvalid),
    .s_bready   (fsa_sram_bready),
    .s_bid      (fsa_sram_bid),
    .s_bresp    (fsa_sram_bresp),
    .s_arvalid  (fsa_sram_arvalid),
    .s_arready  (fsa_sram_arready),
    .s_araddr   (fsa_sram_araddr),
    .s_arid     (fsa_sram_arid),
    .s_arlen    (fsa_sram_arlen),
    .s_arsize   (fsa_sram_arsize),
    .s_arburst  (fsa_sram_arburst),
    .s_rvalid   (fsa_sram_rvalid),
    .s_rready   (fsa_sram_rready),
    .s_rdata    (fsa_sram_rdata),
    .s_rid      (fsa_sram_rid),
    .s_rresp    (fsa_sram_rresp),
    .s_rlast    (fsa_sram_rlast)
  );

  // -------------------------------------------------------------------------
  // [Beta] - Hephaestus: AXI4 32-bit MMIO Demux BEFORE i_fsa_sequencer
  //   0x3000_0000..0x3000_00FF -> Branch 0: i_fsa_sequencer -> AXI4FSA i_fsa
  //   0x3000_0100..0x3000_02FF & 0x3000_1000..0x3000_1FFF -> Branch 1: i_fsa_epilogue
  // -------------------------------------------------------------------------
  logic        seq_axi_awvalid, seq_axi_awready;
  logic [31:0] seq_axi_awaddr;
  logic [3:0]  seq_axi_awid;
  logic [7:0]  seq_axi_awlen;
  logic [2:0]  seq_axi_awsize;
  logic [1:0]  seq_axi_awburst;
  logic        seq_axi_wvalid,  seq_axi_wready;
  logic [31:0] seq_axi_wdata;
  logic [3:0]  seq_axi_wstrb;
  logic        seq_axi_wlast;
  logic        seq_axi_bvalid,  seq_axi_bready;
  logic [3:0]  seq_axi_bid;
  logic [1:0]  seq_axi_bresp;
  logic        seq_axi_arvalid, seq_axi_arready;
  logic [31:0] seq_axi_araddr;
  logic [3:0]  seq_axi_arid;
  logic [7:0]  seq_axi_arlen;
  logic [2:0]  seq_axi_arsize;
  logic [1:0]  seq_axi_arburst;
  logic        seq_axi_rvalid,  seq_axi_rready;
  logic [31:0] seq_axi_rdata;
  logic [3:0]  seq_axi_rid;
  logic [1:0]  seq_axi_rresp;
  logic        seq_axi_rlast;

  logic        epi_axi_awvalid, epi_axi_awready;
  logic [31:0] epi_axi_awaddr;
  logic [3:0]  epi_axi_awid;
  logic [7:0]  epi_axi_awlen;
  logic [2:0]  epi_axi_awsize;
  logic [1:0]  epi_axi_awburst;
  logic        epi_axi_wvalid,  epi_axi_wready;
  logic [31:0] epi_axi_wdata;
  logic [3:0]  epi_axi_wstrb;
  logic        epi_axi_wlast;
  logic        epi_axi_bvalid,  epi_axi_bready;
  logic [3:0]  epi_axi_bid;
  logic [1:0]  epi_axi_bresp;
  logic        epi_axi_arvalid, epi_axi_arready;
  logic [31:0] epi_axi_araddr;
  logic [3:0]  epi_axi_arid;
  logic [7:0]  epi_axi_arlen;
  logic [2:0]  epi_axi_arsize;
  logic [1:0]  epi_axi_arburst;
  logic        epi_axi_rvalid,  epi_axi_rready;
  logic [31:0] epi_axi_rdata;
  logic [3:0]  epi_axi_rid;
  logic [1:0]  epi_axi_rresp;
  logic        epi_axi_rlast;

  axi_sys_demux i_axi_sys_demux (
    .clk_i           (clk_i),
    .rst_ni          (rst_n),
    // Upstream from i_tlul_axi4_bridge
    .s_axi_awvalid   (axi_sys_awvalid),
    .s_axi_awready   (axi_sys_awready),
    .s_axi_awaddr    (axi_sys_awaddr),
    .s_axi_awid      (axi_sys_awid),
    .s_axi_awlen     (axi_sys_awlen),
    .s_axi_awsize    (axi_sys_awsize),
    .s_axi_awburst   (axi_sys_awburst),
    .s_axi_wvalid    (axi_sys_wvalid),
    .s_axi_wready    (axi_sys_wready),
    .s_axi_wdata     (axi_sys_wdata),
    .s_axi_wstrb     (axi_sys_wstrb),
    .s_axi_wlast     (axi_sys_wlast),
    .s_axi_bvalid    (axi_sys_bvalid),
    .s_axi_bready    (axi_sys_bready),
    .s_axi_bid       (axi_sys_bid),
    .s_axi_bresp     (axi_sys_bresp),
    .s_axi_arvalid   (axi_sys_arvalid),
    .s_axi_arready   (axi_sys_arready),
    .s_axi_araddr    (axi_sys_araddr),
    .s_axi_arid      (axi_sys_arid),
    .s_axi_arlen     (axi_sys_arlen),
    .s_axi_arsize    (axi_sys_arsize),
    .s_axi_arburst   (axi_sys_arburst),
    .s_axi_rvalid    (axi_sys_rvalid),
    .s_axi_rready    (axi_sys_rready),
    .s_axi_rdata     (axi_sys_rdata),
    .s_axi_rid       (axi_sys_rid),
    .s_axi_rresp     (axi_sys_rresp),
    .s_axi_rlast     (axi_sys_rlast),
    // Branch 0 -> i_fsa_sequencer
    .m0_axi_awvalid  (seq_axi_awvalid),
    .m0_axi_awready  (seq_axi_awready),
    .m0_axi_awaddr   (seq_axi_awaddr),
    .m0_axi_awid     (seq_axi_awid),
    .m0_axi_awlen    (seq_axi_awlen),
    .m0_axi_awsize   (seq_axi_awsize),
    .m0_axi_awburst  (seq_axi_awburst),
    .m0_axi_wvalid   (seq_axi_wvalid),
    .m0_axi_wready   (seq_axi_wready),
    .m0_axi_wdata    (seq_axi_wdata),
    .m0_axi_wstrb    (seq_axi_wstrb),
    .m0_axi_wlast    (seq_axi_wlast),
    .m0_axi_bvalid   (seq_axi_bvalid),
    .m0_axi_bready   (seq_axi_bready),
    .m0_axi_bid      (seq_axi_bid),
    .m0_axi_bresp    (seq_axi_bresp),
    .m0_axi_arvalid  (seq_axi_arvalid),
    .m0_axi_arready  (seq_axi_arready),
    .m0_axi_araddr   (seq_axi_araddr),
    .m0_axi_arid     (seq_axi_arid),
    .m0_axi_arlen    (seq_axi_arlen),
    .m0_axi_arsize   (seq_axi_arsize),
    .m0_axi_arburst  (seq_axi_arburst),
    .m0_axi_rvalid   (seq_axi_rvalid),
    .m0_axi_rready   (seq_axi_rready),
    .m0_axi_rdata    (seq_axi_rdata),
    .m0_axi_rid      (seq_axi_rid),
    .m0_axi_rresp    (seq_axi_rresp),
    .m0_axi_rlast    (seq_axi_rlast),
    // Branch 1 -> i_fsa_epilogue
    .m1_axi_awvalid  (epi_axi_awvalid),
    .m1_axi_awready  (epi_axi_awready),
    .m1_axi_awaddr   (epi_axi_awaddr),
    .m1_axi_awid     (epi_axi_awid),
    .m1_axi_awlen    (epi_axi_awlen),
    .m1_axi_awsize   (epi_axi_awsize),
    .m1_axi_awburst  (epi_axi_awburst),
    .m1_axi_wvalid   (epi_axi_wvalid),
    .m1_axi_wready   (epi_axi_wready),
    .m1_axi_wdata    (epi_axi_wdata),
    .m1_axi_wstrb    (epi_axi_wstrb),
    .m1_axi_wlast    (epi_axi_wlast),
    .m1_axi_bvalid   (epi_axi_bvalid),
    .m1_axi_bready   (epi_axi_bready),
    .m1_axi_bid      (epi_axi_bid),
    .m1_axi_bresp    (epi_axi_bresp),
    .m1_axi_arvalid  (epi_axi_arvalid),
    .m1_axi_arready  (epi_axi_arready),
    .m1_axi_araddr   (epi_axi_araddr),
    .m1_axi_arid     (epi_axi_arid),
    .m1_axi_arlen    (epi_axi_arlen),
    .m1_axi_arsize   (epi_axi_arsize),
    .m1_axi_arburst  (epi_axi_arburst),
    .m1_axi_rvalid   (epi_axi_rvalid),
    .m1_axi_rready   (epi_axi_rready),
    .m1_axi_rdata    (epi_axi_rdata),
    .m1_axi_rid      (epi_axi_rid),
    .m1_axi_rresp    (epi_axi_rresp),
    .m1_axi_rlast    (epi_axi_rlast)
  );

  // -------------------------------------------------------------------------
  // [Beta] - Hephaestus: 4-Lane FP32 Epilogue & LayerNorm Hardware Engine
  // -------------------------------------------------------------------------
  fsa_epilogue_engine i_fsa_epilogue (
    .clk_i          (clk_i),
    .rst_ni         (rst_n),
    // Control CSR Slave (0x3000_0100..0x3000_02FF + 0x3000_1000..0x3000_1FFF)
    .s_axi_awvalid  (epi_axi_awvalid),
    .s_axi_awready  (epi_axi_awready),
    .s_axi_awaddr   (epi_axi_awaddr),
    .s_axi_awid     (epi_axi_awid),
    .s_axi_awlen    (epi_axi_awlen),
    .s_axi_awsize   (epi_axi_awsize),
    .s_axi_awburst  (epi_axi_awburst),
    .s_axi_wvalid   (epi_axi_wvalid),
    .s_axi_wready   (epi_axi_wready),
    .s_axi_wdata    (epi_axi_wdata),
    .s_axi_wstrb    (epi_axi_wstrb),
    .s_axi_wlast    (epi_axi_wlast),
    .s_axi_bvalid   (epi_axi_bvalid),
    .s_axi_bready   (epi_axi_bready),
    .s_axi_bid      (epi_axi_bid),
    .s_axi_bresp    (epi_axi_bresp),
    .s_axi_arvalid  (epi_axi_arvalid),
    .s_axi_arready  (epi_axi_arready),
    .s_axi_araddr   (epi_axi_araddr),
    .s_axi_arid     (epi_axi_arid),
    .s_axi_arlen    (epi_axi_arlen),
    .s_axi_arsize   (epi_axi_arsize),
    .s_axi_arburst  (epi_axi_arburst),
    .s_axi_rvalid   (epi_axi_rvalid),
    .s_axi_rready   (epi_axi_rready),
    .s_axi_rdata    (epi_axi_rdata),
    .s_axi_rid      (epi_axi_rid),
    .s_axi_rresp    (epi_axi_rresp),
    .s_axi_rlast    (epi_axi_rlast),
    // Data Plane 128-bit SRAM Master (via i_fsa_sram_arb Port 1)
    .m_sram_awvalid (epi_sram_awvalid),
    .m_sram_awready (epi_sram_awready),
    .m_sram_awaddr  (epi_sram_awaddr),
    .m_sram_awid    (epi_sram_awid),
    .m_sram_awlen   (epi_sram_awlen),
    .m_sram_awsize  (epi_sram_awsize),
    .m_sram_awburst (epi_sram_awburst),
    .m_sram_wvalid  (epi_sram_wvalid),
    .m_sram_wready  (epi_sram_wready),
    .m_sram_wdata   (epi_sram_wdata),
    .m_sram_wstrb   (epi_sram_wstrb),
    .m_sram_wlast   (epi_sram_wlast),
    .m_sram_bvalid  (epi_sram_bvalid),
    .m_sram_bready  (epi_sram_bready),
    .m_sram_bid     (epi_sram_bid),
    .m_sram_bresp   (epi_sram_bresp),
    .m_sram_arvalid (epi_sram_arvalid),
    .m_sram_arready (epi_sram_arready),
    .m_sram_araddr  (epi_sram_araddr),
    .m_sram_arid    (epi_sram_arid),
    .m_sram_arlen   (epi_sram_arlen),
    .m_sram_arsize  (epi_sram_arsize),
    .m_sram_arburst (epi_sram_arburst),
    .m_sram_rvalid  (epi_sram_rvalid),
    .m_sram_rready  (epi_sram_rready),
    .m_sram_rdata   (epi_sram_rdata),
    .m_sram_rid     (epi_sram_rid),
    .m_sram_rresp   (epi_sram_rresp),
    .m_sram_rlast   (epi_sram_rlast)
  );

  // -------------------------------------------------------------------------
  // WP1 (v107_wp1): Inline Hardware K-Tile Micro-Sequencer on FSA control bus
  //   0x00..0x30: 0-cycle passthrough to AXI4FSA (100% v106 compatible)
  //   0x34..0x48: Internal CSRs (1 word/cycle HW instruction burst emitter)
  // -------------------------------------------------------------------------
  logic        fsa_cfg_awvalid, fsa_cfg_awready;
  logic [15:0] fsa_cfg_awaddr;
  logic        fsa_cfg_awid;
  logic        fsa_cfg_wvalid,  fsa_cfg_wready;
  logic [31:0] fsa_cfg_wdata;
  logic [3:0]  fsa_cfg_wstrb;
  logic        fsa_cfg_bvalid,  fsa_cfg_bready;
  logic        fsa_cfg_arvalid, fsa_cfg_arready;
  logic [15:0] fsa_cfg_araddr;
  logic        fsa_cfg_arid;
  logic [2:0]  fsa_cfg_arsize;
  logic        fsa_cfg_rvalid,  fsa_cfg_rready;
  logic [31:0] fsa_cfg_rdata;

  fsa_ktile_sequencer i_fsa_sequencer (
    .clk_i          (clk_i),
    .rst_ni         (rst_n),

    .s_axi_awvalid  (seq_axi_awvalid),
    .s_axi_awready  (seq_axi_awready),
    .s_axi_awaddr   (seq_axi_awaddr),
    .s_axi_awid     (seq_axi_awid),
    .s_axi_awlen    (seq_axi_awlen),
    .s_axi_awsize   (seq_axi_awsize),
    .s_axi_awburst  (seq_axi_awburst),
    .s_axi_wvalid   (seq_axi_wvalid),
    .s_axi_wready   (seq_axi_wready),
    .s_axi_wdata    (seq_axi_wdata),
    .s_axi_wstrb    (seq_axi_wstrb),
    .s_axi_wlast    (seq_axi_wlast),
    .s_axi_bvalid   (seq_axi_bvalid),
    .s_axi_bready   (seq_axi_bready),
    .s_axi_bid      (seq_axi_bid),
    .s_axi_bresp    (seq_axi_bresp),
    .s_axi_arvalid  (seq_axi_arvalid),
    .s_axi_arready  (seq_axi_arready),
    .s_axi_araddr   (seq_axi_araddr),
    .s_axi_arid     (seq_axi_arid),
    .s_axi_arlen    (seq_axi_arlen),
    .s_axi_arsize   (seq_axi_arsize),
    .s_axi_arburst  (seq_axi_arburst),
    .s_axi_rvalid   (seq_axi_rvalid),
    .s_axi_rready   (seq_axi_rready),
    .s_axi_rdata    (seq_axi_rdata),
    .s_axi_rid      (seq_axi_rid),
    .s_axi_rresp    (seq_axi_rresp),
    .s_axi_rlast    (seq_axi_rlast),

    .m_axi_awvalid  (fsa_cfg_awvalid),
    .m_axi_awready  (fsa_cfg_awready),
    .m_axi_awaddr   (fsa_cfg_awaddr),
    .m_axi_awid     (fsa_cfg_awid),
    .m_axi_wvalid   (fsa_cfg_wvalid),
    .m_axi_wready   (fsa_cfg_wready),
    .m_axi_wdata    (fsa_cfg_wdata),
    .m_axi_wstrb    (fsa_cfg_wstrb),
    .m_axi_bvalid   (fsa_cfg_bvalid),
    .m_axi_bready   (fsa_cfg_bready),
    .m_axi_arvalid  (fsa_cfg_arvalid),
    .m_axi_arready  (fsa_cfg_arready),
    .m_axi_araddr   (fsa_cfg_araddr),
    .m_axi_arid     (fsa_cfg_arid),
    .m_axi_arsize   (fsa_cfg_arsize),
    .m_axi_rvalid   (fsa_cfg_rvalid),
    .m_axi_rready   (fsa_cfg_rready),
    .m_axi_rdata    (fsa_cfg_rdata)
  );

  // -------------------------------------------------------------------------
  // AXI4FSA 32x32 Dual-Mode INT8 Hardware Accelerator
  // -------------------------------------------------------------------------
  AXI4FSA i_fsa (
    .clock                         (clk_i),
    .reset                         (~rst_n),  // Active-high reset

    // Control Slave Interface (mapped to 0x30000000 via i_tlul_axi4_bridge -> i_fsa_sequencer)
    .auto_config_in_aw_ready       (fsa_cfg_awready),
    .auto_config_in_aw_valid       (fsa_cfg_awvalid),
    .auto_config_in_aw_bits_id     (fsa_cfg_awid),
    .auto_config_in_aw_bits_addr   (fsa_cfg_awaddr),
    .auto_config_in_w_ready        (fsa_cfg_wready),
    .auto_config_in_w_valid        (fsa_cfg_wvalid),
    .auto_config_in_w_bits_data    (fsa_cfg_wdata),
    .auto_config_in_w_bits_strb    (fsa_cfg_wstrb),
    .auto_config_in_b_ready        (fsa_cfg_bready),
    .auto_config_in_b_valid        (fsa_cfg_bvalid),
    .auto_config_in_ar_ready       (fsa_cfg_arready),
    .auto_config_in_ar_valid       (fsa_cfg_arvalid),
    .auto_config_in_ar_bits_id     (fsa_cfg_arid),
    .auto_config_in_ar_bits_addr   (fsa_cfg_araddr),
    .auto_config_in_ar_bits_size   (fsa_cfg_arsize),
    .auto_config_in_r_ready        (fsa_cfg_rready),
    .auto_config_in_r_valid        (fsa_cfg_rvalid),
    .auto_config_in_r_bits_data    (fsa_cfg_rdata),

    // Execution Done Interrupt -> PLIC Source 1
    .io_irq                        (fsa_irq_raw),

    // DMA Master Channels (0..3) -> fsa_axi_adapter -> axi4_arb2 -> Chisel debug_host
    .auto_dma_out_0_aw_ready       (fsa_dma_awready[0]),
    .auto_dma_out_0_aw_valid       (fsa_dma_awvalid[0]),
    .auto_dma_out_0_aw_bits_addr   (fsa_dma_awaddr[0]),
    .auto_dma_out_0_aw_bits_len    (fsa_dma_awlen[0]),
    .auto_dma_out_0_w_ready        (fsa_dma_wready[0]),
    .auto_dma_out_0_w_valid        (fsa_dma_wvalid[0]),
    .auto_dma_out_0_w_bits_data    (fsa_dma_wdata[0]),
    .auto_dma_out_0_w_bits_last    (fsa_dma_wlast[0]),
    .auto_dma_out_0_b_bits_id      (1'b0),
    .auto_dma_out_0_b_bits_resp    (2'b00),
    .auto_dma_out_0_ar_ready       (fsa_dma_arready[0]),
    .auto_dma_out_0_ar_valid       (fsa_dma_arvalid[0]),
    .auto_dma_out_0_ar_bits_addr   (fsa_dma_araddr[0]),
    .auto_dma_out_0_ar_bits_len    (fsa_dma_arlen[0]),
    .auto_dma_out_0_r_ready        (fsa_dma_rready[0]),
    .auto_dma_out_0_r_valid        (fsa_dma_rvalid[0]),
    .auto_dma_out_0_r_bits_id      (1'b0),
    .auto_dma_out_0_r_bits_data    (fsa_dma_rdata[0]),
    .auto_dma_out_0_r_bits_resp    (2'b00),
    .auto_dma_out_0_r_bits_last    (fsa_dma_rlast[0]),

    .auto_dma_out_1_aw_ready       (fsa_dma_awready[1]),
    .auto_dma_out_1_aw_valid       (fsa_dma_awvalid[1]),
    .auto_dma_out_1_aw_bits_addr   (fsa_dma_awaddr[1]),
    .auto_dma_out_1_aw_bits_len    (fsa_dma_awlen[1]),
    .auto_dma_out_1_w_ready        (fsa_dma_wready[1]),
    .auto_dma_out_1_w_valid        (fsa_dma_wvalid[1]),
    .auto_dma_out_1_w_bits_data    (fsa_dma_wdata[1]),
    .auto_dma_out_1_w_bits_last    (fsa_dma_wlast[1]),
    .auto_dma_out_1_b_bits_id      (1'b0),
    .auto_dma_out_1_b_bits_resp    (2'b00),
    .auto_dma_out_1_ar_ready       (fsa_dma_arready[1]),
    .auto_dma_out_1_ar_valid       (fsa_dma_arvalid[1]),
    .auto_dma_out_1_ar_bits_addr   (fsa_dma_araddr[1]),
    .auto_dma_out_1_ar_bits_len    (fsa_dma_arlen[1]),
    .auto_dma_out_1_r_ready        (fsa_dma_rready[1]),
    .auto_dma_out_1_r_valid        (fsa_dma_rvalid[1]),
    .auto_dma_out_1_r_bits_id      (1'b0),
    .auto_dma_out_1_r_bits_data    (fsa_dma_rdata[1]),
    .auto_dma_out_1_r_bits_resp    (2'b00),
    .auto_dma_out_1_r_bits_last    (fsa_dma_rlast[1]),

    .auto_dma_out_2_aw_ready       (fsa_dma_awready[2]),
    .auto_dma_out_2_aw_valid       (fsa_dma_awvalid[2]),
    .auto_dma_out_2_aw_bits_addr   (fsa_dma_awaddr[2]),
    .auto_dma_out_2_aw_bits_len    (fsa_dma_awlen[2]),
    .auto_dma_out_2_w_ready        (fsa_dma_wready[2]),
    .auto_dma_out_2_w_valid        (fsa_dma_wvalid[2]),
    .auto_dma_out_2_w_bits_data    (fsa_dma_wdata[2]),
    .auto_dma_out_2_w_bits_last    (fsa_dma_wlast[2]),
    .auto_dma_out_2_b_bits_id      (1'b0),
    .auto_dma_out_2_b_bits_resp    (2'b00),
    .auto_dma_out_2_ar_ready       (fsa_dma_arready[2]),
    .auto_dma_out_2_ar_valid       (fsa_dma_arvalid[2]),
    .auto_dma_out_2_ar_bits_addr   (fsa_dma_araddr[2]),
    .auto_dma_out_2_ar_bits_len    (fsa_dma_arlen[2]),
    .auto_dma_out_2_r_ready        (fsa_dma_rready[2]),
    .auto_dma_out_2_r_valid        (fsa_dma_rvalid[2]),
    .auto_dma_out_2_r_bits_id      (1'b0),
    .auto_dma_out_2_r_bits_data    (fsa_dma_rdata[2]),
    .auto_dma_out_2_r_bits_resp    (2'b00),
    .auto_dma_out_2_r_bits_last    (fsa_dma_rlast[2]),

    .auto_dma_out_3_aw_ready       (fsa_dma_awready[3]),
    .auto_dma_out_3_aw_valid       (fsa_dma_awvalid[3]),
    .auto_dma_out_3_aw_bits_addr   (fsa_dma_awaddr[3]),
    .auto_dma_out_3_aw_bits_len    (fsa_dma_awlen[3]),
    .auto_dma_out_3_w_ready        (fsa_dma_wready[3]),
    .auto_dma_out_3_w_valid        (fsa_dma_wvalid[3]),
    .auto_dma_out_3_w_bits_data    (fsa_dma_wdata[3]),
    .auto_dma_out_3_w_bits_last    (fsa_dma_wlast[3]),
    .auto_dma_out_3_b_bits_id      (1'b0),
    .auto_dma_out_3_b_bits_resp    (2'b00),
    .auto_dma_out_3_ar_ready       (fsa_dma_arready[3]),
    .auto_dma_out_3_ar_valid       (fsa_dma_arvalid[3]),
    .auto_dma_out_3_ar_bits_addr   (fsa_dma_araddr[3]),
    .auto_dma_out_3_ar_bits_len    (fsa_dma_arlen[3]),
    .auto_dma_out_3_r_ready        (fsa_dma_rready[3]),
    .auto_dma_out_3_r_valid        (fsa_dma_rvalid[3]),
    .auto_dma_out_3_r_bits_id      (1'b0),
    .auto_dma_out_3_r_bits_data    (fsa_dma_rdata[3]),
    .auto_dma_out_3_r_bits_resp    (2'b00),
    .auto_dma_out_3_r_bits_last    (fsa_dma_rlast[3]),

    // DMA Master Channel 4
    .auto_dma_out_4_aw_ready       (fsa_dma_awready[4]),
    .auto_dma_out_4_aw_valid       (fsa_dma_awvalid[4]),
    .auto_dma_out_4_aw_bits_addr   (fsa_dma_awaddr[4]),
    .auto_dma_out_4_aw_bits_len    (fsa_dma_awlen[4]),
    .auto_dma_out_4_w_ready        (fsa_dma_wready[4]),
    .auto_dma_out_4_w_valid        (fsa_dma_wvalid[4]),
    .auto_dma_out_4_w_bits_data    (fsa_dma_wdata[4]),
    .auto_dma_out_4_w_bits_last    (fsa_dma_wlast[4]),
    .auto_dma_out_4_b_bits_id      (1'b0),
    .auto_dma_out_4_b_bits_resp    (2'b00),
    .auto_dma_out_4_ar_ready       (fsa_dma_arready[4]),
    .auto_dma_out_4_ar_valid       (fsa_dma_arvalid[4]),
    .auto_dma_out_4_ar_bits_addr   (fsa_dma_araddr[4]),
    .auto_dma_out_4_ar_bits_len    (fsa_dma_arlen[4]),
    .auto_dma_out_4_r_ready        (fsa_dma_rready[4]),
    .auto_dma_out_4_r_valid        (fsa_dma_rvalid[4]),
    .auto_dma_out_4_r_bits_id      (1'b0),
    .auto_dma_out_4_r_bits_data    (fsa_dma_rdata[4]),
    .auto_dma_out_4_r_bits_resp    (2'b00),
    .auto_dma_out_4_r_bits_last    (fsa_dma_rlast[4]),

    // DMA Master Channel 5
    .auto_dma_out_5_aw_ready       (fsa_dma_awready[5]),
    .auto_dma_out_5_aw_valid       (fsa_dma_awvalid[5]),
    .auto_dma_out_5_aw_bits_addr   (fsa_dma_awaddr[5]),
    .auto_dma_out_5_aw_bits_len    (fsa_dma_awlen[5]),
    .auto_dma_out_5_w_ready        (fsa_dma_wready[5]),
    .auto_dma_out_5_w_valid        (fsa_dma_wvalid[5]),
    .auto_dma_out_5_w_bits_data    (fsa_dma_wdata[5]),
    .auto_dma_out_5_w_bits_last    (fsa_dma_wlast[5]),
    .auto_dma_out_5_b_bits_id      (1'b0),
    .auto_dma_out_5_b_bits_resp    (2'b00),
    .auto_dma_out_5_ar_ready       (fsa_dma_arready[5]),
    .auto_dma_out_5_ar_valid       (fsa_dma_arvalid[5]),
    .auto_dma_out_5_ar_bits_addr   (fsa_dma_araddr[5]),
    .auto_dma_out_5_ar_bits_len    (fsa_dma_arlen[5]),
    .auto_dma_out_5_r_ready        (fsa_dma_rready[5]),
    .auto_dma_out_5_r_valid        (fsa_dma_rvalid[5]),
    .auto_dma_out_5_r_bits_id      (1'b0),
    .auto_dma_out_5_r_bits_data    (fsa_dma_rdata[5]),
    .auto_dma_out_5_r_bits_resp    (2'b00),
    .auto_dma_out_5_r_bits_last    (fsa_dma_rlast[5]),

    // DMA Master Channel 6
    .auto_dma_out_6_aw_ready       (fsa_dma_awready[6]),
    .auto_dma_out_6_aw_valid       (fsa_dma_awvalid[6]),
    .auto_dma_out_6_aw_bits_addr   (fsa_dma_awaddr[6]),
    .auto_dma_out_6_aw_bits_len    (fsa_dma_awlen[6]),
    .auto_dma_out_6_w_ready        (fsa_dma_wready[6]),
    .auto_dma_out_6_w_valid        (fsa_dma_wvalid[6]),
    .auto_dma_out_6_w_bits_data    (fsa_dma_wdata[6]),
    .auto_dma_out_6_w_bits_last    (fsa_dma_wlast[6]),
    .auto_dma_out_6_b_bits_id      (1'b0),
    .auto_dma_out_6_b_bits_resp    (2'b00),
    .auto_dma_out_6_ar_ready       (fsa_dma_arready[6]),
    .auto_dma_out_6_ar_valid       (fsa_dma_arvalid[6]),
    .auto_dma_out_6_ar_bits_addr   (fsa_dma_araddr[6]),
    .auto_dma_out_6_ar_bits_len    (fsa_dma_arlen[6]),
    .auto_dma_out_6_r_ready        (fsa_dma_rready[6]),
    .auto_dma_out_6_r_valid        (fsa_dma_rvalid[6]),
    .auto_dma_out_6_r_bits_id      (1'b0),
    .auto_dma_out_6_r_bits_data    (fsa_dma_rdata[6]),
    .auto_dma_out_6_r_bits_resp    (2'b00),
    .auto_dma_out_6_r_bits_last    (fsa_dma_rlast[6]),

    // DMA Master Channel 7
    .auto_dma_out_7_aw_ready       (fsa_dma_awready[7]),
    .auto_dma_out_7_aw_valid       (fsa_dma_awvalid[7]),
    .auto_dma_out_7_aw_bits_addr   (fsa_dma_awaddr[7]),
    .auto_dma_out_7_aw_bits_len    (fsa_dma_awlen[7]),
    .auto_dma_out_7_w_ready        (fsa_dma_wready[7]),
    .auto_dma_out_7_w_valid        (fsa_dma_wvalid[7]),
    .auto_dma_out_7_w_bits_data    (fsa_dma_wdata[7]),
    .auto_dma_out_7_w_bits_last    (fsa_dma_wlast[7]),
    .auto_dma_out_7_b_bits_id      (1'b0),
    .auto_dma_out_7_b_bits_resp    (2'b00),
    .auto_dma_out_7_ar_ready       (fsa_dma_arready[7]),
    .auto_dma_out_7_ar_valid       (fsa_dma_arvalid[7]),
    .auto_dma_out_7_ar_bits_addr   (fsa_dma_araddr[7]),
    .auto_dma_out_7_ar_bits_len    (fsa_dma_arlen[7]),
    .auto_dma_out_7_r_ready        (fsa_dma_rready[7]),
    .auto_dma_out_7_r_valid        (fsa_dma_rvalid[7]),
    .auto_dma_out_7_r_bits_id      (1'b0),
    .auto_dma_out_7_r_bits_data    (fsa_dma_rdata[7]),
    .auto_dma_out_7_r_bits_resp    (2'b00),
    .auto_dma_out_7_r_bits_last    (fsa_dma_rlast[7])
  );
  uart i_uart0(.clk_i(clk_i),
               .rst_ni(rst_n),
               .tl_i(tl_uart0_o),
               .tl_o(tl_uart0_i),
               .alert_rx_i(1'b0),
               .alert_tx_o(),
               .racl_policies_i(1'b0),
               .racl_error_o(),
               .cio_rx_i(uart_sideband_i[0].cio_rx),
               .cio_tx_o(uart_sideband_o[0].cio_tx),
               .cio_tx_en_o(uart_sideband_o[0].cio_tx_en),
               .intr_tx_watermark_o(uart_sideband_o[0].intr_tx_watermark),
               .intr_tx_empty_o(uart_sideband_o[0].intr_tx_empty),
               .intr_rx_watermark_o(uart_sideband_o[0].intr_rx_watermark),
               .intr_tx_done_o(uart_sideband_o[0].intr_tx_done),
               .intr_rx_overflow_o(uart_sideband_o[0].intr_rx_overflow),
               .intr_rx_frame_err_o(uart_sideband_o[0].intr_rx_frame_err),
               .intr_rx_break_err_o(uart_sideband_o[0].intr_rx_break_err),
               .intr_rx_timeout_o(uart_sideband_o[0].intr_rx_timeout),
               .intr_rx_parity_err_o(uart_sideband_o[0].intr_rx_parity_err),
               .lsio_trigger_o(uart_sideband_o[0].lsio_trigger));

  uart i_uart1(.clk_i(clk_i),
               .rst_ni(rst_n),
               .tl_i(tl_uart1_o),
               .tl_o(tl_uart1_i),
               .alert_rx_i(1'b0),
               .alert_tx_o(),
               .racl_policies_i(1'b0),
               .racl_error_o(),
               .cio_rx_i(uart_sideband_i[1].cio_rx),
               .cio_tx_o(uart_sideband_o[1].cio_tx),
               .cio_tx_en_o(uart_sideband_o[1].cio_tx_en),
               .intr_tx_watermark_o(uart_sideband_o[1].intr_tx_watermark),
               .intr_tx_empty_o(uart_sideband_o[1].intr_tx_empty),
               .intr_rx_watermark_o(uart_sideband_o[1].intr_rx_watermark),
               .intr_tx_done_o(uart_sideband_o[1].intr_tx_done),
               .intr_rx_overflow_o(uart_sideband_o[1].intr_rx_overflow),
               .intr_rx_frame_err_o(uart_sideband_o[1].intr_rx_frame_err),
               .intr_rx_break_err_o(uart_sideband_o[1].intr_rx_break_err),
               .intr_rx_timeout_o(uart_sideband_o[1].intr_rx_timeout),
               .intr_rx_parity_err_o(uart_sideband_o[1].intr_rx_parity_err),
               .lsio_trigger_o(uart_sideband_o[1].lsio_trigger));

  logic rom_req;
  logic [12 : 0] rom_addr;
  logic [31 : 0] rom_rdata;
  logic rom_we;
  logic [31 : 0] rom_wdata;
  logic [3 : 0] rom_wmask;
  logic rom_rvalid;

  tlul_adapter_sram #(.SramAw(13),
                      .SramDw(32),
                      .ErrOnWrite(1),
                      .CmdIntgCheck(1'b1),
                      .EnableRspIntgGen(1'b1),
                      .EnableDataIntgGen(1'b1))
      i_rom_adapter(.clk_i(clk_i),
                    .rst_ni(rst_n),
                    .tl_i(tl_rom_o_32),
                    .tl_o(tl_rom_i_32),
                    .req_o(rom_req),
                    .we_o(rom_we),
                    .addr_o(rom_addr),
                    .wdata_o(rom_wdata),
                    .wmask_o(rom_wmask),
                    .rdata_i(rom_rdata),
                    .gnt_i(1'b1),
                    .rvalid_i(rom_rvalid),
                    .en_ifetch_i(prim_mubi_pkg::MuBi4True),
                    .req_type_o(),
                    .intg_error_o(),
                    .user_rsvd_o(),
                    .rerror_i(2'b0),
                    .compound_txn_in_progress_o(),
                    .readback_en_i(4'b0),
                    .readback_error_o(),
                    .wr_collision_i(1'b0),
                    .write_pending_i(1'b0));

  prim_rom_adv #(.Width(32),
                 .Depth(8192),
                 .MemInitFile(MemInitFile))
      i_rom(.clk_i(clk_i),
            .rst_ni(rst_n),
            .req_i(rom_req),
            .addr_i(rom_addr),
            .rvalid_o(rom_rvalid),
            .rdata_o(rom_rdata),
            .cfg_i('0));

  // Main SRAM is now internal to the Chisel subsystem (TlulSram).
  // The external i_sram instantiation has been removed to save resources.


  // Control (TLUL)




  // -------------------------------------------------------------------------
  // Debug Host Address Translation: Map PS window to NPU internal address space.
  // Using 4GB high window at 0x4_0000_0000 (v47+). Addresses arrive at the
  // 32-bit slave port as 0-based offsets, providing direct 1-to-1 mapping.
  // -------------------------------------------------------------------------
  localparam logic [31:0] DebugHostBase = 32'h0000_0000;
  logic [31:0] debug_host_awaddr_translated;
  logic [31:0] debug_host_araddr_translated;

  assign debug_host_awaddr_translated = io_debug_host_axi_aw_bits_addr - DebugHostBase;
  assign debug_host_araddr_translated = io_debug_host_axi_ar_bits_addr - DebugHostBase;

  // PS debug window connects directly to Chisel debug_host (no axi4_arb2 sharing with FSA).
  logic        dbg_awvalid, dbg_awready, dbg_wvalid, dbg_wready, dbg_wlast, dbg_bvalid, dbg_bready;
  logic        dbg_arvalid, dbg_arready, dbg_rvalid, dbg_rready, dbg_rlast;
  logic [3:0]  dbg_awid, dbg_bid, dbg_arid, dbg_rid, dbg_wstrb, dbg_awcache, dbg_awqos, dbg_awregion;
  logic [3:0]  dbg_arcache, dbg_arqos, dbg_arregion;
  logic [31:0] dbg_awaddr, dbg_araddr, dbg_wdata, dbg_rdata;
  logic [7:0]  dbg_awlen, dbg_arlen;
  logic [2:0]  dbg_awsize, dbg_arsize, dbg_awprot, dbg_arprot;
  logic [1:0]  dbg_awburst, dbg_arburst, dbg_bresp, dbg_rresp;
  logic        dbg_awlock, dbg_arlock;

  assign dbg_awvalid  = io_debug_host_axi_aw_valid;
  assign io_debug_host_axi_aw_ready = dbg_awready;
  assign dbg_awaddr   = debug_host_awaddr_translated;
  assign dbg_awid     = io_debug_host_axi_aw_bits_id;
  assign dbg_awlen    = io_debug_host_axi_aw_bits_len;
  assign dbg_awsize   = io_debug_host_axi_aw_bits_size;
  assign dbg_awburst  = io_debug_host_axi_aw_bits_burst;
  assign dbg_awlock   = io_debug_host_axi_aw_bits_lock;
  assign dbg_awcache  = io_debug_host_axi_aw_bits_cache;
  assign dbg_awprot   = io_debug_host_axi_aw_bits_prot;
  assign dbg_awqos    = io_debug_host_axi_aw_bits_qos;
  assign dbg_awregion = io_debug_host_axi_aw_bits_region;
  assign dbg_wvalid   = io_debug_host_axi_w_valid;
  assign io_debug_host_axi_w_ready  = dbg_wready;
  assign dbg_wdata    = io_debug_host_axi_w_bits_data;
  assign dbg_wstrb    = io_debug_host_axi_w_bits_strb;
  assign dbg_wlast    = io_debug_host_axi_w_bits_last;
  assign io_debug_host_axi_b_valid     = dbg_bvalid;
  assign dbg_bready   = io_debug_host_axi_b_ready;
  assign io_debug_host_axi_b_bits_id   = dbg_bid;
  assign io_debug_host_axi_b_bits_resp = dbg_bresp;
  assign dbg_arvalid  = io_debug_host_axi_ar_valid;
  assign io_debug_host_axi_ar_ready = dbg_arready;
  assign dbg_araddr   = debug_host_araddr_translated;
  assign dbg_arid     = io_debug_host_axi_ar_bits_id;
  assign dbg_arlen    = io_debug_host_axi_ar_bits_len;
  assign dbg_arsize   = io_debug_host_axi_ar_bits_size;
  assign dbg_arburst  = io_debug_host_axi_ar_bits_burst;
  assign dbg_arlock   = io_debug_host_axi_ar_bits_lock;
  assign dbg_arcache  = io_debug_host_axi_ar_bits_cache;
  assign dbg_arprot   = io_debug_host_axi_ar_bits_prot;
  assign dbg_arqos    = io_debug_host_axi_ar_bits_qos;
  assign dbg_arregion = io_debug_host_axi_ar_bits_region;
  assign io_debug_host_axi_r_valid     = dbg_rvalid;
  assign dbg_rready   = io_debug_host_axi_r_ready;
  assign io_debug_host_axi_r_bits_data = dbg_rdata;
  assign io_debug_host_axi_r_bits_id   = dbg_rid;
  assign io_debug_host_axi_r_bits_resp = dbg_rresp;
  assign io_debug_host_axi_r_bits_last = dbg_rlast;

  LPUChiselSubsystemHighmem i_chisel_subsystem (
    .io_clk_i                      (clk_i),
    .io_rst_ni                     (rst_n),


    // External Device Port: rom
    .io_external_devices_rom_a_valid(tl_rom_o_32.a_valid),
    .io_external_devices_rom_a_bits_opcode(tl_rom_o_32.a_opcode),
    .io_external_devices_rom_a_bits_param(tl_rom_o_32.a_param),
    .io_external_devices_rom_a_bits_size(tl_rom_o_32.a_size),
    .io_external_devices_rom_a_bits_source(tl_rom_o_32.a_source),
    .io_external_devices_rom_a_bits_address(tl_rom_o_32.a_address),
    .io_external_devices_rom_a_bits_mask(tl_rom_o_32.a_mask),
    .io_external_devices_rom_a_bits_data(tl_rom_o_32.a_data),
    .io_external_devices_rom_a_bits_user_rsvd(tl_rom_o_32.a_user.rsvd),
    .io_external_devices_rom_a_bits_user_instr_type(tl_rom_o_32.a_user.instr_type),
    .io_external_devices_rom_a_bits_user_cmd_intg(tl_rom_o_32.a_user.cmd_intg),
    .io_external_devices_rom_a_bits_user_data_intg(tl_rom_o_32.a_user.data_intg),
    .io_external_devices_rom_d_ready(tl_rom_o_32.d_ready),
    .io_external_devices_rom_a_ready(tl_rom_i_32.a_ready),
    .io_external_devices_rom_d_valid(tl_rom_i_32.d_valid),
    .io_external_devices_rom_d_bits_opcode(tl_rom_i_32.d_opcode),
    .io_external_devices_rom_d_bits_param(tl_rom_i_32.d_param),
    .io_external_devices_rom_d_bits_size(tl_rom_i_32.d_size),
    .io_external_devices_rom_d_bits_source(tl_rom_i_32.d_source),
    .io_external_devices_rom_d_bits_sink(tl_rom_i_32.d_sink),
    .io_external_devices_rom_d_bits_data(tl_rom_i_32.d_data),
    .io_external_devices_rom_d_bits_error(tl_rom_i_32.d_error),
    .io_external_devices_rom_d_bits_user_rsp_intg(tl_rom_i_32.d_user.rsp_intg),
    .io_external_devices_rom_d_bits_user_data_intg(tl_rom_i_32.d_user.data_intg),

    // External Device Port: uart0
    .io_external_devices_uart0_a_valid(tl_uart0_o.a_valid),
    .io_external_devices_uart0_a_bits_opcode(tl_uart0_o.a_opcode),
    .io_external_devices_uart0_a_bits_param(tl_uart0_o.a_param),
    .io_external_devices_uart0_a_bits_size(tl_uart0_o.a_size),
    .io_external_devices_uart0_a_bits_source(tl_uart0_o.a_source),
    .io_external_devices_uart0_a_bits_address(tl_uart0_o.a_address),
    .io_external_devices_uart0_a_bits_mask(tl_uart0_o.a_mask),
    .io_external_devices_uart0_a_bits_data(tl_uart0_o.a_data),
    .io_external_devices_uart0_a_bits_user_rsvd(tl_uart0_o.a_user.rsvd),
    .io_external_devices_uart0_a_bits_user_instr_type(tl_uart0_o.a_user.instr_type),
    .io_external_devices_uart0_a_bits_user_cmd_intg(tl_uart0_o.a_user.cmd_intg),
    .io_external_devices_uart0_a_bits_user_data_intg(tl_uart0_o.a_user.data_intg),
    .io_external_devices_uart0_d_ready(tl_uart0_o.d_ready),
    .io_external_devices_uart0_a_ready(tl_uart0_i.a_ready),
    .io_external_devices_uart0_d_valid(tl_uart0_i.d_valid),
    .io_external_devices_uart0_d_bits_opcode(tl_uart0_i.d_opcode),
    .io_external_devices_uart0_d_bits_param(tl_uart0_i.d_param),
    .io_external_devices_uart0_d_bits_size(tl_uart0_i.d_size),
    .io_external_devices_uart0_d_bits_source(tl_uart0_i.d_source),
    .io_external_devices_uart0_d_bits_sink(tl_uart0_i.d_sink),
    .io_external_devices_uart0_d_bits_data(tl_uart0_i.d_data),
    .io_external_devices_uart0_d_bits_error(tl_uart0_i.d_error),
    .io_external_devices_uart0_d_bits_user_rsp_intg(tl_uart0_i.d_user.rsp_intg),
    .io_external_devices_uart0_d_bits_user_data_intg(tl_uart0_i.d_user.data_intg),

    // External Device Port: uart1
    .io_external_devices_uart1_a_valid(tl_uart1_o.a_valid),
    .io_external_devices_uart1_a_bits_opcode(tl_uart1_o.a_opcode),
    .io_external_devices_uart1_a_bits_param(tl_uart1_o.a_param),
    .io_external_devices_uart1_a_bits_size(tl_uart1_o.a_size),
    .io_external_devices_uart1_a_bits_source(tl_uart1_o.a_source),
    .io_external_devices_uart1_a_bits_address(tl_uart1_o.a_address),
    .io_external_devices_uart1_a_bits_mask(tl_uart1_o.a_mask),
    .io_external_devices_uart1_a_bits_data(tl_uart1_o.a_data),
    .io_external_devices_uart1_a_bits_user_rsvd(tl_uart1_o.a_user.rsvd),
    .io_external_devices_uart1_a_bits_user_instr_type(tl_uart1_o.a_user.instr_type),
    .io_external_devices_uart1_a_bits_user_cmd_intg(tl_uart1_o.a_user.cmd_intg),
    .io_external_devices_uart1_a_bits_user_data_intg(tl_uart1_o.a_user.data_intg),
    .io_external_devices_uart1_d_ready(tl_uart1_o.d_ready),
    .io_external_devices_uart1_a_ready(tl_uart1_i.a_ready),
    .io_external_devices_uart1_d_valid(tl_uart1_i.d_valid),
    .io_external_devices_uart1_d_bits_opcode(tl_uart1_i.d_opcode),
    .io_external_devices_uart1_d_bits_param(tl_uart1_i.d_param),
    .io_external_devices_uart1_d_bits_size(tl_uart1_i.d_size),
    .io_external_devices_uart1_d_bits_source(tl_uart1_i.d_source),
    .io_external_devices_uart1_d_bits_sink(tl_uart1_i.d_sink),
    .io_external_devices_uart1_d_bits_data(tl_uart1_i.d_data),
    .io_external_devices_uart1_d_bits_error(tl_uart1_i.d_error),
    .io_external_devices_uart1_d_bits_user_rsp_intg(tl_uart1_i.d_user.rsp_intg),
    .io_external_devices_uart1_d_bits_user_data_intg(tl_uart1_i.d_user.data_intg),

    // External Device Port: i2c_master
    .io_external_devices_i2c_master_a_valid(tl_i2c_h2d.a_valid),
    .io_external_devices_i2c_master_a_bits_opcode(tl_i2c_h2d.a_opcode),
    .io_external_devices_i2c_master_a_bits_param(tl_i2c_h2d.a_param),
    .io_external_devices_i2c_master_a_bits_size(tl_i2c_h2d.a_size),
    .io_external_devices_i2c_master_a_bits_source(tl_i2c_h2d.a_source),
    .io_external_devices_i2c_master_a_bits_address(tl_i2c_h2d.a_address),
    .io_external_devices_i2c_master_a_bits_mask(tl_i2c_h2d.a_mask),
    .io_external_devices_i2c_master_a_bits_data(tl_i2c_h2d.a_data),
    .io_external_devices_i2c_master_a_bits_user_rsvd(tl_i2c_h2d.a_user.rsvd),
    .io_external_devices_i2c_master_a_bits_user_instr_type(tl_i2c_h2d.a_user.instr_type),
    .io_external_devices_i2c_master_a_bits_user_cmd_intg(tl_i2c_h2d.a_user.cmd_intg),
    .io_external_devices_i2c_master_a_bits_user_data_intg(tl_i2c_h2d.a_user.data_intg),
    .io_external_devices_i2c_master_d_ready(tl_i2c_h2d.d_ready),
    .io_external_devices_i2c_master_a_ready(tl_i2c_d2h.a_ready),
    .io_external_devices_i2c_master_d_valid(tl_i2c_d2h.d_valid),
    .io_external_devices_i2c_master_d_bits_opcode(tl_i2c_d2h.d_opcode),
    .io_external_devices_i2c_master_d_bits_param(tl_i2c_d2h.d_param),
    .io_external_devices_i2c_master_d_bits_size(tl_i2c_d2h.d_size),
    .io_external_devices_i2c_master_d_bits_source(tl_i2c_d2h.d_source),
    .io_external_devices_i2c_master_d_bits_sink(tl_i2c_d2h.d_sink),
    .io_external_devices_i2c_master_d_bits_data(tl_i2c_d2h.d_data),
    .io_external_devices_i2c_master_d_bits_error(tl_i2c_d2h.d_error),
    .io_external_devices_i2c_master_d_bits_user_rsp_intg(tl_i2c_d2h.d_user.rsp_intg),
    .io_external_devices_i2c_master_d_bits_user_data_intg(tl_i2c_d2h.d_user.data_intg),

    // External Device: systolic (AXISystolicWrapper via TlulToAxi4Bridge)
    .io_external_devices_systolic_a_valid(tl_systolic_o.a_valid),
    .io_external_devices_systolic_a_bits_opcode(tl_systolic_o.a_opcode),
    .io_external_devices_systolic_a_bits_param(tl_systolic_o.a_param),
    .io_external_devices_systolic_a_bits_size(tl_systolic_o.a_size),
    .io_external_devices_systolic_a_bits_source(tl_systolic_o.a_source),
    .io_external_devices_systolic_a_bits_address(tl_systolic_o.a_address),
    .io_external_devices_systolic_a_bits_mask(tl_systolic_o.a_mask),
    .io_external_devices_systolic_a_bits_data(tl_systolic_o.a_data),
    .io_external_devices_systolic_a_bits_user_rsvd(tl_systolic_o.a_user.rsvd),
    .io_external_devices_systolic_a_bits_user_instr_type(tl_systolic_o.a_user.instr_type),
    .io_external_devices_systolic_a_bits_user_cmd_intg(tl_systolic_o.a_user.cmd_intg),
    .io_external_devices_systolic_a_bits_user_data_intg(tl_systolic_o.a_user.data_intg),
    .io_external_devices_systolic_d_ready(tl_systolic_o.d_ready),
    .io_external_devices_systolic_a_ready(tl_systolic_i.a_ready),
    .io_external_devices_systolic_d_valid(tl_systolic_i.d_valid),
    .io_external_devices_systolic_d_bits_opcode(tl_systolic_i.d_opcode),
    .io_external_devices_systolic_d_bits_param(tl_systolic_i.d_param),
    .io_external_devices_systolic_d_bits_size(tl_systolic_i.d_size),
    .io_external_devices_systolic_d_bits_source(tl_systolic_i.d_source),
    .io_external_devices_systolic_d_bits_sink(tl_systolic_i.d_sink),
    .io_external_devices_systolic_d_bits_data(tl_systolic_i.d_data),
    .io_external_devices_systolic_d_bits_error(tl_systolic_i.d_error),
    .io_external_devices_systolic_d_bits_user_rsp_intg(tl_systolic_i.d_user.rsp_intg),
    .io_external_devices_systolic_d_bits_user_data_intg(tl_systolic_i.d_user.data_intg),

    // External Device: weight_sram (WeightSramFetcher via bridge)
    .io_external_devices_weight_sram_a_valid(tl_ws_o.a_valid),
    .io_external_devices_weight_sram_a_bits_opcode(tl_ws_o.a_opcode),
    .io_external_devices_weight_sram_a_bits_param(tl_ws_o.a_param),
    .io_external_devices_weight_sram_a_bits_size(tl_ws_o.a_size),
    .io_external_devices_weight_sram_a_bits_source(tl_ws_o.a_source),
    .io_external_devices_weight_sram_a_bits_address(tl_ws_o.a_address),
    .io_external_devices_weight_sram_a_bits_mask(tl_ws_o.a_mask),
    .io_external_devices_weight_sram_a_bits_data(tl_ws_o.a_data),
    .io_external_devices_weight_sram_a_bits_user_rsvd(tl_ws_o.a_user.rsvd),
    .io_external_devices_weight_sram_a_bits_user_instr_type(tl_ws_o.a_user.instr_type),
    .io_external_devices_weight_sram_a_bits_user_cmd_intg(tl_ws_o.a_user.cmd_intg),
    .io_external_devices_weight_sram_a_bits_user_data_intg(tl_ws_o.a_user.data_intg),
    .io_external_devices_weight_sram_d_ready(tl_ws_o.d_ready),
    .io_external_devices_weight_sram_a_ready(tl_ws_i.a_ready),
    .io_external_devices_weight_sram_d_valid(tl_ws_i.d_valid),
    .io_external_devices_weight_sram_d_bits_opcode(tl_ws_i.d_opcode),
    .io_external_devices_weight_sram_d_bits_param(tl_ws_i.d_param),
    .io_external_devices_weight_sram_d_bits_size(tl_ws_i.d_size),
    .io_external_devices_weight_sram_d_bits_source(tl_ws_i.d_source),
    .io_external_devices_weight_sram_d_bits_sink(tl_ws_i.d_sink),
    .io_external_devices_weight_sram_d_bits_data(tl_ws_i.d_data),
    .io_external_devices_weight_sram_d_bits_error(tl_ws_i.d_error),
    .io_external_devices_weight_sram_d_bits_user_rsp_intg(tl_ws_i.d_user.rsp_intg),
    .io_external_devices_weight_sram_d_bits_user_data_intg(tl_ws_i.d_user.data_intg),

    // External Device: ifmap_sram (IfmapSramFeeder via bridge)
    .io_external_devices_ifmap_sram_a_valid(tl_if_o.a_valid),
    .io_external_devices_ifmap_sram_a_bits_opcode(tl_if_o.a_opcode),
    .io_external_devices_ifmap_sram_a_bits_param(tl_if_o.a_param),
    .io_external_devices_ifmap_sram_a_bits_size(tl_if_o.a_size),
    .io_external_devices_ifmap_sram_a_bits_source(tl_if_o.a_source),
    .io_external_devices_ifmap_sram_a_bits_address(tl_if_o.a_address),
    .io_external_devices_ifmap_sram_a_bits_mask(tl_if_o.a_mask),
    .io_external_devices_ifmap_sram_a_bits_data(tl_if_o.a_data),
    .io_external_devices_ifmap_sram_a_bits_user_rsvd(tl_if_o.a_user.rsvd),
    .io_external_devices_ifmap_sram_a_bits_user_instr_type(tl_if_o.a_user.instr_type),
    .io_external_devices_ifmap_sram_a_bits_user_cmd_intg(tl_if_o.a_user.cmd_intg),
    .io_external_devices_ifmap_sram_a_bits_user_data_intg(tl_if_o.a_user.data_intg),
    .io_external_devices_ifmap_sram_d_ready(tl_if_o.d_ready),
    .io_external_devices_ifmap_sram_a_ready(tl_if_i.a_ready),
    .io_external_devices_ifmap_sram_d_valid(tl_if_i.d_valid),
    .io_external_devices_ifmap_sram_d_bits_opcode(tl_if_i.d_opcode),
    .io_external_devices_ifmap_sram_d_bits_param(tl_if_i.d_param),
    .io_external_devices_ifmap_sram_d_bits_size(tl_if_i.d_size),
    .io_external_devices_ifmap_sram_d_bits_source(tl_if_i.d_source),
    .io_external_devices_ifmap_sram_d_bits_sink(tl_if_i.d_sink),
    .io_external_devices_ifmap_sram_d_bits_data(tl_if_i.d_data),
    .io_external_devices_ifmap_sram_d_bits_error(tl_if_i.d_error),
    .io_external_devices_ifmap_sram_d_bits_user_rsp_intg(tl_if_i.d_user.rsp_intg),
    .io_external_devices_ifmap_sram_d_bits_user_data_intg(tl_if_i.d_user.data_intg),

    // External Device: output_sram (OutputSramDrainer via bridge)
    .io_external_devices_output_sram_a_valid(tl_os_o.a_valid),
    .io_external_devices_output_sram_a_bits_opcode(tl_os_o.a_opcode),
    .io_external_devices_output_sram_a_bits_param(tl_os_o.a_param),
    .io_external_devices_output_sram_a_bits_size(tl_os_o.a_size),
    .io_external_devices_output_sram_a_bits_source(tl_os_o.a_source),
    .io_external_devices_output_sram_a_bits_address(tl_os_o.a_address),
    .io_external_devices_output_sram_a_bits_mask(tl_os_o.a_mask),
    .io_external_devices_output_sram_a_bits_data(tl_os_o.a_data),
    .io_external_devices_output_sram_a_bits_user_rsvd(tl_os_o.a_user.rsvd),
    .io_external_devices_output_sram_a_bits_user_instr_type(tl_os_o.a_user.instr_type),
    .io_external_devices_output_sram_a_bits_user_cmd_intg(tl_os_o.a_user.cmd_intg),
    .io_external_devices_output_sram_a_bits_user_data_intg(tl_os_o.a_user.data_intg),
    .io_external_devices_output_sram_d_ready(tl_os_o.d_ready),
    .io_external_devices_output_sram_a_ready(tl_os_i.a_ready),
    .io_external_devices_output_sram_d_valid(tl_os_i.d_valid),
    .io_external_devices_output_sram_d_bits_opcode(tl_os_i.d_opcode),
    .io_external_devices_output_sram_d_bits_param(tl_os_i.d_param),
    .io_external_devices_output_sram_d_bits_size(tl_os_i.d_size),
    .io_external_devices_output_sram_d_bits_source(tl_os_i.d_source),
    .io_external_devices_output_sram_d_bits_sink(tl_os_i.d_sink),
    .io_external_devices_output_sram_d_bits_data(tl_os_i.d_data),
    .io_external_devices_output_sram_d_bits_error(tl_os_i.d_error),
    .io_external_devices_output_sram_d_bits_user_rsp_intg(tl_os_i.d_user.rsp_intg),
    .io_external_devices_output_sram_d_bits_user_data_intg(tl_os_i.d_user.data_intg),

    // External Device Port: clk_table
    .io_external_devices_clk_table_a_valid(tl_clk_table_h2d.a_valid),
    .io_external_devices_clk_table_a_bits_opcode(tl_clk_table_h2d.a_opcode),
    .io_external_devices_clk_table_a_bits_param(tl_clk_table_h2d.a_param),
    .io_external_devices_clk_table_a_bits_size(tl_clk_table_h2d.a_size),
    .io_external_devices_clk_table_a_bits_source(tl_clk_table_h2d.a_source),
    .io_external_devices_clk_table_a_bits_address(tl_clk_table_h2d.a_address),
    .io_external_devices_clk_table_a_bits_mask(tl_clk_table_h2d.a_mask),
    .io_external_devices_clk_table_a_bits_data(tl_clk_table_h2d.a_data),
    .io_external_devices_clk_table_a_bits_user_rsvd(tl_clk_table_h2d.a_user.rsvd),
    .io_external_devices_clk_table_a_bits_user_instr_type(tl_clk_table_h2d.a_user.instr_type),
    .io_external_devices_clk_table_a_bits_user_cmd_intg(tl_clk_table_h2d.a_user.cmd_intg),
    .io_external_devices_clk_table_a_bits_user_data_intg(tl_clk_table_h2d.a_user.data_intg),
    .io_external_devices_clk_table_d_ready(tl_clk_table_h2d.d_ready),
    .io_external_devices_clk_table_a_ready(tl_clk_table_d2h.a_ready),
    .io_external_devices_clk_table_d_valid(tl_clk_table_d2h.d_valid),
    .io_external_devices_clk_table_d_bits_opcode(tl_clk_table_d2h.d_opcode),
    .io_external_devices_clk_table_d_bits_param(tl_clk_table_d2h.d_param),
    .io_external_devices_clk_table_d_bits_size(tl_clk_table_d2h.d_size),
    .io_external_devices_clk_table_d_bits_source(tl_clk_table_d2h.d_source),
    .io_external_devices_clk_table_d_bits_sink(tl_clk_table_d2h.d_sink),
    .io_external_devices_clk_table_d_bits_data(tl_clk_table_d2h.d_data),
    .io_external_devices_clk_table_d_bits_error(tl_clk_table_d2h.d_error),
    .io_external_devices_clk_table_d_bits_user_rsp_intg(tl_clk_table_d2h.d_user.rsp_intg),
    .io_external_devices_clk_table_d_bits_user_data_intg(tl_clk_table_d2h.d_user.data_intg),

    // Peripheral Ports
    .io_external_ports_halted(io_halted_internal),      // halted
    .io_external_ports_fault(io_fault),       // fault
    .io_external_ports_wfi(),               // wfi (unused)
    .io_external_ports_ext_intrs({30'b0, systolic_irq_o}),  // systolic done → PLIC src 1
    .io_external_ports_te(1'b0),           // te (tied off)
    .io_external_ports_boot_addr(boot_addr_i),
    .io_external_ports_dm_req_valid(io_dm_req_valid),
    .io_external_ports_dm_req_ready(io_dm_req_ready),
    .io_external_ports_dm_req_bits_address(io_dm_req_bits_address),
    .io_external_ports_dm_req_bits_data(io_dm_req_bits_data),
    .io_external_ports_dm_req_bits_op(io_dm_req_bits_op),
    .io_external_ports_dm_rsp_valid(io_dm_rsp_valid),
    .io_external_ports_dm_rsp_ready(io_dm_rsp_ready),
    .io_external_ports_dm_rsp_bits_data(io_dm_rsp_bits_data),
    .io_external_ports_dm_rsp_bits_op(io_dm_rsp_bits_op),
    .io_external_ports_spi_clk(spi_clk_i),
    .io_external_ports_spi_csb(spi_csb_i),
    .io_external_ports_spi_mosi(spi_mosi_i),
    .io_external_ports_spi_miso(spi_internal_miso),
    .io_external_ports_spim_sclk(spim_sclk_o),
    .io_external_ports_spim_csb(spim_csb_o),
    .io_external_ports_spim_mosi(spim_mosi_o),
    .io_external_ports_spim_miso(spim_miso_i),
    .io_external_ports_spim_clk_i(spim_clk_i),
    .io_external_ports_gpio_o(gpio_o),
    .io_external_ports_gpio_en_o(gpio_en_o),
    .io_external_ports_gpio_i(gpio_i),
    .io_external_ports_spim_flash_sclk(spim_flash_sclk_o),
    .io_external_ports_spim_flash_csb(spim_flash_csb_o),
    .io_external_ports_spim_flash_mosi(spim_flash_mosi_o),
    .io_external_ports_spim_flash_miso(spim_flash_miso_i),
    .io_external_ports_spim_flash_clk_i(spim_flash_clk_i),

    .io_async_ports_devices_ddr_clock(ddr_clk_i),
    .io_async_ports_devices_ddr_reset(ddr_rst),






    
    // Autoboot Host (TileLink)
    .io_autoboot_a_ready(tl_autoboot_d2h.a_ready),
    .io_autoboot_a_valid(tl_autoboot_h2d.a_valid),
    .io_autoboot_a_bits_opcode(tl_autoboot_h2d.a_opcode),
    .io_autoboot_a_bits_param(tl_autoboot_h2d.a_param),
    .io_autoboot_a_bits_size(tl_autoboot_h2d.a_size),
    .io_autoboot_a_bits_source(tl_autoboot_h2d.a_source[5:0]),
    .io_autoboot_a_bits_address(tl_autoboot_h2d.a_address),
    .io_autoboot_a_bits_mask(tl_autoboot_h2d.a_mask),
    .io_autoboot_a_bits_data(tl_autoboot_h2d.a_data),
    .io_autoboot_a_bits_user_rsvd(tl_autoboot_h2d.a_user.rsvd),
    .io_autoboot_a_bits_user_instr_type(tl_autoboot_h2d.a_user.instr_type),
    .io_autoboot_a_bits_user_cmd_intg(tl_autoboot_h2d.a_user.cmd_intg),
    .io_autoboot_a_bits_user_data_intg(tl_autoboot_h2d.a_user.data_intg),
    .io_autoboot_d_ready(tl_autoboot_h2d.d_ready),
    .io_autoboot_d_valid(tl_autoboot_d2h.d_valid),
    .io_autoboot_d_bits_opcode(tl_autoboot_d2h.d_opcode),
    .io_autoboot_d_bits_param(tl_autoboot_d2h.d_param),
    .io_autoboot_d_bits_size(tl_autoboot_d2h.d_size),
    .io_autoboot_d_bits_source(tl_autoboot_d2h.d_source[5:0]),
    .io_autoboot_d_bits_sink(tl_autoboot_d2h.d_sink),
    .io_autoboot_d_bits_data(tl_autoboot_d2h.d_data),
    .io_autoboot_d_bits_error(tl_autoboot_d2h.d_error),
    .io_autoboot_d_bits_user_rsp_intg(tl_autoboot_d2h.d_user.rsp_intg),
    .io_autoboot_d_bits_user_data_intg(tl_autoboot_d2h.d_user.data_intg),
    .io_ddr_ctrl_axi_write_addr_valid(io_ddr_ctrl_axi_aw_valid),
    .io_ddr_ctrl_axi_write_addr_ready(io_ddr_ctrl_axi_aw_ready),
    .io_ddr_ctrl_axi_write_addr_bits_addr(io_ddr_ctrl_axi_aw_bits_addr),
    .io_ddr_ctrl_axi_write_addr_bits_prot(io_ddr_ctrl_axi_aw_bits_prot),
    .io_ddr_ctrl_axi_write_addr_bits_id(io_ddr_ctrl_axi_aw_bits_id),
    .io_ddr_ctrl_axi_write_addr_bits_len(io_ddr_ctrl_axi_aw_bits_len),
    .io_ddr_ctrl_axi_write_addr_bits_size(io_ddr_ctrl_axi_aw_bits_size),
    .io_ddr_ctrl_axi_write_addr_bits_burst(io_ddr_ctrl_axi_aw_bits_burst),
    .io_ddr_ctrl_axi_write_addr_bits_lock(io_ddr_ctrl_axi_aw_bits_lock),
    .io_ddr_ctrl_axi_write_addr_bits_cache(io_ddr_ctrl_axi_aw_bits_cache),
    .io_ddr_ctrl_axi_write_addr_bits_qos(io_ddr_ctrl_axi_aw_bits_qos),
    .io_ddr_ctrl_axi_write_addr_bits_region(io_ddr_ctrl_axi_aw_bits_region),
    .io_ddr_ctrl_axi_write_data_valid(io_ddr_ctrl_axi_w_valid),
    .io_ddr_ctrl_axi_write_data_ready(io_ddr_ctrl_axi_w_ready),
    .io_ddr_ctrl_axi_write_data_bits_data(io_ddr_ctrl_axi_w_bits_data),
    .io_ddr_ctrl_axi_write_data_bits_last(io_ddr_ctrl_axi_w_bits_last),
    .io_ddr_ctrl_axi_write_data_bits_strb(io_ddr_ctrl_axi_w_bits_strb),
    .io_ddr_ctrl_axi_write_resp_valid(io_ddr_ctrl_axi_b_valid),
    .io_ddr_ctrl_axi_write_resp_ready(io_ddr_ctrl_axi_b_ready),
    .io_ddr_ctrl_axi_write_resp_bits_id(io_ddr_ctrl_axi_b_bits_id),
    .io_ddr_ctrl_axi_write_resp_bits_resp(io_ddr_ctrl_axi_b_bits_resp),
    .io_ddr_ctrl_axi_read_addr_valid(io_ddr_ctrl_axi_ar_valid),
    .io_ddr_ctrl_axi_read_addr_ready(io_ddr_ctrl_axi_ar_ready),
    .io_ddr_ctrl_axi_read_addr_bits_addr(io_ddr_ctrl_axi_ar_bits_addr),
    .io_ddr_ctrl_axi_read_addr_bits_prot(io_ddr_ctrl_axi_ar_bits_prot),
    .io_ddr_ctrl_axi_read_addr_bits_id(io_ddr_ctrl_axi_ar_bits_id),
    .io_ddr_ctrl_axi_read_addr_bits_len(io_ddr_ctrl_axi_ar_bits_len),
    .io_ddr_ctrl_axi_read_addr_bits_size(io_ddr_ctrl_axi_ar_bits_size),
    .io_ddr_ctrl_axi_read_addr_bits_burst(io_ddr_ctrl_axi_ar_bits_burst),
    .io_ddr_ctrl_axi_read_addr_bits_lock(io_ddr_ctrl_axi_ar_bits_lock),
    .io_ddr_ctrl_axi_read_addr_bits_cache(io_ddr_ctrl_axi_ar_bits_cache),
    .io_ddr_ctrl_axi_read_addr_bits_qos(io_ddr_ctrl_axi_ar_bits_qos),
    .io_ddr_ctrl_axi_read_addr_bits_region(io_ddr_ctrl_axi_ar_bits_region),
    .io_ddr_ctrl_axi_read_data_valid(io_ddr_ctrl_axi_r_valid),
    .io_ddr_ctrl_axi_read_data_ready(io_ddr_ctrl_axi_r_ready),
    .io_ddr_ctrl_axi_read_data_bits_data(io_ddr_ctrl_axi_r_bits_data),
    .io_ddr_ctrl_axi_read_data_bits_id(io_ddr_ctrl_axi_r_bits_id),
    .io_ddr_ctrl_axi_read_data_bits_resp(io_ddr_ctrl_axi_r_bits_resp),
    .io_ddr_ctrl_axi_read_data_bits_last(io_ddr_ctrl_axi_r_bits_last),
    .io_ddr_mem_axi_write_addr_valid(io_ddr_mem_axi_aw_valid),
    .io_ddr_mem_axi_write_addr_ready(io_ddr_mem_axi_aw_ready),
    .io_ddr_mem_axi_write_addr_bits_addr(io_ddr_mem_axi_aw_bits_addr),
    .io_ddr_mem_axi_write_addr_bits_prot(io_ddr_mem_axi_aw_bits_prot),
    .io_ddr_mem_axi_write_addr_bits_id(io_ddr_mem_axi_aw_bits_id),
    .io_ddr_mem_axi_write_addr_bits_len(io_ddr_mem_axi_aw_bits_len),
    .io_ddr_mem_axi_write_addr_bits_size(io_ddr_mem_axi_aw_bits_size),
    .io_ddr_mem_axi_write_addr_bits_burst(io_ddr_mem_axi_aw_bits_burst),
    .io_ddr_mem_axi_write_addr_bits_lock(io_ddr_mem_axi_aw_bits_lock),
    .io_ddr_mem_axi_write_addr_bits_cache(io_ddr_mem_axi_aw_bits_cache),
    .io_ddr_mem_axi_write_addr_bits_qos(io_ddr_mem_axi_aw_bits_qos),
    .io_ddr_mem_axi_write_addr_bits_region(io_ddr_mem_axi_aw_bits_region),
    .io_ddr_mem_axi_write_data_valid(io_ddr_mem_axi_w_valid),
    .io_ddr_mem_axi_write_data_ready(io_ddr_mem_axi_w_ready),
    .io_ddr_mem_axi_write_data_bits_data(io_ddr_mem_axi_w_bits_data),
    .io_ddr_mem_axi_write_data_bits_last(io_ddr_mem_axi_w_bits_last),
    .io_ddr_mem_axi_write_data_bits_strb(io_ddr_mem_axi_w_bits_strb),
    .io_ddr_mem_axi_write_resp_valid(io_ddr_mem_axi_b_valid),
    .io_ddr_mem_axi_write_resp_ready(io_ddr_mem_axi_b_ready),
    .io_ddr_mem_axi_write_resp_bits_id(io_ddr_mem_axi_b_bits_id),
    .io_ddr_mem_axi_write_resp_bits_resp(io_ddr_mem_axi_b_bits_resp),
    .io_ddr_mem_axi_read_addr_valid(io_ddr_mem_axi_ar_valid),
    .io_ddr_mem_axi_read_addr_ready(io_ddr_mem_axi_ar_ready),
    .io_ddr_mem_axi_read_addr_bits_addr(io_ddr_mem_axi_ar_bits_addr),
    .io_ddr_mem_axi_read_addr_bits_prot(io_ddr_mem_axi_ar_bits_prot),
    .io_ddr_mem_axi_read_addr_bits_id(io_ddr_mem_axi_ar_bits_id),
    .io_ddr_mem_axi_read_addr_bits_len(io_ddr_mem_axi_ar_bits_len),
    .io_ddr_mem_axi_read_addr_bits_size(io_ddr_mem_axi_ar_bits_size),
    .io_ddr_mem_axi_read_addr_bits_burst(io_ddr_mem_axi_ar_bits_burst),
    .io_ddr_mem_axi_read_addr_bits_lock(io_ddr_mem_axi_ar_bits_lock),
    .io_ddr_mem_axi_read_addr_bits_cache(io_ddr_mem_axi_ar_bits_cache),
    .io_ddr_mem_axi_read_addr_bits_qos(io_ddr_mem_axi_ar_bits_qos),
    .io_ddr_mem_axi_read_addr_bits_region(io_ddr_mem_axi_ar_bits_region),
    .io_ddr_mem_axi_read_data_valid(io_ddr_mem_axi_r_valid),
    .io_ddr_mem_axi_read_data_ready(io_ddr_mem_axi_r_ready),
    .io_ddr_mem_axi_read_data_bits_data(io_ddr_mem_axi_r_bits_data),
    .io_ddr_mem_axi_read_data_bits_id(io_ddr_mem_axi_r_bits_id),
    .io_ddr_mem_axi_read_data_bits_resp(io_ddr_mem_axi_r_bits_resp),
    .io_ddr_mem_axi_read_data_bits_last(io_ddr_mem_axi_r_bits_last),

    // v74: DDR4 — 128-bit TLUL (external_devices). Replaces the prior
    // io_ddr4_axi_* port set. The new i_tlul_ddr4_bridge above converts
    // TLUL → 256-bit AXI4 and drives the top-level io_ddr4_axi_* ports
    // directly. See project_v73_dma_ddr4_bug_localized memory note for
    // rationale.
    .io_external_devices_ddr4_a_valid                (tl_ddr4_o.a_valid),
    .io_external_devices_ddr4_a_bits_opcode          (tl_ddr4_o.a_opcode),
    .io_external_devices_ddr4_a_bits_param           (tl_ddr4_o.a_param),
    .io_external_devices_ddr4_a_bits_size            (tl_ddr4_o.a_size),
    .io_external_devices_ddr4_a_bits_source          (tl_ddr4_o.a_source),
    .io_external_devices_ddr4_a_bits_address         (tl_ddr4_o.a_address),
    .io_external_devices_ddr4_a_bits_mask            (tl_ddr4_o.a_mask),
    .io_external_devices_ddr4_a_bits_data            (tl_ddr4_o.a_data),
    .io_external_devices_ddr4_a_bits_user_rsvd       (tl_ddr4_o.a_user.rsvd),
    .io_external_devices_ddr4_a_bits_user_instr_type (tl_ddr4_o.a_user.instr_type),
    .io_external_devices_ddr4_a_bits_user_cmd_intg   (tl_ddr4_o.a_user.cmd_intg),
    .io_external_devices_ddr4_a_bits_user_data_intg  (tl_ddr4_o.a_user.data_intg),
    .io_external_devices_ddr4_d_ready                (tl_ddr4_o.d_ready),
    .io_external_devices_ddr4_a_ready                (tl_ddr4_i.a_ready),
    .io_external_devices_ddr4_d_valid                (tl_ddr4_i.d_valid),
    .io_external_devices_ddr4_d_bits_opcode          (tl_ddr4_i.d_opcode),
    .io_external_devices_ddr4_d_bits_param           (tl_ddr4_i.d_param),
    .io_external_devices_ddr4_d_bits_size            (tl_ddr4_i.d_size),
    .io_external_devices_ddr4_d_bits_source          (tl_ddr4_i.d_source),
    .io_external_devices_ddr4_d_bits_sink            (tl_ddr4_i.d_sink),
    .io_external_devices_ddr4_d_bits_data            (tl_ddr4_i.d_data),
    .io_external_devices_ddr4_d_bits_error           (tl_ddr4_i.d_error),
    .io_external_devices_ddr4_d_bits_user_rsp_intg   (tl_ddr4_i.d_user.rsp_intg),
    .io_external_devices_ddr4_d_bits_user_data_intg  (tl_ddr4_i.d_user.data_intg),

    // Debug Host AXI Interface
    .io_debug_host_axi_write_addr_ready      (dbg_awready),
    .io_debug_host_axi_write_addr_valid      (dbg_awvalid),
    .io_debug_host_axi_write_addr_bits_addr  (dbg_awaddr),
    .io_debug_host_axi_write_addr_bits_prot  (dbg_awprot),
    .io_debug_host_axi_write_addr_bits_id    (dbg_awid),
    .io_debug_host_axi_write_addr_bits_len   (dbg_awlen),
    .io_debug_host_axi_write_addr_bits_size  (dbg_awsize),
    .io_debug_host_axi_write_addr_bits_burst (dbg_awburst),
    .io_debug_host_axi_write_addr_bits_lock  (dbg_awlock),
    .io_debug_host_axi_write_addr_bits_cache (dbg_awcache),
    .io_debug_host_axi_write_addr_bits_qos   (dbg_awqos),
    .io_debug_host_axi_write_addr_bits_region(dbg_awregion),
    .io_debug_host_axi_write_data_ready      (dbg_wready),
    .io_debug_host_axi_write_data_valid      (dbg_wvalid),
    .io_debug_host_axi_write_data_bits_data  (dbg_wdata),
    .io_debug_host_axi_write_data_bits_last  (dbg_wlast),
    .io_debug_host_axi_write_data_bits_strb  (dbg_wstrb),
    .io_debug_host_axi_write_resp_ready      (dbg_bready),
    .io_debug_host_axi_write_resp_valid      (dbg_bvalid),
    .io_debug_host_axi_write_resp_bits_id    (dbg_bid),
    .io_debug_host_axi_write_resp_bits_resp  (dbg_bresp),
    .io_debug_host_axi_read_addr_ready       (dbg_arready),
    .io_debug_host_axi_read_addr_valid       (dbg_arvalid),
    .io_debug_host_axi_read_addr_bits_addr   (dbg_araddr),
    .io_debug_host_axi_read_addr_bits_prot   (dbg_arprot),
    .io_debug_host_axi_read_addr_bits_id     (dbg_arid),
    .io_debug_host_axi_read_addr_bits_len    (dbg_arlen),
    .io_debug_host_axi_read_addr_bits_size   (dbg_arsize),
    .io_debug_host_axi_read_addr_bits_burst  (dbg_arburst),
    .io_debug_host_axi_read_addr_bits_lock   (dbg_arlock),
    .io_debug_host_axi_read_addr_bits_cache  (dbg_arcache),
    .io_debug_host_axi_read_addr_bits_qos    (dbg_arqos),
    .io_debug_host_axi_read_addr_bits_region (dbg_arregion),
    .io_debug_host_axi_read_data_ready       (dbg_rready),
    .io_debug_host_axi_read_data_valid       (dbg_rvalid),
    .io_debug_host_axi_read_data_bits_data   (dbg_rdata),
    .io_debug_host_axi_read_data_bits_id     (dbg_rid),
    .io_debug_host_axi_read_data_bits_resp   (dbg_rresp),
    .io_debug_host_axi_read_data_bits_last   (dbg_rlast),

    // FSA SRAM AXI Interface (128-bit)
    .io_fsa_sram_axi_write_addr_ready       (fsa_sram_awready),
    .io_fsa_sram_axi_write_addr_valid       (fsa_sram_awvalid),
    .io_fsa_sram_axi_write_addr_bits_addr   (fsa_sram_awaddr),
    .io_fsa_sram_axi_write_addr_bits_prot   (3'b000),
    .io_fsa_sram_axi_write_addr_bits_id     (fsa_sram_awid),
    .io_fsa_sram_axi_write_addr_bits_len    (fsa_sram_awlen),
    .io_fsa_sram_axi_write_addr_bits_size   (fsa_sram_awsize),
    .io_fsa_sram_axi_write_addr_bits_burst  (fsa_sram_awburst),
    .io_fsa_sram_axi_write_addr_bits_lock   (1'b0),
    .io_fsa_sram_axi_write_addr_bits_cache  (4'b0000),
    .io_fsa_sram_axi_write_addr_bits_qos    (4'b0000),
    .io_fsa_sram_axi_write_addr_bits_region (4'b0000),
    .io_fsa_sram_axi_write_data_ready       (fsa_sram_wready),
    .io_fsa_sram_axi_write_data_valid       (fsa_sram_wvalid),
    .io_fsa_sram_axi_write_data_bits_data   (fsa_sram_wdata),
    .io_fsa_sram_axi_write_data_bits_last   (fsa_sram_wlast),
    .io_fsa_sram_axi_write_data_bits_strb   (fsa_sram_wstrb),
    .io_fsa_sram_axi_write_resp_ready       (fsa_sram_bready),
    .io_fsa_sram_axi_write_resp_valid       (fsa_sram_bvalid),
    .io_fsa_sram_axi_write_resp_bits_id     (fsa_sram_bid),
    .io_fsa_sram_axi_write_resp_bits_resp   (fsa_sram_bresp),
    .io_fsa_sram_axi_read_addr_ready        (fsa_sram_arready),
    .io_fsa_sram_axi_read_addr_valid        (fsa_sram_arvalid),
    .io_fsa_sram_axi_read_addr_bits_addr    (fsa_sram_araddr),
    .io_fsa_sram_axi_read_addr_bits_prot    (3'b000),
    .io_fsa_sram_axi_read_addr_bits_id      (fsa_sram_arid),
    .io_fsa_sram_axi_read_addr_bits_len     (fsa_sram_arlen),
    .io_fsa_sram_axi_read_addr_bits_size    (fsa_sram_arsize),
    .io_fsa_sram_axi_read_addr_bits_burst   (fsa_sram_arburst),
    .io_fsa_sram_axi_read_addr_bits_lock    (1'b0),
    .io_fsa_sram_axi_read_addr_bits_cache   (4'b0000),
    .io_fsa_sram_axi_read_addr_bits_qos     (4'b0000),
    .io_fsa_sram_axi_read_addr_bits_region  (4'b0000),
    .io_fsa_sram_axi_read_data_ready        (fsa_sram_rready),
    .io_fsa_sram_axi_read_data_valid        (fsa_sram_rvalid),
    .io_fsa_sram_axi_read_data_bits_data    (fsa_sram_rdata),
    .io_fsa_sram_axi_read_data_bits_id      (fsa_sram_rid),
    .io_fsa_sram_axi_read_data_bits_resp    (fsa_sram_rresp),
    .io_fsa_sram_axi_read_data_bits_last    (fsa_sram_rlast)
  );
endmodule