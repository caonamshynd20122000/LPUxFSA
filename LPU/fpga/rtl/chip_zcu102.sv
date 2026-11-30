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

module chip_zcu102
    #(parameter MemInitFile = "",
      parameter int ClockFrequencyMhz = 100,
      parameter int IspClockFrequencyMhz = 10,
      parameter int SpimClockFrequencyMhz = 100,
      parameter int BootAddr = 0,
      parameter int EnableAutoboot = 0,
      parameter int ItcmSizeKBytes = 8,
      parameter int DtcmSizeKBytes = 32
) (
     input spi_clk_i,
     input spi_csb_i,
     input spi_mosi_i,
     output logic spi_miso_o,
     output logic spim_sclk_o,
     output logic spim_csb_o,
     output logic spim_mosi_o,
     input spim_miso_i,
     output logic spim_flash_sclk_o,
     output logic spim_flash_csb_o,
     output logic spim_flash_mosi_o,
     input spim_flash_miso_i,
     output logic spim_flash_rst_no,
     inout wire [3:0] gpio,
     output [1 : 0] uart_tx_o,
     input [1 : 0] uart_rx_i,
     inout wire i2c_scl,
     inout wire i2c_sda,
     output logic io_halted,
     output logic io_fault,
     output logic io_ddr_mem_axi_aw_ready,
     output logic io_ddr_mem_axi_ar_ready,
     output logic c0_ddr4_act_n,
     output logic [16:0] c0_ddr4_adr,
     output logic [1:0] c0_ddr4_ba,
     output logic [1:0] c0_ddr4_bg,
     output logic [1:0] c0_ddr4_cke,
     output logic [1:0] c0_ddr4_odt,
     output logic [1:0] c0_ddr4_cs_n,
     output logic [0:0] c0_ddr4_ck_t,
     output logic [0:0] c0_ddr4_ck_c,
     output logic c0_ddr4_reset_n,
     output logic c0_ddr4_parity,
     inout wire [1:0] c0_ddr4_dm_dbi_n,
     inout wire [71:0] c0_ddr4_dq,
     inout wire [17:0] c0_ddr4_dqs_c,
     inout wire [17:0] c0_ddr4_dqs_t,
     input logic c0_sys_clk_p,
     input logic c0_sys_clk_n,
     output logic ddr_cal_complete_o,
     output ddr_ui_clk,
     output ddr_ui_clk_sync_rst,
     input tck_i,
     input tms_i,
     input trst_ni,
     input td_i,
     output td_o
    );

  logic clk;
  logic rst_n;
  logic clk_isp;
  logic clk_spim;
  logic locked;
  logic eos;
  logic mig_sys_rst;
  logic c0_init_calib_complete;
  logic c0_ddr4_ui_clk;
  logic c0_ddr4_ui_clk_sync_rst;

  // Fallback for DDR4 stub: drive everything in DDR domain from main PL clock.
  // This ensures AXI handshakes and crossbar async FIFOs have a toggle source.
  assign ddr_ui_clk = clk;
  assign ddr_ui_clk_sync_rst = ~ps_resetn0;

  //================================================================
  //== PS wrapper: provides FCLK0 (~100 MHz) and PL active-low reset
  //================================================================
  logic ps_fclk0;
  logic ps_resetn0;
  logic [31:0] soc_ddr4_awaddr;
  logic [31:0] soc_ddr4_araddr;
  logic        soc_ddr4_awvalid, soc_ddr4_awready;
  logic        soc_ddr4_arvalid, soc_ddr4_arready;
  // DDR4 port (C1) — full AXI channels for ddr4 device at 0xC0000000
  logic         soc_ddr4_awid;
  logic [7:0]   soc_ddr4_awlen;
  logic [2:0]   soc_ddr4_awsize;
  logic [1:0]   soc_ddr4_awburst;
  logic         soc_ddr4_awlock;
  logic [3:0]   soc_ddr4_awcache;
  logic [2:0]   soc_ddr4_awprot;
  logic [3:0]   soc_ddr4_awqos;
  logic         soc_ddr4_wvalid;
  logic         soc_ddr4_wready;
  logic [255:0] soc_ddr4_wdata;
  logic [31:0]  soc_ddr4_wstrb;
  logic         soc_ddr4_wlast;
  logic         soc_ddr4_bvalid;
  logic         soc_ddr4_bready;
  logic         soc_ddr4_bid;
  logic [1:0]   soc_ddr4_bresp;
  logic         soc_ddr4_arid;
  logic [7:0]   soc_ddr4_arlen;
  logic [2:0]   soc_ddr4_arsize;
  logic [1:0]   soc_ddr4_arburst;
  logic         soc_ddr4_arlock;
  logic [3:0]   soc_ddr4_arcache;
  logic [2:0]   soc_ddr4_arprot;
  logic [3:0]   soc_ddr4_arqos;
  logic         soc_ddr4_rvalid;
  logic         soc_ddr4_rready;
  logic [255:0] soc_ddr4_rdata;
  logic         soc_ddr4_rid;
  logic [1:0]   soc_ddr4_rresp;
  logic         soc_ddr4_rlast;
  logic [39:0]  soc_ddr4_awaddr_ext, soc_ddr4_araddr_ext;
  assign soc_ddr4_awaddr_ext = {8'b0, soc_ddr4_awaddr};
  assign soc_ddr4_araddr_ext = {8'b0, soc_ddr4_araddr};

  // Debug Host AXI signals from PS
  logic        ps_debug_awvalid, ps_debug_awready;
  logic [31:0] ps_debug_awaddr;
  logic [2:0]  ps_debug_awprot;
  logic [7:0]  ps_debug_awlen;
  logic [2:0]  ps_debug_awsize;
  logic [1:0]  ps_debug_awburst;
  logic [3:0]  ps_debug_awcache;
  logic        ps_debug_awlock;
  logic [3:0]  ps_debug_awqos;
  logic [15:0] ps_debug_awuser;
  logic        ps_debug_wvalid,  ps_debug_wready;
  logic [31:0] ps_debug_wdata;
  logic        ps_debug_wlast;
  logic [3:0]  ps_debug_wstrb;
  logic        ps_debug_bvalid,  ps_debug_bready;
  logic [1:0]  ps_debug_bresp;
  logic        ps_debug_arvalid, ps_debug_arready;
  logic [31:0] ps_debug_araddr;
  logic [2:0]  ps_debug_arprot;
  logic [7:0]  ps_debug_arlen;
  logic [2:0]  ps_debug_arsize;
  logic [1:0]  ps_debug_arburst;
  logic [3:0]  ps_debug_arcache;
  logic        ps_debug_arlock;
  logic [3:0]  ps_debug_arqos;
  logic [15:0] ps_debug_aruser;
  logic        ps_debug_rvalid,  ps_debug_rready;
  logic [31:0] ps_debug_rdata;
  logic [1:0]  ps_debug_rresp;
  logic        ps_debug_rlast;

  zynq_ps_subsystem_wrapper i_ps (
    .fclk_clk0    (ps_fclk0),
    .pl_resetn0   (ps_resetn0),
    // gpio_in feeds AXI GPIO readable by PS at 0xA0000000
    //   [0]    = io_halted        (0 = CPU running)
    //   [1]    = io_fault         (0 = no fault)
    //   [28:2] = count_diag_gray  (Gray-coded; safe to read across PS/PL boundary)
    .gpio_in      ({3'b0, count_diag_gray, io_fault, io_halted}),
    // npu_uart_tx: NPU UART0 TX routed into BD for AXI UART Lite relay (v43+)
    .npu_uart_tx  (uart_sideband_o[0].cio_tx),

    // Debug Host AXI signals (v44+)
    .debug_host_awvalid (ps_debug_awvalid),
    .debug_host_awready (ps_debug_awready),
    .debug_host_awaddr  (ps_debug_awaddr),
    .debug_host_awprot  (ps_debug_awprot),
    .debug_host_awlen   (ps_debug_awlen),
    .debug_host_awsize  (ps_debug_awsize),
    .debug_host_awburst (ps_debug_awburst),
    .debug_host_awcache (ps_debug_awcache),
    .debug_host_awlock  (ps_debug_awlock),
    .debug_host_awqos   (ps_debug_awqos),
    .debug_host_awuser  (ps_debug_awuser),
    .debug_host_wvalid  (ps_debug_wvalid),
    .debug_host_wready  (ps_debug_wready),
    .debug_host_wdata   (ps_debug_wdata),
    .debug_host_wlast   (ps_debug_wlast),
    .debug_host_wstrb   (ps_debug_wstrb),
    .debug_host_bvalid  (ps_debug_bvalid),
    .debug_host_bready  (ps_debug_bready),
    .debug_host_bresp   (ps_debug_bresp),
    .debug_host_arvalid (ps_debug_arvalid),
    .debug_host_arready (ps_debug_arready),
    .debug_host_araddr  (ps_debug_araddr),
    .debug_host_arprot  (ps_debug_arprot),
    .debug_host_arlen   (ps_debug_arlen),
    .debug_host_arsize  (ps_debug_arsize),
    .debug_host_arburst (ps_debug_arburst),
    .debug_host_arcache (ps_debug_arcache),
    .debug_host_arlock  (ps_debug_arlock),
    .debug_host_arqos   (ps_debug_arqos),
    .debug_host_aruser  (ps_debug_aruser),
    .debug_host_rvalid  (ps_debug_rvalid),
    .debug_host_rready  (ps_debug_rready),
    .debug_host_rdata   (ps_debug_rdata),
    .debug_host_rresp   (ps_debug_rresp),
    .debug_host_rlast   (ps_debug_rlast),

    // NPU 0xC0000000 path: generated BD wrapper owns ddr4_smc + real MIG.
    .ddr4_npu_axi_awvalid (soc_ddr4_awvalid),
    .ddr4_npu_axi_awready (soc_ddr4_awready),
    .ddr4_npu_axi_awaddr  (soc_ddr4_awaddr_ext),
    .ddr4_npu_axi_awid    (soc_ddr4_awid),
    .ddr4_npu_axi_awlen   (soc_ddr4_awlen),
    .ddr4_npu_axi_awsize  (soc_ddr4_awsize),
    .ddr4_npu_axi_awburst (soc_ddr4_awburst),
    .ddr4_npu_axi_awlock  (soc_ddr4_awlock),
    .ddr4_npu_axi_awcache (soc_ddr4_awcache),
    .ddr4_npu_axi_awprot  (soc_ddr4_awprot),
    .ddr4_npu_axi_awqos   (soc_ddr4_awqos),
    .ddr4_npu_axi_wvalid  (soc_ddr4_wvalid),
    .ddr4_npu_axi_wready  (soc_ddr4_wready),
    .ddr4_npu_axi_wdata   (soc_ddr4_wdata),
    .ddr4_npu_axi_wstrb   (soc_ddr4_wstrb),
    .ddr4_npu_axi_wlast   (soc_ddr4_wlast),
    .ddr4_npu_axi_bvalid  (soc_ddr4_bvalid),
    .ddr4_npu_axi_bready  (soc_ddr4_bready),
    .ddr4_npu_axi_bid     (soc_ddr4_bid),
    .ddr4_npu_axi_bresp   (soc_ddr4_bresp),
    .ddr4_npu_axi_arvalid (soc_ddr4_arvalid),
    .ddr4_npu_axi_arready (soc_ddr4_arready),
    .ddr4_npu_axi_araddr  (soc_ddr4_araddr_ext),
    .ddr4_npu_axi_arid    (soc_ddr4_arid),
    .ddr4_npu_axi_arlen   (soc_ddr4_arlen),
    .ddr4_npu_axi_arsize  (soc_ddr4_arsize),
    .ddr4_npu_axi_arburst (soc_ddr4_arburst),
    .ddr4_npu_axi_arlock  (soc_ddr4_arlock),
    .ddr4_npu_axi_arcache (soc_ddr4_arcache),
    .ddr4_npu_axi_arprot  (soc_ddr4_arprot),
    .ddr4_npu_axi_arqos   (soc_ddr4_arqos),
    .ddr4_npu_axi_rvalid  (soc_ddr4_rvalid),
    .ddr4_npu_axi_rready  (soc_ddr4_rready),
    .ddr4_npu_axi_rdata   (soc_ddr4_rdata),
    .ddr4_npu_axi_rid     (soc_ddr4_rid),
    .ddr4_npu_axi_rresp   (soc_ddr4_rresp),
    .ddr4_npu_axi_rlast   (soc_ddr4_rlast),

    .c0_ddr4_act_n            (c0_ddr4_act_n),
    .c0_ddr4_adr              (c0_ddr4_adr),
    .c0_ddr4_ba               (c0_ddr4_ba),
    .c0_ddr4_bg               (c0_ddr4_bg[0]),
    .c0_ddr4_cke              (c0_ddr4_cke[0]),
    .c0_ddr4_odt              (c0_ddr4_odt[0]),
    .c0_ddr4_cs_n             (c0_ddr4_cs_n[0]),
    .c0_ddr4_ck_t             (c0_ddr4_ck_t),
    .c0_ddr4_ck_c             (c0_ddr4_ck_c),
    .c0_ddr4_reset_n          (c0_ddr4_reset_n),
    .c0_ddr4_dm_dbi_n         (c0_ddr4_dm_dbi_n),
    .c0_ddr4_dq               (c0_ddr4_dq[15:0]),
    .c0_ddr4_dqs_c            (c0_ddr4_dqs_c[1:0]),
    .c0_ddr4_dqs_t            (c0_ddr4_dqs_t[1:0]),
    .c0_init_calib_complete   (c0_init_calib_complete),
    .c0_sys_clk_clk_p         (c0_sys_clk_p),
    .c0_sys_clk_clk_n         (c0_sys_clk_n),
    .sys_rst                  (mig_sys_rst)
  );

  //================================================================
  //== STARTUPE3 Primitive for reliable FPGA startup
  //================================================================
  STARTUPE3 i_startupe3 (
      .EOS(eos),
      // --- Unused ports, connect to dummy wires or tie off ---
      .CFGCLK(),
      .CFGMCLK(),
      .PREQ(),
      // --- Tie off unused inputs ---
      .GSR(1'b0),
      .GTS(1'b0),
      .KEYCLEARB(1'b0),
      .PACK(1'b0),
      .USRCCLKO(1'b0),
      .USRCCLKTS(1'b0),
      .USRDONEO(1'b0),
      .USRDONETS(1'b0)
  );

  //================================================================
  //== Combined Reset Logic for DDR4 MIG
  //================================================================
  assign mig_sys_rst = (~locked) | (~eos) | (~ps_resetn0);

  top_pkg::uart_sideband_i_t[1 : 0] uart_sideband_i;
  top_pkg::uart_sideband_o_t[1 : 0] uart_sideband_o;

  assign uart_sideband_i[0].cio_rx = uart_rx_i[0];
  assign uart_sideband_i[1].cio_rx = uart_rx_i[1];
  assign uart_tx_o[0] = uart_sideband_o[0].cio_tx;
  assign uart_tx_o[1] = uart_sideband_o[1].cio_tx;

  wire [3:0] gpio_out;
  wire [3:0] gpio_en;
  wire [3:0] gpio_in;

  genvar i;
  generate
    for (i = 0; i < 4; i = i + 1) begin : gen_gpio_iobuf
      IOBUF i_iobuf (
        .O(gpio_in[i]),
        .IO(gpio[i]),
        .I(gpio_out[i]),
        .T(~gpio_en[i]) // T is active low enable (Tristate)
      );
    end
  endgenerate

  logic scl_in, scl_out, scl_en;
  logic sda_in, sda_out, sda_en;

  IOBUF i_scl_iobuf (.O(scl_in), .IO(i2c_scl), .I(scl_out), .T(~scl_en));
  IOBUF i_sda_iobuf (.O(sda_in), .IO(i2c_sda), .I(sda_out), .T(~sda_en));

  assign ddr_cal_complete_o = c0_init_calib_complete;
  logic dbg_clk;
  logic [63:0] dbg_rd_data_cmp;
  logic [63:0] dbg_expected_data;
  logic [2:0] dbg_cal_seq;
  logic [31:0] dbg_cal_seq_cnt;
  logic [7:0] dbg_cal_seq_rd_cnt;
  logic dbg_rd_valid;
  logic [5:0] dbg_cmp_byte;
  logic [63:0] dbg_rd_data;
  logic [15:0] dbg_cplx_config;
  logic [1:0] dbg_cplx_status;
  logic [27:0] dbg_io_address;
  logic dbg_pllGate;
  logic [19:0] dbg_phy2clb_fixdly_rdy_low;
  logic [19:0] dbg_phy2clb_fixdly_rdy_upp;
  logic [19:0] dbg_phy2clb_phy_rdy_low;
  logic [19:0] dbg_phy2clb_phy_rdy_upp;
  logic [127:0] cal_r0_status;
  logic [8:0] cal_post_status;
  logic c0_ddr4_s_axi_ctrl_awvalid;
  logic c0_ddr4_s_axi_ctrl_awready;
  logic [31:0] c0_ddr4_s_axi_ctrl_awaddr;
  logic c0_ddr4_s_axi_ctrl_wvalid;
  logic c0_ddr4_s_axi_ctrl_wready;
  logic [31:0] c0_ddr4_s_axi_ctrl_wdata;
  logic c0_ddr4_s_axi_ctrl_bvalid;
  logic c0_ddr4_s_axi_ctrl_bready;
  logic [1:0] c0_ddr4_s_axi_ctrl_bresp;
  logic c0_ddr4_s_axi_ctrl_arvalid;
  logic c0_ddr4_s_axi_ctrl_arready;
  logic [31:0] c0_ddr4_s_axi_ctrl_araddr;
  logic c0_ddr4_s_axi_ctrl_rvalid;
  logic c0_ddr4_s_axi_ctrl_rready;
  logic [31:0] c0_ddr4_s_axi_ctrl_rdata;
  logic [1:0] c0_ddr4_s_axi_ctrl_rresp;
  logic c0_ddr4_interrupt;
  logic c0_ddr4_aresetn;
  logic [0:0] c0_ddr4_s_axi_awid;
  logic [7:0] c0_ddr4_s_axi_awlen;
  logic [2:0] c0_ddr4_s_axi_awsize;
  logic [1:0] c0_ddr4_s_axi_awburst;
  logic [0:0] c0_ddr4_s_axi_awlock;
  logic [3:0] c0_ddr4_s_axi_awcache;
  logic [2:0] c0_ddr4_s_axi_awprot;
  logic [3:0] c0_ddr4_s_axi_awqos;
  logic c0_ddr4_s_axi_awvalid;
  logic c0_ddr4_s_axi_awready;
  logic c0_ddr4_s_axi_wvalid;
  logic c0_ddr4_s_axi_wready;
  logic [255:0] c0_ddr4_s_axi_wdata;
  logic [31:0] c0_ddr4_s_axi_wstrb;
  logic c0_ddr4_s_axi_wlast;
  logic c0_ddr4_s_axi_bready;
  logic [0:0] c0_ddr4_s_axi_bid;
  logic [1:0] c0_ddr4_s_axi_bresp;
  logic c0_ddr4_s_axi_bvalid;
  logic [31:0] soc_ddr_awaddr;
  logic [33:0] c0_ddr4_s_axi_awaddr;
  // SoC provides 32-bit AXI address; DDR MIG port is 34-bit (16 GiB space).
  // Upper 2 bits tied to zero — SoC is limited to the lower 4 GiB of DDR.
  assign c0_ddr4_s_axi_awaddr = {2'b0, soc_ddr_awaddr};

  logic [31:0] soc_ddr_araddr;
  logic [33:0] c0_ddr4_s_axi_araddr;
  assign c0_ddr4_s_axi_araddr = {2'b0, soc_ddr_araddr};

  logic [7:0] c0_ddr4_s_axi_arlen;
  logic [2:0] c0_ddr4_s_axi_arsize;
  logic [1:0] c0_ddr4_s_axi_arburst;
  logic [0:0] c0_ddr4_s_axi_arlock;
  logic [3:0] c0_ddr4_s_axi_arcache;
  logic [2:0] c0_ddr4_s_axi_arprot;
  logic [3:0] c0_ddr4_s_axi_arqos;
  logic c0_ddr4_s_axi_arvalid;
  logic c0_ddr4_s_axi_arready;
  logic c0_ddr4_s_axi_rready;
  logic [0:0] c0_ddr4_s_axi_rid;
  logic [255:0] c0_ddr4_s_axi_rdata;
  logic [1:0] c0_ddr4_s_axi_rresp;
  logic c0_ddr4_s_axi_rlast;
  logic c0_ddr4_s_axi_rvalid;
  logic [511:0] dbg_bus;
  assign io_ddr_mem_axi_aw_ready = c0_ddr4_s_axi_awready;
  assign io_ddr_mem_axi_ar_ready = c0_ddr4_s_axi_arready;
  assign c0_ddr4_aresetn = ps_resetn0;

  // NPU 0x80000000 path remains a tiny OK responder. The escape hatch only
  // routes the 0xC0000000 DDR4 path to the real PL MIG.
  assign c0_ddr4_s_axi_awready = 1'b1;
  assign c0_ddr4_s_axi_wready  = 1'b1;
  assign c0_ddr4_s_axi_arready = 1'b1;
  assign c0_ddr4_s_axi_bvalid  = c0_ddr4_s_axi_awvalid & c0_ddr4_s_axi_wvalid & c0_ddr4_s_axi_wlast;
  assign c0_ddr4_s_axi_bid     = c0_ddr4_s_axi_awid;
  assign c0_ddr4_s_axi_bresp   = 2'b00;
  assign c0_ddr4_s_axi_rvalid  = c0_ddr4_s_axi_arvalid;
  assign c0_ddr4_s_axi_rid     = c0_ddr4_s_axi_arid;
  assign c0_ddr4_s_axi_rdata   = '0;
  assign c0_ddr4_s_axi_rresp   = 2'b00;
  assign c0_ddr4_s_axi_rlast   = 1'b1;

  assign c0_ddr4_s_axi_ctrl_awready = 1'b1;
  assign c0_ddr4_s_axi_ctrl_wready  = 1'b1;
  assign c0_ddr4_s_axi_ctrl_bvalid  = c0_ddr4_s_axi_ctrl_awvalid & c0_ddr4_s_axi_ctrl_wvalid;
  assign c0_ddr4_s_axi_ctrl_bresp   = 2'b00;
  assign c0_ddr4_s_axi_ctrl_arready = 1'b1;
  assign c0_ddr4_s_axi_ctrl_rvalid  = c0_ddr4_s_axi_ctrl_arvalid;
  assign c0_ddr4_s_axi_ctrl_rdata   = 32'h0;
  assign c0_ddr4_s_axi_ctrl_rresp   = 2'b00;
  assign c0_ddr4_interrupt          = 1'b0;

  assign c0_ddr4_bg[1]   = 1'b0;
  assign c0_ddr4_cke[1]  = 1'b0;
  assign c0_ddr4_odt[1]  = 1'b0;
  assign c0_ddr4_cs_n[1] = 1'b1;
  assign c0_ddr4_parity  = 1'b0;
  assign dbg_bus         = '0;

  // v17: PS FCLK0 (100 MHz) as system clock; ps_resetn0 as active-low PL reset.
  // clkgen_wrapper removed — PS PLLs provide all clocks, no MMCM needed.
  //
  // Reset note: rst_n / rst_board_i is the Zynq PS active-low asynchronous PL reset.
  // The internal RTL standard (synchronous active-high) applies to sub-modules we write;
  // the top-level FPGA wrapper must use what the PS hard block provides. lpu_soc
  // receives rst_board_i and handles internal synchronization.
  assign clk      = ps_fclk0;
  assign clk_isp  = ps_fclk0;
  assign clk_spim = ps_fclk0;
  assign rst_n    = ps_resetn0;
  assign locked   = 1'b1;

  // v18: PL runs on PS FCLK0 (100 MHz), reset from ps_resetn0.
  // io_halted driven by SoC CPU (halted signal from lpu_soc).

  logic [26:0] count_diag;
  always_ff @(posedge clk) count_diag <= count_diag + 1;
  // Gray code: only 1 bit changes per tick — safe to read across PS/PL boundary
  logic [26:0] count_diag_gray;
  assign count_diag_gray = count_diag ^ (count_diag >> 1);

  logic dm_req_valid, dm_req_ready;
  dm::dmi_req_t dm_req;
  logic dm_rsp_valid, dm_rsp_ready;
  dm::dmi_resp_t dm_rsp;
  logic dmi_rst_n;

  dmi_jtag #(.IdcodeValue(32'h04f5484d)) i_jtag (
    .clk_i(clk),
    .rst_ni(rst_n),
    .testmode_i(1'b0),
    .test_rst_ni(1'b1),
    .dmi_rst_no(dmi_rst_n),
    .dmi_req_o(dm_req),
    .dmi_req_valid_o(dm_req_valid),
    .dmi_req_ready_i(dm_req_ready),
    .dmi_resp_i(dm_rsp),
    .dmi_resp_ready_o(dm_rsp_ready),
    .dmi_resp_valid_i(dm_rsp_valid),
    .tck_i(tck_i),
    .tms_i(tms_i),
    .trst_ni(trst_ni),
    .td_i(td_i),
    .td_o(td_o),
    .tdo_oe_o(/*tdo_oe_o*/)
  );

  lpu_soc #(.MemInitFile(MemInitFile),
                 .ClockFrequencyMhz(ClockFrequencyMhz),
                 .SpimClockFrequencyMhz(SpimClockFrequencyMhz),
                 .EnableAutoboot(EnableAutoboot),
                 .ItcmSizeKBytes(ItcmSizeKBytes),
                 .DtcmSizeKBytes(DtcmSizeKBytes))
  i_lpu_soc(
    .clk_i(clk),
    .rst_board_i(rst_n),
    .spi_clk_i(spi_clk_i),
    .spi_csb_i(spi_csb_i),
    .spi_mosi_i(spi_mosi_i),
    .spi_miso_o(spi_miso_o),
    .spim_sclk_o(spim_sclk_o),
    .spim_csb_o(spim_csb_o),
    .spim_mosi_o(spim_mosi_o),
    .spim_miso_i(spim_miso_i),
    .spim_clk_i(clk_spim),
    .boot_addr_i(BootAddr),
    .spim_flash_sclk_o(spim_flash_sclk_o),
    .spim_flash_csb_o(spim_flash_csb_o),
    .spim_flash_mosi_o(spim_flash_mosi_o),
    .spim_flash_miso_i(spim_flash_miso_i),
    .spim_flash_clk_i(clk_spim),
    .spim_flash_rst_no(spim_flash_rst_no),
    .gpio_o(gpio_out),
    .gpio_en_o(gpio_en),
    .gpio_i(gpio_in),
    .scanmode_i('0),
    .uart_sideband_i(uart_sideband_i),
    .uart_sideband_o(uart_sideband_o),
    .scl_i(scl_in),
    .scl_o(scl_out),
    .scl_en_o(scl_en),
    .sda_i(sda_in),
    .sda_o(sda_out),
    .sda_en_o(sda_en),
    .io_halted(io_halted),
    .io_fault(io_fault),
    .ddr_clk_i(clk),
    .ddr_rst(~ps_resetn0),
    .io_ddr_ctrl_axi_aw_valid(c0_ddr4_s_axi_ctrl_awvalid),
    .io_ddr_ctrl_axi_aw_ready(c0_ddr4_s_axi_ctrl_awready),
    .io_ddr_ctrl_axi_aw_bits_addr(c0_ddr4_s_axi_ctrl_awaddr),
    .io_ddr_ctrl_axi_w_valid(c0_ddr4_s_axi_ctrl_wvalid),
    .io_ddr_ctrl_axi_w_ready(c0_ddr4_s_axi_ctrl_wready),
    .io_ddr_ctrl_axi_w_bits_data(c0_ddr4_s_axi_ctrl_wdata),
    .io_ddr_ctrl_axi_b_valid(c0_ddr4_s_axi_ctrl_bvalid),
    .io_ddr_ctrl_axi_b_ready(c0_ddr4_s_axi_ctrl_bready),
    .io_ddr_ctrl_axi_b_bits_resp(c0_ddr4_s_axi_ctrl_bresp),
    .io_ddr_ctrl_axi_ar_valid(c0_ddr4_s_axi_ctrl_arvalid),
    .io_ddr_ctrl_axi_ar_ready(c0_ddr4_s_axi_ctrl_arready),
    .io_ddr_ctrl_axi_ar_bits_addr(c0_ddr4_s_axi_ctrl_araddr),
    .io_ddr_ctrl_axi_r_valid(c0_ddr4_s_axi_ctrl_rvalid),
    .io_ddr_ctrl_axi_r_ready(c0_ddr4_s_axi_rready),
    .io_ddr_ctrl_axi_r_bits_data(c0_ddr4_s_axi_ctrl_rdata),
    .io_ddr_ctrl_axi_r_bits_resp(c0_ddr4_s_axi_ctrl_rresp),
    .io_ddr_mem_axi_aw_valid(c0_ddr4_s_axi_awvalid),
    .io_ddr_mem_axi_aw_ready(c0_ddr4_s_axi_awready),
    .io_ddr_mem_axi_aw_bits_addr(soc_ddr_awaddr),
    .io_ddr_mem_axi_aw_bits_prot(c0_ddr4_s_axi_awprot),
    .io_ddr_mem_axi_aw_bits_id(c0_ddr4_s_axi_awid),
    .io_ddr_mem_axi_aw_bits_len(c0_ddr4_s_axi_awlen),
    .io_ddr_mem_axi_aw_bits_size(c0_ddr4_s_axi_awsize),
    .io_ddr_mem_axi_aw_bits_burst(c0_ddr4_s_axi_awburst),
    .io_ddr_mem_axi_aw_bits_lock(c0_ddr4_s_axi_awlock),
    .io_ddr_mem_axi_aw_bits_cache(c0_ddr4_s_axi_awcache),
    .io_ddr_mem_axi_aw_bits_qos(c0_ddr4_s_axi_awqos),
    .io_ddr_mem_axi_w_valid(c0_ddr4_s_axi_wvalid),
    .io_ddr_mem_axi_w_ready(c0_ddr4_s_axi_wready),
    .io_ddr_mem_axi_w_bits_data(c0_ddr4_s_axi_wdata),
    .io_ddr_mem_axi_w_bits_last(c0_ddr4_s_axi_wlast),
    .io_ddr_mem_axi_w_bits_strb(c0_ddr4_s_axi_wstrb),
    .io_ddr_mem_axi_b_valid(c0_ddr4_s_axi_bvalid),
    .io_ddr_mem_axi_b_ready(c0_ddr4_s_axi_bready),
    .io_ddr_mem_axi_b_bits_id(c0_ddr4_s_axi_bid),
    .io_ddr_mem_axi_b_bits_resp(c0_ddr4_s_axi_bresp),
    .io_ddr_mem_axi_ar_valid(c0_ddr4_s_axi_arvalid),
    .io_ddr_mem_axi_ar_ready(c0_ddr4_s_axi_arready),
    .io_ddr_mem_axi_ar_bits_addr(soc_ddr_araddr),
    .io_ddr_mem_axi_ar_bits_prot(c0_ddr4_s_axi_arprot),
    .io_ddr_mem_axi_ar_bits_id(c0_ddr4_s_axi_arid),
    .io_ddr_mem_axi_ar_bits_len(c0_ddr4_s_axi_arlen),
    .io_ddr_mem_axi_ar_bits_size(c0_ddr4_s_axi_arsize),
    .io_ddr_mem_axi_ar_bits_burst(c0_ddr4_s_axi_arburst),
    .io_ddr_mem_axi_ar_bits_lock(c0_ddr4_s_axi_arlock),
    .io_ddr_mem_axi_ar_bits_cache(c0_ddr4_s_axi_arcache),
    .io_ddr_mem_axi_ar_bits_qos(c0_ddr4_s_axi_arqos),
    .io_ddr_mem_axi_r_valid(c0_ddr4_s_axi_rvalid),
    .io_ddr_mem_axi_r_ready(c0_ddr4_s_axi_rready),
    .io_ddr_mem_axi_r_bits_data(c0_ddr4_s_axi_rdata),
    .io_ddr_mem_axi_r_bits_id(c0_ddr4_s_axi_rid),
    .io_ddr_mem_axi_r_bits_resp(c0_ddr4_s_axi_rresp),
    .io_ddr_mem_axi_r_bits_last(c0_ddr4_s_axi_rlast),
    // DDR4 AXI Interface — ddr4 device at 0xC0000000, routed to stub C1 port
    .io_ddr4_axi_aw_valid(soc_ddr4_awvalid),
    .io_ddr4_axi_aw_ready(soc_ddr4_awready),
    .io_ddr4_axi_aw_bits_addr(soc_ddr4_awaddr),
    .io_ddr4_axi_aw_bits_prot(soc_ddr4_awprot),
    .io_ddr4_axi_aw_bits_id(soc_ddr4_awid),
    .io_ddr4_axi_aw_bits_len(soc_ddr4_awlen),
    .io_ddr4_axi_aw_bits_size(soc_ddr4_awsize),
    .io_ddr4_axi_aw_bits_burst(soc_ddr4_awburst),
    .io_ddr4_axi_aw_bits_lock(soc_ddr4_awlock),
    .io_ddr4_axi_aw_bits_cache(soc_ddr4_awcache),
    .io_ddr4_axi_aw_bits_qos(soc_ddr4_awqos),
    .io_ddr4_axi_aw_bits_region(),
    .io_ddr4_axi_w_valid(soc_ddr4_wvalid),
    .io_ddr4_axi_w_ready(soc_ddr4_wready),
    .io_ddr4_axi_w_bits_data(soc_ddr4_wdata),
    .io_ddr4_axi_w_bits_last(soc_ddr4_wlast),
    .io_ddr4_axi_w_bits_strb(soc_ddr4_wstrb),
    .io_ddr4_axi_b_valid(soc_ddr4_bvalid),
    .io_ddr4_axi_b_ready(soc_ddr4_bready),
    .io_ddr4_axi_b_bits_id(soc_ddr4_bid),
    .io_ddr4_axi_b_bits_resp(soc_ddr4_bresp),
    .io_ddr4_axi_ar_valid(soc_ddr4_arvalid),
    .io_ddr4_axi_ar_ready(soc_ddr4_arready),
    .io_ddr4_axi_ar_bits_addr(soc_ddr4_araddr),
    .io_ddr4_axi_ar_bits_prot(soc_ddr4_arprot),
    .io_ddr4_axi_ar_bits_id(soc_ddr4_arid),
    .io_ddr4_axi_ar_bits_len(soc_ddr4_arlen),
    .io_ddr4_axi_ar_bits_size(soc_ddr4_arsize),
    .io_ddr4_axi_ar_bits_burst(soc_ddr4_arburst),
    .io_ddr4_axi_ar_bits_lock(soc_ddr4_arlock),
    .io_ddr4_axi_ar_bits_cache(soc_ddr4_arcache),
    .io_ddr4_axi_ar_bits_qos(soc_ddr4_arqos),
    .io_ddr4_axi_ar_bits_region(),
    .io_ddr4_axi_r_valid(soc_ddr4_rvalid),
    .io_ddr4_axi_r_ready(soc_ddr4_rready),
    .io_ddr4_axi_r_bits_data(soc_ddr4_rdata),
    .io_ddr4_axi_r_bits_id(soc_ddr4_rid),
    .io_ddr4_axi_r_bits_resp(soc_ddr4_rresp),
    .io_ddr4_axi_r_bits_last(soc_ddr4_rlast),
    // Debug Host AXI Interface
    .io_debug_host_axi_aw_valid(ps_debug_awvalid),
    .io_debug_host_axi_aw_ready(ps_debug_awready),
    .io_debug_host_axi_aw_bits_addr(ps_debug_awaddr),
    .io_debug_host_axi_aw_bits_prot(ps_debug_awprot),
    .io_debug_host_axi_aw_bits_id(4'h0),
    .io_debug_host_axi_aw_bits_len(ps_debug_awlen),
    .io_debug_host_axi_aw_bits_size(ps_debug_awsize),
    .io_debug_host_axi_aw_bits_burst(ps_debug_awburst),
    .io_debug_host_axi_aw_bits_lock(ps_debug_awlock),
    .io_debug_host_axi_aw_bits_cache(ps_debug_awcache),
    .io_debug_host_axi_aw_bits_qos(ps_debug_awqos),
    .io_debug_host_axi_aw_bits_region(4'h0),
    .io_debug_host_axi_w_valid(ps_debug_wvalid),
    .io_debug_host_axi_w_ready(ps_debug_wready),
    .io_debug_host_axi_w_bits_data(ps_debug_wdata),
    .io_debug_host_axi_w_bits_last(ps_debug_wlast),
    .io_debug_host_axi_w_bits_strb(ps_debug_wstrb),
    .io_debug_host_axi_b_valid(ps_debug_bvalid),
    .io_debug_host_axi_b_ready(ps_debug_bready),
    .io_debug_host_axi_b_bits_id(),
    .io_debug_host_axi_b_bits_resp(ps_debug_bresp),
    .io_debug_host_axi_ar_valid(ps_debug_arvalid),
    .io_debug_host_axi_ar_ready(ps_debug_arready),
    .io_debug_host_axi_ar_bits_addr(ps_debug_araddr),
    .io_debug_host_axi_ar_bits_prot(ps_debug_arprot),
    .io_debug_host_axi_ar_bits_id(4'h0),
    .io_debug_host_axi_ar_bits_len(ps_debug_arlen),
    .io_debug_host_axi_ar_bits_size(ps_debug_arsize),
    .io_debug_host_axi_ar_bits_burst(ps_debug_arburst),
    .io_debug_host_axi_ar_bits_lock(ps_debug_arlock),
    .io_debug_host_axi_ar_bits_cache(ps_debug_arcache),
    .io_debug_host_axi_ar_bits_qos(ps_debug_arqos),
    .io_debug_host_axi_ar_bits_region(4'h0),
    .io_debug_host_axi_r_valid(ps_debug_rvalid),
    .io_debug_host_axi_r_ready(ps_debug_rready),
    .io_debug_host_axi_r_bits_data(ps_debug_rdata),
    .io_debug_host_axi_r_bits_id(),
    .io_debug_host_axi_r_bits_resp(ps_debug_rresp),
    .io_debug_host_axi_r_bits_last(ps_debug_rlast),
    .io_dm_req_valid(dm_req_valid),

    .io_dm_req_ready(dm_req_ready),
    .io_dm_req_bits_address(dm_req.addr),
    .io_dm_req_bits_data(dm_req.data),
    .io_dm_req_bits_op(dm_req.op),
    .io_dm_rsp_ready(dm_rsp_ready),
    .io_dm_rsp_valid(dm_rsp_valid),
    .io_dm_rsp_bits_data(dm_rsp.data),
    .io_dm_rsp_bits_op(dm_rsp.resp)
  );

endmodule
