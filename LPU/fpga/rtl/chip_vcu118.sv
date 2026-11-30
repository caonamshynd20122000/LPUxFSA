// Top-level wrapper for Xilinx VCU118 (xcvu9p-flga2104-2L-e)
// Replaces ZCU102 PS wrapper with pure-PL MIG clock (50 MHz), reset, DDR4 C1 (64-bit),
// and JTAG-to-AXI Master for debug_host.

module chip_vcu118
    #(parameter MemInitFile = "",
      parameter int ClockFrequencyMhz = 50,
      parameter int IspClockFrequencyMhz = 10,
      parameter int SpimClockFrequencyMhz = 50,
      parameter int BootAddr = 0,
      parameter int EnableAutoboot = 0,
      parameter int ItcmSizeKBytes = 8,
      parameter int DtcmSizeKBytes = 32
) (
     input  logic        sys_rst_i,          // Active-high CPU_RESET button on VCU118 (L19)
     output logic        uart_tx_o,          // VCU118 USB-UART0 FPGA TXD (BB21)
     input  logic        uart_rx_i,          // VCU118 USB-UART0 FPGA RXD (AW25)
     output logic        io_halted,          // GPIO_LED_0 (AT32)
     output logic        io_fault,           // GPIO_LED_1 (AV34)
     output logic        ddr_cal_complete_o, // GPIO_LED_2 (AY30)
     // DDR4 C1 (VCU118 64-bit component)
     output logic        c0_ddr4_act_n,
     output logic [16:0] c0_ddr4_adr,
     output logic [1:0]  c0_ddr4_ba,
     output logic [0:0]  c0_ddr4_bg,
     output logic [0:0]  c0_ddr4_cke,
     output logic [0:0]  c0_ddr4_odt,
     output logic [0:0]  c0_ddr4_cs_n,
     output logic [0:0]  c0_ddr4_ck_t,
     output logic [0:0]  c0_ddr4_ck_c,
     output logic        c0_ddr4_reset_n,
     inout  wire  [7:0]  c0_ddr4_dm_dbi_n,
     inout  wire  [63:0] c0_ddr4_dq,
     inout  wire  [7:0]  c0_ddr4_dqs_c,
     inout  wire  [7:0]  c0_ddr4_dqs_t,
     input  logic        c0_sys_clk_p,
     input  logic        c0_sys_clk_n
);

  logic clk;
  logic rst_n;
  logic eos;
  logic c0_init_calib_complete;

  assign ddr_cal_complete_o = c0_init_calib_complete;

  // Unused SPI outputs (internal autoboot + jtag_axi used on VCU118)
  logic spi_miso_o, spim_sclk_o, spim_csb_o, spim_mosi_o;
  logic spim_flash_sclk_o, spim_flash_csb_o, spim_flash_mosi_o, spim_flash_rst_no;

  // Real DDR4 AXI (256-bit, 0xC0000000) from lpu_soc -> ddr4_smc -> MIG
  logic         soc_ddr4_awvalid, soc_ddr4_awready;
  logic [31:0]  soc_ddr4_awaddr,  soc_ddr4_araddr;
  logic [39:0]  soc_ddr4_awaddr_ext, soc_ddr4_araddr_ext;
  assign soc_ddr4_awaddr_ext = {8'b0, soc_ddr4_awaddr};
  assign soc_ddr4_araddr_ext = {8'b0, soc_ddr4_araddr};
  logic         soc_ddr4_awid, soc_ddr4_arid, soc_ddr4_bid, soc_ddr4_rid;
  logic [7:0]   soc_ddr4_awlen, soc_ddr4_arlen;
  logic [2:0]   soc_ddr4_awsize, soc_ddr4_arsize;
  logic [1:0]   soc_ddr4_awburst, soc_ddr4_arburst;
  logic         soc_ddr4_awlock, soc_ddr4_arlock;
  logic [3:0]   soc_ddr4_awcache, soc_ddr4_arcache;
  logic [2:0]   soc_ddr4_awprot, soc_ddr4_arprot;
  logic [3:0]   soc_ddr4_awqos, soc_ddr4_arqos;
  logic         soc_ddr4_wvalid, soc_ddr4_wready, soc_ddr4_wlast;
  logic [255:0] soc_ddr4_wdata, soc_ddr4_rdata;
  logic [31:0]  soc_ddr4_wstrb;
  logic         soc_ddr4_bvalid, soc_ddr4_bready;
  logic [1:0]   soc_ddr4_bresp, soc_ddr4_rresp;
  logic         soc_ddr4_arvalid, soc_ddr4_arready;
  logic         soc_ddr4_rvalid, soc_ddr4_rready, soc_ddr4_rlast;

  // Legacy 0x80000000 DDR stub + DDR ctrl AXI OK responders (matches chip_zcu102)
  logic        leg_ctrl_awvalid, leg_ctrl_wvalid, leg_ctrl_arvalid;
  logic [5:0]  leg_ctrl_awid, leg_ctrl_arid;
  logic        leg_mem_awvalid, leg_mem_wvalid, leg_mem_wlast, leg_mem_arvalid;
  logic [0:0]  leg_mem_awid, leg_mem_arid;

  // Debug Host AXI (32-bit) from jtag_axi -> lpu_soc
  logic        ps_debug_awvalid, ps_debug_awready;
  logic        ps_debug_awid, ps_debug_arid;
  logic [3:0]  ps_debug_bid_full, ps_debug_rid_full;
  logic [31:0] ps_debug_awaddr, ps_debug_araddr;
  logic [2:0]  ps_debug_awprot, ps_debug_arprot;
  logic [7:0]  ps_debug_awlen, ps_debug_arlen;
  logic [2:0]  ps_debug_awsize, ps_debug_arsize;
  logic [1:0]  ps_debug_awburst, ps_debug_arburst;
  logic [3:0]  ps_debug_awcache, ps_debug_arcache;
  logic        ps_debug_awlock, ps_debug_arlock;
  logic [3:0]  ps_debug_awqos, ps_debug_arqos;
  logic        ps_debug_wvalid, ps_debug_wready, ps_debug_wlast;
  logic [31:0] ps_debug_wdata, ps_debug_rdata;
  logic [3:0]  ps_debug_wstrb;
  logic        ps_debug_bvalid, ps_debug_bready;
  logic [1:0]  ps_debug_bresp, ps_debug_rresp;
  logic        ps_debug_arvalid, ps_debug_arready;
  logic        ps_debug_rvalid, ps_debug_rready, ps_debug_rlast;

  // 4 x 64-bit FSA DDR4 AXI (0xC0000000) from lpu_soc -> ddr4_smc S01..S04 -> MIG
  logic [3:0]        fsa_ddr_awvalid, fsa_ddr_awready;
  logic [3:0][3:0]   fsa_ddr_awid;
  logic [3:0][31:0]  fsa_ddr_awaddr;
  logic [3:0][7:0]   fsa_ddr_awlen;
  logic [3:0][2:0]   fsa_ddr_awsize;
  logic [3:0][1:0]   fsa_ddr_awburst;
  logic [3:0]        fsa_ddr_wvalid, fsa_ddr_wready;
  logic [3:0][63:0]  fsa_ddr_wdata;
  logic [3:0][7:0]   fsa_ddr_wstrb;
  logic [3:0]        fsa_ddr_wlast;
  logic [3:0]        fsa_ddr_bvalid, fsa_ddr_bready;
  logic [3:0][3:0]   fsa_ddr_bid;
  logic [3:0][1:0]   fsa_ddr_bresp;
  logic [3:0]        fsa_ddr_arvalid, fsa_ddr_arready;
  logic [3:0][3:0]   fsa_ddr_arid;
  logic [3:0][31:0]  fsa_ddr_araddr;
  logic [3:0][7:0]   fsa_ddr_arlen;
  logic [3:0][2:0]   fsa_ddr_arsize;
  logic [3:0][1:0]   fsa_ddr_arburst;
  logic [3:0]        fsa_ddr_rvalid, fsa_ddr_rready;
  logic [3:0][3:0]   fsa_ddr_rid;
  logic [3:0][63:0]  fsa_ddr_rdata;
  logic [3:0][1:0]   fsa_ddr_rresp;
  logic [3:0]        fsa_ddr_rlast;

  vcu118_ps_subsystem_wrapper i_bd (
    .fclk_clk0              (clk),
    .pl_resetn0             (rst_n),
    .debug_host_awvalid     (ps_debug_awvalid),
    .debug_host_awready     (ps_debug_awready),
    .debug_host_awid        (ps_debug_awid),
    .debug_host_awaddr      (ps_debug_awaddr),
    .debug_host_awprot      (ps_debug_awprot),
    .debug_host_awlen       (ps_debug_awlen),
    .debug_host_awsize      (ps_debug_awsize),
    .debug_host_awburst     (ps_debug_awburst),
    .debug_host_awcache     (ps_debug_awcache),
    .debug_host_awlock      (ps_debug_awlock),
    .debug_host_awqos       (ps_debug_awqos),
    .debug_host_wvalid      (ps_debug_wvalid),
    .debug_host_wready      (ps_debug_wready),
    .debug_host_wdata       (ps_debug_wdata),
    .debug_host_wlast       (ps_debug_wlast),
    .debug_host_wstrb       (ps_debug_wstrb),
    .debug_host_bvalid      (ps_debug_bvalid),
    .debug_host_bready      (ps_debug_bready),
    .debug_host_bid         (ps_debug_bid_full[0]),
    .debug_host_bresp       (ps_debug_bresp),
    .debug_host_arvalid     (ps_debug_arvalid),
    .debug_host_arready     (ps_debug_arready),
    .debug_host_arid        (ps_debug_arid),
    .debug_host_araddr      (ps_debug_araddr),
    .debug_host_arprot      (ps_debug_arprot),
    .debug_host_arlen       (ps_debug_arlen),
    .debug_host_arsize      (ps_debug_arsize),
    .debug_host_arburst     (ps_debug_arburst),
    .debug_host_arcache     (ps_debug_arcache),
    .debug_host_arlock      (ps_debug_arlock),
    .debug_host_arqos       (ps_debug_arqos),
    .debug_host_rvalid      (ps_debug_rvalid),
    .debug_host_rready      (ps_debug_rready),
    .debug_host_rid         (ps_debug_rid_full[0]),
    .debug_host_rdata       (ps_debug_rdata),
    .debug_host_rresp       (ps_debug_rresp),
    .debug_host_rlast       (ps_debug_rlast),
    .ddr4_npu_axi_awvalid   (soc_ddr4_awvalid),
    .ddr4_npu_axi_awready   (soc_ddr4_awready),
    .ddr4_npu_axi_awaddr    (soc_ddr4_awaddr_ext),
    .ddr4_npu_axi_awid      (soc_ddr4_awid),
    .ddr4_npu_axi_awlen     (soc_ddr4_awlen),
    .ddr4_npu_axi_awsize    (soc_ddr4_awsize),
    .ddr4_npu_axi_awburst   (soc_ddr4_awburst),
    .ddr4_npu_axi_awlock    (soc_ddr4_awlock),
    .ddr4_npu_axi_awcache   (soc_ddr4_awcache),
    .ddr4_npu_axi_awprot    (soc_ddr4_awprot),
    .ddr4_npu_axi_awqos     (soc_ddr4_awqos),
    .ddr4_npu_axi_wvalid    (soc_ddr4_wvalid),
    .ddr4_npu_axi_wready    (soc_ddr4_wready),
    .ddr4_npu_axi_wdata     (soc_ddr4_wdata),
    .ddr4_npu_axi_wstrb     (soc_ddr4_wstrb),
    .ddr4_npu_axi_wlast     (soc_ddr4_wlast),
    .ddr4_npu_axi_bvalid    (soc_ddr4_bvalid),
    .ddr4_npu_axi_bready    (soc_ddr4_bready),
    .ddr4_npu_axi_bid       (soc_ddr4_bid),
    .ddr4_npu_axi_bresp     (soc_ddr4_bresp),
    .ddr4_npu_axi_arvalid   (soc_ddr4_arvalid),
    .ddr4_npu_axi_arready   (soc_ddr4_arready),
    .ddr4_npu_axi_araddr    (soc_ddr4_araddr_ext),
    .ddr4_npu_axi_arid      (soc_ddr4_arid),
    .ddr4_npu_axi_arlen     (soc_ddr4_arlen),
    .ddr4_npu_axi_arsize    (soc_ddr4_arsize),
    .ddr4_npu_axi_arburst   (soc_ddr4_arburst),
    .ddr4_npu_axi_arlock    (soc_ddr4_arlock),
    .ddr4_npu_axi_arcache   (soc_ddr4_arcache),
    .ddr4_npu_axi_arprot    (soc_ddr4_arprot),
    .ddr4_npu_axi_arqos     (soc_ddr4_arqos),
    .ddr4_npu_axi_rvalid    (soc_ddr4_rvalid),
    .ddr4_npu_axi_rready    (soc_ddr4_rready),
    .ddr4_npu_axi_rdata     (soc_ddr4_rdata),
    .ddr4_npu_axi_rid       (soc_ddr4_rid),
    .ddr4_npu_axi_rresp     (soc_ddr4_rresp),
    .ddr4_npu_axi_rlast     (soc_ddr4_rlast),
    // 4 x 64-bit FSA DDR4 AXI -> ddr4_smc S01..S04 (cache=4'b0011 enables 64b->512b SmartConnect upsizing)
    .fsa_ddr_0_axi_awvalid  (fsa_ddr_awvalid[0]), .fsa_ddr_0_axi_awready (fsa_ddr_awready[0]),
    .fsa_ddr_0_axi_awaddr   ({8'b0, fsa_ddr_awaddr[0]}), .fsa_ddr_0_axi_awid (fsa_ddr_awid[0]),
    .fsa_ddr_0_axi_awlen    (fsa_ddr_awlen[0]),   .fsa_ddr_0_axi_awsize  (fsa_ddr_awsize[0]),
    .fsa_ddr_0_axi_awburst  (fsa_ddr_awburst[0]), .fsa_ddr_0_axi_awlock  (1'b0),
    .fsa_ddr_0_axi_awcache  (4'b0011),            .fsa_ddr_0_axi_awprot  (3'b000),
    .fsa_ddr_0_axi_awqos    (4'b0000),
    .fsa_ddr_0_axi_wvalid   (fsa_ddr_wvalid[0]),  .fsa_ddr_0_axi_wready  (fsa_ddr_wready[0]),
    .fsa_ddr_0_axi_wdata    (fsa_ddr_wdata[0]),   .fsa_ddr_0_axi_wstrb   (fsa_ddr_wstrb[0]),
    .fsa_ddr_0_axi_wlast    (fsa_ddr_wlast[0]),
    .fsa_ddr_0_axi_bvalid   (fsa_ddr_bvalid[0]),  .fsa_ddr_0_axi_bready  (fsa_ddr_bready[0]),
    .fsa_ddr_0_axi_bid      (fsa_ddr_bid[0]),     .fsa_ddr_0_axi_bresp   (fsa_ddr_bresp[0]),
    .fsa_ddr_0_axi_arvalid  (fsa_ddr_arvalid[0]), .fsa_ddr_0_axi_arready (fsa_ddr_arready[0]),
    .fsa_ddr_0_axi_araddr   ({8'b0, fsa_ddr_araddr[0]}), .fsa_ddr_0_axi_arid (fsa_ddr_arid[0]),
    .fsa_ddr_0_axi_arlen    (fsa_ddr_arlen[0]),   .fsa_ddr_0_axi_arsize  (fsa_ddr_arsize[0]),
    .fsa_ddr_0_axi_arburst  (fsa_ddr_arburst[0]), .fsa_ddr_0_axi_arlock  (1'b0),
    .fsa_ddr_0_axi_arcache  (4'b0011),            .fsa_ddr_0_axi_arprot  (3'b000),
    .fsa_ddr_0_axi_arqos    (4'b0000),
    .fsa_ddr_0_axi_rvalid   (fsa_ddr_rvalid[0]),  .fsa_ddr_0_axi_rready  (fsa_ddr_rready[0]),
    .fsa_ddr_0_axi_rdata    (fsa_ddr_rdata[0]),   .fsa_ddr_0_axi_rid     (fsa_ddr_rid[0]),
    .fsa_ddr_0_axi_rresp    (fsa_ddr_rresp[0]),   .fsa_ddr_0_axi_rlast   (fsa_ddr_rlast[0]),
    .fsa_ddr_1_axi_awvalid  (fsa_ddr_awvalid[1]), .fsa_ddr_1_axi_awready (fsa_ddr_awready[1]),
    .fsa_ddr_1_axi_awaddr   ({8'b0, fsa_ddr_awaddr[1]}), .fsa_ddr_1_axi_awid (fsa_ddr_awid[1]),
    .fsa_ddr_1_axi_awlen    (fsa_ddr_awlen[1]),   .fsa_ddr_1_axi_awsize  (fsa_ddr_awsize[1]),
    .fsa_ddr_1_axi_awburst  (fsa_ddr_awburst[1]), .fsa_ddr_1_axi_awlock  (1'b0),
    .fsa_ddr_1_axi_awcache  (4'b0011),            .fsa_ddr_1_axi_awprot  (3'b000),
    .fsa_ddr_1_axi_awqos    (4'b0000),
    .fsa_ddr_1_axi_wvalid   (fsa_ddr_wvalid[1]),  .fsa_ddr_1_axi_wready  (fsa_ddr_wready[1]),
    .fsa_ddr_1_axi_wdata    (fsa_ddr_wdata[1]),   .fsa_ddr_1_axi_wstrb   (fsa_ddr_wstrb[1]),
    .fsa_ddr_1_axi_wlast    (fsa_ddr_wlast[1]),
    .fsa_ddr_1_axi_bvalid   (fsa_ddr_bvalid[1]),  .fsa_ddr_1_axi_bready  (fsa_ddr_bready[1]),
    .fsa_ddr_1_axi_bid      (fsa_ddr_bid[1]),     .fsa_ddr_1_axi_bresp   (fsa_ddr_bresp[1]),
    .fsa_ddr_1_axi_arvalid  (fsa_ddr_arvalid[1]), .fsa_ddr_1_axi_arready (fsa_ddr_arready[1]),
    .fsa_ddr_1_axi_araddr   ({8'b0, fsa_ddr_araddr[1]}), .fsa_ddr_1_axi_arid (fsa_ddr_arid[1]),
    .fsa_ddr_1_axi_arlen    (fsa_ddr_arlen[1]),   .fsa_ddr_1_axi_arsize  (fsa_ddr_arsize[1]),
    .fsa_ddr_1_axi_arburst  (fsa_ddr_arburst[1]), .fsa_ddr_1_axi_arlock  (1'b0),
    .fsa_ddr_1_axi_arcache  (4'b0011),            .fsa_ddr_1_axi_arprot  (3'b000),
    .fsa_ddr_1_axi_arqos    (4'b0000),
    .fsa_ddr_1_axi_rvalid   (fsa_ddr_rvalid[1]),  .fsa_ddr_1_axi_rready  (fsa_ddr_rready[1]),
    .fsa_ddr_1_axi_rdata    (fsa_ddr_rdata[1]),   .fsa_ddr_1_axi_rid     (fsa_ddr_rid[1]),
    .fsa_ddr_1_axi_rresp    (fsa_ddr_rresp[1]),   .fsa_ddr_1_axi_rlast   (fsa_ddr_rlast[1]),
    .fsa_ddr_2_axi_awvalid  (fsa_ddr_awvalid[2]), .fsa_ddr_2_axi_awready (fsa_ddr_awready[2]),
    .fsa_ddr_2_axi_awaddr   ({8'b0, fsa_ddr_awaddr[2]}), .fsa_ddr_2_axi_awid (fsa_ddr_awid[2]),
    .fsa_ddr_2_axi_awlen    (fsa_ddr_awlen[2]),   .fsa_ddr_2_axi_awsize  (fsa_ddr_awsize[2]),
    .fsa_ddr_2_axi_awburst  (fsa_ddr_awburst[2]), .fsa_ddr_2_axi_awlock  (1'b0),
    .fsa_ddr_2_axi_awcache  (4'b0011),            .fsa_ddr_2_axi_awprot  (3'b000),
    .fsa_ddr_2_axi_awqos    (4'b0000),
    .fsa_ddr_2_axi_wvalid   (fsa_ddr_wvalid[2]),  .fsa_ddr_2_axi_wready  (fsa_ddr_wready[2]),
    .fsa_ddr_2_axi_wdata    (fsa_ddr_wdata[2]),   .fsa_ddr_2_axi_wstrb   (fsa_ddr_wstrb[2]),
    .fsa_ddr_2_axi_wlast    (fsa_ddr_wlast[2]),
    .fsa_ddr_2_axi_bvalid   (fsa_ddr_bvalid[2]),  .fsa_ddr_2_axi_bready  (fsa_ddr_bready[2]),
    .fsa_ddr_2_axi_bid      (fsa_ddr_bid[2]),     .fsa_ddr_2_axi_bresp   (fsa_ddr_bresp[2]),
    .fsa_ddr_2_axi_arvalid  (fsa_ddr_arvalid[2]), .fsa_ddr_2_axi_arready (fsa_ddr_arready[2]),
    .fsa_ddr_2_axi_araddr   ({8'b0, fsa_ddr_araddr[2]}), .fsa_ddr_2_axi_arid (fsa_ddr_arid[2]),
    .fsa_ddr_2_axi_arlen    (fsa_ddr_arlen[2]),   .fsa_ddr_2_axi_arsize  (fsa_ddr_arsize[2]),
    .fsa_ddr_2_axi_arburst  (fsa_ddr_arburst[2]), .fsa_ddr_2_axi_arlock  (1'b0),
    .fsa_ddr_2_axi_arcache  (4'b0011),            .fsa_ddr_2_axi_arprot  (3'b000),
    .fsa_ddr_2_axi_arqos    (4'b0000),
    .fsa_ddr_2_axi_rvalid   (fsa_ddr_rvalid[2]),  .fsa_ddr_2_axi_rready  (fsa_ddr_rready[2]),
    .fsa_ddr_2_axi_rdata    (fsa_ddr_rdata[2]),   .fsa_ddr_2_axi_rid     (fsa_ddr_rid[2]),
    .fsa_ddr_2_axi_rresp    (fsa_ddr_rresp[2]),   .fsa_ddr_2_axi_rlast   (fsa_ddr_rlast[2]),
    .fsa_ddr_3_axi_awvalid  (fsa_ddr_awvalid[3]), .fsa_ddr_3_axi_awready (fsa_ddr_awready[3]),
    .fsa_ddr_3_axi_awaddr   ({8'b0, fsa_ddr_awaddr[3]}), .fsa_ddr_3_axi_awid (fsa_ddr_awid[3]),
    .fsa_ddr_3_axi_awlen    (fsa_ddr_awlen[3]),   .fsa_ddr_3_axi_awsize  (fsa_ddr_awsize[3]),
    .fsa_ddr_3_axi_awburst  (fsa_ddr_awburst[3]), .fsa_ddr_3_axi_awlock  (1'b0),
    .fsa_ddr_3_axi_awcache  (4'b0011),            .fsa_ddr_3_axi_awprot  (3'b000),
    .fsa_ddr_3_axi_awqos    (4'b0000),
    .fsa_ddr_3_axi_wvalid   (fsa_ddr_wvalid[3]),  .fsa_ddr_3_axi_wready  (fsa_ddr_wready[3]),
    .fsa_ddr_3_axi_wdata    (fsa_ddr_wdata[3]),   .fsa_ddr_3_axi_wstrb   (fsa_ddr_wstrb[3]),
    .fsa_ddr_3_axi_wlast    (fsa_ddr_wlast[3]),
    .fsa_ddr_3_axi_bvalid   (fsa_ddr_bvalid[3]),  .fsa_ddr_3_axi_bready  (fsa_ddr_bready[3]),
    .fsa_ddr_3_axi_bid      (fsa_ddr_bid[3]),     .fsa_ddr_3_axi_bresp   (fsa_ddr_bresp[3]),
    .fsa_ddr_3_axi_arvalid  (fsa_ddr_arvalid[3]), .fsa_ddr_3_axi_arready (fsa_ddr_arready[3]),
    .fsa_ddr_3_axi_araddr   ({8'b0, fsa_ddr_araddr[3]}), .fsa_ddr_3_axi_arid (fsa_ddr_arid[3]),
    .fsa_ddr_3_axi_arlen    (fsa_ddr_arlen[3]),   .fsa_ddr_3_axi_arsize  (fsa_ddr_arsize[3]),
    .fsa_ddr_3_axi_arburst  (fsa_ddr_arburst[3]), .fsa_ddr_3_axi_arlock  (1'b0),
    .fsa_ddr_3_axi_arcache  (4'b0011),            .fsa_ddr_3_axi_arprot  (3'b000),
    .fsa_ddr_3_axi_arqos    (4'b0000),
    .fsa_ddr_3_axi_rvalid   (fsa_ddr_rvalid[3]),  .fsa_ddr_3_axi_rready  (fsa_ddr_rready[3]),
    .fsa_ddr_3_axi_rdata    (fsa_ddr_rdata[3]),   .fsa_ddr_3_axi_rid     (fsa_ddr_rid[3]),
    .fsa_ddr_3_axi_rresp    (fsa_ddr_rresp[3]),   .fsa_ddr_3_axi_rlast   (fsa_ddr_rlast[3]),
    .c0_ddr4_act_n          (c0_ddr4_act_n),
    .c0_ddr4_adr            (c0_ddr4_adr),
    .c0_ddr4_ba             (c0_ddr4_ba),
    .c0_ddr4_bg             (c0_ddr4_bg),
    .c0_ddr4_cke            (c0_ddr4_cke),
    .c0_ddr4_odt            (c0_ddr4_odt),
    .c0_ddr4_cs_n           (c0_ddr4_cs_n),
    .c0_ddr4_ck_t           (c0_ddr4_ck_t),
    .c0_ddr4_ck_c           (c0_ddr4_ck_c),
    .c0_ddr4_reset_n        (c0_ddr4_reset_n),
    .c0_ddr4_dm_dbi_n       (c0_ddr4_dm_dbi_n),
    .c0_ddr4_dq             (c0_ddr4_dq),
    .c0_ddr4_dqs_c          (c0_ddr4_dqs_c),
    .c0_ddr4_dqs_t          (c0_ddr4_dqs_t),
    .c0_init_calib_complete (c0_init_calib_complete),
    .c0_sys_clk_clk_p       (c0_sys_clk_p),
    .c0_sys_clk_clk_n       (c0_sys_clk_n),
    .sys_rst                (sys_rst_i | (~eos))
  );

  STARTUPE3 i_startupe3 (
    .EOS(eos),
    .CFGCLK(), .CFGMCLK(), .PREQ(),
    .GSR(1'b0), .GTS(1'b0), .KEYCLEARB(1'b0), .PACK(1'b0),
    .USRCCLKO(1'b0), .USRCCLKTS(1'b0), .USRDONEO(1'b0), .USRDONETS(1'b0)
  );

  top_pkg::uart_sideband_i_t[1:0] uart_sideband_i;
  top_pkg::uart_sideband_o_t[1:0] uart_sideband_o;
  assign uart_sideband_i[0].cio_rx = uart_rx_i;
  assign uart_sideband_i[1].cio_rx = 1'b1; // Idle high on unused UART1
  assign uart_tx_o = uart_sideband_o[0].cio_tx;

  // Unused dmi_jtag tied off (jtag_axi is used via Vivado BSCAN/JTAG)
  logic dm_req_valid, dm_req_ready, dm_rsp_valid, dm_rsp_ready;
  dm::dmi_req_t dm_req;
  dm::dmi_resp_t dm_rsp;
  assign dm_req_valid = 1'b0;
  assign dm_req       = '0;
  assign dm_rsp_ready = 1'b1;

  lpu_soc #(
    .MemInitFile           (MemInitFile),
    .ClockFrequencyMhz     (ClockFrequencyMhz),
    .SpimClockFrequencyMhz (SpimClockFrequencyMhz),
    .EnableAutoboot        (EnableAutoboot),
    .ItcmSizeKBytes        (ItcmSizeKBytes),
    .DtcmSizeKBytes        (DtcmSizeKBytes)
  ) i_lpu_soc (
    .clk_i                          (clk),
    .rst_board_i                    (rst_n),
    .spi_clk_i                      (1'b0),
    .spi_csb_i                      (1'b1),
    .spi_mosi_i                     (1'b0),
    .spi_miso_o                     (spi_miso_o),
    .spim_sclk_o                    (spim_sclk_o),
    .spim_csb_o                     (spim_csb_o),
    .spim_mosi_o                    (spim_mosi_o),
    .spim_miso_i                    (1'b0),
    .spim_clk_i                     (clk),
    .boot_addr_i                    (BootAddr),
    .spim_flash_sclk_o              (spim_flash_sclk_o),
    .spim_flash_csb_o               (spim_flash_csb_o),
    .spim_flash_mosi_o              (spim_flash_mosi_o),
    .spim_flash_miso_i              (1'b0),
    .spim_flash_clk_i               (clk),
    .spim_flash_rst_no              (spim_flash_rst_no),
    .gpio_o                         (),
    .gpio_en_o                      (),
    .gpio_i                         (8'h00),
    .scanmode_i                     ('0),
    .uart_sideband_i                (uart_sideband_i),
    .uart_sideband_o                (uart_sideband_o),
    .scl_i                          (1'b1),
    .scl_o                          (),
    .scl_en_o                       (),
    .sda_i                          (1'b1),
    .sda_o                          (),
    .sda_en_o                       (),
    .io_halted                      (io_halted),
    .io_fault                       (io_fault),
    .ddr_clk_i                      (clk),
    .ddr_rst                        (~rst_n),
    // Legacy DDR ctrl AXI OK responder
    .io_ddr_ctrl_axi_aw_valid       (leg_ctrl_awvalid),
    .io_ddr_ctrl_axi_aw_ready       (1'b1),
    .io_ddr_ctrl_axi_aw_bits_addr   (),
    .io_ddr_ctrl_axi_aw_bits_prot   (),
    .io_ddr_ctrl_axi_aw_bits_id     (leg_ctrl_awid),
    .io_ddr_ctrl_axi_aw_bits_len    (),
    .io_ddr_ctrl_axi_aw_bits_size   (),
    .io_ddr_ctrl_axi_aw_bits_burst  (),
    .io_ddr_ctrl_axi_aw_bits_lock   (),
    .io_ddr_ctrl_axi_aw_bits_cache  (),
    .io_ddr_ctrl_axi_aw_bits_qos    (),
    .io_ddr_ctrl_axi_aw_bits_region (),
    .io_ddr_ctrl_axi_w_valid        (leg_ctrl_wvalid),
    .io_ddr_ctrl_axi_w_ready        (1'b1),
    .io_ddr_ctrl_axi_w_bits_data    (),
    .io_ddr_ctrl_axi_w_bits_last    (),
    .io_ddr_ctrl_axi_w_bits_strb    (),
    .io_ddr_ctrl_axi_b_valid        (leg_ctrl_awvalid & leg_ctrl_wvalid),
    .io_ddr_ctrl_axi_b_ready        (),
    .io_ddr_ctrl_axi_b_bits_id      (leg_ctrl_awid),
    .io_ddr_ctrl_axi_b_bits_resp    (2'b00),
    .io_ddr_ctrl_axi_ar_valid       (leg_ctrl_arvalid),
    .io_ddr_ctrl_axi_ar_ready       (1'b1),
    .io_ddr_ctrl_axi_ar_bits_addr   (),
    .io_ddr_ctrl_axi_ar_bits_prot   (),
    .io_ddr_ctrl_axi_ar_bits_id     (leg_ctrl_arid),
    .io_ddr_ctrl_axi_ar_bits_len    (),
    .io_ddr_ctrl_axi_ar_bits_size   (),
    .io_ddr_ctrl_axi_ar_bits_burst  (),
    .io_ddr_ctrl_axi_ar_bits_lock   (),
    .io_ddr_ctrl_axi_ar_bits_cache  (),
    .io_ddr_ctrl_axi_ar_bits_qos    (),
    .io_ddr_ctrl_axi_ar_bits_region (),
    .io_ddr_ctrl_axi_r_valid        (leg_ctrl_arvalid),
    .io_ddr_ctrl_axi_r_ready        (),
    .io_ddr_ctrl_axi_r_bits_data    (32'h0),
    .io_ddr_ctrl_axi_r_bits_id      (leg_ctrl_arid),
    .io_ddr_ctrl_axi_r_bits_resp    (2'b00),
    .io_ddr_ctrl_axi_r_bits_last    (1'b1),
    // Legacy 0x80000000 DDR stub OK responder
    .io_ddr_mem_axi_aw_valid        (leg_mem_awvalid),
    .io_ddr_mem_axi_aw_ready        (1'b1),
    .io_ddr_mem_axi_aw_bits_addr    (),
    .io_ddr_mem_axi_aw_bits_prot    (),
    .io_ddr_mem_axi_aw_bits_id      (leg_mem_awid),
    .io_ddr_mem_axi_aw_bits_len     (),
    .io_ddr_mem_axi_aw_bits_size    (),
    .io_ddr_mem_axi_aw_bits_burst   (),
    .io_ddr_mem_axi_aw_bits_lock    (),
    .io_ddr_mem_axi_aw_bits_cache   (),
    .io_ddr_mem_axi_aw_bits_qos     (),
    .io_ddr_mem_axi_aw_bits_region  (),
    .io_ddr_mem_axi_w_valid         (leg_mem_wvalid),
    .io_ddr_mem_axi_w_ready         (1'b1),
    .io_ddr_mem_axi_w_bits_data     (),
    .io_ddr_mem_axi_w_bits_last     (leg_mem_wlast),
    .io_ddr_mem_axi_w_bits_strb     (),
    .io_ddr_mem_axi_b_valid         (leg_mem_awvalid & leg_mem_wvalid & leg_mem_wlast),
    .io_ddr_mem_axi_b_ready         (),
    .io_ddr_mem_axi_b_bits_id       (leg_mem_awid),
    .io_ddr_mem_axi_b_bits_resp     (2'b00),
    .io_ddr_mem_axi_ar_valid        (leg_mem_arvalid),
    .io_ddr_mem_axi_ar_ready        (1'b1),
    .io_ddr_mem_axi_ar_bits_addr    (),
    .io_ddr_mem_axi_ar_bits_prot    (),
    .io_ddr_mem_axi_ar_bits_id      (leg_mem_arid),
    .io_ddr_mem_axi_ar_bits_len     (),
    .io_ddr_mem_axi_ar_bits_size    (),
    .io_ddr_mem_axi_ar_bits_burst   (),
    .io_ddr_mem_axi_ar_bits_lock    (),
    .io_ddr_mem_axi_ar_bits_cache   (),
    .io_ddr_mem_axi_ar_bits_qos     (),
    .io_ddr_mem_axi_ar_bits_region  (),
    .io_ddr_mem_axi_r_valid         (leg_mem_arvalid),
    .io_ddr_mem_axi_r_ready         (),
    .io_ddr_mem_axi_r_bits_data     (256'h0),
    .io_ddr_mem_axi_r_bits_id       (leg_mem_arid),
    .io_ddr_mem_axi_r_bits_resp     (2'b00),
    .io_ddr_mem_axi_r_bits_last     (1'b1),
    // Real DDR4 at 0xC0000000
    .io_ddr4_axi_aw_valid           (soc_ddr4_awvalid),
    .io_ddr4_axi_aw_ready           (soc_ddr4_awready),
    .io_ddr4_axi_aw_bits_addr       (soc_ddr4_awaddr),
    .io_ddr4_axi_aw_bits_prot       (soc_ddr4_awprot),
    .io_ddr4_axi_aw_bits_id         (soc_ddr4_awid),
    .io_ddr4_axi_aw_bits_len        (soc_ddr4_awlen),
    .io_ddr4_axi_aw_bits_size       (soc_ddr4_awsize),
    .io_ddr4_axi_aw_bits_burst      (soc_ddr4_awburst),
    .io_ddr4_axi_aw_bits_lock       (soc_ddr4_awlock),
    .io_ddr4_axi_aw_bits_cache      (soc_ddr4_awcache),
    .io_ddr4_axi_aw_bits_qos        (soc_ddr4_awqos),
    .io_ddr4_axi_aw_bits_region     (),
    .io_ddr4_axi_w_valid            (soc_ddr4_wvalid),
    .io_ddr4_axi_w_ready            (soc_ddr4_wready),
    .io_ddr4_axi_w_bits_data        (soc_ddr4_wdata),
    .io_ddr4_axi_w_bits_last        (soc_ddr4_wlast),
    .io_ddr4_axi_w_bits_strb        (soc_ddr4_wstrb),
    .io_ddr4_axi_b_valid            (soc_ddr4_bvalid),
    .io_ddr4_axi_b_ready            (soc_ddr4_bready),
    .io_ddr4_axi_b_bits_id          (soc_ddr4_bid),
    .io_ddr4_axi_b_bits_resp        (soc_ddr4_bresp),
    .io_ddr4_axi_ar_valid           (soc_ddr4_arvalid),
    .io_ddr4_axi_ar_ready           (soc_ddr4_arready),
    .io_ddr4_axi_ar_bits_addr       (soc_ddr4_araddr),
    .io_ddr4_axi_ar_bits_prot       (soc_ddr4_arprot),
    .io_ddr4_axi_ar_bits_id         (soc_ddr4_arid),
    .io_ddr4_axi_ar_bits_len        (soc_ddr4_arlen),
    .io_ddr4_axi_ar_bits_size       (soc_ddr4_arsize),
    .io_ddr4_axi_ar_bits_burst      (soc_ddr4_arburst),
    .io_ddr4_axi_ar_bits_lock       (soc_ddr4_arlock),
    .io_ddr4_axi_ar_bits_cache      (soc_ddr4_arcache),
    .io_ddr4_axi_ar_bits_qos        (soc_ddr4_arqos),
    .io_ddr4_axi_ar_bits_region     (),
    .io_ddr4_axi_r_valid            (soc_ddr4_rvalid),
    .io_ddr4_axi_r_ready            (soc_ddr4_rready),
    .io_ddr4_axi_r_bits_data        (soc_ddr4_rdata),
    .io_ddr4_axi_r_bits_id          (soc_ddr4_rid),
    .io_ddr4_axi_r_bits_resp        (soc_ddr4_rresp),
    .io_ddr4_axi_r_bits_last        (soc_ddr4_rlast),
    // Debug Host AXI
    .io_debug_host_axi_aw_valid     (ps_debug_awvalid),
    .io_debug_host_axi_aw_ready     (ps_debug_awready),
    .io_debug_host_axi_aw_bits_addr (ps_debug_awaddr),
    .io_debug_host_axi_aw_bits_prot (ps_debug_awprot),
    .io_debug_host_axi_aw_bits_id   ({3'h0, ps_debug_awid}),
    .io_debug_host_axi_aw_bits_len  (ps_debug_awlen),
    .io_debug_host_axi_aw_bits_size (ps_debug_awsize),
    .io_debug_host_axi_aw_bits_burst(ps_debug_awburst),
    .io_debug_host_axi_aw_bits_lock (ps_debug_awlock),
    .io_debug_host_axi_aw_bits_cache(ps_debug_awcache),
    .io_debug_host_axi_aw_bits_qos  (ps_debug_awqos),
    .io_debug_host_axi_aw_bits_region(4'h0),
    .io_debug_host_axi_w_valid      (ps_debug_wvalid),
    .io_debug_host_axi_w_ready      (ps_debug_wready),
    .io_debug_host_axi_w_bits_data  (ps_debug_wdata),
    .io_debug_host_axi_w_bits_last  (ps_debug_wlast),
    .io_debug_host_axi_w_bits_strb  (ps_debug_wstrb),
    .io_debug_host_axi_b_valid      (ps_debug_bvalid),
    .io_debug_host_axi_b_ready      (ps_debug_bready),
    .io_debug_host_axi_b_bits_id    (ps_debug_bid_full),
    .io_debug_host_axi_b_bits_resp  (ps_debug_bresp),
    .io_debug_host_axi_ar_valid     (ps_debug_arvalid),
    .io_debug_host_axi_ar_ready     (ps_debug_arready),
    .io_debug_host_axi_ar_bits_addr (ps_debug_araddr),
    .io_debug_host_axi_ar_bits_prot (ps_debug_arprot),
    .io_debug_host_axi_ar_bits_id   ({3'h0, ps_debug_arid}),
    .io_debug_host_axi_ar_bits_len  (ps_debug_arlen),
    .io_debug_host_axi_ar_bits_size (ps_debug_arsize),
    .io_debug_host_axi_ar_bits_burst(ps_debug_arburst),
    .io_debug_host_axi_ar_bits_lock (ps_debug_arlock),
    .io_debug_host_axi_ar_bits_cache(ps_debug_arcache),
    .io_debug_host_axi_ar_bits_qos  (ps_debug_arqos),
    .io_debug_host_axi_ar_bits_region(4'h0),
    .io_debug_host_axi_r_valid      (ps_debug_rvalid),
    .io_debug_host_axi_r_ready      (ps_debug_rready),
    .io_debug_host_axi_r_bits_data  (ps_debug_rdata),
    .io_debug_host_axi_r_bits_id    (ps_debug_rid_full),
    .io_debug_host_axi_r_bits_resp  (ps_debug_rresp),
    .io_debug_host_axi_r_bits_last  (ps_debug_rlast),
    .io_dm_req_valid                (dm_req_valid),
    .io_dm_req_ready                (dm_req_ready),
    .io_dm_req_bits_address         (dm_req.addr),
    .io_dm_req_bits_data            (dm_req.data),
    .io_dm_req_bits_op              (dm_req.op),
    .io_dm_rsp_ready                (dm_rsp_ready),
    .io_dm_rsp_valid                (dm_rsp_valid),
    .io_dm_rsp_bits_data            (dm_rsp.data),
    .io_dm_rsp_bits_op              (dm_rsp.resp),
    .systolic_irq_o                 (),
    .io_fsa_ddr_awvalid             (fsa_ddr_awvalid),
    .io_fsa_ddr_awready             (fsa_ddr_awready),
    .io_fsa_ddr_awid                (fsa_ddr_awid),
    .io_fsa_ddr_awaddr              (fsa_ddr_awaddr),
    .io_fsa_ddr_awlen               (fsa_ddr_awlen),
    .io_fsa_ddr_awsize              (fsa_ddr_awsize),
    .io_fsa_ddr_awburst             (fsa_ddr_awburst),
    .io_fsa_ddr_wvalid              (fsa_ddr_wvalid),
    .io_fsa_ddr_wready              (fsa_ddr_wready),
    .io_fsa_ddr_wdata               (fsa_ddr_wdata),
    .io_fsa_ddr_wstrb               (fsa_ddr_wstrb),
    .io_fsa_ddr_wlast               (fsa_ddr_wlast),
    .io_fsa_ddr_bvalid              (fsa_ddr_bvalid),
    .io_fsa_ddr_bready              (fsa_ddr_bready),
    .io_fsa_ddr_bid                 (fsa_ddr_bid),
    .io_fsa_ddr_bresp               (fsa_ddr_bresp),
    .io_fsa_ddr_arvalid             (fsa_ddr_arvalid),
    .io_fsa_ddr_arready             (fsa_ddr_arready),
    .io_fsa_ddr_arid                (fsa_ddr_arid),
    .io_fsa_ddr_araddr              (fsa_ddr_araddr),
    .io_fsa_ddr_arlen               (fsa_ddr_arlen),
    .io_fsa_ddr_arsize              (fsa_ddr_arsize),
    .io_fsa_ddr_arburst             (fsa_ddr_arburst),
    .io_fsa_ddr_rvalid              (fsa_ddr_rvalid),
    .io_fsa_ddr_rready              (fsa_ddr_rready),
    .io_fsa_ddr_rid                 (fsa_ddr_rid),
    .io_fsa_ddr_rdata               (fsa_ddr_rdata),
    .io_fsa_ddr_rresp               (fsa_ddr_rresp),
    .io_fsa_ddr_rlast               (fsa_ddr_rlast)
  );

endmodule
