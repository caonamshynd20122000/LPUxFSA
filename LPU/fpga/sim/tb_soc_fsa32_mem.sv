`timescale 1ns / 1ps
//
// tb_soc_fsa32_mem.sv -- whole-SoC check of the FSA 32x32 INT8 <-> real memory path (recipe of fsa_gemm_ktiles()).
//
//   PS-like AXI master   --> io_debug_host_axi (via axi4_arb2) --> Chisel crossbar --> SRAM / DDR4 / FSA config
//   AXI4FSA DMA (8 ch)   --> fsa_axi_adapter --^                                     --> io_ddr4_axi (256-bit model)
//
// The testbench plays the Zynq PS: it loads K tiles of the stationary operand (W^T blocks, 1 KB each) into DDR4 and the
// moving rows (mr rows of K INT8, row stride K bytes, as fsa_wl_fc() stages them) into the on-chip SRAM, programs the FSA
// through its config port at 0x3000_0000 with the same instruction sequence as fsa_gemm_ktiles(), waits for the IRQ,
// stores the accumulator into SRAM and reads it back through the debug window.
// Reference: C[i][j] = sum_k sum_t X[i][k*32+t] * S_k[j][t]   (INT8 x INT8 -> INT32, signed).
//
// Plusargs: +NKT=<n> K tiles (1..8, default 2)   +MR=<rows> moving rows (1..32, default 32)
//           +LAT=<DDR4 model wait cycles> (default 4)   +STDLY=<cycles> (default 100)   +SEED=<n>
//           +DMAROWS=<rows> rows moved by the moving load and the store DMA (default 32, as the firmware; <32 reproduces a hang)
//           +DUMPWORDS=1 print every instruction word / START written to the FSA ("W <addr> <word>")
//           +TRACE=1 +FSATRACE=1 +DBGTRACE=1 +IRQTRACE=1 optional traces
module tb_soc_fsa32_mem;

  // Addresses are the ones fsa_wl_fc() uses (fsa_fc.h: FSA_FC_A_SRAM / FSA_FC_C_SRAM, weights in DDR4), so the
  // instruction stream of this testbench can be diffed against the firmware's (see fpga/scripts/run_soc_fsa32_mem_test.sh).
  localparam logic [31:0] W_ADDR = 32'hC000_1000;   // stationary tiles (INT8 32x32 = 1 KB, row = 32 B) in DDR4
  localparam logic [31:0] M_BASE = 32'h2006_0000;   // moving rows in SRAM, row stride K bytes
  localparam logic [31:0] C_ADDR = 32'h2008_0000;   // C rows (INT32, 128 B each) in SRAM
  localparam logic [31:0] FSA_BASE = 32'h3000_0000; // FSA config port

  logic clk;
  initial begin clk = 0; forever #5 clk = ~clk; end
  // both SoC clocks (as chip_zcu102 does: ddr_clk_i = clk)
  assign clk_i     = clk;
  assign ddr_clk_i = clk;

  // ---- every lpu_soc port as a TB signal ----
  logic  clk_i;
  logic  rst_board_i;
  logic  spi_clk_i;
  logic  spi_csb_i;
  logic  spi_mosi_i;
  logic  spi_miso_o;
  logic  spim_sclk_o;
  logic  spim_csb_o;
  logic  spim_mosi_o;
  logic  spim_miso_i;
  logic  spim_clk_i;
  logic [31:0] boot_addr_i;
  logic  spim_flash_sclk_o;
  logic  spim_flash_csb_o;
  logic  spim_flash_mosi_o;
  logic  spim_flash_miso_i;
  logic  spim_flash_clk_i;
  logic  spim_flash_rst_no;
  logic [7:0] gpio_o;
  logic [7:0] gpio_en_o;
  logic [7:0] gpio_i;
  logic  scl_i;
  logic  scl_o;
  logic  scl_en_o;
  logic  sda_i;
  logic  sda_o;
  logic  sda_en_o;
  logic  io_halted;
  logic  io_fault;
  logic  ddr_clk_i;
  logic  ddr_rst;
  logic  io_ddr_ctrl_axi_aw_valid;
  logic  io_ddr_ctrl_axi_aw_ready;
  logic [31:0] io_ddr_ctrl_axi_aw_bits_addr;
  logic [2:0] io_ddr_ctrl_axi_aw_bits_prot;
  logic [5:0] io_ddr_ctrl_axi_aw_bits_id;
  logic [7:0] io_ddr_ctrl_axi_aw_bits_len;
  logic [2:0] io_ddr_ctrl_axi_aw_bits_size;
  logic [1:0] io_ddr_ctrl_axi_aw_bits_burst;
  logic  io_ddr_ctrl_axi_aw_bits_lock;
  logic [3:0] io_ddr_ctrl_axi_aw_bits_cache;
  logic [3:0] io_ddr_ctrl_axi_aw_bits_qos;
  logic [3:0] io_ddr_ctrl_axi_aw_bits_region;
  logic  io_ddr_ctrl_axi_w_valid;
  logic  io_ddr_ctrl_axi_w_ready;
  logic [31:0] io_ddr_ctrl_axi_w_bits_data;
  logic  io_ddr_ctrl_axi_w_bits_last;
  logic [3:0] io_ddr_ctrl_axi_w_bits_strb;
  logic  io_ddr_ctrl_axi_b_valid;
  logic  io_ddr_ctrl_axi_b_ready;
  logic [5:0] io_ddr_ctrl_axi_b_bits_id;
  logic [1:0] io_ddr_ctrl_axi_b_bits_resp;
  logic  io_ddr_ctrl_axi_ar_valid;
  logic  io_ddr_ctrl_axi_ar_ready;
  logic [31:0] io_ddr_ctrl_axi_ar_bits_addr;
  logic [2:0] io_ddr_ctrl_axi_ar_bits_prot;
  logic [5:0] io_ddr_ctrl_axi_ar_bits_id;
  logic [7:0] io_ddr_ctrl_axi_ar_bits_len;
  logic [2:0] io_ddr_ctrl_axi_ar_bits_size;
  logic [1:0] io_ddr_ctrl_axi_ar_bits_burst;
  logic  io_ddr_ctrl_axi_ar_bits_lock;
  logic [3:0] io_ddr_ctrl_axi_ar_bits_cache;
  logic [3:0] io_ddr_ctrl_axi_ar_bits_qos;
  logic [3:0] io_ddr_ctrl_axi_ar_bits_region;
  logic  io_ddr_ctrl_axi_r_valid;
  logic  io_ddr_ctrl_axi_r_ready;
  logic [31:0] io_ddr_ctrl_axi_r_bits_data;
  logic [5:0] io_ddr_ctrl_axi_r_bits_id;
  logic [1:0] io_ddr_ctrl_axi_r_bits_resp;
  logic  io_ddr_ctrl_axi_r_bits_last;
  logic  io_ddr_mem_axi_aw_valid;
  logic  io_ddr_mem_axi_aw_ready;
  logic [31:0] io_ddr_mem_axi_aw_bits_addr;
  logic [2:0] io_ddr_mem_axi_aw_bits_prot;
  logic [0:0] io_ddr_mem_axi_aw_bits_id;
  logic [7:0] io_ddr_mem_axi_aw_bits_len;
  logic [2:0] io_ddr_mem_axi_aw_bits_size;
  logic [1:0] io_ddr_mem_axi_aw_bits_burst;
  logic  io_ddr_mem_axi_aw_bits_lock;
  logic [3:0] io_ddr_mem_axi_aw_bits_cache;
  logic [3:0] io_ddr_mem_axi_aw_bits_qos;
  logic [3:0] io_ddr_mem_axi_aw_bits_region;
  logic  io_ddr_mem_axi_w_valid;
  logic  io_ddr_mem_axi_w_ready;
  logic [255:0] io_ddr_mem_axi_w_bits_data;
  logic  io_ddr_mem_axi_w_bits_last;
  logic [31:0] io_ddr_mem_axi_w_bits_strb;
  logic  io_ddr_mem_axi_b_valid;
  logic  io_ddr_mem_axi_b_ready;
  logic [0:0] io_ddr_mem_axi_b_bits_id;
  logic [1:0] io_ddr_mem_axi_b_bits_resp;
  logic  io_ddr_mem_axi_ar_valid;
  logic  io_ddr_mem_axi_ar_ready;
  logic [31:0] io_ddr_mem_axi_ar_bits_addr;
  logic [2:0] io_ddr_mem_axi_ar_bits_prot;
  logic [0:0] io_ddr_mem_axi_ar_bits_id;
  logic [7:0] io_ddr_mem_axi_ar_bits_len;
  logic [2:0] io_ddr_mem_axi_ar_bits_size;
  logic [1:0] io_ddr_mem_axi_ar_bits_burst;
  logic  io_ddr_mem_axi_ar_bits_lock;
  logic [3:0] io_ddr_mem_axi_ar_bits_cache;
  logic [3:0] io_ddr_mem_axi_ar_bits_qos;
  logic [3:0] io_ddr_mem_axi_ar_bits_region;
  logic  io_ddr_mem_axi_r_valid;
  logic  io_ddr_mem_axi_r_ready;
  logic [255:0] io_ddr_mem_axi_r_bits_data;
  logic [0:0] io_ddr_mem_axi_r_bits_id;
  logic [1:0] io_ddr_mem_axi_r_bits_resp;
  logic  io_ddr_mem_axi_r_bits_last;
  logic  io_dm_req_valid;
  logic [31:0] io_dm_req_bits_address;
  logic [31:0] io_dm_req_bits_data;
  logic [1:0] io_dm_req_bits_op;
  logic  io_dm_req_ready;
  logic  io_dm_rsp_ready;
  logic  io_dm_rsp_valid;
  logic [31:0] io_dm_rsp_bits_data;
  logic [1:0] io_dm_rsp_bits_op;
  logic  io_ddr4_axi_aw_valid;
  logic  io_ddr4_axi_aw_ready;
  logic [31:0] io_ddr4_axi_aw_bits_addr;
  logic [2:0] io_ddr4_axi_aw_bits_prot;
  logic  io_ddr4_axi_aw_bits_id;
  logic [7:0] io_ddr4_axi_aw_bits_len;
  logic [2:0] io_ddr4_axi_aw_bits_size;
  logic [1:0] io_ddr4_axi_aw_bits_burst;
  logic  io_ddr4_axi_aw_bits_lock;
  logic [3:0] io_ddr4_axi_aw_bits_cache;
  logic [3:0] io_ddr4_axi_aw_bits_qos;
  logic [3:0] io_ddr4_axi_aw_bits_region;
  logic  io_ddr4_axi_w_valid;
  logic  io_ddr4_axi_w_ready;
  logic [255:0] io_ddr4_axi_w_bits_data;
  logic  io_ddr4_axi_w_bits_last;
  logic [31:0] io_ddr4_axi_w_bits_strb;
  logic  io_ddr4_axi_b_valid;
  logic  io_ddr4_axi_b_ready;
  logic  io_ddr4_axi_b_bits_id;
  logic [1:0] io_ddr4_axi_b_bits_resp;
  logic  io_ddr4_axi_ar_valid;
  logic  io_ddr4_axi_ar_ready;
  logic [31:0] io_ddr4_axi_ar_bits_addr;
  logic [2:0] io_ddr4_axi_ar_bits_prot;
  logic  io_ddr4_axi_ar_bits_id;
  logic [7:0] io_ddr4_axi_ar_bits_len;
  logic [2:0] io_ddr4_axi_ar_bits_size;
  logic [1:0] io_ddr4_axi_ar_bits_burst;
  logic  io_ddr4_axi_ar_bits_lock;
  logic [3:0] io_ddr4_axi_ar_bits_cache;
  logic [3:0] io_ddr4_axi_ar_bits_qos;
  logic [3:0] io_ddr4_axi_ar_bits_region;
  logic  io_ddr4_axi_r_valid;
  logic  io_ddr4_axi_r_ready;
  logic [255:0] io_ddr4_axi_r_bits_data;
  logic  io_ddr4_axi_r_bits_id;
  logic [1:0] io_ddr4_axi_r_bits_resp;
  logic  io_ddr4_axi_r_bits_last;
  logic  io_debug_host_axi_aw_valid;
  logic  io_debug_host_axi_aw_ready;
  logic [31:0] io_debug_host_axi_aw_bits_addr;
  logic [2:0] io_debug_host_axi_aw_bits_prot;
  logic [3:0] io_debug_host_axi_aw_bits_id;
  logic [7:0] io_debug_host_axi_aw_bits_len;
  logic [2:0] io_debug_host_axi_aw_bits_size;
  logic [1:0] io_debug_host_axi_aw_bits_burst;
  logic  io_debug_host_axi_aw_bits_lock;
  logic [3:0] io_debug_host_axi_aw_bits_cache;
  logic [3:0] io_debug_host_axi_aw_bits_qos;
  logic [3:0] io_debug_host_axi_aw_bits_region;
  logic  io_debug_host_axi_w_valid;
  logic  io_debug_host_axi_w_ready;
  logic [31:0] io_debug_host_axi_w_bits_data;
  logic  io_debug_host_axi_w_bits_last;
  logic [3:0] io_debug_host_axi_w_bits_strb;
  logic  io_debug_host_axi_b_valid;
  logic  io_debug_host_axi_b_ready;
  logic [3:0] io_debug_host_axi_b_bits_id;
  logic [1:0] io_debug_host_axi_b_bits_resp;
  logic  io_debug_host_axi_ar_valid;
  logic  io_debug_host_axi_ar_ready;
  logic [31:0] io_debug_host_axi_ar_bits_addr;
  logic [2:0] io_debug_host_axi_ar_bits_prot;
  logic [3:0] io_debug_host_axi_ar_bits_id;
  logic [7:0] io_debug_host_axi_ar_bits_len;
  logic [2:0] io_debug_host_axi_ar_bits_size;
  logic [1:0] io_debug_host_axi_ar_bits_burst;
  logic  io_debug_host_axi_ar_bits_lock;
  logic [3:0] io_debug_host_axi_ar_bits_cache;
  logic [3:0] io_debug_host_axi_ar_bits_qos;
  logic [3:0] io_debug_host_axi_ar_bits_region;
  logic  io_debug_host_axi_r_valid;
  logic  io_debug_host_axi_r_ready;
  logic [31:0] io_debug_host_axi_r_bits_data;
  logic [3:0] io_debug_host_axi_r_bits_id;
  logic [1:0] io_debug_host_axi_r_bits_resp;
  logic  io_debug_host_axi_r_bits_last;
  logic  systolic_irq_o;
  // 4 x 64-bit FSA DDR4 AXI ports
  logic [3:0]        io_fsa_ddr_awvalid, io_fsa_ddr_awready;
  logic [3:0][3:0]   io_fsa_ddr_awid;
  logic [3:0][31:0]  io_fsa_ddr_awaddr;
  logic [3:0][7:0]   io_fsa_ddr_awlen;
  logic [3:0][2:0]   io_fsa_ddr_awsize;
  logic [3:0][1:0]   io_fsa_ddr_awburst;
  logic [3:0]        io_fsa_ddr_wvalid, io_fsa_ddr_wready;
  logic [3:0][63:0]  io_fsa_ddr_wdata;
  logic [3:0][7:0]   io_fsa_ddr_wstrb;
  logic [3:0]        io_fsa_ddr_wlast;
  logic [3:0]        io_fsa_ddr_bvalid, io_fsa_ddr_bready;
  logic [3:0][3:0]   io_fsa_ddr_bid;
  logic [3:0][1:0]   io_fsa_ddr_bresp;
  logic [3:0]        io_fsa_ddr_arvalid, io_fsa_ddr_arready;
  logic [3:0][3:0]   io_fsa_ddr_arid;
  logic [3:0][31:0]  io_fsa_ddr_araddr;
  logic [3:0][7:0]   io_fsa_ddr_arlen;
  logic [3:0][2:0]   io_fsa_ddr_arsize;
  logic [3:0][1:0]   io_fsa_ddr_arburst;
  logic [3:0]        io_fsa_ddr_rvalid, io_fsa_ddr_rready;
  logic [3:0][3:0]   io_fsa_ddr_rid;
  logic [3:0][63:0]  io_fsa_ddr_rdata;
  logic [3:0][1:0]   io_fsa_ddr_rresp;
  logic [3:0]        io_fsa_ddr_rlast;
  prim_mubi_pkg::mubi4_t                    scanmode_i;
  top_pkg::uart_sideband_i_t [1:0]          uart_sideband_i;
  top_pkg::uart_sideband_o_t [1:0]          uart_sideband_o;

  lpu_soc #(.MemInitFile(""), .ClockFrequencyMhz(50), .SpimClockFrequencyMhz(50), .EnableAutoboot(0),
            .ItcmSizeKBytes(8), .DtcmSizeKBytes(32)) dut (
    .clk_i(clk_i),
    .rst_board_i(rst_board_i),
    .spi_clk_i(spi_clk_i),
    .spi_csb_i(spi_csb_i),
    .spi_mosi_i(spi_mosi_i),
    .spi_miso_o(spi_miso_o),
    .spim_sclk_o(spim_sclk_o),
    .spim_csb_o(spim_csb_o),
    .spim_mosi_o(spim_mosi_o),
    .spim_miso_i(spim_miso_i),
    .spim_clk_i(spim_clk_i),
    .boot_addr_i(boot_addr_i),
    .spim_flash_sclk_o(spim_flash_sclk_o),
    .spim_flash_csb_o(spim_flash_csb_o),
    .spim_flash_mosi_o(spim_flash_mosi_o),
    .spim_flash_miso_i(spim_flash_miso_i),
    .spim_flash_clk_i(spim_flash_clk_i),
    .spim_flash_rst_no(spim_flash_rst_no),
    .gpio_o(gpio_o),
    .gpio_en_o(gpio_en_o),
    .gpio_i(gpio_i),
    .scl_i(scl_i),
    .scl_o(scl_o),
    .scl_en_o(scl_en_o),
    .sda_i(sda_i),
    .sda_o(sda_o),
    .sda_en_o(sda_en_o),
    .io_halted(io_halted),
    .io_fault(io_fault),
    .ddr_clk_i(ddr_clk_i),
    .ddr_rst(ddr_rst),
    .io_ddr_ctrl_axi_aw_valid(io_ddr_ctrl_axi_aw_valid),
    .io_ddr_ctrl_axi_aw_ready(io_ddr_ctrl_axi_aw_ready),
    .io_ddr_ctrl_axi_aw_bits_addr(io_ddr_ctrl_axi_aw_bits_addr),
    .io_ddr_ctrl_axi_aw_bits_prot(io_ddr_ctrl_axi_aw_bits_prot),
    .io_ddr_ctrl_axi_aw_bits_id(io_ddr_ctrl_axi_aw_bits_id),
    .io_ddr_ctrl_axi_aw_bits_len(io_ddr_ctrl_axi_aw_bits_len),
    .io_ddr_ctrl_axi_aw_bits_size(io_ddr_ctrl_axi_aw_bits_size),
    .io_ddr_ctrl_axi_aw_bits_burst(io_ddr_ctrl_axi_aw_bits_burst),
    .io_ddr_ctrl_axi_aw_bits_lock(io_ddr_ctrl_axi_aw_bits_lock),
    .io_ddr_ctrl_axi_aw_bits_cache(io_ddr_ctrl_axi_aw_bits_cache),
    .io_ddr_ctrl_axi_aw_bits_qos(io_ddr_ctrl_axi_aw_bits_qos),
    .io_ddr_ctrl_axi_aw_bits_region(io_ddr_ctrl_axi_aw_bits_region),
    .io_ddr_ctrl_axi_w_valid(io_ddr_ctrl_axi_w_valid),
    .io_ddr_ctrl_axi_w_ready(io_ddr_ctrl_axi_w_ready),
    .io_ddr_ctrl_axi_w_bits_data(io_ddr_ctrl_axi_w_bits_data),
    .io_ddr_ctrl_axi_w_bits_last(io_ddr_ctrl_axi_w_bits_last),
    .io_ddr_ctrl_axi_w_bits_strb(io_ddr_ctrl_axi_w_bits_strb),
    .io_ddr_ctrl_axi_b_valid(io_ddr_ctrl_axi_b_valid),
    .io_ddr_ctrl_axi_b_ready(io_ddr_ctrl_axi_b_ready),
    .io_ddr_ctrl_axi_b_bits_id(io_ddr_ctrl_axi_b_bits_id),
    .io_ddr_ctrl_axi_b_bits_resp(io_ddr_ctrl_axi_b_bits_resp),
    .io_ddr_ctrl_axi_ar_valid(io_ddr_ctrl_axi_ar_valid),
    .io_ddr_ctrl_axi_ar_ready(io_ddr_ctrl_axi_ar_ready),
    .io_ddr_ctrl_axi_ar_bits_addr(io_ddr_ctrl_axi_ar_bits_addr),
    .io_ddr_ctrl_axi_ar_bits_prot(io_ddr_ctrl_axi_ar_bits_prot),
    .io_ddr_ctrl_axi_ar_bits_id(io_ddr_ctrl_axi_ar_bits_id),
    .io_ddr_ctrl_axi_ar_bits_len(io_ddr_ctrl_axi_ar_bits_len),
    .io_ddr_ctrl_axi_ar_bits_size(io_ddr_ctrl_axi_ar_bits_size),
    .io_ddr_ctrl_axi_ar_bits_burst(io_ddr_ctrl_axi_ar_bits_burst),
    .io_ddr_ctrl_axi_ar_bits_lock(io_ddr_ctrl_axi_ar_bits_lock),
    .io_ddr_ctrl_axi_ar_bits_cache(io_ddr_ctrl_axi_ar_bits_cache),
    .io_ddr_ctrl_axi_ar_bits_qos(io_ddr_ctrl_axi_ar_bits_qos),
    .io_ddr_ctrl_axi_ar_bits_region(io_ddr_ctrl_axi_ar_bits_region),
    .io_ddr_ctrl_axi_r_valid(io_ddr_ctrl_axi_r_valid),
    .io_ddr_ctrl_axi_r_ready(io_ddr_ctrl_axi_r_ready),
    .io_ddr_ctrl_axi_r_bits_data(io_ddr_ctrl_axi_r_bits_data),
    .io_ddr_ctrl_axi_r_bits_id(io_ddr_ctrl_axi_r_bits_id),
    .io_ddr_ctrl_axi_r_bits_resp(io_ddr_ctrl_axi_r_bits_resp),
    .io_ddr_ctrl_axi_r_bits_last(io_ddr_ctrl_axi_r_bits_last),
    .io_ddr_mem_axi_aw_valid(io_ddr_mem_axi_aw_valid),
    .io_ddr_mem_axi_aw_ready(io_ddr_mem_axi_aw_ready),
    .io_ddr_mem_axi_aw_bits_addr(io_ddr_mem_axi_aw_bits_addr),
    .io_ddr_mem_axi_aw_bits_prot(io_ddr_mem_axi_aw_bits_prot),
    .io_ddr_mem_axi_aw_bits_id(io_ddr_mem_axi_aw_bits_id),
    .io_ddr_mem_axi_aw_bits_len(io_ddr_mem_axi_aw_bits_len),
    .io_ddr_mem_axi_aw_bits_size(io_ddr_mem_axi_aw_bits_size),
    .io_ddr_mem_axi_aw_bits_burst(io_ddr_mem_axi_aw_bits_burst),
    .io_ddr_mem_axi_aw_bits_lock(io_ddr_mem_axi_aw_bits_lock),
    .io_ddr_mem_axi_aw_bits_cache(io_ddr_mem_axi_aw_bits_cache),
    .io_ddr_mem_axi_aw_bits_qos(io_ddr_mem_axi_aw_bits_qos),
    .io_ddr_mem_axi_aw_bits_region(io_ddr_mem_axi_aw_bits_region),
    .io_ddr_mem_axi_w_valid(io_ddr_mem_axi_w_valid),
    .io_ddr_mem_axi_w_ready(io_ddr_mem_axi_w_ready),
    .io_ddr_mem_axi_w_bits_data(io_ddr_mem_axi_w_bits_data),
    .io_ddr_mem_axi_w_bits_last(io_ddr_mem_axi_w_bits_last),
    .io_ddr_mem_axi_w_bits_strb(io_ddr_mem_axi_w_bits_strb),
    .io_ddr_mem_axi_b_valid(io_ddr_mem_axi_b_valid),
    .io_ddr_mem_axi_b_ready(io_ddr_mem_axi_b_ready),
    .io_ddr_mem_axi_b_bits_id(io_ddr_mem_axi_b_bits_id),
    .io_ddr_mem_axi_b_bits_resp(io_ddr_mem_axi_b_bits_resp),
    .io_ddr_mem_axi_ar_valid(io_ddr_mem_axi_ar_valid),
    .io_ddr_mem_axi_ar_ready(io_ddr_mem_axi_ar_ready),
    .io_ddr_mem_axi_ar_bits_addr(io_ddr_mem_axi_ar_bits_addr),
    .io_ddr_mem_axi_ar_bits_prot(io_ddr_mem_axi_ar_bits_prot),
    .io_ddr_mem_axi_ar_bits_id(io_ddr_mem_axi_ar_bits_id),
    .io_ddr_mem_axi_ar_bits_len(io_ddr_mem_axi_ar_bits_len),
    .io_ddr_mem_axi_ar_bits_size(io_ddr_mem_axi_ar_bits_size),
    .io_ddr_mem_axi_ar_bits_burst(io_ddr_mem_axi_ar_bits_burst),
    .io_ddr_mem_axi_ar_bits_lock(io_ddr_mem_axi_ar_bits_lock),
    .io_ddr_mem_axi_ar_bits_cache(io_ddr_mem_axi_ar_bits_cache),
    .io_ddr_mem_axi_ar_bits_qos(io_ddr_mem_axi_ar_bits_qos),
    .io_ddr_mem_axi_ar_bits_region(io_ddr_mem_axi_ar_bits_region),
    .io_ddr_mem_axi_r_valid(io_ddr_mem_axi_r_valid),
    .io_ddr_mem_axi_r_ready(io_ddr_mem_axi_r_ready),
    .io_ddr_mem_axi_r_bits_data(io_ddr_mem_axi_r_bits_data),
    .io_ddr_mem_axi_r_bits_id(io_ddr_mem_axi_r_bits_id),
    .io_ddr_mem_axi_r_bits_resp(io_ddr_mem_axi_r_bits_resp),
    .io_ddr_mem_axi_r_bits_last(io_ddr_mem_axi_r_bits_last),
    .io_dm_req_valid(io_dm_req_valid),
    .io_dm_req_bits_address(io_dm_req_bits_address),
    .io_dm_req_bits_data(io_dm_req_bits_data),
    .io_dm_req_bits_op(io_dm_req_bits_op),
    .io_dm_req_ready(io_dm_req_ready),
    .io_dm_rsp_ready(io_dm_rsp_ready),
    .io_dm_rsp_valid(io_dm_rsp_valid),
    .io_dm_rsp_bits_data(io_dm_rsp_bits_data),
    .io_dm_rsp_bits_op(io_dm_rsp_bits_op),
    .io_ddr4_axi_aw_valid(io_ddr4_axi_aw_valid),
    .io_ddr4_axi_aw_ready(io_ddr4_axi_aw_ready),
    .io_ddr4_axi_aw_bits_addr(io_ddr4_axi_aw_bits_addr),
    .io_ddr4_axi_aw_bits_prot(io_ddr4_axi_aw_bits_prot),
    .io_ddr4_axi_aw_bits_id(io_ddr4_axi_aw_bits_id),
    .io_ddr4_axi_aw_bits_len(io_ddr4_axi_aw_bits_len),
    .io_ddr4_axi_aw_bits_size(io_ddr4_axi_aw_bits_size),
    .io_ddr4_axi_aw_bits_burst(io_ddr4_axi_aw_bits_burst),
    .io_ddr4_axi_aw_bits_lock(io_ddr4_axi_aw_bits_lock),
    .io_ddr4_axi_aw_bits_cache(io_ddr4_axi_aw_bits_cache),
    .io_ddr4_axi_aw_bits_qos(io_ddr4_axi_aw_bits_qos),
    .io_ddr4_axi_aw_bits_region(io_ddr4_axi_aw_bits_region),
    .io_ddr4_axi_w_valid(io_ddr4_axi_w_valid),
    .io_ddr4_axi_w_ready(io_ddr4_axi_w_ready),
    .io_ddr4_axi_w_bits_data(io_ddr4_axi_w_bits_data),
    .io_ddr4_axi_w_bits_last(io_ddr4_axi_w_bits_last),
    .io_ddr4_axi_w_bits_strb(io_ddr4_axi_w_bits_strb),
    .io_ddr4_axi_b_valid(io_ddr4_axi_b_valid),
    .io_ddr4_axi_b_ready(io_ddr4_axi_b_ready),
    .io_ddr4_axi_b_bits_id(io_ddr4_axi_b_bits_id),
    .io_ddr4_axi_b_bits_resp(io_ddr4_axi_b_bits_resp),
    .io_ddr4_axi_ar_valid(io_ddr4_axi_ar_valid),
    .io_ddr4_axi_ar_ready(io_ddr4_axi_ar_ready),
    .io_ddr4_axi_ar_bits_addr(io_ddr4_axi_ar_bits_addr),
    .io_ddr4_axi_ar_bits_prot(io_ddr4_axi_ar_bits_prot),
    .io_ddr4_axi_ar_bits_id(io_ddr4_axi_ar_bits_id),
    .io_ddr4_axi_ar_bits_len(io_ddr4_axi_ar_bits_len),
    .io_ddr4_axi_ar_bits_size(io_ddr4_axi_ar_bits_size),
    .io_ddr4_axi_ar_bits_burst(io_ddr4_axi_ar_bits_burst),
    .io_ddr4_axi_ar_bits_lock(io_ddr4_axi_ar_bits_lock),
    .io_ddr4_axi_ar_bits_cache(io_ddr4_axi_ar_bits_cache),
    .io_ddr4_axi_ar_bits_qos(io_ddr4_axi_ar_bits_qos),
    .io_ddr4_axi_ar_bits_region(io_ddr4_axi_ar_bits_region),
    .io_ddr4_axi_r_valid(io_ddr4_axi_r_valid),
    .io_ddr4_axi_r_ready(io_ddr4_axi_r_ready),
    .io_ddr4_axi_r_bits_data(io_ddr4_axi_r_bits_data),
    .io_ddr4_axi_r_bits_id(io_ddr4_axi_r_bits_id),
    .io_ddr4_axi_r_bits_resp(io_ddr4_axi_r_bits_resp),
    .io_ddr4_axi_r_bits_last(io_ddr4_axi_r_bits_last),
    .io_debug_host_axi_aw_valid(io_debug_host_axi_aw_valid),
    .io_debug_host_axi_aw_ready(io_debug_host_axi_aw_ready),
    .io_debug_host_axi_aw_bits_addr(io_debug_host_axi_aw_bits_addr),
    .io_debug_host_axi_aw_bits_prot(io_debug_host_axi_aw_bits_prot),
    .io_debug_host_axi_aw_bits_id(io_debug_host_axi_aw_bits_id),
    .io_debug_host_axi_aw_bits_len(io_debug_host_axi_aw_bits_len),
    .io_debug_host_axi_aw_bits_size(io_debug_host_axi_aw_bits_size),
    .io_debug_host_axi_aw_bits_burst(io_debug_host_axi_aw_bits_burst),
    .io_debug_host_axi_aw_bits_lock(io_debug_host_axi_aw_bits_lock),
    .io_debug_host_axi_aw_bits_cache(io_debug_host_axi_aw_bits_cache),
    .io_debug_host_axi_aw_bits_qos(io_debug_host_axi_aw_bits_qos),
    .io_debug_host_axi_aw_bits_region(io_debug_host_axi_aw_bits_region),
    .io_debug_host_axi_w_valid(io_debug_host_axi_w_valid),
    .io_debug_host_axi_w_ready(io_debug_host_axi_w_ready),
    .io_debug_host_axi_w_bits_data(io_debug_host_axi_w_bits_data),
    .io_debug_host_axi_w_bits_last(io_debug_host_axi_w_bits_last),
    .io_debug_host_axi_w_bits_strb(io_debug_host_axi_w_bits_strb),
    .io_debug_host_axi_b_valid(io_debug_host_axi_b_valid),
    .io_debug_host_axi_b_ready(io_debug_host_axi_b_ready),
    .io_debug_host_axi_b_bits_id(io_debug_host_axi_b_bits_id),
    .io_debug_host_axi_b_bits_resp(io_debug_host_axi_b_bits_resp),
    .io_debug_host_axi_ar_valid(io_debug_host_axi_ar_valid),
    .io_debug_host_axi_ar_ready(io_debug_host_axi_ar_ready),
    .io_debug_host_axi_ar_bits_addr(io_debug_host_axi_ar_bits_addr),
    .io_debug_host_axi_ar_bits_prot(io_debug_host_axi_ar_bits_prot),
    .io_debug_host_axi_ar_bits_id(io_debug_host_axi_ar_bits_id),
    .io_debug_host_axi_ar_bits_len(io_debug_host_axi_ar_bits_len),
    .io_debug_host_axi_ar_bits_size(io_debug_host_axi_ar_bits_size),
    .io_debug_host_axi_ar_bits_burst(io_debug_host_axi_ar_bits_burst),
    .io_debug_host_axi_ar_bits_lock(io_debug_host_axi_ar_bits_lock),
    .io_debug_host_axi_ar_bits_cache(io_debug_host_axi_ar_bits_cache),
    .io_debug_host_axi_ar_bits_qos(io_debug_host_axi_ar_bits_qos),
    .io_debug_host_axi_ar_bits_region(io_debug_host_axi_ar_bits_region),
    .io_debug_host_axi_r_valid(io_debug_host_axi_r_valid),
    .io_debug_host_axi_r_ready(io_debug_host_axi_r_ready),
    .io_debug_host_axi_r_bits_data(io_debug_host_axi_r_bits_data),
    .io_debug_host_axi_r_bits_id(io_debug_host_axi_r_bits_id),
    .io_debug_host_axi_r_bits_resp(io_debug_host_axi_r_bits_resp),
    .io_debug_host_axi_r_bits_last(io_debug_host_axi_r_bits_last),
    .systolic_irq_o(systolic_irq_o),
    .io_fsa_ddr_awvalid(io_fsa_ddr_awvalid),
    .io_fsa_ddr_awready(io_fsa_ddr_awready),
    .io_fsa_ddr_awid(io_fsa_ddr_awid),
    .io_fsa_ddr_awaddr(io_fsa_ddr_awaddr),
    .io_fsa_ddr_awlen(io_fsa_ddr_awlen),
    .io_fsa_ddr_awsize(io_fsa_ddr_awsize),
    .io_fsa_ddr_awburst(io_fsa_ddr_awburst),
    .io_fsa_ddr_wvalid(io_fsa_ddr_wvalid),
    .io_fsa_ddr_wready(io_fsa_ddr_wready),
    .io_fsa_ddr_wdata(io_fsa_ddr_wdata),
    .io_fsa_ddr_wstrb(io_fsa_ddr_wstrb),
    .io_fsa_ddr_wlast(io_fsa_ddr_wlast),
    .io_fsa_ddr_bvalid(io_fsa_ddr_bvalid),
    .io_fsa_ddr_bready(io_fsa_ddr_bready),
    .io_fsa_ddr_bid(io_fsa_ddr_bid),
    .io_fsa_ddr_bresp(io_fsa_ddr_bresp),
    .io_fsa_ddr_arvalid(io_fsa_ddr_arvalid),
    .io_fsa_ddr_arready(io_fsa_ddr_arready),
    .io_fsa_ddr_arid(io_fsa_ddr_arid),
    .io_fsa_ddr_araddr(io_fsa_ddr_araddr),
    .io_fsa_ddr_arlen(io_fsa_ddr_arlen),
    .io_fsa_ddr_arsize(io_fsa_ddr_arsize),
    .io_fsa_ddr_arburst(io_fsa_ddr_arburst),
    .io_fsa_ddr_rvalid(io_fsa_ddr_rvalid),
    .io_fsa_ddr_rready(io_fsa_ddr_rready),
    .io_fsa_ddr_rid(io_fsa_ddr_rid),
    .io_fsa_ddr_rdata(io_fsa_ddr_rdata),
    .io_fsa_ddr_rresp(io_fsa_ddr_rresp),
    .io_fsa_ddr_rlast(io_fsa_ddr_rlast),
    .scanmode_i(scanmode_i),
    .uart_sideband_i(uart_sideband_i),
    .uart_sideband_o(uart_sideband_o)
  );

  // ---- static input drive ----
  initial begin
    rst_board_i = 0; ddr_rst = 1;
    spi_clk_i = 0; spi_csb_i = 1; spi_mosi_i = 0; spim_miso_i = 1; spim_clk_i = 0;
    spim_flash_miso_i = 1; spim_flash_clk_i = 0; gpio_i = 0; scl_i = 1; sda_i = 1;
    boot_addr_i = 32'h1000_0000; scanmode_i = prim_mubi_pkg::MuBi4False; uart_sideband_i = '0;
    io_dm_req_valid = 0; io_dm_req_bits_address = 0; io_dm_req_bits_data = 0; io_dm_req_bits_op = 0; io_dm_rsp_ready = 1;
    // unused DDR_MEM / DDR_CTRL targets: never respond
    io_ddr_mem_axi_aw_ready = 0; io_ddr_mem_axi_w_ready = 0; io_ddr_mem_axi_b_valid = 0; io_ddr_mem_axi_b_bits_id = 0; io_ddr_mem_axi_b_bits_resp = 0;
    io_ddr_mem_axi_ar_ready = 0; io_ddr_mem_axi_r_valid = 0; io_ddr_mem_axi_r_bits_data = 0; io_ddr_mem_axi_r_bits_id = 0; io_ddr_mem_axi_r_bits_resp = 0; io_ddr_mem_axi_r_bits_last = 0;
    io_ddr_ctrl_axi_aw_ready = 0; io_ddr_ctrl_axi_w_ready = 0; io_ddr_ctrl_axi_b_valid = 0; io_ddr_ctrl_axi_b_bits_id = 0; io_ddr_ctrl_axi_b_bits_resp = 0;
    io_ddr_ctrl_axi_ar_ready = 0; io_ddr_ctrl_axi_r_valid = 0; io_ddr_ctrl_axi_r_bits_data = 0; io_ddr_ctrl_axi_r_bits_id = 0; io_ddr_ctrl_axi_r_bits_resp = 0; io_ddr_ctrl_axi_r_bits_last = 0;
    // PS master idle
    io_debug_host_axi_aw_valid = 0; io_debug_host_axi_w_valid = 0; io_debug_host_axi_b_ready = 0;
    io_debug_host_axi_ar_valid = 0; io_debug_host_axi_r_ready = 0;
    io_debug_host_axi_aw_bits_addr = 0; io_debug_host_axi_aw_bits_prot = 0; io_debug_host_axi_aw_bits_id = 0; io_debug_host_axi_aw_bits_len = 0;
    io_debug_host_axi_aw_bits_size = 3'd2; io_debug_host_axi_aw_bits_burst = 2'b01; io_debug_host_axi_aw_bits_lock = 0; io_debug_host_axi_aw_bits_cache = 0;
    io_debug_host_axi_aw_bits_qos = 0; io_debug_host_axi_aw_bits_region = 0;
    io_debug_host_axi_w_bits_data = 0; io_debug_host_axi_w_bits_last = 1; io_debug_host_axi_w_bits_strb = 4'hF;
    io_debug_host_axi_ar_bits_addr = 0; io_debug_host_axi_ar_bits_prot = 0; io_debug_host_axi_ar_bits_id = 0; io_debug_host_axi_ar_bits_len = 0;
    io_debug_host_axi_ar_bits_size = 3'd2; io_debug_host_axi_ar_bits_burst = 2'b01; io_debug_host_axi_ar_bits_lock = 0; io_debug_host_axi_ar_bits_cache = 0;
    io_debug_host_axi_ar_bits_qos = 0; io_debug_host_axi_ar_bits_region = 0;
    repeat (40) @(posedge clk);
    rst_board_i = 1; ddr_rst = 0;
  end

  // ---------------------------------------------------------------------------
  // DDR4 model: AXI4 slave, 256-bit, INCR bursts, byte strobes, random wait states
  // ---------------------------------------------------------------------------
  logic [7:0] ddr [0:(1<<24)-1];
  int lat_max, ddr_rd_beats, ddr_wr_beats, ddr_rd_req, ddr_wr_req;

  // 4 x 64-bit FSA DDR4 slave responders backed by the same `ddr[]` byte array
  genvar fdp;
  generate
    for (fdp = 0; fdp < 4; fdp++) begin : gen_fsa_ddr_slv
      logic        fr_act;
      logic [3:0]  fr_id;
      logic [31:0] fr_addr;
      logic [7:0]  fr_rem;

      logic        fw_act;
      logic [3:0]  fw_id;
      logic [31:0] fw_addr;

      assign io_fsa_ddr_arready[fdp] = !fr_act;
      assign io_fsa_ddr_rvalid[fdp]  = fr_act;
      assign io_fsa_ddr_rid[fdp]     = fr_id;
      assign io_fsa_ddr_rresp[fdp]   = 2'b00;
      assign io_fsa_ddr_rlast[fdp]   = fr_act && (fr_rem == 8'd0);

      assign io_fsa_ddr_awready[fdp] = !fw_act && !io_fsa_ddr_bvalid[fdp];
      assign io_fsa_ddr_wready[fdp]  = fw_act;

      always @(posedge clk) begin
        if (!rst_board_i) begin
          fr_act <= 1'b0; fr_id <= 4'd0; fr_addr <= 32'd0; fr_rem <= 8'd0;
          io_fsa_ddr_rdata[fdp] <= 64'd0;
          fw_act <= 1'b0; fw_id <= 4'd0; fw_addr <= 32'd0;
          io_fsa_ddr_bvalid[fdp] <= 1'b0; io_fsa_ddr_bid[fdp] <= 4'd0; io_fsa_ddr_bresp[fdp] <= 2'b00;
        end else begin
          if (io_fsa_ddr_arvalid[fdp] && io_fsa_ddr_arready[fdp]) begin
            fr_act  <= 1'b1;
            fr_id   <= io_fsa_ddr_arid[fdp];
            fr_addr <= io_fsa_ddr_araddr[fdp];
            fr_rem  <= io_fsa_ddr_arlen[fdp];
            for (int b = 0; b < 8; b++) begin
              io_fsa_ddr_rdata[fdp][8*b +: 8] <= ddr[io_fsa_ddr_araddr[fdp][23:0] + b];
            end
          end else if (io_fsa_ddr_rvalid[fdp] && io_fsa_ddr_rready[fdp]) begin
            if (fr_rem == 8'd0) fr_act <= 1'b0;
            else begin
              fr_rem  <= fr_rem - 8'd1;
              fr_addr <= fr_addr + 32'd8;
              for (int b = 0; b < 8; b++) begin
                io_fsa_ddr_rdata[fdp][8*b +: 8] <= ddr[fr_addr[23:0] + 24'd8 + b];
              end
            end
          end

          if (io_fsa_ddr_awvalid[fdp] && io_fsa_ddr_awready[fdp]) begin
            fw_act  <= 1'b1;
            fw_id   <= io_fsa_ddr_awid[fdp];
            fw_addr <= io_fsa_ddr_awaddr[fdp];
          end
          if (io_fsa_ddr_wvalid[fdp] && io_fsa_ddr_wready[fdp]) begin
            for (int b = 0; b < 8; b++) begin
              if (io_fsa_ddr_wstrb[fdp][b]) ddr[fw_addr[23:0] + b] = io_fsa_ddr_wdata[fdp][8*b +: 8];
            end
            fw_addr <= fw_addr + 32'd8;
            if (io_fsa_ddr_wlast[fdp]) begin
              fw_act <= 1'b0;
              io_fsa_ddr_bvalid[fdp] <= 1'b1;
              io_fsa_ddr_bid[fdp]    <= fw_id;
            end
          end
          if (io_fsa_ddr_bvalid[fdp] && io_fsa_ddr_bready[fdp]) io_fsa_ddr_bvalid[fdp] <= 1'b0;
        end
      end
    end
  endgenerate
  initial if (!$value$plusargs("LAT=%d", lat_max)) lat_max = 4;
  function automatic int rw(); rw = (lat_max == 0) ? 0 : $urandom_range(lat_max, 0); endfunction

  typedef struct { logic id; logic [31:0] addr; int len; int size; } d_req_t;
  d_req_t drq[$], dwq[$];
  logic   dbq[$];
  int d_ar_cool, d_r_cool, d_aw_cool, d_w_cool, d_b_cool, d_rbeat, d_wbeat;
  bit d_r_active, d_w_active;
  d_req_t d_rcur, d_wcur;

  always @(posedge clk or negedge rst_board_i) begin
    if (!rst_board_i) begin
      io_ddr4_axi_ar_ready <= 0; io_ddr4_axi_r_valid <= 0; io_ddr4_axi_r_bits_last <= 0; io_ddr4_axi_r_bits_data <= 0;
      io_ddr4_axi_r_bits_id <= 0; io_ddr4_axi_r_bits_resp <= 0;
      io_ddr4_axi_aw_ready <= 0; io_ddr4_axi_w_ready <= 0; io_ddr4_axi_b_valid <= 0; io_ddr4_axi_b_bits_id <= 0; io_ddr4_axi_b_bits_resp <= 0;
      drq.delete(); dwq.delete(); dbq.delete();
      d_ar_cool = 0; d_r_cool = 0; d_aw_cool = 0; d_w_cool = 0; d_b_cool = 0; d_r_active = 0; d_w_active = 0; d_rbeat = 0; d_wbeat = 0;
      ddr_rd_beats = 0; ddr_wr_beats = 0; ddr_rd_req = 0; ddr_wr_req = 0;
    end else begin
      // ---- reads ----
      if (io_ddr4_axi_ar_valid && io_ddr4_axi_ar_ready) begin
        d_req_t t; t.id = io_ddr4_axi_ar_bits_id; t.addr = io_ddr4_axi_ar_bits_addr; t.len = io_ddr4_axi_ar_bits_len + 1; t.size = io_ddr4_axi_ar_bits_size;
        drq.push_back(t); ddr_rd_req++; d_ar_cool = rw(); io_ddr4_axi_ar_ready <= 0;
      end else if (!io_ddr4_axi_ar_ready) begin
        if (d_ar_cool > 0) d_ar_cool--; else io_ddr4_axi_ar_ready <= 1;
      end
      if (io_ddr4_axi_r_valid && io_ddr4_axi_r_ready) begin
        io_ddr4_axi_r_valid <= 0; io_ddr4_axi_r_bits_last <= 0; d_rbeat++; ddr_rd_beats++;
        if (d_rbeat == d_rcur.len) d_r_active = 0;
        d_r_cool = rw();
      end else if (!io_ddr4_axi_r_valid) begin
        if (d_r_cool > 0) d_r_cool--;
        else if (!d_r_active && drq.size() > 0) begin d_rcur = drq.pop_front(); d_r_active = 1; d_rbeat = 0; d_r_cool = rw(); end
        else if (d_r_active) begin
          logic [23:0] base; logic [255:0] dd;
          base = (d_rcur.addr + d_rbeat * (1 << d_rcur.size));
          base = {base[23:5], 5'b0};
          for (int b = 0; b < 32; b++) dd[8*b +: 8] = ddr[base + b];
          io_ddr4_axi_r_valid <= 1; io_ddr4_axi_r_bits_data <= dd; io_ddr4_axi_r_bits_id <= d_rcur.id; io_ddr4_axi_r_bits_resp <= 0;
          io_ddr4_axi_r_bits_last <= (d_rbeat == d_rcur.len - 1);
        end
      end
      // ---- writes ----
      if (io_ddr4_axi_aw_valid && io_ddr4_axi_aw_ready) begin
        d_req_t t; t.id = io_ddr4_axi_aw_bits_id; t.addr = io_ddr4_axi_aw_bits_addr; t.len = io_ddr4_axi_aw_bits_len + 1; t.size = io_ddr4_axi_aw_bits_size;
        dwq.push_back(t); ddr_wr_req++; d_aw_cool = rw(); io_ddr4_axi_aw_ready <= 0;
      end else if (!io_ddr4_axi_aw_ready) begin
        if (d_aw_cool > 0) d_aw_cool--; else io_ddr4_axi_aw_ready <= 1;
      end
      if (io_ddr4_axi_w_valid && io_ddr4_axi_w_ready) begin
        logic [23:0] base;
        base = (d_wcur.addr + d_wbeat * (1 << d_wcur.size));
        base = {base[23:5], 5'b0};
        for (int b = 0; b < 32; b++) if (io_ddr4_axi_w_bits_strb[b]) ddr[base + b] = io_ddr4_axi_w_bits_data[8*b +: 8];
        d_wbeat++; ddr_wr_beats++;
        if (io_ddr4_axi_w_bits_last != (d_wbeat == d_wcur.len)) $error("ddr4 model: wlast mismatch");
        if (d_wbeat == d_wcur.len) begin d_w_active = 0; dbq.push_back(d_wcur.id); end
        d_w_cool = rw(); io_ddr4_axi_w_ready <= 0;
      end else if (!io_ddr4_axi_w_ready) begin
        if (d_w_cool > 0) d_w_cool--;
        else begin
          if (!d_w_active && dwq.size() > 0) begin d_wcur = dwq.pop_front(); d_w_active = 1; d_wbeat = 0; end
          if (d_w_active) io_ddr4_axi_w_ready <= 1;
        end
      end
      if (io_ddr4_axi_b_valid && io_ddr4_axi_b_ready) begin io_ddr4_axi_b_valid <= 0; d_b_cool = rw(); end
      else if (!io_ddr4_axi_b_valid) begin
        if (d_b_cool > 0) d_b_cool--;
        else if (dbq.size() > 0) begin io_ddr4_axi_b_valid <= 1; io_ddr4_axi_b_bits_id <= dbq.pop_front(); io_ddr4_axi_b_bits_resp <= 0; end
      end
    end
  end


  // optional handshake trace (+TRACE=1)
  int trace;
  initial if (!$value$plusargs("TRACE=%d", trace)) trace = 0;
  always @(posedge clk) if (trace && rst_board_i) begin
    if (io_debug_host_axi_aw_valid && io_debug_host_axi_aw_ready) $display("[%0t] PS  AW %08x", $time, io_debug_host_axi_aw_bits_addr);
    if (io_debug_host_axi_w_valid  && io_debug_host_axi_w_ready)  $display("[%0t] PS  W  %08x", $time, io_debug_host_axi_w_bits_data);
    if (io_debug_host_axi_b_valid  && io_debug_host_axi_b_ready)  $display("[%0t] PS  B  resp=%0d", $time, io_debug_host_axi_b_bits_resp);
    if (io_debug_host_axi_ar_valid && io_debug_host_axi_ar_ready) $display("[%0t] PS  AR %08x", $time, io_debug_host_axi_ar_bits_addr);
    if (io_debug_host_axi_r_valid  && io_debug_host_axi_r_ready)  $display("[%0t] PS  R  %08x resp=%0d", $time, io_debug_host_axi_r_bits_data, io_debug_host_axi_r_bits_resp);
    if (dut.dbg_bvalid) $display("[%0t]   dbg_bvalid ready=%0d id=%0d resp=%0d", $time, dut.dbg_bready, dut.dbg_bid, dut.dbg_bresp);
    if (io_ddr4_axi_ar_valid && io_ddr4_axi_ar_ready) $display("[%0t] DDR AR %08x len=%0d size=%0d", $time, io_ddr4_axi_ar_bits_addr, io_ddr4_axi_ar_bits_len, io_ddr4_axi_ar_bits_size);
    if (io_ddr4_axi_aw_valid && io_ddr4_axi_aw_ready) $display("[%0t] DDR AW %08x len=%0d size=%0d", $time, io_ddr4_axi_aw_bits_addr, io_ddr4_axi_aw_bits_len, io_ddr4_axi_aw_bits_size);
  end


  // optional FSA DMA trace (+FSATRACE=1): what the FSA asks for and what it receives / sends
  int fsatrace;
  initial if (!$value$plusargs("FSATRACE=%d", fsatrace)) fsatrace = 0;
  always @(posedge clk) if (fsatrace && rst_board_i) begin
    for (int c = 0; c < 8; c++) begin
      if (dut.fsa_dma_arvalid[c] && dut.fsa_dma_arready[c]) $display("[%0t] FSA ch%0d AR %08x len=%0d", $time, c, dut.fsa_dma_araddr[c], dut.fsa_dma_arlen[c]);
      if (dut.fsa_dma_rvalid[c]  && dut.fsa_dma_rready[c])  $display("[%0t] FSA ch%0d R  %032x last=%0d", $time, c, dut.fsa_dma_rdata[c], dut.fsa_dma_rlast[c]);
      if (dut.fsa_dma_awvalid[c] && dut.fsa_dma_awready[c]) $display("[%0t] FSA ch%0d AW %08x len=%0d", $time, c, dut.fsa_dma_awaddr[c], dut.fsa_dma_awlen[c]);
      if (dut.fsa_dma_wvalid[c]  && dut.fsa_dma_wready[c])  $display("[%0t] FSA ch%0d W  %032x last=%0d", $time, c, dut.fsa_dma_wdata[c], dut.fsa_dma_wlast[c]);
    end
  end


  // optional trace of the arbitrated slave port (+DBGTRACE=1)
  int dbgtrace;
  initial if (!$value$plusargs("DBGTRACE=%d", dbgtrace)) dbgtrace = 0;
  always @(posedge clk) if (dbgtrace && rst_board_i) begin
    if (dut.dbg_awvalid && dut.dbg_awready) $display("[%0t] DBG AW id=%0d %08x len=%0d", $time, dut.dbg_awid, dut.dbg_awaddr, dut.dbg_awlen);
    if (dut.dbg_wvalid  && dut.dbg_wready)  $display("[%0t] DBG W  %08x", $time, dut.dbg_wdata);
    if (dut.dbg_bvalid  && dut.dbg_bready)  $display("[%0t] DBG B  id=%0d resp=%0d", $time, dut.dbg_bid, dut.dbg_bresp);
  end


  // IRQ edges (+IRQTRACE=1)
  int irqtrace;
  initial if (!$value$plusargs("IRQTRACE=%d", irqtrace)) irqtrace = 0;
  always @(dut.fsa_irq_raw or systolic_irq_o) if (irqtrace) $display("[%0t] IRQ raw=%0d gated=%0d", $time, dut.fsa_irq_raw, systolic_irq_o);

  // ---------------------------------------------------------------------------
  // PS-like master on the debug window: 32-bit single-beat accesses
  // ---------------------------------------------------------------------------
  int ps_err;
  task automatic ps_write(input [31:0] addr, input [31:0] data);
    begin
      @(posedge clk);
      io_debug_host_axi_aw_valid <= 1; io_debug_host_axi_aw_bits_addr <= addr;
      io_debug_host_axi_w_valid  <= 1; io_debug_host_axi_w_bits_data  <= data;
      fork
        begin do @(posedge clk); while (!io_debug_host_axi_aw_ready); io_debug_host_axi_aw_valid <= 0; end
        begin do @(posedge clk); while (!io_debug_host_axi_w_ready);  io_debug_host_axi_w_valid  <= 0; end
      join
      io_debug_host_axi_b_ready <= 1;
      do @(posedge clk); while (!io_debug_host_axi_b_valid);
      io_debug_host_axi_b_ready <= 0;
      if (io_debug_host_axi_b_bits_resp !== 2'b00) begin ps_err++; $display("PS write %08x: bresp=%0d", addr, io_debug_host_axi_b_bits_resp); end
    end
  endtask

  task automatic ps_read(input [31:0] addr, output [31:0] data);
    begin
      @(posedge clk);
      io_debug_host_axi_ar_valid <= 1; io_debug_host_axi_ar_bits_addr <= addr; io_debug_host_axi_r_ready <= 1;
      do @(posedge clk); while (!io_debug_host_axi_ar_ready);
      io_debug_host_axi_ar_valid <= 0;
      do @(posedge clk); while (!io_debug_host_axi_r_valid);
      data = io_debug_host_axi_r_bits_data;
      io_debug_host_axi_r_ready <= 0;
      if (io_debug_host_axi_r_bits_resp !== 2'b00) begin ps_err++; $display("PS read %08x: rresp=%0d", addr, io_debug_host_axi_r_bits_resp); end
    end
  endtask


  // burst read of `n` 32-bit beats (INCR) with a given AXI id; returns the beats in `d`
  logic [31:0] bdata [16];
  task automatic ps_read_burst(input [31:0] addr, input int n, input [3:0] id);
    begin
      @(posedge clk);
      io_debug_host_axi_ar_valid <= 1; io_debug_host_axi_ar_bits_addr <= addr; io_debug_host_axi_ar_bits_len <= n-1;
      io_debug_host_axi_ar_bits_id <= id; io_debug_host_axi_r_ready <= 1;
      do @(posedge clk); while (!io_debug_host_axi_ar_ready);
      io_debug_host_axi_ar_valid <= 0;
      for (int b = 0; b < n; b++) begin
        do @(posedge clk); while (!io_debug_host_axi_r_valid);
        bdata[b] = io_debug_host_axi_r_bits_data;
      end
      io_debug_host_axi_r_ready <= 0; io_debug_host_axi_ar_bits_len <= 0; io_debug_host_axi_ar_bits_id <= 0;
    end
  endtask

  // ---------------------------------------------------------------------------
  // FSA driver (instruction words go through the config port).  Field layout: generators/fsa isa/ISA.scala
  // ---------------------------------------------------------------------------
  int dumpwords;
  initial if (!$value$plusargs("DUMPWORDS=%d", dumpwords)) dumpwords = 0;
  task automatic fsa_write_word(input [31:0] word);
    if (dumpwords) $display("W %08x %08x", FSA_BASE + 32'h0, word);
    ps_write(FSA_BASE + 32'h0, word);
  endtask
  task automatic fsa_start;
    if (dumpwords) $display("W %08x %08x", FSA_BASE + 32'h4, 32'h1);
    ps_write(FSA_BASE + 32'h4, 32'h1);
  endtask

  //   header[28:24]=semId [23]=acquireValid [22:20]=acquireVal [19]=releaseValid [18:16]=releaseVal
  function automatic logic [31:0] sem_bits(input int sid, input bit aq, input int aqv, input bit rl, input int rlv);
    sem_bits = ((sid & 32'h1F) << 24) | ((aq ? 32'd1 : 32'd0) << 23) | ((aqv & 32'h7) << 20)
             | ((rl ? 32'd1 : 32'd0) << 19) | ((rlv & 32'h7) << 16);
  endfunction

  // DMA: header | sram word (addr[31:12] stride[11:7] isAccum[6] mem_stride[20:15]) | mem[31:0] | mem[63:32]
  task automatic push_dma_s(input [3:0] func, input bit is_accum, input [19:0] sram_addr,
                            input [4:0] sram_stride, input [31:0] mem_addr, input [9:0] row_bytes,
                            input [31:0] mem_stride, input [8:0] num_rows,
                            input int sid, input bit aq, input int aqv, input bit rl, input int rlv);
    logic [31:0] w0, w1, w2, w3;
    begin
      w0 = (32'd2 << 29) | sem_bits(sid, aq, aqv, rl, rlv) | ((func & 32'hF) << 12) | ((num_rows & 32'h1FF) << 3);
      w1 = ((sram_addr & 32'hFFFFF) << 12) | ((sram_stride & 32'h1F) << 7) | ((is_accum ? 32'd1 : 32'd0) << 6)
         | (((mem_stride >> 15) & 32'h3F));
      w2 = (row_bytes & 32'h3FF) | ((mem_stride & 32'h7FFF) << 10) | ((mem_addr & 32'h7F) << 25);
      w3 = (mem_addr >> 7) & 32'h1FFFFFF;
      fsa_write_word(w0); fsa_write_word(w1); fsa_write_word(w2); fsa_write_word(w3);
    end
  endtask

  // MATRIX: header | spad word (addr[31:12] stride[11:7] flags[6:4]) | acc word (addr[31:12] stride[11:7] zero[6])
  task automatic push_mx_s(input [4:0] func, input [19:0] spad_addr, input [4:0] spad_stride,
                           input [19:0] acc_addr, input [4:0] acc_stride, input int acc_zero,
                           input int sid, input bit aq, input int aqv, input bit rl, input int rlv,
                           input bit wait_prev_acc, input [2:0] fl);
    logic [31:0] w0, w1, w2;
    begin
      w0 = (32'd1 << 29) | sem_bits(sid, aq, aqv, rl, rlv) | ((func & 32'h1F) << 11) | ((wait_prev_acc ? 32'd1 : 32'd0) << 10);
      w1 = ((spad_addr & 32'hFFFFF) << 12) | ((spad_stride & 32'h1F) << 7) | ({29'b0, fl} << 4);   // revInput[6] revOutput[5] delayOutput[4]
      w2 = ((acc_addr & 32'hFFFFF) << 12) | ((acc_stride & 32'h1F) << 7) | ((acc_zero & 1) << 6);
      fsa_write_word(w0); fsa_write_word(w1); fsa_write_word(w2);
    end
  endtask

  task automatic push_fence(input int stop, input int dma, input int matrix);
    begin
      fsa_write_word(((matrix & 1) << 28) | ((dma & 1) << 27) | ((stop & 1) << 26));
    end
  endtask

  // ---------------------------------------------------------------------------
  // Test
  // ---------------------------------------------------------------------------
  localparam int NKT_MAX = 8;
  localparam int T = 32;                       // array edge
  byte signed S [NKT_MAX][T][T];               // S[k][j][t]: stationary tile k, row j (= W^T block row), 32 INT8
  byte signed X [T][NKT_MAX*T];                // X[i][k*32+t]: moving rows
  int Cref [T][T];
  int nkt, mr, dmar, kdim, st_dly, seed;

  task automatic wait_irq(input int timeout_ns, input string tag);
    bit to;
    begin
      to = 0;
      fork : irqw
        begin wait (systolic_irq_o == 1'b1); disable irqw; end
        begin #(timeout_ns); to = 1; disable irqw; end
      join
      if (to) begin
        logic [31:0] st;
        $display("TIMEOUT waiting for IRQ (%s)", tag);
        $display("  irq raw=%0b gated=%0b  wide_dma: wr_pending=%0d wr_busy=%0b",
                 dut.fsa_irq_raw, systolic_irq_o, dut.i_fsa_wide_dma.wr_pending, dut.fsa_wr_busy);
        $display("  ddr4: rd_req=%0d rd_beats=%0d wr_req=%0d wr_beats=%0d", ddr_rd_req, ddr_rd_beats, ddr_wr_req, ddr_wr_beats);
        $display("RESULT FAIL (timeout in %s)", tag);
        ps_read(FSA_BASE + 32'h8, st);
        $display("  FSA state register = %0d (0 IDLE, 1 ACTIVE, 2 DONE)", st);
        $finish;
      end
    end
  endtask

  logic [31:0] rng;      // test-data generator state (xsim has no $urandom(seed)); reproducible per +SEED
  function automatic byte signed rnd8();
    rng = rng * 32'd1664525 + 32'd1013904223;
    rnd8 = rng[23:16];
  endfunction

  function automatic logic [31:0] pack4(input byte signed a, input byte signed b, input byte signed c, input byte signed d);
    pack4 = {d[7:0], c[7:0], b[7:0], a[7:0]};
  endfunction

  initial begin
    logic [31:0] rd;
    int bad, rows_bad, bd_bad, ps_bad;
    ps_err = 0;
    for (int i = 0; i < (1<<24); i++) ddr[i] = 8'h00;
    if (!$value$plusargs("NKT=%d", nkt)) nkt = 2;
    if (!$value$plusargs("MR=%d", mr)) mr = 32;
    // rows moved by the moving-tile load and by the store DMA.  The firmware always uses 32 (a row count that is not a
    // multiple of the 8 DMA channels hangs the FSA in simulation); +DMAROWS=<mr> reproduces the partial-row behaviour.
    if (!$value$plusargs("DMAROWS=%d", dmar)) dmar = 32;
    if (!$value$plusargs("STDLY=%d", st_dly)) st_dly = 100;
    if (!$value$plusargs("SEED=%d", seed)) seed = 1;
    if (nkt > NKT_MAX) nkt = NKT_MAX;
    if (nkt < 1) nkt = 1;
    if (mr > T) mr = T;
    if (mr < 1) mr = 1;
    if (dmar > T) dmar = T;
    if (dmar < mr) dmar = mr;
    kdim = nkt * T;
    $display("=== SoC FSA 32x32 INT8 <-> real memory: NKT=%0d MR=%0d DMAROWS=%0d K=%0d DDR4 wait<=%0d seed=%0d ===", nkt, mr, dmar, kdim, lat_max, seed);

    rng = 32'h9E3779B1 * 32'(seed) + 32'd12345;
    for (int k = 0; k < nkt; k++)
      for (int j = 0; j < T; j++)
        for (int t = 0; t < T; t++) S[k][j][t] = rnd8();
    for (int i = 0; i < T; i++)
      for (int c = 0; c < kdim; c++) X[i][c] = rnd8();
    // corner values: -128 and 127 in the first row / column
    S[0][0][0] = -128; X[0][0] = -128; S[0][1][0] = 127; X[0][1] = 127; X[0][2] = -128; S[0][0][2] = 127;
    for (int i = 0; i < mr; i++)
      for (int j = 0; j < T; j++) begin
        int s; s = 0;
        for (int k = 0; k < nkt; k++) for (int t = 0; t < T; t++) s += int'(X[i][k*T+t]) * int'(S[k][j][t]);
        Cref[i][j] = s;
      end

    wait (rst_board_i === 1'b1);
    repeat (200) @(posedge clk);

    // ---- 1. PS sanity: SRAM (incl. the firmware staging area) and DDR4 round trip through the debug window ----
    ps_write(M_BASE, 32'h1234_ABCD); ps_write(C_ADDR + 32'hFFC, 32'h0BAD_5EED); ps_write(W_ADDR, 32'hCAFE_F00D);
    ps_read(M_BASE, rd);           if (rd !== 32'h1234_ABCD) begin ps_err++; $display("SRAM  M_BASE readback %08x (exp 1234abcd)", rd); end
    ps_read(C_ADDR + 32'hFFC, rd); if (rd !== 32'h0BAD_5EED) begin ps_err++; $display("SRAM  C_ADDR+FFC readback %08x (exp 0bad5eed)", rd); end
    ps_read(W_ADDR, rd);           if (rd !== 32'hCAFE_F00D) begin ps_err++; $display("DDR4  readback %08x (exp cafef00d)", rd); end
    $display("[%0t] PS sanity done, errors=%0d  (ddr4 rd_req=%0d wr_req=%0d)", $time, ps_err, ddr_rd_req, ddr_wr_req);

    // ---- 2. load: stationary tiles -> DDR4 (1 KB each), moving rows -> SRAM (row stride K), poison C ----
    for (int k = 0; k < nkt; k++)
      for (int j = 0; j < T; j++)
        for (int t = 0; t < T; t += 4)
          ps_write(W_ADDR + k*1024 + j*32 + t, pack4(S[k][j][t], S[k][j][t+1], S[k][j][t+2], S[k][j][t+3]));
    for (int i = 0; i < dmar; i++)
      for (int c = 0; c < kdim; c += 4)
        ps_write(M_BASE + i*kdim + c, pack4(X[i][c], X[i][c+1], X[i][c+2], X[i][c+3]));
    for (int r = 0; r < T*T; r++) ps_write(C_ADDR + r*4, 32'hDEAD_BEEF);
    $display("[%0t] tiles loaded", $time);
    // verify the load itself: backdoor view of DDR4 and PS read-back of SRAM
    bd_bad = 0; ps_bad = 0;
    for (int k = 0; k < nkt; k++)
      for (int j = 0; j < T; j++)
        for (int t = 0; t < T; t++) begin
          logic [31:0] a;
          a = W_ADDR + k*1024 + j*32 + t;
          if (ddr[a[23:0]] !== S[k][j][t][7:0]) begin bd_bad++; if (bd_bad <= 6) $display("  DDR4 backdoor %08x = %02x exp %02x", a, ddr[a[23:0]], S[k][j][t][7:0]); end
        end
    for (int i = 0; i < dmar; i++)
      for (int c = 0; c < kdim; c += 4) begin
        logic [31:0] got;
        ps_read(M_BASE + i*kdim + c, got);
        if (got !== pack4(X[i][c], X[i][c+1], X[i][c+2], X[i][c+3])) begin ps_bad++; if (ps_bad <= 6) $display("  SRAM PS-read row %0d col %0d = %08x", i, c, got); end
      end
    $display("[%0t] load check: DDR4 backdoor bad=%0d, SRAM PS-read bad=%0d", $time, bd_bad, ps_bad);
    if (bd_bad != 0 || ps_bad != 0) ps_err++;

    // ---- 3. accumulate all K tiles (same sequence as fsa_gemm_ktiles(), run 1) ----
    // START first, then stream the instructions.
    fsa_start();
    for (int k = 0; k < nkt; k++) begin
      push_dma_s(4'h0, 1'b0, 20'd0,  5'h1, W_ADDR + k*1024, 10'd32, 32'd32, 9'd32, 0, 1'b1, 0, 1'b1, 1);          // S_k -> spad 0..31
      push_mx_s (5'h0, 20'd31, 5'h1F, 20'h0, 5'h0, 0, 0, 1'b1, 1, 1'b1, 0, 1'b0, 3'd0);                        // LOAD_STATIONARY 31, -1
      push_dma_s(4'h0, 1'b0, 20'd32, 5'h1, M_BASE + k*32,   10'd32, kdim,   9'(dmar), 1, 1'b1, 0, 1'b1, 1);      // X_k -> spad 32.., stride K
      push_mx_s (5'h5, 20'd32, 5'h1, 20'h0, 5'h1, (k == 0) ? 1 : 0, 1, 1'b1, 1, 1'b1, 0, 1'b0, 3'd1);           // GEMM 32, +1, delayOutput
    end
    push_fence(1, 1, 1);
    wait_irq(2_000_000 + nkt * 600_000, "phase 1 (accumulate)");
    $display("[%0t] phase 1 done (ddr4 rd_req=%0d beats=%0d)", $time, ddr_rd_req, ddr_rd_beats);
    begin
      logic [31:0] st;
      ps_read(FSA_BASE + 32'h8, st);
      $display("  FSA state register (0x30000008) after phase 1 = %0d (2 = DONE)", st);
      if (st[1:0] !== 2'd2) begin ps_err++; $display("  ERROR: FSA state is not DONE"); end
    end
    repeat (st_dly) @(posedge clk);

    // ---- 4. store the accumulator into SRAM (run 2): dmar rows of 128 B ----
    fsa_start();
    fork : wlow
      begin wait (systolic_irq_o == 1'b0); disable wlow; end
      begin #2000; disable wlow; end
    join
    push_dma_s(4'h1, 1'b1, 20'd0, 5'h1, C_ADDR, 10'd128, 32'd128, 9'(dmar), 2, 1'b0, 0, 1'b1, 1);
    push_fence(1, 1, 1);
    wait_irq(2_000_000, "phase 2 (store)");
    $display("[%0t] phase 2 done", $time);

    // ---- 5. read C back through the debug window and compare ----
    bad = 0; rows_bad = 0;
    for (int r = 0; r < mr; r++) begin
      int rb; rb = 0;
      for (int c = 0; c < T; c++) begin
        ps_read(C_ADDR + r*128 + c*4, rd);
        if ($signed(rd) !== Cref[r][c]) begin
          bad++; rb++;
          if (bad <= 8) $display("  C[%0d][%0d] = %0d (0x%08x), expected %0d", r, c, $signed(rd), rd, Cref[r][c]);
        end
      end
      if (rb) rows_bad++;
    end
    // rows beyond the stored rows must be untouched by the store DMA
    for (int r = dmar; r < T; r++) begin
      ps_read(C_ADDR + r*128, rd);          if (rd !== 32'hDEAD_BEEF) begin bad++; $display("  row %0d first word overwritten: %08x", r, rd); end
      ps_read(C_ADDR + r*128 + 124, rd);    if (rd !== 32'hDEAD_BEEF) begin bad++; $display("  row %0d last word overwritten: %08x", r, rd); end
    end
    $display("RESULT NKT=%0d MR=%0d DMAROWS=%0d LAT=%0d : %s (%0d mismatches in %0d rows, ps_err=%0d)  ddr4: rd_req=%0d rd_beats=%0d wr_req=%0d wr_beats=%0d  fsa_wr_busy=%0d",
             nkt, mr, dmar, lat_max, (bad == 0 && ps_err == 0 && dut.fsa_wr_busy == 0) ? "PASS" : "FAIL", bad, rows_bad, ps_err,
             ddr_rd_req, ddr_rd_beats, ddr_wr_req, ddr_wr_beats, dut.fsa_wr_busy);
    $finish;
  end

  // global watchdog (simulated time)
  initial begin #200_000_000; $display("RESULT FAIL (global timeout)"); $finish; end

endmodule
