// Copyright 2024 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef TESTS_SYSTEMC_XBAR_H_
#define TESTS_SYSTEMC_XBAR_H_

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

// "Crossbar" containing a memory, a UART, and a functional systolic-array model.
//
// To use real RTL instead of the functional systolic model, call
// set_systolic_rtl() before sc_start() with a pointer to an ISystolicTarget.
class Xbar : sc_core::sc_module {
 public:
  // Interface implemented by SystolicRTLTarget (tests/systemc/SystolicRTLTarget.h).
  // When set, systolic_b_transport_() forwards transactions here instead of
  // using the built-in functional triple-loop model.
  struct ISystolicTarget {
    virtual void b_transport(tlm::tlm_generic_payload& trans,
                             sc_core::sc_time& delay) = 0;
    virtual ~ISystolicTarget() = default;
  };

  // Interface implemented by DmaRTLTarget (tests/systemc/DmaRTLTarget.h).
  // When set, DMA CSR accesses at 0x40050000 are forwarded to the real RTL.
  struct IDmaTarget {
    virtual void b_transport(tlm::tlm_generic_payload& trans,
                             sc_core::sc_time& delay) = 0;
    virtual ~IDmaTarget() = default;
  };
 public:
  Xbar(sc_core::sc_module_name name) : sc_core::sc_module(std::move(name)),
                                        systolic_rtl_(nullptr),
                                        dma_rtl_(nullptr) {
    memset(memory_, 0xa5, kMemorySizeBytes);
    memset(weight_sram_,  0, sizeof(weight_sram_));
    memset(ifmap_sram_,   0, sizeof(ifmap_sram_));
    memset(output_sram_,  0, sizeof(output_sram_));
    systolic_ctrl_       = 0;
    systolic_status_     = 0;
    weight_tile_idx_     = 0;
    socket_.register_b_transport(this, &Xbar::b_transport);
    dma_socket_.register_b_transport(this, &Xbar::b_transport);
  }

  // Redirect systolic MMIO (0x30000000) to a real RTL model.  Must be called
  // before sc_start().  Set to nullptr to revert to the functional model.
  void set_systolic_rtl(ISystolicTarget* t) { systolic_rtl_ = t; }

  // Redirect DMA CSR MMIO (0x40050000) to a real DmaEngine RTL model.
  // Must be called before sc_start().  If nullptr, DMA accesses return error.
  void set_dma_rtl(IDmaTarget* t) { dma_rtl_ = t; }

  // Write directly to SRAM (0x20000000), bypassing TLM/AXI — used to load
  // ELF PT_LOAD segments whose physical addresses are in EXTMEM but outside
  // the CPU slave AXI port's decode range (which only handles ITCM/DTCM).
  void BackdoorLoadSram(uint64_t addr, const uint8_t* data, size_t count) {
    uint64_t offset = addr - kMemoryAddr;
    assert(offset + count <= kMemorySizeBytes);
    memcpy(memory_ + offset, data, count);
  }

  tlm_utils::simple_target_socket<Xbar>& socket() { return socket_; }
  // Second target socket for DMA master — binds separately so DmaRTLTarget's
  // initiator_socket does not conflict with the CPU AXI bridge binding.
  tlm_utils::simple_target_socket<Xbar>& dma_socket() { return dma_socket_; }

  void b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay) {
    sc_dt::uint64 addr = trans.get_address();
    unsigned int len = trans.get_data_length();

    if (((addr & kMemoryAddr) == kMemoryAddr) &&
        (addr + len < kMemoryAddr + kMemorySizeBytes)) {
      memory_b_transport_(trans, delay);
    } else if (addr == kUartAddr) {
      uart_b_transport_(trans, delay);
    } else if (addr >= kSystolicBase &&
               addr < kSystolicBase + kSystolicSize) {
      systolic_b_transport_(trans, delay);
    } else if (addr >= kWeightSramBase &&
               addr < kWeightSramBase + kWeightSramSize) {
      // When the RTL model is active, forward weight SRAM transactions to it
      // so it can drive the ws_axi_* ports of AXISystolicWrapper.
      if (systolic_rtl_) {
        systolic_rtl_->b_transport(trans, delay);
      } else {
        weight_sram_b_transport_(trans, delay);
      }
    } else if (addr >= kIfmapSramBase &&
               addr < kIfmapSramBase + kIfmapSramSize) {
      // When the RTL model is active, forward ifmap SRAM transactions to it
      // so it can drive the if_axi_* ports of AXISystolicWrapper.
      if (systolic_rtl_) {
        systolic_rtl_->b_transport(trans, delay);
      } else {
        ifmap_sram_b_transport_(trans, delay);
      }
    } else if (addr >= kOutputSramBase &&
               addr < kOutputSramBase + kOutputSramSize) {
      // Output SRAM (Phase C): 4 KB read-only result tile at 0x33000000.
      // When the RTL model is active, forward to it so it drives os_axi_*.
      if (systolic_rtl_) {
        systolic_rtl_->b_transport(trans, delay);
      } else {
        output_sram_b_transport_(trans, delay);
      }
    } else if (addr >= kDmaBase && addr < kDmaBase + kDmaSize) {
      if (dma_rtl_) {
        dma_rtl_->b_transport(trans, delay);
      } else {
        trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
      }
    } else {
      trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
      return;
    }
  }

 private:
  void memory_b_transport_(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay) {
    sc_dt::uint64 addr = trans.get_address() & ~kMemoryAddr;
    unsigned char* ptr = trans.get_data_ptr();
    unsigned int len = trans.get_data_length();
    unsigned int streaming_width = trans.get_streaming_width();
    unsigned char* be = trans.get_byte_enable_ptr();
    unsigned int be_len = trans.get_byte_enable_length();
    if (streaming_width == 0) {
      streaming_width = len;
    }
    if (be_len || streaming_width != len) {
      for (unsigned int pos = 0; pos < len; ++pos) {
        bool do_access = true;
        if (be_len) {
          do_access = be[pos % be_len] == TLM_BYTE_ENABLED;
        }
        if (do_access) {
          if ((addr + (pos % streaming_width)) >= sc_dt::uint64(kMemorySizeBytes)) {
            trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            SC_REPORT_FATAL("Memory", "Bad address\n");
            return;
          }

          if (trans.is_read()) {
            ptr[pos] = memory_[addr + pos];
          } else {
            memory_[addr + pos] = ptr[pos];
          }
        }
      }
    } else {
      if ((addr + len) > sc_dt::uint64(kMemorySizeBytes)) {
        trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        SC_REPORT_FATAL("Memory", "Bad address\n");
        return;
      }

      if (trans.is_read()) {
        memcpy(ptr, memory_ + addr, len);
      } else if (trans.is_write()) {
        memcpy(memory_ + addr, ptr, len);
      } else {
        trans.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        SC_REPORT_FATAL("Memory", "Bad command\n");
        return;
      }
    }
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }

  void uart_b_transport_(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay) {
    sc_dt::uint64 addr = trans.get_address() & ~kUartAddr;
    unsigned char* ptr = trans.get_data_ptr();
    unsigned int len = trans.get_data_length();
    unsigned int streaming_width = trans.get_streaming_width();
    unsigned char* be = trans.get_byte_enable_ptr();
    unsigned int be_len = trans.get_byte_enable_length();
    if (streaming_width == 0) {
      streaming_width = len;
    }

    if (!be_len && streaming_width == len) {
      for (unsigned int pos = 0; pos < len; ++pos) {
        if (ptr[pos] == '\n') {
          uart_buffer_.push_back('\0');
          printf("%s\n", uart_buffer_.data());
          uart_buffer_.clear();
        } else {
          uart_buffer_.push_back(ptr[pos]);
        }
      }
    } else {
      for (unsigned int pos = 0; pos < len / 8; ++pos) {
        if (be_len && be[pos % (be_len / 8)] != TLM_BYTE_ENABLED) {
          continue;
        }

        if (addr != 0 || trans.is_read()) {
          trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
          SC_REPORT_FATAL("Uart", "Unsupported access\n");
          return;
        }

        if (ptr[pos] == '\n') {
          uart_buffer_.push_back('\0');
          printf("%s\n", uart_buffer_.data());
          uart_buffer_.clear();
        } else {
          uart_buffer_.push_back(ptr[pos]);
        }
      }
    }
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }

  // ---- Systolic dispatch: RTL model (if set) or functional model ----
  void systolic_b_transport_(tlm::tlm_generic_payload& trans,
                              sc_core::sc_time& delay) {
    if (systolic_rtl_) {
      systolic_rtl_->b_transport(trans, delay);
      return;
    }
    systolic_functional_b_transport_(trans, delay);
  }

  // ---- Functional model of AXISystolicWrapper at 0x30000000 ----
  // Memory map (byte offsets from kSystolicBase):
  //   0x000  CTRL        [4]=sw_reset  [2]=start(self-clearing)
  //   0x004  STATUS      [3]=done(W1C) [4]=busy
  //   0x008  WEIGHT_TILE [15:0]=tile_idx for WeightSramFetcher (Phase A)
  //   0x800–0xBFF  (former INPUT_BUF, silently ignored — Phase B)
  //   0xC00–0x1BFF (deprecated OUTPUT_BUF — Phase C: reads return SLVERR)
  //
  // Weight SRAM (Phase A) at 0x31000000: weight_sram_b_transport_().
  //   On START: weights from weight_sram_[weight_tile_idx_ * N + k][j].
  // Ifmap SRAM (Phase B) at 0x32000000: ifmap_sram_b_transport_().
  //   On START: activations from ifmap_sram_[i][k].
  // Output SRAM (Phase C) at 0x33000000: output_sram_b_transport_().
  //   After DONE: results in output_sram_[i][j] (INT32, row-major).
  void systolic_functional_b_transport_(tlm::tlm_generic_payload& trans,
                                        sc_core::sc_time& delay) {
    sc_dt::uint64 addr   = trans.get_address();
    uint32_t      offset = static_cast<uint32_t>(addr - kSystolicBase);
    unsigned char* ptr   = trans.get_data_ptr();
    unsigned int   len   = trans.get_data_length();

    if (trans.is_write()) {
      if (offset == 0x000 && len == 4) {
        // CTRL register write
        uint32_t val;
        memcpy(&val, ptr, 4);
        systolic_ctrl_ = val;
        if (val & (1u << 4)) {
          // SW reset: clear output state; weight_sram_ and ifmap_sram_ preserved
          memset(output_sram_, 0, sizeof(output_sram_));
          systolic_status_ = 0;
        }
        if (val & (1u << 2)) {
          // START: compute C = A × B (ifmap_sram_ × weight_sram_ tile) INT8→INT32
          int tile_base = static_cast<int>(weight_tile_idx_) * kSystolicN;
          for (int i = 0; i < kSystolicN; i++) {
            for (int j = 0; j < kSystolicN; j++) {
              int32_t acc = 0;
              for (int k = 0; k < kSystolicN; k++) {
                acc += static_cast<int32_t>(
                           static_cast<int8_t>(ifmap_sram_[i][k])) *
                       static_cast<int32_t>(
                           static_cast<int8_t>(weight_sram_[tile_base + k][j]));
              }
              output_sram_[i][j] = acc;
            }
          }
          // Set done bit; clear busy
          systolic_status_ = (1u << 3);
        }
      } else if (offset == 0x004 && len == 4) {
        // STATUS W1C: writing 1 to done bit clears it
        uint32_t val;
        memcpy(&val, ptr, 4);
        systolic_status_ &= ~val;
      } else if (offset == 0x008 && len == 4) {
        // WEIGHT_TILE CSR: selects which 1 KB tile in weight_sram_ to stream
        uint32_t val;
        memcpy(&val, ptr, 4);
        weight_tile_idx_ = static_cast<uint16_t>(val & 0xFFFFu);
      } else if (offset >= 0x800 && offset < 0xC00) {
        // Former INPUT_BUF (Phase B removed): silently ignore writes.
        // Software should write to ifmap_sram_ at 0x32000000 instead.
      } else {
        trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
      }
    } else if (trans.is_read()) {
      if (offset == 0x000 && len == 4) {
        memcpy(ptr, &systolic_ctrl_, 4);
      } else if (offset == 0x004 && len == 4) {
        memcpy(ptr, &systolic_status_, 4);
      } else if (offset == 0x008 && len == 4) {
        uint32_t val = static_cast<uint32_t>(weight_tile_idx_);
        memcpy(ptr, &val, 4);
      } else if (offset >= 0xC00 && offset < 0x1C00) {
        // Phase C: OUTPUT_BUF deprecated — results moved to OutputSramDrainer
        // at 0x33000000 (output_sram_b_transport_).  Return error to match RTL
        // SLVERR behaviour so functional-model bugs surface the same way.
        trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
      } else {
        trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
      }
    } else {
      trans.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
      return;
    }
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }

  // ---- Weight SRAM functional model at 0x31000000 (Phase A) ----
  // 64 KB flat write window: byte offset maps to weight_sram_[row][col]
  //   row = offset[15:5]  (tile * N + row_in_tile)
  //   col = offset[4:0]   (byte within row — one INT8 element)
  void weight_sram_b_transport_(tlm::tlm_generic_payload& trans,
                                 sc_core::sc_time& delay) {
    sc_dt::uint64  addr   = trans.get_address();
    uint32_t       offset = static_cast<uint32_t>(addr - kWeightSramBase);
    unsigned char* ptr    = trans.get_data_ptr();
    unsigned int   len    = trans.get_data_length();
    unsigned char* be     = trans.get_byte_enable_ptr();
    unsigned int   be_len = trans.get_byte_enable_length();

    if (trans.is_write()) {
      for (unsigned int b = 0; b < len; b++) {
        if (be_len && be[b % be_len] != TLM_BYTE_ENABLED) continue;
        uint32_t byte_off = offset + b;
        if (byte_off >= kWeightSramSize) {
          trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
          return;
        }
        int row = static_cast<int>(byte_off >> 5);   // byte_off / 32
        int col = static_cast<int>(byte_off & 0x1f); // byte_off % 32
        weight_sram_[row][col] = ptr[b];
      }
    } else if (trans.is_read()) {
      for (unsigned int b = 0; b < len; b++) {
        uint32_t byte_off = offset + b;
        if (byte_off >= kWeightSramSize) {
          trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
          return;
        }
        int row = static_cast<int>(byte_off >> 5);
        int col = static_cast<int>(byte_off & 0x1f);
        ptr[b] = weight_sram_[row][col];
      }
    } else {
      trans.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
      return;
    }
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }

  // ---- Ifmap SRAM functional model at 0x32000000 (Phase B) ----
  // 1 KB flat write window: byte offset maps to ifmap_sram_[row][col]
  //   row = offset[9:5]  (activation row 0..N-1)
  //   col = offset[4:0]  (PE row index 0..N-1)
  void ifmap_sram_b_transport_(tlm::tlm_generic_payload& trans,
                                sc_core::sc_time& delay) {
    sc_dt::uint64  addr   = trans.get_address();
    uint32_t       offset = static_cast<uint32_t>(addr - kIfmapSramBase);
    unsigned char* ptr    = trans.get_data_ptr();
    unsigned int   len    = trans.get_data_length();
    unsigned char* be     = trans.get_byte_enable_ptr();
    unsigned int   be_len = trans.get_byte_enable_length();

    if (trans.is_write()) {
      for (unsigned int b = 0; b < len; b++) {
        if (be_len && be[b % be_len] != TLM_BYTE_ENABLED) continue;
        uint32_t byte_off = offset + b;
        if (byte_off >= kIfmapSramSize) {
          trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
          return;
        }
        int row = static_cast<int>(byte_off >> 5);   // byte_off / 32
        int col = static_cast<int>(byte_off & 0x1f); // byte_off % 32
        ifmap_sram_[row][col] = ptr[b];
      }
    } else if (trans.is_read()) {
      for (unsigned int b = 0; b < len; b++) {
        uint32_t byte_off = offset + b;
        if (byte_off >= kIfmapSramSize) {
          trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
          return;
        }
        int row = static_cast<int>(byte_off >> 5);
        int col = static_cast<int>(byte_off & 0x1f);
        ptr[b] = ifmap_sram_[row][col];
      }
    } else {
      trans.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
      return;
    }
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }

  // ---- Output SRAM functional model at 0x33000000 (Phase C) ----
  // 4 KB read-only window: word offset maps to output_sram_[row][col].
  //   row = offset[11:7]  (result row 0..N-1)
  //   col = offset[6:2]   (PE column 0..N-1, 4-byte aligned INT32)
  void output_sram_b_transport_(tlm::tlm_generic_payload& trans,
                                 sc_core::sc_time& delay) {
    sc_dt::uint64  addr   = trans.get_address();
    uint32_t       offset = static_cast<uint32_t>(addr - kOutputSramBase);
    unsigned char* ptr    = trans.get_data_ptr();
    unsigned int   len    = trans.get_data_length();

    if (trans.is_read()) {
      for (unsigned int b = 0; b < len; b++) {
        uint32_t byte_off = offset + b;
        if (byte_off >= kOutputSramSize) {
          trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
          return;
        }
        int row = static_cast<int>(byte_off >> 7);          // byte_off / 128
        int col = static_cast<int>((byte_off >> 2) & 0x1f); // (byte_off/4) % 32
        int lane = static_cast<int>(byte_off & 0x3);         // byte lane within INT32
        ptr[b] = reinterpret_cast<const uint8_t*>(&output_sram_[row][col])[lane];
      }
    } else {
      // Output SRAM is read-only from SW perspective; writes are ignored.
      trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
      return;
    }
    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }

  static constexpr uint32_t kMemoryAddr = 0x20000000;
  static constexpr size_t kMemorySizeBytes = 0x400000;
  static constexpr uint32_t kUartAddr = 0x54000000;

  // Systolic array functional model constants
  static constexpr uint32_t kSystolicBase = 0x30000000;
  static constexpr uint32_t kSystolicSize = 0x2000;  // covers 0x30000000–0x30001FFF
  static constexpr int kSystolicN = 32;

  // Weight SRAM (Phase A): 64 KB flat write window at 0x31000000
  static constexpr uint32_t kWeightSramBase = 0x31000000;
  static constexpr uint32_t kWeightSramSize = 0x10000;   // 64 KB
  static constexpr int kWeightSramNumTiles  = 64;        // kWeightSramSize / (N*N)

  // Ifmap SRAM (Phase B): 1 KB flat write window at 0x32000000
  static constexpr uint32_t kIfmapSramBase = 0x32000000;
  static constexpr uint32_t kIfmapSramSize = 0x400;      // 1 KB (N*N bytes)

  // Output SRAM (Phase C): 4 KB read-only result tile at 0x33000000
  static constexpr uint32_t kOutputSramBase = 0x33000000;
  static constexpr uint32_t kOutputSramSize = 0x1000;    // 4 KB (N*N*4 bytes)

  // DMA engine CSR port: 4 KB at 0x40050000 (device slave port of DmaEngine RTL)
  static constexpr uint32_t kDmaBase = 0x40050000;
  static constexpr uint32_t kDmaSize = 0x1000;   // 4 KB CSR window

  ISystolicTarget*  systolic_rtl_;   // nullptr → functional model
  IDmaTarget*       dma_rtl_;        // nullptr → ADDRESS_ERROR
  uint8_t memory_[kMemorySizeBytes];
  std::vector<char> uart_buffer_;

  // Systolic model state (Phase C: results live in output_sram_)
  uint8_t  weight_sram_[kWeightSramNumTiles * kSystolicN][kSystolicN]; // 64 KB
  uint8_t  ifmap_sram_[kSystolicN][kSystolicN];   // 1 KB (replaces input_buf_)
  int32_t  output_sram_[kSystolicN][kSystolicN];  //  4 KB (replaces output_buf_)
  uint32_t systolic_ctrl_;
  uint32_t systolic_status_;
  uint16_t weight_tile_idx_;   // set by WEIGHT_TILE CSR write (offset 0x008)

  tlm_utils::simple_target_socket<Xbar> socket_;
  tlm_utils::simple_target_socket<Xbar> dma_socket_;  // DMA master binding
};

#endif  // TESTS_SYSTEMC_XBAR_H_
