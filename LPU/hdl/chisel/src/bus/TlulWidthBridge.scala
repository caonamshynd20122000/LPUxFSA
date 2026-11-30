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

package bus

import chisel3._
import chisel3.util._
import common.FifoX

class TlulWidthBridge(val host_p: TLULParameters, val device_p: TLULParameters) extends Module {
  val io = IO(new Bundle {
    val tl_h = Flipped(new OpenTitanTileLink.Host2Device(host_p))
    val tl_d = new OpenTitanTileLink.Host2Device(device_p)

    val fault_a_o = Output(Bool())
    val fault_d_o = Output(Bool())
  })

  // ==========================================================================
  // Parameters and Constants
  // ==========================================================================
  val hostWidth = host_p.w * 8
  val deviceWidth = device_p.w * 8

  // Default fault outputs
  io.fault_a_o := false.B
  io.fault_d_o := false.B

  // ==========================================================================
  // Wide to Narrow Path (e.g., 128-bit host to 32-bit device)
  //
  // v69: SIMPLIFIED single-outstanding-transaction model. Previous version
  // had per-source-id state (d_data_reg(256)(4), beats_received(256), etc.)
  // creating a 256-entry runtime mux that didn't behave correctly post-synth
  // on this design (confirmed by xsdb PS read timeout + ILA dead-net probes).
  //
  // This version tracks ONE outstanding transaction at a time:
  //   - Block host A until current host D fires (single-outstanding)
  //   - Single d_data_reg(ratio), beats_received(ratio bits)
  //   - State: IDLE = ready for new request, IN_FLIGHT = waiting for beats
  // Eliminates the 256-entry array completely.
  // ==========================================================================
  if (hostWidth > deviceWidth) {
    val ratio = hostWidth / deviceWidth
    val narrowBytes = deviceWidth / 8
    val hostBytes = hostWidth / 8

    // Single-outstanding state (replaces per-source-id arrays)
    val s_IDLE :: s_IN_FLIGHT :: Nil = Enum(2)
    val state = RegInit(s_IDLE)
    val saved_source       = Reg(UInt(host_p.o.W))
    val saved_size         = Reg(UInt(host_p.z.W))
    val saved_total_beats  = Reg(UInt(log2Ceil(ratio + 1).W))
    val d_data_reg         = RegInit(VecInit(Seq.fill(ratio)(0.U(deviceWidth.W))))
    val beats_received     = RegInit(0.U(ratio.W))
    val saved_opcode       = Reg(UInt(3.W))
    val saved_param        = Reg(UInt(3.W))
    val saved_sink         = Reg(UInt(1.W))
    val saved_error        = RegInit(false.B)

    val beat_idx = io.tl_d.d.bits.source(log2Ceil(ratio) - 1, 0)
    val all_received = state === s_IN_FLIGHT && PopCount(beats_received) === saved_total_beats

    // Informational check
    val d_check = Module(new ResponseIntegrityCheck(device_p))
    d_check.io.d_i := io.tl_d.d.bits
    dontTouch(d_check.io.fault)

    // Device D side: accept while in flight and not yet fully aggregated.
    io.tl_d.d.ready := state === s_IN_FLIGHT
    val next_beats_received = beats_received | (1.U << beat_idx)
    when (io.tl_d.d.fire) {
      d_data_reg(beat_idx) := io.tl_d.d.bits.data
      beats_received := next_beats_received
      // Sticky error across all beats; capture opcode/param from any beat
      // (they should all match for a single transaction's responses).
      saved_opcode := io.tl_d.d.bits.opcode
      saved_param  := io.tl_d.d.bits.param
      saved_sink   := io.tl_d.d.bits.sink
      saved_error  := saved_error || io.tl_d.d.bits.error
    }

    // Aggregated data (current state + current-cycle beat being firing)
    val aggregated_data = VecInit(d_data_reg.zipWithIndex.map { case (d, i) =>
      Mux(io.tl_d.d.fire && i.U === beat_idx, io.tl_d.d.bits.data, d)
    })
    val full_data = Cat(aggregated_data.reverse)

    // Build host D response from accumulated state
    val wide_resp_wire = Wire(new OpenTitanTileLink.D_Channel(host_p))
    wide_resp_wire.opcode := saved_opcode
    wide_resp_wire.param  := saved_param
    wide_resp_wire.size   := saved_size
    wide_resp_wire.source := saved_source
    wide_resp_wire.sink   := saved_sink
    wide_resp_wire.data   := full_data
    wide_resp_wire.error  := saved_error || io.tl_d.d.bits.error  // include current beat's error
    wide_resp_wire.user.rsp_intg  := 0.U
    wide_resp_wire.user.data_intg := 0.U

    val d_gen = Module(new ResponseIntegrityGen(host_p))
    d_gen.io.d_i := wide_resp_wire

    io.tl_h.d.valid := all_received

    val d_h_bits = Wire(new OpenTitanTileLink.D_Channel(host_p))
    d_h_bits.opcode := d_gen.io.d_o.opcode
    d_h_bits.param  := d_gen.io.d_o.param
    d_h_bits.size   := d_gen.io.d_o.size
    d_h_bits.source := d_gen.io.d_o.source
    d_h_bits.sink   := d_gen.io.d_o.sink
    d_h_bits.data   := full_data
    d_h_bits.error  := d_gen.io.d_o.error
    d_h_bits.user   := d_gen.io.d_o.user
    io.tl_h.d.bits := d_h_bits

    // On host D fire, clear state and return to IDLE
    when (io.tl_h.d.fire) {
      state := s_IDLE
      beats_received := 0.U
      saved_error := false.B
      for (i <- 0 until ratio) { d_data_reg(i) := 0.U }
    }

    // v69 ILA diagnostic: dontTouch on the simplified state signals
    val dbg_state = WireDefault(state)
    val dbg_beats_received = WireDefault(beats_received)
    val dbg_saved_total_beats = WireDefault(saved_total_beats)
    val dbg_saved_source = WireDefault(saved_source)
    val dbg_beat_idx = WireDefault(beat_idx)
    val dbg_device_d_fire = WireDefault(io.tl_d.d.fire)
    val dbg_host_d_valid = WireDefault(all_received)
    chisel3.dontTouch(dbg_state)
    chisel3.dontTouch(dbg_beats_received)
    chisel3.dontTouch(dbg_saved_total_beats)
    chisel3.dontTouch(dbg_saved_source)
    chisel3.dontTouch(dbg_beat_idx)
    chisel3.dontTouch(dbg_device_d_fire)
    chisel3.dontTouch(dbg_host_d_valid)

    // ------------------------------------------------------------------------
    // Request Path (A Channel): Split wide request into multiple narrow ones
    // ------------------------------------------------------------------------
    // Informational check; enforcement is at the xbar boundary.
    val a_check = Module(new RequestIntegrityCheck(host_p))
    a_check.io.a_i := io.tl_h.a.bits
    io.fault_a_o := a_check.io.fault
    dontTouch(a_check.io.fault)

    val is_write = io.tl_h.a.bits.opcode === TLULOpcodesA.PutFullData.asUInt ||
                   io.tl_h.a.bits.opcode === TLULOpcodesA.PutPartialData.asUInt
    val address_offset = io.tl_h.a.bits.address(log2Ceil(hostBytes) - 1, 0)
    val size_in_bytes = 1.U << io.tl_h.a.bits.size
    val read_mask = (((1.U << size_in_bytes) - 1.U) << address_offset)(hostBytes - 1, 0)
    val effective_mask = Mux(is_write, io.tl_h.a.bits.mask, read_mask)

    val device_size_cap = log2Ceil(device_p.w).U
    val full_mask = ((1 << narrowBytes) - 1).U

    val is_wide_transaction = io.tl_h.a.bits.size > device_size_cap
    val host_beat_idx = io.tl_h.a.bits.address(log2Ceil(hostBytes) - 1, log2Ceil(narrowBytes))

    require(device_p.o >= (host_p.o + log2Ceil(ratio)), 
      s"Device source ID width (${device_p.o}) is too narrow for host source ID width (${host_p.o}) plus ${log2Ceil(ratio)} beat bits")

    val req_fifo = Module(new FifoX(new OpenTitanTileLink.A_Channel(device_p), ratio, ratio * 2 + 1))
    val beats = Wire(Vec(ratio, Valid(new OpenTitanTileLink.A_Channel(device_p))))

    for (i <- 0 until ratio) {
      val req_gen = Module(new RequestIntegrityGen(device_p))
      val narrow_req = Wire(new OpenTitanTileLink.A_Channel(device_p))
      val narrow_mask = (effective_mask >> (i * narrowBytes)).asUInt(narrowBytes-1, 0)
      val is_full_beat = narrow_mask === full_mask

      narrow_req.opcode := Mux(is_write,
                             Mux(is_full_beat && io.tl_h.a.bits.opcode === TLULOpcodesA.PutFullData.asUInt,
                                 TLULOpcodesA.PutFullData.asUInt,
                                 TLULOpcodesA.PutPartialData.asUInt),
                             io.tl_h.a.bits.opcode)
      narrow_req.param   := io.tl_h.a.bits.param
      narrow_req.size    := device_size_cap

      val beat_source_offset = Mux(is_wide_transaction, i.U, host_beat_idx)
      narrow_req.source  := Cat(io.tl_h.a.bits.source, beat_source_offset(log2Ceil(ratio)-1, 0))

      narrow_req.address := (io.tl_h.a.bits.address & ~((hostBytes - 1).U(32.W))) + (i * narrowBytes).U
      narrow_req.mask    := narrow_mask
      narrow_req.data    := (io.tl_h.a.bits.data >> (i * deviceWidth)).asUInt
      narrow_req.user.rsvd := io.tl_h.a.bits.user.rsvd
      narrow_req.user.instr_type := io.tl_h.a.bits.user.instr_type
      narrow_req.user.cmd_intg := io.tl_h.a.bits.user.cmd_intg
      narrow_req.user.data_intg := io.tl_h.a.bits.user.data_intg

      req_gen.io.a_i := narrow_req
      beats(i).bits := req_gen.io.a_o
      beats(i).valid := Mux(is_wide_transaction, true.B, i.U === host_beat_idx)
    }

    // v69 single-outstanding: only accept host A when in IDLE state.
    // When host A fires, save the per-transaction info into single regs
    // and transition to IN_FLIGHT (blocking subsequent host A).
    val total_beats = PopCount(beats.map(_.valid))

    req_fifo.io.in.bits := beats
    req_fifo.io.in.valid := io.tl_h.a.valid && state === s_IDLE
    io.tl_h.a.ready := req_fifo.io.in.ready && state === s_IDLE
    io.tl_d.a <> req_fifo.io.out

    when (io.tl_h.a.fire) {
      saved_source      := io.tl_h.a.bits.source
      saved_size        := io.tl_h.a.bits.size
      saved_total_beats := total_beats
      state             := s_IN_FLIGHT
    }

  // ==========================================================================
  // Narrow to Wide Path (e.g., 32-bit host to 128-bit device)
  // ==========================================================================
  } else if (hostWidth < deviceWidth) {
    val wideBytes = deviceWidth / 8
    val hostBytes = hostWidth / 8
    val numSourceIds = 1 << host_p.o
    val addr_lsb_width = log2Ceil(wideBytes)
    val host_align_bits = log2Ceil(hostBytes)
    val index_width = log2Ceil(numSourceIds)
    val addr_lsb_regs = RegInit(VecInit(Seq.fill(numSourceIds)(0.U(addr_lsb_width.W))))

    val req_addr_lsb = io.tl_h.a.bits.address(addr_lsb_width - 1, 0)

    for (s <- 0 until numSourceIds) {
      val source_match = if (index_width > 0) io.tl_h.a.bits.source(index_width-1, 0) === s.U else true.B
      addr_lsb_regs(s) := Mux(io.tl_h.a.fire && source_match, req_addr_lsb, addr_lsb_regs(s))
    }

    // Informational check; enforcement is at the xbar boundary.
    val a_check = Module(new RequestIntegrityCheck(host_p))
    a_check.io.a_i := io.tl_h.a.bits
    io.fault_a_o := a_check.io.fault
    dontTouch(a_check.io.fault)

    val a_gen = Module(new RequestIntegrityGen(device_p))
    val wide_req = Wire(new OpenTitanTileLink.A_Channel(device_p))
    val is_put_full = io.tl_h.a.bits.opcode === TLULOpcodesA.PutFullData.asUInt

    wide_req.opcode  := Mux(is_put_full, TLULOpcodesA.PutPartialData.asUInt, io.tl_h.a.bits.opcode)
    wide_req.param   := io.tl_h.a.bits.param
    wide_req.size    := io.tl_h.a.bits.size
    wide_req.source  := io.tl_h.a.bits.source

    // Address Alignment: Keep address unaligned. Downstream bridges/devices
    // should handle unaligned TileLink addresses. Our internal steering handles
    // alignment within this bridge's width conversion.
    wide_req.address := io.tl_h.a.bits.address
    wide_req.user.rsvd := io.tl_h.a.bits.user.rsvd
    wide_req.user.instr_type := io.tl_h.a.bits.user.instr_type
    wide_req.user.cmd_intg := io.tl_h.a.bits.user.cmd_intg
    wide_req.user.data_intg := io.tl_h.a.bits.user.data_intg

    // Steering: Only shift by bits that are NEW to this bridge.
    // Bits below 'host_align_bits' are already handled by the host's native steering.
    val steering_shift = (req_addr_lsb >> host_align_bits) << host_align_bits
    wide_req.mask    := (io.tl_h.a.bits.mask.asUInt << steering_shift).asUInt
    wide_req.data    := (io.tl_h.a.bits.data.asUInt << (steering_shift << 3.U)).asUInt
    a_gen.io.a_i := wide_req

    io.tl_d.a.valid := io.tl_h.a.valid
    io.tl_d.a.bits := a_gen.io.a_o
    io.tl_h.a.ready := io.tl_d.a.ready

    // Informational check; enforcement is at the xbar boundary.
    val d_check = Module(new ResponseIntegrityCheck(device_p))
    d_check.io.d_i := io.tl_d.d.bits
    io.fault_d_o := d_check.io.fault
    dontTouch(d_check.io.fault)

    val d_gen = Module(new ResponseIntegrityGen(host_p))
    val narrow_resp = Wire(new OpenTitanTileLink.D_Channel(host_p))
    val resp_addr_lsb = if (index_width > 0) {
      addr_lsb_regs(io.tl_d.d.bits.source(index_width-1, 0))
    } else {
      addr_lsb_regs(0)
    }

    narrow_resp.opcode := io.tl_d.d.bits.opcode
    narrow_resp.param  := io.tl_d.d.bits.param
    narrow_resp.size   := io.tl_d.d.bits.size
    narrow_resp.source := io.tl_d.d.bits.source
    narrow_resp.sink   := io.tl_d.d.bits.sink

    // Shifting back: Only shift back the bits NEW to this bridge.
    val resp_steering_shift = (resp_addr_lsb >> host_align_bits) << host_align_bits
    narrow_resp.data   := (io.tl_d.d.bits.data >> (resp_steering_shift << 3.U)).asUInt
    narrow_resp.error  := io.tl_d.d.bits.error
    narrow_resp.user.rsp_intg := io.tl_d.d.bits.user.rsp_intg
    narrow_resp.user.data_intg := io.tl_d.d.bits.user.data_intg

    d_gen.io.d_i := narrow_resp

    io.tl_h.d.valid := io.tl_d.d.valid
    io.tl_h.d.bits := d_gen.io.d_o
    io.tl_d.d.ready := io.tl_h.d.ready

  // ==========================================================================
  // Equal Widths Path
  // ==========================================================================
  } else {
    io.tl_d <> io.tl_h
  }
}
