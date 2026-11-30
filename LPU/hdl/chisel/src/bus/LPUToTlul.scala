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

import bus._

object LPUToTlul {
  object State extends ChiselEnum {
    val sIdle, sWaitForReady, sWaitForResponse = Value
  }

  def apply(tlul_p: TLULParameters, lpu_p: lpu.Parameters): LPUToTlul = {
    return Module(new LPUToTlul(tlul_p, lpu_p))
  }
}

class LPUToTlul(tlul_p: TLULParameters, lpu_p: lpu.Parameters) extends Module {
  import LPUToTlul.State._

  val io = IO(new Bundle {
    val tl_i = Input(new TileLinkULIO_D2H(tlul_p))
    val tl_o = Output(new TileLinkULIO_H2D(tlul_p))
    val lpu = Flipped(new LPUMemIO(lpu_p))
  })
  val state = RegInit(sIdle)

  val wmask_width = io.lpu.wmask.getWidth
  val wmask_bits = (0 until wmask_width)
    .map(x => Mux(io.lpu.wmask(x), 0xff.U(wmask_width.W) << (x * 8).U, 0.U(wmask_width.W)))
    .reduce(_ | _)

  io.tl_o := 0.U.asTypeOf(new TileLinkULIO_H2D(tlul_p))
  io.tl_o.a_user.instr_type := 9.U
  io.tl_o.a_source := 0.U
  io.tl_o.d_ready := true.B
  io.lpu.rid := 0.U
  io.lpu.cready := true.B
  io.lpu.rvalid := false.B
  io.lpu.rdata := 0.U
  io.tl_o.a_mask := -1.S(io.tl_o.a_mask.getWidth.W).asUInt
  io.tl_o.a_param := 0.U
  io.tl_o.a_size := 5.U

  // state            | transition       | next state
  // sIdle            | valid & a_ready  | sWaitForResponse
  // sIdle            | valid & !a_ready | sWaitForReady
  // sWaitForReady    | a_ready          | sWaitForResponse
  // sWaitForResponse | d_valid          | sIdle
  switch(state) {
    is(sIdle) {
      io.lpu.cready := true.B
      when(io.lpu.cvalid) {
        io.lpu.cready := false.B
        io.tl_o.a_valid := true.B
        io.tl_o.a_address := io.lpu.caddr
        val cwrite = io.lpu.cwrite
        io.tl_o.a_opcode := Mux(cwrite, TLULOpcodesA.PutFullData.asUInt, TLULOpcodesA.Get.asUInt)
        io.tl_o.a_data := Mux(cwrite, io.lpu.wdata & wmask_bits, 0.U)
        state := Mux(io.tl_i.a_ready, sWaitForResponse, sWaitForReady)
      }
    }
    is(sWaitForReady) {
      when(io.tl_i.a_ready) {
        state := sWaitForResponse
      }
    }
    is(sWaitForResponse) {
      io.tl_o.a_valid := false.B
      when(io.tl_i.d_valid) {
        val (value, valid) = TLULOpcodesD.safe(io.tl_i.d_opcode)
        val valid2 = valid && (value =/= TLULOpcodesD.End)
        assert(valid2, "Received invalid TLUL-D opcode\n")

        val rdata = chisel3.util.MuxLookup(value, 0.U(32.W))(
          Seq(
            TLULOpcodesD.AccessAck -> 0.U,
            TLULOpcodesD.AccessAckData -> io.tl_i.d_data
          )
        )
        val rvalid = chisel3.util.MuxLookup(value, false.B)(
          Seq(
            TLULOpcodesD.AccessAck -> false.B,
            TLULOpcodesD.AccessAckData -> true.B
          )
        )
        val rid = chisel3.util.MuxLookup(value, 0.U)(
          Seq(
            TLULOpcodesD.AccessAck -> 0.U,
            TLULOpcodesD.AccessAckData -> io.lpu.cid
          )
        )
        io.lpu.rvalid := rvalid
        io.lpu.rdata := rdata
        io.lpu.cready := true.B
        io.lpu.rid := rid
        state := sIdle
      }
    }
  }
}
