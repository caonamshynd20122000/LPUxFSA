package fsa.sa

import chisel3._
import chisel3.util._
import chisel3.experimental.hierarchy._
import fsa.arithmetic._


class PECtrl extends Bundle {
  val mac = Bool()
  val acc_ui = Bool()
  val load_reg_li = Bool()
  val load_reg_ui = Bool()
  // pass through
  val flow_lr = Bool()
  val flow_ud = Bool()
  val flow_du = Bool()
  // mac_out -> reg
  val update_reg = Bool()
  // compute 2^reg
  val exp2 = Bool()
  // INT8 softmax: exp_add -> expReg + in_c (S - max)
  val exp_add = Bool()
  // INT8 softmax: exp_s1 -> (expReg * scale) >> 3 (Q4.4)
  val exp_s1 = Bool()
  // V3.3.0: shadow weight shift (w_input -> regShadow -> w_output) & 1-cycle swap (regShadow -> reg)
  val load_shadow = Bool()
  val swap_shadow = Bool()

  // getElements might be dangerous, define them manually
  def getCtrlElements: Seq[Bool]= Seq(
    mac, acc_ui, load_reg_li, load_reg_ui,
    flow_lr, flow_ud, flow_du,
    update_reg, exp2, exp_add, exp_s1,
    load_shadow, swap_shadow
  )
}

@instantiable
class PE[E <: Data : Arithmetic, A <: Data : Arithmetic]
(ev: ArithmeticImpl[E, A]) extends Module
{
  val (accType, elemType, macGen) = (ev.accType, ev.elemType, ev.peMac _)
  @public val io = IO(new Bundle {
    val in_ctrl = Flipped(Valid(new PECtrl))
    val out_ctrl = Valid(new PECtrl)
    val u_input = Flipped(Valid(accType))
    val u_output = Valid(accType)
    val d_input = Flipped(Valid(accType))
    val d_output = Valid(accType)
    val l_input = Flipped(Valid(elemType))
    val r_output = Valid(elemType)
    val w_input = Flipped(Valid(elemType))
    val w_output = Valid(elemType)
  })

  val macUnit = Module(macGen())

  val reg = Reg(elemType)
  val regShadow = Reg(elemType)
  // 32-bit softmax scratch register.  The 8-bit `reg` cannot hold raw
  // S - max or the scaled delta for INT8 attention, so the softmax path
  // uses this register instead.
  val expReg = Reg(accType)
  val ctrl = io.in_ctrl.bits
  // TODO: this is actually useless, ctrl signals does not depend on fire
  val fire = io.in_ctrl.fire

  // as long as exp2 is not the first operation, exp2Done does not need to be reset
  val exp2Done = Reg(Bool())
  when(fire) {
    when(ctrl.exp2) {
      exp2Done := exp2Done || macUnit.io.out_exp2
    }.otherwise({
      exp2Done := false.B
    })
  }

  // Dedicated shadow-weight shift register (overlaps with MAC / flow_lr)
  when(fire && ctrl.load_shadow) {
    regShadow := io.w_input.bits
  }

  when(fire) {
    when(ctrl.load_reg_li) {
      reg := io.l_input.bits
    }.elsewhen(ctrl.swap_shadow) {
      reg := regShadow
    }.elsewhen(ctrl.load_reg_ui) {
      reg := ev.viewAasE(io.u_input.bits)
      // Keep the full 32-bit value for the INT8 softmax path.
      expReg := io.u_input.bits
    }.elsewhen(ctrl.update_reg || (macUnit.io.out_exp2 && !exp2Done)) {
      reg := macUnit.io.out_elemType
      when(ctrl.update_reg) {
        expReg := macUnit.io.out_accType
      }
    }
  }

  macUnit.io.in_a := Mux(ctrl.swap_shadow, regShadow, reg)
  macUnit.io.in_b := io.l_input.bits
  macUnit.io.in_c := Mux(ctrl.acc_ui, io.u_input.bits, io.d_input.bits)
  macUnit.io.in_exp := expReg
  macUnit.io.in_cmd := Mux(ctrl.exp2, MacCMD.EXP2,
    Mux(ctrl.exp_add, MacCMD.EXP_ADD,
      Mux(ctrl.exp_s1, MacCMD.EXP_S1, MacCMD.MAC)))

  io.out_ctrl := io.in_ctrl

  io.r_output.bits := Mux(ctrl.load_reg_li, reg, io.l_input.bits)
  io.r_output.valid := fire && (ctrl.load_reg_li || ctrl.flow_lr)

  io.w_output.bits := regShadow
  io.w_output.valid := fire && ctrl.load_shadow

  io.d_output.bits := Mux(ctrl.mac && ctrl.acc_ui, macUnit.io.out_accType, io.u_input.bits)
  io.d_output.valid := fire && (ctrl.mac && ctrl.acc_ui || ctrl.flow_ud)

  io.u_output.bits := Mux(ctrl.mac && !ctrl.acc_ui, macUnit.io.out_accType, io.d_input.bits)
  io.u_output.valid := fire && (ctrl.mac && !ctrl.acc_ui || ctrl.flow_du)
}
