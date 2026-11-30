package fsa

import chisel3._
import chisel3.util._
import fsa.arithmetic.ArithmeticSyntax._
import fsa.arithmetic._

object AccumulatorCmd {
  def width = 3

  def EXP_S1        = 0.U(width.W) // Scale difference: s <- delta * (log2e / sqrt(dk))
  def EXP_S2        = 1.U(width.W) // Exponentiation: s <- exp2(s)
  def ACC_SA        = 2.U(width.W) // Accumulate: out <- s * sram_in + sa_in
  def ACC           = 3.U(width.W) // Accumulate: out <- s * sram_in
  def SET_SCALE     = 4.U(width.W) // Set scale register: s <- sram_in
  def RECIPROCAL    = 5.U(width.W) // Compute reciprocal: s <- 2^24 / sram_in (sum_exp)
  def ACC_SA_DIRECT = 6.U(width.W) // Direct accumulate for GEMM: out <- sa_in + sram_in
  def SET_ONE       = 7.U(width.W) // Set scale register to 1.0 in acc Q format
}

class AccumulatorControl extends Bundle {
  val cmd = UInt(AccumulatorCmd.width.W)
}

class Accumulator[A <: Data : Arithmetic]
(
  rows: Int, 
  cols: Int,
  accType: A,
  accGen: () => MacUnit[A, A] with HasMultiCycleIO,
  headDim: Int = 64, // Configurable head dimension (default 64 for GPT-2 124M)
  expS1Scale: A,
  accOne: A
) extends Module {

  val io = IO(new Bundle {
    val ctrl_in  = Flipped(Valid(new AccumulatorControl))
    val sa_in    = Input(Vec(cols, accType))
    val sram_in  = Input(Vec(cols, accType))
    val sram_out = Output(Vec(cols, accType))
  })

  val accUnit = Seq.fill(cols) { Module(accGen()) }
  val scale   = Seq.fill(cols) { Reg(accType) }

  val valid         = io.ctrl_in.valid
  val cmd           = io.ctrl_in.bits.cmd
  val exp_s1        = cmd === AccumulatorCmd.EXP_S1
  val exp_s2        = cmd === AccumulatorCmd.EXP_S2
  val acc_sa        = cmd === AccumulatorCmd.ACC_SA
  val acc_cmd       = cmd === AccumulatorCmd.ACC
  val set           = cmd === AccumulatorCmd.SET_SCALE
  val reciprocal    = cmd === AccumulatorCmd.RECIPROCAL
  val acc_sa_direct = cmd === AccumulatorCmd.ACC_SA_DIRECT
  val set_one       = cmd === AccumulatorCmd.SET_ONE

  for (((((s, acc), sa_in), sram_in), sram_out) <- scale.zip(accUnit).zip(io.sa_in).zip(io.sram_in).zip(io.sram_out)) {

    // -------------------------------------------------------------------------
    // 1. Multiplicand & Multiplier routing
    // -------------------------------------------------------------------------
    // in_a: In EXP_S1, pass delta (sa_in). In EXP_S2, pass scaled delta (s). In GEMM, pass 1.0.
    acc.io.in_a := Mux(acc_sa_direct, accType.one, Mux(exp_s1, sa_in, s))

    // in_b: In EXP_S1, pass the Q1.7 scale (INT8) or FP scale. In others,
    // pass the SRAM input (old L/O or sum_exp for the reciprocal).
    acc.io.in_b := Mux(exp_s1, expS1Scale, sram_in)

    // in_c: Feed systolic array output when accumulating, otherwise zero
    acc.io.in_c := Mux(acc_sa || acc_sa_direct, sa_in, accType.zero)

    // The accumulator softmax path does not use the PE scratch register.
    acc.io.in_exp := accType.zero

    // Mode command:
    //   EXP_S1   -> scale delta max into Q4.4
    //   EXP_S2   -> exp2(Q4.4) -> Q8.24
    //   ACC/ACC_SA -> Q8.24 multiply with >>24 normalization
    //   ACC_SA_DIRECT -> plain MAC (GEMM)
    acc.io.in_cmd := Mux(exp_s2, MacCMD.EXP2,
      Mux(exp_s1, MacCMD.EXP_S1,
        Mux(acc_sa || acc_cmd, MacCMD.ACC_NORM, MacCMD.MAC)))

    // -------------------------------------------------------------------------
    // 2. Reciprocal Engine Interface
    // -------------------------------------------------------------------------
    // Handshake valid pulse on the first cycle of RECIPROCAL
    val reciprocal_r = RegNext(reciprocal, false.B)
    val reciprocal_pulse = reciprocal && !reciprocal_r
    acc.multiCycleIO.reciprocal_in_valid := valid && reciprocal_pulse

    // -------------------------------------------------------------------------
    // 3. State update logic
    // -------------------------------------------------------------------------
    when(acc.multiCycleIO.reciprocal_out_valid) {
      s := acc.io.out_accType
    }.elsewhen(valid) {
      when(exp_s1 || exp_s2) {
        // Output from MAC arrives on acc.io.out_accType
        s := acc.io.out_accType
      }.elsewhen(set) {
        s := sram_in
      }.elsewhen(set_one) {
        s := accOne
      }
    }

    // Output result to Accumulator SRAM
    sram_out := acc.io.out_accType
  }
}