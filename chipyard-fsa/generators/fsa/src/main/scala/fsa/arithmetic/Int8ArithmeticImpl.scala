package fsa.arithmetic

import chisel3._
import chisel3.util._
import ArithmeticSyntax._

/**
 * 1. Integer MAC PE Unit for Systolic Array:
 *    Computes: SInt(8) * SInt(8) + SInt(32) -> SInt(32)
 *    Includes saturating rounding logic when converting back to 8-bit elements.
 *
 *    INT8 attention softmax uses three extra modes:
 *      EXP_ADD : out = in_c + in_exp          (S - max, 32-bit)
 *      EXP_S1  : out = (in_exp * in_b) >> 7   (Q5.7 scaled delta, range [-16, 0])
 *      EXP2    : out = 2^in_exp               (16-piece PWL over [-16, 0])
 *
 *    in_exp is the PE's 32-bit expReg.  Using it avoids the old 8-bit
 *    `reg` bottleneck where S - max (thousands) collapsed to -1.
 *
 *    [Task 3] Q5.7 upgrade: extended from 8-piece ([-8,0]) to 16-piece ([-16,0])
 *    to handle GPT-2 124M d_head=64 attention score differences without saturation.
 */
class Int8MacUnit extends MacUnit[SInt, SInt](SInt(8.W), SInt(32.W)) {
  val mult = io.in_a * io.in_b // SInt(16.W)

  // 32-bit accumulation with overflow protection
  val accResult = (io.in_c + mult)(31, 0).asSInt

  // Saturated clamping to [-128, 127] when feeding back into PE registers
  val isOverflowUpper = accResult > 127.S
  val isOverflowLower = accResult < -128.S
  val saturated8b     = Mux(isOverflowUpper, 127.S(8.W),
                        Mux(isOverflowLower, -128.S(8.W), accResult(7, 0).asSInt))

  // ---------------------------------------------------------------------------
  // INT8 softmax helper modes (32-bit path)
  // ---------------------------------------------------------------------------
  val isExp2   = io.in_cmd === MacCMD.EXP2
  val isExpAdd = io.in_cmd === MacCMD.EXP_ADD
  val isExpS1  = io.in_cmd === MacCMD.EXP_S1

  // EXP_ADD: (S) + (-max), both 32-bit with saturation to prevent wrap-around on masked values
  val add64 = io.in_c.asSInt.pad(40) + io.in_exp.asSInt.pad(40)
  val addResult = Mux(add64 < (-(BigInt(1) << 31)).S(40.W), (-(BigInt(1) << 31)).S(32.W),
                  Mux(add64 > ((BigInt(1) << 31) - 1).S(40.W), ((BigInt(1) << 31) - 1).S(32.W), add64(31, 0).asSInt))
  val add8 = Mux(addResult > 127.S, 127.S(8.W),
             Mux(addResult < -128.S, -128.S(8.W), addResult(7, 0).asSInt))

  // EXP_S1: (S - max) * scale(Q1.7) -> Q5.7, clamped to [-16, 0] * 128
  // Result range: [-2048, 0] in Q5.7 (represents [-16.0, 0.0])
  val s1Raw = io.in_exp * io.in_b
  val s1Clamped = Mux(s1Raw < (-2048).S(40.W), (-2048).S(32.W),
                  Mux(s1Raw > 0.S(40.W), 0.S(32.W), s1Raw(31, 0).asSInt))

  // ---------------------------------------------------------------------------
  // Piecewise-linear exp2 for INT8 (Q5.7 input, 16 pieces over [-16, 0])
  //
  //   in_exp = x      Q5.7, range [-2048, 0]  ([-16.0, 0.0])
  //   in_b   = slope  Q1.7, positive (streamed from the constant SPAD)
  //   in_c   = intercept Q8.24, low 4 bits carry the streamed piece index
  //
  //   u     = x + 2048                    (0..2048, 11-bit)
  //   k     = u >> 7                      (0..16, clamp 16 -> 15)
  //   frac  = u & 127                     (0..127)
  //   P     = intercept + (frac * slope) << 10      (Q8.24)
  //
  // The low 4 bits of in_c encode the piece currently streamed by the CMP;
  // out_exp2 is asserted only for the matching piece, so the PE latches the
  // PWL result exactly once (same handshake as the FP path).
  // ---------------------------------------------------------------------------
  val xClamped = Mux(io.in_exp > 0.S, 0.S(32.W),
                 Mux(io.in_exp < (-2048).S(32.W), (-2048).S(32.W), io.in_exp))
  // Offset [-2048, 0] to [0, 2048]
  val u        = (xClamped + 2048.S(32.W)).asUInt
  val kRaw     = u(11, 7)                     // 5-bit, range 0..16
  val fracRaw  = u(6, 0)                      // 7-bit, range 0..127

  val k    = Mux(kRaw === 16.U, 15.U(4.W), kRaw(3, 0))
  val frac = Mux(kRaw === 16.U, 128.U(8.W), fracRaw)

  // 16-piece PWL base-2 exp2 over [-16, 0] with direct local LUT lookup.
  // Avoids 2D systolic skew between streaming slopes and intercepts.
  val exp2Intercepts = Seq(
       256,    512,   1024,   2048,   4096,   8192,  16384,  32768,
     65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608
  )
  val exp2Slopes = Seq(
     0, 0, 0, 0, 0, 0, 0, 0,
     1, 1, 2, 4, 8, 16, 32, 64
  )

  val kIdx      = k(3, 0)
  val intercept = VecInit(exp2Intercepts.map(_.S(32.W)))(kIdx)
  val slope     = VecInit(exp2Slopes.map(_.S(8.W)))(kIdx)
  val slopeU    = slope.asUInt
  // frac(7-bit) * slope(8-bit Q1.7) << 10 -> Q8.24; max = 127*128<<10 = ~16M < 2^24 OK
  val pwlRaw    = intercept + (((frac * slopeU) << 10).asSInt)
  val pwl       = Mux(pwlRaw > (1 << 24).S(32.W), (1 << 24).S(32.W),
                  Mux(pwlRaw < 0.S(32.W), 0.S(32.W), pwlRaw))

  // Q8.24 probability -> int8 probability in [0, 127]
  val pShifted = (pwl + (1 << 16).S(32.W)) >> 17
  val p8 = Mux(pShifted > 127.S, 127.S(8.W),
           Mux(pShifted < 0.S, 0.S(8.W), pShifted(7, 0).asSInt))

  io.out_accType := Mux(isExp2, pwl,
    Mux(isExpAdd, addResult,
      Mux(isExpS1, s1Clamped, accResult)))
  io.out_elemType := Mux(isExp2, p8,
    Mux(isExpAdd, add8,
      Mux(isExpS1, s1Clamped(7, 0).asSInt, saturated8b)))
  io.out_exp2     := isExp2
}

/**
 * 2. Integer Accumulator Unit with Reciprocal Divider:
 *    - INT8 softmax: EXP_S1 (Q1.7 scaled delta -> Q5.7), EXP2 (Q5.7 -> Q8.24)
 *    - ACC_NORM: out = (s * sram_in) >> 24 + in_c  (Q8.24 scale)
 *    - Reciprocal: out = 2^24 / sum_exp
 */
class Int32AccUnit extends MacUnit[SInt, SInt](SInt(32.W), SInt(32.W)) with HasMultiCycleIO {
  val mult      = io.in_a * io.in_b
  val accResult = (io.in_c + mult)(31, 0).asSInt

  val isExp2    = io.in_cmd === MacCMD.EXP2
  val isExpS1   = io.in_cmd === MacCMD.EXP_S1
  val isAccNorm = io.in_cmd === MacCMD.ACC_NORM

  // EXP_S1: (delta_max * scale_q7) -> Q5.7, clamp [-2048, 0]
  val s1Raw = io.in_a * io.in_b
  val s1Clamped = Mux(s1Raw < (-2048).S(64.W), (-2048).S(32.W),
                  Mux(s1Raw > 0.S(64.W), 0.S(32.W), s1Raw(31, 0).asSInt))

  // EXP2: 16-piece PWL over [-16, 0], input Q5.7, output Q8.24
  val exp2Intercepts = Seq(
       256,    512,   1024,   2048,   4096,   8192,  16384,  32768,
     65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608
  )
  val exp2Slopes = Seq(
     0, 0, 0, 0, 0, 0, 0, 0,
     1, 1, 2, 4, 8, 16, 32, 64
  )

  val xClamped = Mux(io.in_a > 0.S, 0.S(32.W),
                 Mux(io.in_a < (-2048).S(32.W), (-2048).S(32.W), io.in_a))
  val u       = (xClamped + 2048.S(32.W)).asUInt
  val kRaw    = u(11, 7)
  val fracRaw = u(6, 0)
  val k       = Mux(kRaw === 16.U, 15.U(4.W), kRaw(3, 0))
  val frac    = Mux(kRaw === 16.U, 128.U(8.W), fracRaw)
  val kIdx      = k(3, 0)
  val intercept = VecInit(exp2Intercepts.map(_.S(32.W)))(kIdx)
  val slope     = VecInit(exp2Slopes.map(_.S(8.W)))(kIdx)
  val slopeU    = slope.asUInt
  val pwlRaw    = intercept + (((frac * slopeU) << 10).asSInt)
  val pwl       = Mux(pwlRaw > (1 << 24).S(32.W), (1 << 24).S(32.W),
                  Mux(pwlRaw < 0.S(32.W), 0.S(32.W), pwlRaw))

  // ACC_NORM: out = (s * old) >> 24 + new  (s is Q8.24)
  val normRaw = ((io.in_a * io.in_b) >> 24) + io.in_c
  val norm    = normRaw(31, 0).asSInt

  // Pipelined reciprocal calculation: out = 2^24 / in
  // inData is taken from io.in_a (which holds 's' from SET_SCALE)
  val inData = io.in_a.asUInt

  val recipValid_stage1 = RegNext(multiCycleIO.reciprocal_in_valid, init = false.B)
  val recipValid_stage2 = RegNext(recipValid_stage1, init = false.B)
  multiCycleIO.reciprocal_out_valid := recipValid_stage2

  val NUMERATOR = 16777216.U(32.W) // 2^24
  val denomReg  = RegNext(Mux(inData === 0.U, 1.U, inData))
  val divResult = RegNext(NUMERATOR / denomReg)

  io.out_accType  := Mux(recipValid_stage2, divResult.asSInt,
    Mux(isExp2, pwl,
      Mux(isExpS1, s1Clamped,
        Mux(isAccNorm, norm, accResult))))
  io.out_elemType := io.out_accType
  io.out_exp2     := isExp2
}

/**
 * 3. 32-bit Integer Comparator Unit:
 *    Finds maximum value along rows for online softmax numerical stability.
 */
class Int32CmpUnit extends CmpUnit[SInt](SInt(32.W)) {
  io.out_max  := Mux(io.in_a > io.in_b, io.in_a, io.in_b)
  io.out_diff := io.in_a - io.in_b
}

/**
 * 4. Main INT8 Execution Configuration:
 *    Defines exact 8-piece PWL constants, scaling factors, and fixed-point conversions.
 */
class Int8ArithmeticImpl extends ArithmeticImpl[SInt, SInt] {
  override def elemType: SInt = SInt(8.W)
  override def accType: SInt  = SInt(32.W)

  override def peMac: MacUnit[SInt, SInt] = new Int8MacUnit
  override def accUnit: MacUnit[SInt, SInt] with HasMultiCycleIO = new Int32AccUnit
  override def accCmp: CmpUnit[SInt] = new Int32CmpUnit

  override val reciprocalLatency: Int = 3
  override val exp2PwlPieces: Int = 16
  override val isInt8: Boolean = true

  /**
   * Exact 16-piece PWL constants for 2^x on [-16, 0]:
   * Intercepts: B_k = 2^(k-16) * 2^24 = 2^(k+8) in Q8.24
   * Slopes:     S_k for k=0..15
   *
   * Breakpoints: x = -16, -15, ..., -1 (piece width = 1.0).
   * The low 4 bits of each intercept carry the piece index for the PE.
   */
  override def exp2PwlIntercepts: Seq[SInt] = {
    val raw = Seq(
           256.S(32.W),   // k = 0:  x in [-16, -15), 2^-16
           512.S(32.W),   // k = 1:  x in [-15, -14), 2^-15
          1024.S(32.W),   // k = 2:  x in [-14, -13), 2^-14
          2048.S(32.W),   // k = 3:  x in [-13, -12), 2^-13
          4096.S(32.W),   // k = 4:  x in [-12, -11), 2^-12
          8192.S(32.W),   // k = 5:  x in [-11, -10), 2^-11
         16384.S(32.W),   // k = 6:  x in [-10,  -9), 2^-10
         32768.S(32.W),   // k = 7:  x in [ -9,  -8), 2^-9
         65536.S(32.W),   // k = 8:  x in [ -8,  -7), 2^-8
        131072.S(32.W),   // k = 9:  x in [ -7,  -6), 2^-7
        262144.S(32.W),   // k = 10: x in [ -6,  -5), 2^-6
        524288.S(32.W),   // k = 11: x in [ -5,  -4), 2^-5
       1048576.S(32.W),   // k = 12: x in [ -4,  -3), 2^-4
       2097152.S(32.W),   // k = 13: x in [ -3,  -2), 2^-3
       4194304.S(32.W),   // k = 14: x in [ -2,  -1), 2^-2
       8388608.S(32.W)    // k = 15: x in [ -1,   0), 2^-1
    )
    // Encode the piece index in the low 4 bits (Q8.24 LSBs are negligible).
    raw.zipWithIndex.map { case (v, i) =>
      (v & (-16).S(32.W)) | i.S(32.W)
    }
  }

  override def exp2PwlSlopes: Seq[SInt] = Seq(
     0.S(8.W),   // k = 0:  2^-16
     0.S(8.W),   // k = 1:  2^-15
     0.S(8.W),   // k = 2:  2^-14
     0.S(8.W),   // k = 3:  2^-13
     0.S(8.W),   // k = 4:  2^-12
     0.S(8.W),   // k = 5:  2^-11
     0.S(8.W),   // k = 6:  2^-10
     0.S(8.W),   // k = 7:  2^-9
     1.S(8.W),   // k = 8:  2^-8
     1.S(8.W),   // k = 9:  2^-7
     2.S(8.W),   // k = 10: 2^-6
     4.S(8.W),   // k = 11: 2^-5
     8.S(8.W),   // k = 12: 2^-4
    16.S(8.W),   // k = 13: 2^-3
    32.S(8.W),   // k = 14: 2^-2
    64.S(8.W)    // k = 15: 2^-1
  )

  /**
   * Saturated 32-bit -> 8-bit cast.  No >>17: INT8 softmax now feeds
   * Q4.4 values (already in [-128, 0]) and P8 probabilities directly.
   */
  override def viewAasE: SInt => SInt = (a: SInt) => {
    Mux(a > 127.S, 127.S(8.W),
      Mux(a < -128.S, -128.S(8.W), a(7, 0).asSInt))
  }

  override def viewEasA: SInt => SInt = (e: SInt) => e.pad(32)

  override def cvtAtoE: SInt => SInt = (a: SInt) => {
    Mux(a > 127.S, 127.S(8.W),
      Mux(a < -128.S, -128.S(8.W), a(7, 0).asSInt))
  }

  // EXP_S1 needs log2(e)/sqrt(dk) in Q1.7 (not the 32-bit Q8.24 form).
  override def expS1Scale(dk: Int): SInt = elemType.attentionScale(dk).pad(32)

  // 1.0 in Q8.24 for the accumulator's ACC_SA normalization.
  override def accOne: SInt = (1 << 24).S(32.W)
}
