package fsa.arithmetic

import chisel3._

trait Arithmetic[T] {
  implicit def cast(self: T): ArithmeticOps[T]
}

trait ArithmeticOps[T] {
  def zero: T
  def one: T
  def minimum: T
  // log2(e) / sqrt(dk)
  def attentionScale(dk: Int): T
  def typeRepr: String
}

object Arithmetic {
  implicit object FPArithmetic extends Arithmetic[FloatPoint] {
    import easyfloat.{IEEEFloat, PyFPConst}
    override implicit def cast(self: FloatPoint): ArithmeticOps[FloatPoint] = new ArithmeticOps[FloatPoint] {
      override def zero = 0.U.asTypeOf(self)
      override def one = {
        val bits = IEEEFloat.expBias(self.expWidth) << self.mantissaWidth
        bits.U.asTypeOf(self)
      }
      override def minimum = {
        // -inf
        val sign = BigInt(1) << (self.expWidth + self.mantissaWidth)
        val exp = ((BigInt(1) << self.expWidth) - 1) << self.mantissaWidth
        val bits = sign | exp
        bits.U.asTypeOf(self)
      }
      override def attentionScale(dk: Int) = PyFPConst.attentionScale(
        self.expWidth, self.mantissaWidth,
        dk = dk,
        projectDir = "generators/easyfloat"
      ).U.asTypeOf(self)

      override def typeRepr: String = (self.expWidth, self.mantissaWidth) match {
        case (5, 10) => "fp16"
        case (8, 7) => "bf16"
        case (8, 23) => "fp32"
        case (e, m) => f"e${e}m$m"
      }
    }
  }

  implicit object SIntArithmetic extends Arithmetic[SInt] {
    override implicit def cast(self: SInt): ArithmeticOps[SInt] = new ArithmeticOps[SInt] {
      override def zero: SInt = 0.S(self.getWidth.W)
      override def one: SInt = 1.S(self.getWidth.W)
      // Giá trị âm nhỏ nhất: ví dụ 8-bit là -128, 32-bit là -(2^31)
      override def minimum: SInt = (-(BigInt(1) << (self.getWidth - 1))).S(self.getWidth.W)
      // log2(e) / sqrt(dk) in fixed-point:
      //   8-bit  -> Q1.7  (matches the 8-bit PE reg / PWL input)
      //   16-bit -> Q1.15
      //   32-bit -> Q8.24 (matches the accumulator / PWL intercept format)
      override def attentionScale(dk: Int): SInt = {
        val scale = 1.0 / (scala.math.log(2.0) * scala.math.sqrt(dk.toDouble))
        if (self.getWidth == 32) {
          scala.math.round(scale * (1L << 24)).S(32.W)
        } else {
          val fracBits = self.getWidth - 1
          scala.math.round(scale * (1 << fracBits)).S(self.getWidth.W)
        }
      }
      override def typeRepr: String = f"int${self.getWidth}"
    }
  }
}

// import this to directly access T.zero / T.minimum
object ArithmeticSyntax {
  implicit class ArithmeticOpsSyntax[T](self: T)(implicit arith: Arithmetic[T]) {
    import arith._
    def zero: T = self.zero
    def one: T = self.one
    def minimum: T = self.minimum
    def attentionScale(dk: Int): T = self.attentionScale(dk)
    def typeRepr: String = self.typeRepr
  }
}


object MacCMD {
  def width = 3
  def MAC      = 0.U(width.W)
  def EXP2     = 1.U(width.W)
  def EXP_ADD  = 2.U(width.W) // INT8 softmax: out <- in_c + in_exp (S - max)
  def EXP_S1   = 3.U(width.W) // INT8 softmax: out <- (in_exp * in_b) >> 3 (Q4.4)
  def ACC_NORM = 4.U(width.W) // INT8 accumulator: out <- (in_a * in_b) >> 24 + in_c
}

object CmpCMD {
  def width = 1
  def MAX = 0.U(width.W)
  def SUB = 1.U(width.W)
}

abstract class MacUnit[E <: Data : Arithmetic, A <: Data : Arithmetic](val elemType: E, val accType: A) extends Module {
  val io = IO(new Bundle {
    val in_a = Input(elemType) // reg in PE
    val in_b = Input(elemType) // left input
    val in_c = Input(accType) // up/down input
    val in_exp = Input(accType) // 32-bit softmax scratch (PE expReg / accumulator)
    val in_cmd = Input(UInt(MacCMD.width.W))
    val out_accType = Output(accType)
    val out_elemType = Output(elemType)
    val out_exp2 = Output(Bool())
  })
}

abstract class CmpUnit[A <: Data](val accType: A) extends Module {
  val io = IO(new Bundle {
    val in_a = Input(accType)
    val in_b = Input(accType)
    val out_max = Output(accType)
    val out_diff = Output(accType)
  })
}

trait HasMultiCycleIO { this: Module =>
  val multiCycleIO = IO(new Bundle {
    val reciprocal_in_valid = Input(Bool())
    val reciprocal_out_valid = Output(Bool())
  })
}

trait HasArithmeticParams {
  val reciprocalLatency: Int
  val exp2PwlPieces: Int
  // INT8 uses a fixed-point softmax datapath (32-bit S/max, Q4.4 exp2 input).
  val isInt8: Boolean = false
}

abstract class ArithmeticImpl[E <: Data : Arithmetic, A <: Data : Arithmetic] extends HasArithmeticParams {
  def elemType: E
  def accType: A
  def peMac: MacUnit[E, A]
  def accUnit: MacUnit[A, A] with HasMultiCycleIO
  def accCmp: CmpUnit[A]
  def exp2PwlIntercepts: Seq[A]
  def exp2PwlSlopes: Seq[E]
  def viewAasE: A => E
  def viewEasA: E => A
  def cvtAtoE: A => E

  /**
   * Conversion used when a value is re-streamed through the comparator
   * (`CMP` UPDATE path).  FP16 keeps its existing round-to-elem behaviour;
   * INT8 must keep the full 32-bit S value, otherwise S/max collapse.
   */
  def accRestream(a: A): A = a

  /**
   * Fixed-point scale used by the accumulator EXP_S1 step:
   *   scale = log2(e) / sqrt(dk)
   * FP16 uses the native elem type; INT8 overrides this with Q1.7.
   */
  def expS1Scale(dk: Int): A =
    viewEasA(implicitly[Arithmetic[E]].cast(elemType).attentionScale(dk))

  /**
   * 1.0 in the accumulator's Q format (INT8 uses Q8.24 = 1 << 24).
   */
  def accOne: A = implicitly[Arithmetic[A]].cast(accType).one
}