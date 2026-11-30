package fsa.utils

import circt.stage._
import fsa.Configs
import fsa.arithmetic.FloatPoint

object SVGen {
  def main(args: Array[String]): Unit = {
    val rows = 128
    val cols = 128
    implicit val ev = Configs.fp16MulFp32AddArithmeticImpl
    ChiselStage.emitSystemVerilogFile(
      new fsa.sa.SystolicArray[FloatPoint, FloatPoint](rows, cols), 
      args
    )
  }
}