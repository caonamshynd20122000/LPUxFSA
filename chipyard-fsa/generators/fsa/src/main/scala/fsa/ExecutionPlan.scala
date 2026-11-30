package fsa

import collection.mutable.ListBuffer
import chisel3._
import chisel3.util._
import fsa.arithmetic.HasArithmeticParams
import fsa.isa._
import fsa.sa._
import fsa.utils.UIntRangeHelper._
import org.chipsalliance.cde.config.Parameters

trait CanGenerateHw[T <: Data] {
  def toHardware(rs1: MatrixInstructionSpad, rs2: MatrixInstructionAcc, timer: UInt)(implicit p: Parameters): T
}

trait HasEffRange {
  val cycle: Int
  val repeat: Int

  def valid(t: UInt, base: Int = 0): Bool = {
    require(repeat >= 1)
    if (cycle < 0) false.B else t.between(cycle - base, cycle + repeat - base)
  }
}

trait ExecutionPlan {
  val rows: Int
  val cols: Int
  // PE control signals are more complex than spad/acc/cmp control, use a dedicate ControlGen to optimize them
  val pe_signals = (0 until 13).map(_ => ControlGen(rows)).toList
  val mac :: acc_ui :: load_reg_li :: load_reg_ui :: flow_lr :: flow_ud :: flow_du :: update_reg :: exp2 :: exp_add :: exp_s1 :: load_shadow :: swap_shadow :: Nil = pe_signals

  def genPECtrl(timer: UInt, valid: Bool): Vec[PECtrl] = {
    val pe_ctrl = Wire(Vec(rows, new PECtrl))
    pe_signals
      .zip(pe_ctrl.map(_.getCtrlElements).transpose)
      .foreach { case (gen, ctrlBits) =>
        gen.generateCtrl(timer, valid).zip(ctrlBits).foreach {
          case (generated, connected) => connected := generated
        }
      }
    pe_ctrl
  }

  case class ConstRead(idx: Int, revIn: Boolean, revOut: Boolean, delay: Boolean)

  case class SpReadDesc(cycle: Int, repeat: Int, const: Option[ConstRead], shadow: Boolean = false) extends
    CanGenerateHw[SpRead] with HasEffRange
  {
    override def toHardware(rs1: MatrixInstructionSpad, rs2: MatrixInstructionAcc, timer: UInt)(implicit p: Parameters): SpRead = {
      val r = Wire(new SpRead())
      r.rev_sram_out := rs1.revInput
      r.rev_delayer_out := rs1.revOutput
      r.delay_sram_out := rs1.delayOutput
      r.addr := rs1.addr
      r.is_constant := const.nonEmpty.B
      r.is_shadow := shadow.B
      const.foreach { c =>
        r.rev_sram_out := c.revIn.B
        r.rev_delayer_out := c.revOut.B
        r.delay_sram_out := c.delay.B
        r.addr := c.idx.U
      }
      r
    }
  }

  case class AccReadDesc(cycle: Int, repeat: Int, const: Option[ConstRead], rmw: Boolean, offset: Int = 0)
    extends CanGenerateHw[AccRead] with HasEffRange
  {
    override def toHardware(rs1: MatrixInstructionSpad, rs2: MatrixInstructionAcc, timer: UInt)(implicit p: Parameters): AccRead = {
      val r = Wire(new AccRead())
      r.addr := rs2.addr + offset.U
      r.is_constant := const.nonEmpty.B || rs2.zero
      r.const_idx := const.map(_.idx).getOrElse(AccConstIdx.ZERO).U
      r.rmw := rmw.B
      r
    }
  }

  case class CmpCtrlDesc(cycle: Int, repeat: Int, command: UInt)
    extends CanGenerateHw[CmpControl] with HasEffRange
  {
    override def toHardware(rs1: MatrixInstructionSpad, rs2: MatrixInstructionAcc, timer: UInt)(implicit p: Parameters): CmpControl = {
      val ctrl = Wire(new CmpControl)
      ctrl.cmd := command
      ctrl.causal := rs2.causal
      ctrl.causalCounter := timer - cycle.U
      ctrl
    }
  }

  case class AccCtrlDesc(cycle: Int, repeat: Int, command: UInt)
    extends CanGenerateHw[AccumulatorControl] with HasEffRange
  {
    override def toHardware(rs1: MatrixInstructionSpad, rs2: MatrixInstructionAcc, timer: UInt)(implicit p: Parameters): AccumulatorControl = {
      val ctrl = Wire(new AccumulatorControl)
      ctrl.cmd := command
      ctrl
    }
  }

  def useAccTimer(cycle: Int): Boolean = {
    require(
      cycle < computeMaxCycle || cycle < accumulateMaxCycle,
      f"cycle $cycle must be less than computeMaxCycle $computeMaxCycle or accumulateMaxCycle $accumulateMaxCycle"
    )
    accumulateMaxCycle > 0 && cycle >= accStartCycle
  }

  val sp_read = ListBuffer[SpReadDesc]()
  val cmp_ctrl = ListBuffer[CmpCtrlDesc]()
  val acc_read = ListBuffer[AccReadDesc]()
  val acc_ctrl = ListBuffer[AccCtrlDesc]()

  var semaphoreReleaseCycle: Option[Int] = None
  var conflictFreeCycle: Option[Int] = None

  lazy val sem_write: HasEffRange = new HasEffRange {
    override val cycle: Int = semaphoreReleaseCycle.getOrElse(-1)
    override val repeat: Int = 1
  }
  lazy val conflict_free: HasEffRange = new HasEffRange {
    override val cycle: Int = conflictFreeCycle.get
    override val repeat: Int = 1
  }

  def readScratchPad(cycle: Int, repeat: Int, const: Option[ConstRead], shadow: Boolean = false) = {
    sp_read += SpReadDesc(cycle, repeat, const, shadow)
  }

  def readAccRAM(cycle: Int, repeat: Int, const: Option[ConstRead], rmw: Boolean = true, offset: Int = 0) = {
    acc_read += AccReadDesc(cycle, repeat, const, rmw, offset)
  }

  def setComparator(cycle: Int, repeat: Int, command: UInt) = {
    cmp_ctrl += CmpCtrlDesc(cycle, repeat, command)
  }

  def setAccumulator(cycle: Int, repeat: Int, command: UInt) = {
    acc_ctrl += AccCtrlDesc(cycle, repeat, command)
  }

  def releaseSemaphore(cycle: Int) = {
    require(semaphoreReleaseCycle.isEmpty)
    semaphoreReleaseCycle = Some(cycle)
  }

  def setConflictFree(cycle: Int) = {
    require(conflictFreeCycle.isEmpty)
    conflictFreeCycle = Some(cycle)
  }

  // exclusive
  def maxCycle(desc_list: Seq[HasEffRange]) = desc_list.map(d => d.cycle + d.repeat).maxOption.getOrElse(0)

  def computeMaxCycle = (
    Seq(sp_read, cmp_ctrl).map(x => maxCycle(x.toSeq)) ++ pe_signals.map(_.maxCycle)
  ).max

  // inclusive
  def accStartCycle = {
    Seq(acc_read, acc_ctrl).flatMap(_.map(_.cycle)).minOption.map { m =>
      Seq(m, computeMaxCycle).min
    }.getOrElse(-1)
  }

  def accumulateMaxCycle = Seq(acc_read, acc_ctrl).map(x => maxCycle(x.toSeq)).max

  def computeDone(timer: UInt) = if (computeMaxCycle == 0) true.B else timer === (computeMaxCycle - 1).U

  def accumDone(timer: UInt) = {
    if (accumulateMaxCycle > 0) {
      timer === (accumulateMaxCycle - 1 - accStartCycle).U
    } else {
      false.B
    }
  }
}

class LoadStationary(val rows: Int, val cols: Int) extends ExecutionPlan {
  // read Q from spad
  readScratchPad(0, cols, None)
  // release the semaphore immediately at the last cycle of reading sram
  releaseSemaphore(cols - 1)
  // load into systolic array
  load_reg_li.parallel(1, cols)
  setConflictFree(cols - 1)
}

/**
 * Pass 1 for dk=64: Compute S0 = Q0 @ K0^T and save into AccRAM without triggering Softmax
 */
class AttentionScorePreExecPlan(val rows: Int, val cols: Int) extends ExecutionPlan {
  /****** S0 = Q0 @ K0^T (Upward Matmul) ******/
  setComparator(0, 1, CmpControlCmd.RESET)
  readScratchPad(0, rows, None)
  releaseSemaphore(rows - 1)

  mac.flow_up(1, rows)
  flow_lr.flow_up(1, rows)

  flow_ud.flow_down(rows + 2, rows)
  setComparator(rows + 1, rows, CmpControlCmd.UPDATE)
  readAccRAM(2 * rows + cols, rows, None, rmw = true)
  setAccumulator(2 * rows + cols + 1, rows, AccumulatorCmd.ACC_SA_DIRECT)
  setConflictFree(2 * rows + cols + rows)
}

/**
 * Standard Attention Score Plan (or Pass 2 for dk=64 with accumulation)
 * Computes S = Q @ K^T (+ S_prev), followed by rowmax, element-wise exp2, and rowsum
 */
class AttentionScoreExecPlan
(
  val rows: Int, 
  val cols: Int, 
  ap: HasArithmeticParams,
  val isAccumulate: Boolean = false
) extends ExecutionPlan {

  /****** 1. Matrix Multiplication: S = Q @ K^T ******/
  setComparator(0, 1, CmpControlCmd.RESET)
  readScratchPad(0, rows, None)
  releaseSemaphore(rows - 1)

  mac.flow_up(1, rows)
  flow_lr.flow_up(1, rows)

  if (isAccumulate) {
    readAccRAM(0, rows, None, rmw = false)
    flow_du.flow_up(1, rows)
  }

  /****** 2. Restream S downward & Update Row Max ******/
  flow_ud.flow_down(rows + 1, rows)
  setComparator(rows + 1, rows, CmpControlCmd.UPDATE)

  /****** 3. Prepare zero flow for exponent summation ******/
  flow_du.flow_up(rows + 4, rows)

  // Stream-down propagation reaches PE row (rows - 1 - r) exactly at cycle 2*rows + 1.
  // Latch the full 32-bit S in parallel into PE expReg for both INT8 and FP.
  load_reg_ui.parallel(2 * rows + 1, 1)
  setComparator(2 * rows + 1, 1, CmpControlCmd.PROP_MAX)
  readScratchPad(
    2 * rows + 1, 1,
    Some(ConstRead(SpadConstIdx.ONE, revIn = false, revOut = false, delay = true))
  )

  /****** 4. Element-wise ops: N = S - max ******/
  // INT8: use the 32-bit expReg path (exp_add -> S-max, exp_s1 -> Q4.4).
  // FP16: keep the original elemType register path.
  if (ap.isInt8) {
    exp_add.flow_down(2 * rows + 2, 1)
  }
  update_reg.flow_down(2 * rows + 2, 1)
  acc_ui.flow_down(2 * rows + 2, 1)
  flow_ud.flow_down(2 * rows + 2, 1)
  flow_lr.flow_down(2 * rows + 2, 1)

  // INT8: PROP_MAX re-broadcasts -max so exp_add(S + -max) = S - max.
  // FP16: keep the original max-diff path.
  setComparator(2 * rows + 2, 1,
    if (ap.isInt8) CmpControlCmd.PROP_MAX else CmpControlCmd.PROP_MAX_DIFF)
  readScratchPad(
    2 * rows + 2, 1,
    Some(ConstRead(SpadConstIdx.AttentionScale, revIn = false, revOut = false, delay = true))
  )
  flow_ud.flow_down(2 * rows + 3, 1)
  if (ap.isInt8) {
    exp_s1.flow_down(2 * rows + 3, 1)
  }
  update_reg.flow_down(2 * rows + 3, 1)
  flow_lr.flow_down(2 * rows + 3, 1)

  /****** 5. In-place Piecewise Linear Exp2 (8 pieces) ******/
  val exp2_start  = 2 * rows + 4
  val exp2_cycles = ap.exp2PwlPieces
  val exp2_end    = exp2_start + exp2_cycles - 1

  setComparator(exp2_start - 1, exp2_cycles, CmpControlCmd.PROP_EXP2_INTERCEPTS)
  readScratchPad(
    exp2_start - 1, exp2_cycles,
    Some(ConstRead(SpadConstIdx.Exp2Slopes, revIn = false, revOut = false, delay = true))
  )
  flow_ud.flow_down(exp2_start, exp2_cycles)
  flow_lr.flow_down(exp2_start, exp2_cycles)
  acc_ui.flow_down(exp2_start, exp2_cycles)
  exp2.flow_down(exp2_start, exp2_cycles)

  /****** 6. Rowsum of P: local_l = sum(P) ******/
  setComparator(exp2_end, 1, CmpControlCmd.PROP_ZERO)
  readScratchPad(
    exp2_end, 1,
    Some(ConstRead(SpadConstIdx.ONE, revIn = false, revOut = false, delay = true))
  )
  mac.flow_down(exp2_end + 1, 1)
  acc_ui.flow_down(exp2_end + 1, 1)
  flow_lr.flow_down(exp2_end + 1, 1)

  /****** 7. Accumulator operations: write rowsum L into AccRAM ******/
  // SET_ONE sets internal scale s = 1.0 (Q8.24)
  setAccumulator(exp2_end, 1, AccumulatorCmd.SET_ONE)
  // For 2-pass K-tiling (isAccumulate=true), rs2.addr starts at S0 and advances by `rows`
  // after reading S0, so rs2.addr already points directly to L_tile (offset 0).
  // For 1-pass (isAccumulate=false), rs2.addr was configured directly to L_tile.
  // In both cases, offset = 0 writes L into the correct L_tile address.
  readAccRAM(
    exp2_end + rows + cols - 1, 1,
    Some(ConstRead(AccConstIdx.ZERO, revIn = false, revOut = false, delay = false)),
    rmw = true,
    offset = 0
  )
  setAccumulator(exp2_end + rows + cols, 1, AccumulatorCmd.ACC_SA)

  setConflictFree(exp2_end + rows + cols)
}

class AttentionValueExecPlan(val rows: Int, val cols: Int) extends ExecutionPlan {
  /****** O = P @ V ******/
  readScratchPad(0, rows, None)
  releaseSemaphore(rows - 1)

  mac.flow_down(1, rows)
  acc_ui.flow_down(1, rows)
  flow_lr.flow_down(1, rows)

  setConflictFree(2 * rows - 2)

  readAccRAM(rows + cols - 1, rows, None)
  setAccumulator(rows + cols, rows, AccumulatorCmd.ACC_SA)
}

class AttentionLseNormScale
(
  val rows: Int,
  val cols: Int,
  ap: HasArithmeticParams
) extends ExecutionPlan {
  readAccRAM(0, 1, None, rmw = false)
  setAccumulator(1, 1, AccumulatorCmd.SET_SCALE)
  setAccumulator(2, ap.reciprocalLatency, AccumulatorCmd.RECIPROCAL)
  releaseSemaphore(2 + ap.reciprocalLatency - 1)
  setConflictFree(2 + ap.reciprocalLatency - 1)
}

class AttentionLseNorm(val rows: Int, val cols: Int) extends ExecutionPlan {
  setComparator(0, 1, CmpControlCmd.RESET)
  readAccRAM(0, rows, None)
  setAccumulator(1, rows, AccumulatorCmd.ACC)
  releaseSemaphore(rows)
  setConflictFree(rows)
}

class GEMMExecPlan(val rows: Int, val cols: Int) extends ExecutionPlan {
  /****** D = Stationary_A @ Moving_B + AccRAM_C ******/
  readScratchPad(0, rows, None)
  releaseSemaphore(rows - 1)

  setComparator(0, rows, CmpControlCmd.PROP_ZERO)

  mac.flow_down(1, rows)
  acc_ui.flow_down(1, rows)
  flow_lr.flow_down(1, rows)

  setConflictFree(2 * rows - 2)

  readAccRAM(rows + cols - 1, rows, None)
  setAccumulator(rows + cols, rows, AccumulatorCmd.ACC_SA_DIRECT)
}

/**
 * V3.3.0-alpha: M=1 single-row GEMM (skips 31 dummy rows; writes only 1 row into AccRAM[nt]).
 * Period with LoadStationary: 32 + 34 = 66 cycles/K-tile (down from 95).
 */
class GEMMM1ExecPlan(val rows: Int, val cols: Int) extends ExecutionPlan {
  readScratchPad(0, 1, None)
  releaseSemaphore(0)

  setComparator(0, 1, CmpControlCmd.PROP_ZERO)

  mac.flow_down(1, 1)
  acc_ui.flow_down(1, 1)
  flow_lr.flow_down(1, 1)

  setConflictFree(rows - 1)

  readAccRAM(rows + cols - 1, 1, None)
  setAccumulator(rows + cols, 1, AccumulatorCmd.ACC_SA_DIRECT)
}

/**
 * V3.3.0-beta: Load stationary weights into PE regShadow over dedicated w_input->w_output bus.
 * Uses SPAD read cycles 0..cols-1 with is_shadow=true (bypasses InputDelayer), overlapping GEMM_M1.
 */
class LoadShadow(val rows: Int, val cols: Int) extends ExecutionPlan {
  readScratchPad(0, cols, None, shadow = true)
  releaseSemaphore(cols - 1)
  load_shadow.parallel(1, cols)
  setConflictFree(cols - 1)
}

/**
 * V3.3.0-beta: M=1 GEMM with parallel 1-cycle regShadow -> reg swap at cycle 1.
 * Conflict-free at cycle 0 so the immediately following LoadShadow(k+1) begins reading SPAD
 * on cycle 1 (sharing the single SPAD read port with zero conflicts -> ~33.5 cycles/K-tile).
 */
class GEMMM1SwapExecPlan(val rows: Int, val cols: Int) extends ExecutionPlan {
  readScratchPad(0, 1, None)
  releaseSemaphore(0)

  setComparator(0, 1, CmpControlCmd.PROP_ZERO)

  swap_shadow.parallel(1, 1)
  mac.flow_down(1, 1)
  acc_ui.flow_down(1, 1)
  flow_lr.flow_down(1, 1)

  setConflictFree(0)

  readAccRAM(rows + cols - 1, 1, None)
  setAccumulator(rows + cols, 1, AccumulatorCmd.ACC_SA_DIRECT)
}