// Copyright 2025 Google LLC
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

package lpu.soc

import chisel3._
import lpu.Parameters
import lpu.MemorySize

/**
 * A simple case class for defining memory regions.
 *
 * @param base The base address of the memory region.
 * @param size The size of the memory region in bytes.
 */
case class AddressRange(base: BigInt, size: BigInt) {
  /**
   * Checks if a given dynamic address is within this range.
   * @param addr The address to check.
   * @return A Chisel Bool indicating if the address is contained.
   */
  def contains(addr: UInt): Bool = {
    (addr >= base.U) && (addr < (base + size).U)
  }
}

/**
 * Defines the parameters for a host (master) in the crossbar.
 * @param name The unique name of the host.
 * @param width The data width of the host interface.
 */
case class HostConfig(name: String, width: Int, clockDomain: String = "main")

/**
 * Defines the parameters for a device (slave) in the crossbar.
 * @param name The unique name of the device.
 * @param addr A sequence of AddressRanges that this device occupies.
 * @param clockDomain An identifier for the clock domain this device belongs to.
 * @param width The data width of the device interface.
 */
case class DeviceConfig(
  name: String,
  addr: Seq[AddressRange],
  clockDomain: String = "main",
  width: Int = 32
)

object CrossbarConfig {
  def apply(itcmSize: MemorySize = MemorySize.fromKBytes(Parameters.itcmSizeKBytesDefault), dtcmSize: MemorySize = MemorySize.fromKBytes(Parameters.dtcmSizeKBytesDefault)): CrossbarConfig = {
    new CrossbarConfig(itcmSize, dtcmSize)
  }
}

class CrossbarConfig(itcmSize: MemorySize, dtcmSize: MemorySize) {
  // List of all host (master) interfaces.
  def hosts(enableTestHarness: Boolean): Seq[HostConfig] = {
    val baseHosts = Seq(
      HostConfig("lpu_core", width = 128),
      HostConfig("spi2tlul", width = 128),
      HostConfig("dma", width = 128),
      HostConfig("autoboot", width = 32),
      HostConfig("debug_host", width = 32),
      HostConfig("fsa_sram", width = 128)
    )
    if (enableTestHarness) {
      baseHosts :+ HostConfig("test_host_32", width = 32, clockDomain = "test")
    } else {
      baseHosts
    }
  }

  val lpu_ranges = {
    val defaultItcmSize = MemorySize.fromKBytes(Parameters.itcmSizeKBytesDefault)
    val defaultDtcmSize = MemorySize.fromKBytes(Parameters.dtcmSizeKBytesDefault)

    if (itcmSize == defaultItcmSize && dtcmSize == defaultDtcmSize) {
      // Default configuration
      Seq(
        AddressRange(0x00000000, 0x00002000),    // 8kB ITCM
        AddressRange(0x00010000, 0x00008000),    // 32kB DTCM
        AddressRange(0x00030000, 0x00001000)     // 4kB peripheral space (default peripheral address)
      )
    } else {
      // Custom configuration
      Seq(
        AddressRange(0x00000000, itcmSize.bytes),
        AddressRange(0x00100000, dtcmSize.bytes),
        AddressRange(0x00200000, 0x00001000)     // 4kB peripheral space (custom peripheral address)
      )
    }
  }

  // List of all device (slave) interfaces with their address maps.
  val devices = Seq(
    DeviceConfig("lpu_device", lpu_ranges, width = 128),
    DeviceConfig("rom",  Seq(AddressRange(0x10000000, 0x8000))),      // 32kB
    DeviceConfig("sram", Seq(AddressRange(0x20000000, 0x100000)), width = 128),    // 1MB
    DeviceConfig("uart0", Seq(AddressRange(0x40000000, 0x1000))),
    DeviceConfig("clk_table", Seq(AddressRange(0x40001000, 0x1000))),
    DeviceConfig("uart1", Seq(AddressRange(0x40010000, 0x1000))),
    DeviceConfig("spi_master", Seq(AddressRange(0x40020000, 0x1000))),
    DeviceConfig("gpio", Seq(AddressRange(0x40030000, 0x1000))),
    DeviceConfig("clint", Seq(AddressRange(0x02000000, 0x10000))),
    DeviceConfig("plic", Seq(AddressRange(0x0C000000, 0x4000000))),
    DeviceConfig("i2c_master", Seq(AddressRange(0x40040000, 0x1000))),
    DeviceConfig("dma", Seq(AddressRange(0x40050000, 0x1000))),
    DeviceConfig("spi_master_flash", Seq(AddressRange(0x40070000, 0x1000))),
    DeviceConfig("ddr_ctrl", Seq(AddressRange(0x70000000, 0x1000)), clockDomain = "ddr", width = 32), // 4kB for DDR Control
    DeviceConfig("ddr_mem",  Seq(AddressRange(BigInt("80000000", 16), BigInt("40000000", 16))), clockDomain = "ddr", width = 128),    // 1GB for DDR Memory
    DeviceConfig("ddr4",     Seq(AddressRange(BigInt("C0000000", 16), BigInt("40000000", 16))), clockDomain = "ddr", width = 128),    // 1GB for DDR4 Memory
    // v70: width=128 for the four systolic external slaves so the chisel
    // xbar exposes 128-bit external_devices ports (no internal TlulWidthBridge
    // instantiated for these). The 128→32 width conversion is now handled by
    // a hand-verified SV bridge `tlul128_to_axi4_32bit_bridge.sv` instead of
    // the chisel WidthBridge, which has a bug that drops response data for
    // sub-128-bit slaves (verified by xsdb PS read timeout + v69 simplified
    // WidthBridge rebuild that didn't fix the symptom).
    DeviceConfig("systolic",     Seq(AddressRange(0x30000000, 0x2000)),   width = 128),   //  8 KB: AXISystolicWrapper
    DeviceConfig("weight_sram",  Seq(AddressRange(0x31000000, 0x10000)),  width = 128), // 64 KB: WeightSramFetcher
    DeviceConfig("ifmap_sram",   Seq(AddressRange(0x32000000, 0x400)),    width = 128),   //  1 KB: IfmapSramFeeder
    DeviceConfig("output_sram",  Seq(AddressRange(0x33000000, 0x1000)),   width = 128)
    )

    // A map defining which hosts are allowed to connect to which devices.
    def connections(enableTestHarness: Boolean): Map[String, Seq[String]] = {
    val baseConnections = Map(
      "lpu_core" -> Seq("sram", "uart1", "lpu_device", "rom", "uart0", "ddr_ctrl", "ddr_mem", "ddr4", "spi_master", "gpio", "i2c_master", "dma", "spi_master_flash", "systolic", "weight_sram", "ifmap_sram", "output_sram", "clint", "plic", "clk_table"),
      "spi2tlul" -> Seq("lpu_device", "sram", "ddr_ctrl", "ddr_mem", "ddr4"),
      "dma" -> Seq("sram", "lpu_device", "rom", "ddr_ctrl", "ddr_mem", "ddr4", "spi_master", "gpio", "i2c_master", "uart0", "uart1", "spi_master_flash", "clint", "plic", "systolic", "weight_sram", "ifmap_sram", "output_sram", "clk_table"),
      "autoboot" -> Seq("lpu_device"),
      "debug_host" -> Seq("sram", "lpu_device", "rom", "ddr_ctrl", "ddr_mem", "ddr4", "systolic", "weight_sram", "ifmap_sram", "output_sram", "clk_table"),
      "fsa_sram" -> Seq("sram")
    )


    if (enableTestHarness) {
      baseConnections + ("test_host_32" -> Seq("rom", "sram", "uart0", "lpu_device", "ddr_ctrl", "ddr_mem", "spi_master", "gpio", "i2c_master", "dma", "spi_master_flash", "clint", "plic", "clk_table"))
    } else {
      baseConnections
    }
  }
}

/**
 * A standalone validator for the CrossbarConfig.
 *
 * This object can be run to check for configuration errors, such as overlapping
 * address ranges between devices.
 */
object CrossbarConfigValidator extends App {
  val devices = CrossbarConfig().devices

  println("Running CrossbarConfig validation...")

  // Check for address range collisions
  for (i <- devices.indices) {
    for (j <- i + 1 until devices.length) {
      val dev1 = devices(i)
      val dev2 = devices(j)

      for (range1 <- dev1.addr) {
        for (range2 <- dev2.addr) {
          val start1 = range1.base
          val end1 = range1.base + range1.size
          val start2 = range2.base
          val end2 = range2.base + range2.size

          // Check for overlap: max(start1, start2) < min(end1, end2)
          val overlap = (start1 < end2) && (start2 < end1)

          if (overlap) {
            val errorMsg =
              s"""
                 |FATAL: Address range collision detected!
                 |  Device 1: ${dev1.name} -> Range [0x${start1.toString(16)}, 0x${(end1 - 1).toString(16)}]
                 |  Device 2: ${dev2.name} -> Range [0x${start2.toString(16)}, 0x${(end2 - 1).toString(16)}]
               """
            System.err.println(errorMsg)
            throw new Exception("Crossbar configuration validation failed.")
          }
        }
      }
    }
  }

  println("Validation successful: No address range collisions found.")

  def printConfig(enableTestHarness: Boolean): Unit = {
    println(s"\n--- Crossbar Configuration (TestHarness: $enableTestHarness) ---")
    println("Hosts:")
    CrossbarConfig().hosts(enableTestHarness).foreach(h => println(s"  - ${h.name}"))

    println("\nDevices:")
    CrossbarConfig().devices.foreach {
      d =>
        println(s"  - ${d.name} (${d.clockDomain} clock domain)")
        d.addr.foreach {
          a =>
            println(f"    - 0x${a.base}%08x - 0x${a.base + a.size - 1}%08x (Size: ${a.size / 1024}kB)")
        }
    }

    println("\nConnections:")
    CrossbarConfig().connections(enableTestHarness).foreach {
      case (host, devices) =>
        println(s"  - ${host} -> [${devices.mkString(", ")}]")
    }
    println("\n--------------------------")
  }

  printConfig(false)
  printConfig(true)
}
