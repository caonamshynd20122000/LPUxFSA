# ZCU102 FPGA Bringup Tutorial

**Target board:** Xilinx ZCU102 (Zynq UltraScale+ MPSoC xczu9eg-ffvb1156-2-e)
**Toolchain:** Vivado 2024.2 + xsdb (system debugger)
**Audience:** Engineers bringing up a fresh bitstream on real hardware after a Vivado build

This tutorial walks through the end-to-end flow: program bitstream → initialize PS → load bare-metal payload → run + observe → recover when things wedge. The same patterns work for any LPU bitstream (`build_v44.tcl` onwards).

## Table of contents

1. [Prerequisites](#prerequisites)
2. [Hardware overview — what each switch / port does](#hardware-overview)
3. [GUI workflow (Vivado Hardware Manager)](#gui-workflow-vivado-hardware-manager) — start here if you prefer click-through
4. [Anatomy of a bringup script (8-step pattern)](#anatomy-of-a-bringup-script)
5. [Step-by-step: program + bringup a bitstream](#step-by-step-program--bringup)
6. [Loading + running a bare-metal binary](#loading--running-a-bare-metal-binary)
7. [Capturing waveforms with the ILA](#capturing-waveforms-with-the-ila)
8. [UART monitoring via CP2108](#uart-monitoring-via-cp2108)
9. [Troubleshooting](#troubleshooting)
10. [Cookbook — common recipes](#cookbook)

---

## Prerequisites

### Hardware

- ZCU102 board with onboard FT4232HL USB-JTAG + Silicon Labs CP2108 USB-UART
- 12V power brick (verify before any session — PSU on/off behavior depends on it being plugged in)
- Two USB cables: one to the JTAG port (J2), one to the UART port (J83)
- Boot mode switches set to **JTAG** (SW6 dipswitches all OFF for JTAG-only mode)

### Software

```
Vivado 2024.2 installed at /tools/Xilinx/Vivado/2024.2/
```

Tools you'll use:

| Tool | Path | Purpose |
|---|---|---|
| `xsdb` | `/tools/Xilinx/Vivado/2024.2/bin/xsdb` | System debugger — `fpga -file`, `mrd`, `mwr`, `dow`, `targets` |
| `vivado -mode batch` | `/tools/Xilinx/Vivado/2024.2/bin/vivado` | HW Manager — ILA commands (`get_hw_ilas`, `run_hw_ila`) |
| `hw_server` | `/tools/Xilinx/Vivado/2024.2/bin/hw_server` | JTAG TCF server (auto-launched by xsdb) |

Always source the Vivado environment before launching `hw_server` directly:

```bash
source /tools/Xilinx/Vivado/2024.2/settings64.sh
```

Without this, `hw_server` fails to load `libxftdi.so` and the JTAG chain doesn't enumerate.

### Repository artifacts you need

For a typical bringup session, gather:

- **Bitstream:** `lpu_zcu102_v<N>.bit` (built by `fpga/scripts/build_v<N>.tcl`)
- **Debug probes:** `lpu_zcu102_v<N>.ltx` (built alongside the bitstream when ILA is in the design)
- **Bringup script:** `fpga/scripts/por_bringup_zcu102_v<N>.tcl`
- **Payload runner:** `fpga/scripts/fpga_run_v<N>.tcl`
- **Bare-metal binary:** any `.bin` file built via `bazel build //sw/systolic:<target>`

---

## Hardware overview

### ZCU102 switches you'll use

| Switch | Label | Function | Used for |
|---|---|---|---|
| **SW6** | Boot mode | Sets JTAG/QSPI/SD boot | Set to JTAG (all OFF) at session start |
| **SW1** | Power button (latching) | Master power | Avoid; use 12V brick disconnect for full power cycle |
| **SW4** | PS-SRST | Soft PS reset | Part of DAP wedge recovery |
| **SW7** | SYSCTLR RST | System controller reset | Part of DAP wedge recovery |
| **SW9** | PROG_B | Force PL reconfig | Part of DAP wedge recovery |
| **SW11** | DONE LED | (Indicator only) | Green = bitstream loaded |

**DAP wedge recovery combo: press SW9 + SW4 + SW7 together** — clears the `0x30000021` AXI AP transaction error without a wall power cycle. Documented in detail under [Troubleshooting](#troubleshooting).

### USB ports

- **J2 (USB-JTAG, micro-USB):** programs the FPGA, hosts xsdb debug
- **J83 (USB-UART, micro-USB):** carries 4 UART channels via CP2108 (Silicon Labs IF0–IF3)
  - On LPU: PL UART output typically lands on CP2108 **IF2**

### LEDs to watch

- **DS25 (DONE):** green = bitstream loaded successfully
- **DS3 (PS_DONE):** green = PSU init complete (after `psu_init`)
- **DS40 (INIT_B):** error if red after bitstream load (config rejected)

---

## GUI workflow (Vivado Hardware Manager)

If you prefer Vivado's GUI to the scripted xsdb flow, here's the equivalent click-through. Useful for ad-hoc debugging, ILA waveform exploration, and one-off bringups. **For repeatable production flows, prefer the scripted approach** in the next section.

### Prerequisites for GUI access

If you're on a remote workstation:

| Setup | Command |
|---|---|
| Local X server (Linux desktop) | `vivado &` |
| SSH with X forwarding | `ssh -Y user@host` then `vivado &` |
| VNC server on the workstation | Connect VNC, then `vivado &` in the remote desktop |
| Windows + WSL | Use VcXsrv or X410, set `DISPLAY=...`, then `vivado &` |

The HW Manager GUI works with the same `hw_server` instance an xsdb session uses, so you can mix-and-match (e.g., bringup via xsdb, ILA exploration via GUI).

### Step 1: Launch Vivado and open Hardware Manager

```bash
source /tools/Xilinx/Vivado/2024.2/settings64.sh
vivado &
```

In the Vivado welcome screen:

1. Click **"Open Hardware Manager"** under the "Tasks" panel
   (or: Top menu → **Flow → Open Hardware Manager**)
2. A new window opens with "No hardware target is open" message

### Step 2: Connect to hw_server

In the Hardware Manager window:

1. Click the green link **"Open target"** (or top menu: **Tools → Auto Connect**)
2. Auto Connect will find the local `hw_server` running on `localhost:3121`
3. The "Hardware" tree on the left populates with:
   ```
   localhost (1)
     xilinx_tcf/Digilent/210308ABA281  (or similar JTAG cable ID)
       xczu9_0  (1)
         XADC (System Monitor)
   ```

If the tree is empty: `hw_server` isn't running or the JTAG cable isn't enumerated. See [Troubleshooting → Empty JTAG chain](#empty-jtag-chain-hw_server-shows-no-targets).

### Step 3: Program the bitstream

1. Right-click **`xczu9_0`** in the Hardware tree → **"Program Device..."**
2. In the dialog:
   - **Bitstream file:** browse to `lpu_zcu102_v<N>.bit`
   - **Debug probes file:** browse to `lpu_zcu102_v<N>.ltx` (this enables the ILA)
3. Click **"Program"**
4. Wait ~5–10 seconds. The DONE LED (DS25) on the board turns green when done.

After programming, the Hardware tree shows additional children under `xczu9_0`:
```
xczu9_0  (1)
  PS TAP
  PL
    hw_axi_1  (if AXI debug bridge is in design)
    hw_ila_1  ← your ILA
    Debug Hub
  XADC
```

If you see `hw_ila_1`, **the ILA is reachable** — you can capture waveforms without doing any of the PS-side bringup yet (skip ahead to "ILA capture via GUI" below if that's what you want).

### Step 4: Initialize the PS (via XSDB console embedded in Vivado)

Vivado's HW Manager doesn't have a native "Run psu_init" button. You need the **XSCT console**, which Vivado launches as a separate window:

1. Top menu → **Window → Show Tcl Console** (or use the bottom Tcl Console panel — both work)
2. In the Tcl Console, manually invoke `xsdb`-equivalent commands:

```tcl
# These are the same commands the scripted bringup runs.
# Run them in order in the Tcl Console:

connect
configparams force-mem-access 1
after 6000

# Reset DAP
targets -set -nocase -filter {name =~ "*DAP*"}
rst -dap
after 2000

# Verify PSU is accessible
targets -set -nocase -filter {name =~ "PSU"}
mrd -value -force 0xFF5E0024
# Should return something like 0x7E5DCC6C

# Run psu_init (path varies per build)
source ./vivado_v<N>/lpu_v<N>.gen/sources_1/bd/zynq_ps_subsystem/ip/zynq_ps_subsystem_zynq_ultra_ps_e_0_0/psu_init.tcl
psu_init

# Release PS-PL isolation
psu_ps_pl_isolation_removal
psu_ps_pl_reset_config

# Park APU cores at known address (optional but recommended)
mwr 0xFFFF0000 0x14000000
targets -set -nocase -filter {name =~ "Cortex-A53 #0"}
rst -processor -clear-registers
rwr pc 0xFFFF0000
con
after 300
stop

# Lock NPU in soft-reset
targets -set -nocase -filter {name =~ "PSU"}
mwr -force 0x400200000 0x1
```

Each command prints output in the console. If any returns "AXI AP transaction error" → DAP has wedged, recover via SW9+SW4+SW7 (see Troubleshooting) and restart from `connect`.

**Tip:** Save the working command sequence to a `.tcl` file and `source` it next time, e.g.:

```tcl
source ~/my_bringup.tcl
```

This converges to the scripted workflow without losing the GUI for ILA work.

### Step 5: Load a bare-metal binary (via Tcl Console)

```tcl
# Load the .bin to NPU ITCM (PS view: 0x400000000)
dow -data /path/to/your_binary.bin 0x400000000

# Pulse reset to start the NPU CPU
mwr -force 0x400200000 1
after 100
mwr -force 0x400200000 0
```

The NPU is now running your code.

### Step 6: ILA capture via GUI

The most useful GUI feature is the ILA waveform view. After `hw_ila_1` appears in the Hardware tree:

1. **Click `hw_ila_1` in the Hardware tree.** This opens the **Waveform** view (large panel on the right) and the **Trigger Setup** panel (bottom-left).

2. **Add probes to the waveform** (if not already present):
   - Top menu → **Waveform → Add Probes...** OR drag probes from the "Hardware" tree's `hw_ila_1` children into the Waveform area
   - Each probe shows as a row in the Waveform view

3. **Configure the trigger** in the Trigger Setup panel:
   - Click the **`+`** button to add a trigger condition
   - Select a probe (e.g., `dma/status_done`)
   - Set the comparison: dropdown shows `==`, `!=`, etc. with a value field
   - For "always trigger" (capture current state regardless): set comparison to `==` and value to `X` (don't care)

4. **Set capture controls** in the same panel:
   - **Data Depth:** typically 1024 (max depends on synth-time `C_DATA_DEPTH`)
   - **Trigger Position:** 0 = trigger fires at sample 0 (all post-trigger); 256 = 256 pre-trigger samples + 768 post-trigger; 1023 = all pre-trigger
   - **Window:** usually leave at 1 (single capture window)

5. **Arm the ILA:** click the blue **"Run trigger"** button (▶ in the Hardware tree toolbar, or in the Waveform view's top-right). The ILA core's icon shows "Waiting for trigger".

6. **Trigger your event** — kick a canary, run a test, etc. As soon as the trigger condition is hit, the Waveform view auto-populates with the captured data.

7. **Inspect the waveform:**
   - Zoom: scroll wheel + Ctrl, or use the magnifier icons
   - Add markers: right-click a sample → "Add Marker"
   - Search for a value: right-click probe → "Search" → enter value
   - Export to CSV: top menu → **Waveform → Export... → CSV**

8. **Force trigger** (to inspect current live state when no trigger condition matches): right-click `hw_ila_1` → **"Run Trigger Immediate"**. Fills the buffer right away.

### Step 7: GUI shortcuts for common workflows

| Goal | GUI path |
|---|---|
| Re-program with new bitstream | Right-click `xczu9_0` → **Program Device...** (no need to close anything) |
| Refresh device (after manual external state change) | Right-click `xczu9_0` → **Refresh Device** |
| Disable ILA temporarily (don't capture but keep visible) | Right-click `hw_ila_1` → **Disable** |
| Save current trigger setup | Top menu → **File → Save Waveform Configuration As...** (writes `.wcfg`) |
| Re-load a saved trigger setup | Top menu → **File → Open Waveform Configuration...** |
| Change number of probes shown | Drag probes into / out of the Waveform area |
| Switch radix (binary/hex/decimal) | Right-click probe → **Radix → Hexadecimal/Binary/...** |
| Save the entire HW Manager session | **File → Save Hardware Project As...** (`.xsa` or `.hw` file) |

### Step 8: Tear down

When done:

1. **File → Close Hardware Target** (releases the JTAG cable; doesn't reset the FPGA)
2. **File → Close Hardware Manager**
3. Optionally exit Vivado

The bitstream remains loaded and the PSU stays initialized until the next power cycle / SW9 / re-program.

### GUI vs scripted — when to use which

| Use the GUI when | Use scripts when |
|---|---|
| First-time bringup of an unfamiliar bitstream | Repeating the same test 10+ times |
| Exploring an unknown ILA waveform | Production CI / automated test |
| Adding markers + zooming around a capture | Capturing on a precise trigger condition you've debugged |
| Teaching someone else the workflow | Headless server / no X-forwarding available |
| Modifying trigger conditions interactively | Multi-step orchestration (bringup → kick → upload → analyze) |

The two are interoperable: you can launch xsdb scripts from a terminal while the Vivado HW Manager GUI is also connected — both attach to the same `hw_server`. Just don't try to run two `program_device` calls simultaneously.

### Common GUI mistakes (and what they look like)

| Symptom in GUI | What went wrong |
|---|---|
| "No hardware target is open" stays after Auto Connect | `hw_server` not running, or USB-JTAG cable not enumerated |
| Right-click → Program Device... is greyed out | No target selected; click on `xczu9_0` first |
| ILA waveform stays empty after "Run trigger" | Trigger condition never matched; force-trigger to confirm ILA is alive |
| `hw_ila_1` doesn't appear in Hardware tree after programming | `.ltx` file not specified when programming, OR bitstream has no `mark_debug` nets |
| "Cannot find debug probes file" warning | `.ltx` was generated separately from `.bit`; specify both in Program Device dialog |
| Tcl Console returns "AXI AP transaction error" mid-session | DAP wedged → SW9+SW4+SW7 to recover, then re-Auto-Connect |

---

## Anatomy of a bringup script

Every `por_bringup_zcu102_v<N>.tcl` follows the same 8-step pattern:

| Step | Purpose | Critical signal |
|---|---|---|
| 1 | `fpga -file <bitstream>.bit` — program the FPGA via JTAG | DS25 (DONE) turns green |
| 2 | `rst -dap` — clear DAP state, retry PSU enumeration | `mrd 0xFF5E0024` returns IOPLL value |
| 3 | `psu_init` — initialize PSU clocks, MIO, DDR controller | PS clocks running |
| 4 | `psu_ps_pl_isolation_removal` + `psu_ps_pl_reset_config` | `pl_resetn0` released |
| 5 | A53 bootloop — park APU cores at known address | A53 stopped at `0xFFFF0000` |
| 6 | GPIO liveness check — read PS GPIO at `0xA0000000` | Gray counter incrementing = PL clock alive |
| 7 | PS DDR4 round-trip — write/readback `0xDEADBEEF` at `0x800000000` | PS DDR4 controller working |
| 8 | Lock NPU core in soft-reset — write `1` to `resetReg @ 0x400200000` | NPU halted, ITCM safe to load |

If any step fails, see [Troubleshooting](#troubleshooting). All 8 steps **MUST PASS** before loading a payload.

---

## Step-by-step: program + bringup

### Setup

```bash
cd /path/to/lpu
# Confirm bitstream + bringup script are in place
ls lpu_zcu102_v<N>.bit fpga/scripts/por_bringup_zcu102_v<N>.tcl
```

### Check DAP state before starting

```bash
/tools/Xilinx/Vivado/2024.2/bin/xsdb -eval 'connect; after 3000; puts [targets]; disconnect; exit'
```

Healthy output:

```
1  PS TAP
   2  PMU
   3  PL
4  PSU
   5  RPU (Reset)
      6  Cortex-R5 #0 (RPU Reset)
   ...
   9  Cortex-A53 #0 (APU Reset)
   ...
```

If you see `DAP (AXI AP transaction error, DAP status 0x30000021)` → board is wedged. Go to [Troubleshooting → DAP wedge](#dap-wedge-0x30000021).

### Run the bringup script

```bash
/tools/Xilinx/Vivado/2024.2/bin/xsdb fpga/scripts/por_bringup_zcu102_v<N>.tcl 2>&1 | tee bringup.log
```

Expected output (truncated):

```
Step 1: Program v<N> bitstream...
  OK

Step 2: Reset sequence (rst -dap only)...
  PSU/LPD accessible on try 1 (IOPLL FRAC_CFG = 0x7E5DCC6C)

Step 3: psu_init...
  Using: vivado_v<N>/.../psu_init.tcl
  psu_init: OK

Step 4: PS-PL isolation removal (enables debug_host_axi + HPC0)...
  OK — pl_resetn0 released; core still in reset (EnableAutoboot=0)

Step 5: A53 bootloop...
  A53 parked at 0xFFFF0000

Step 6: Liveness check (GPIO at 0xA0000000)...
  bit[0]=io_halted  bit[1]=io_fault  bits[28:2]=count_diag_gray
    t+0ms: gpio=0x0B...  halted=1  fault=0
    t+250ms: gpio=0x18...  halted=0  fault=0
    t+500ms: gpio=0x1A...  halted=0  fault=0   ← Gray counter advancing = PL clock alive
    t+750ms: gpio=0x1D...  halted=0  fault=0

Step 7: PS DDR4 HIGH sanity check (write/readback @ PS 0x800000000)...
  OK — PS DDR4 HIGH readback matches (0xDEADBEEF)

Step 8: Lock NPU core in soft-reset (write resetReg <- 0x1)...
  OK - core halted, ITCM safe from corruption

=== v<N> Bringup complete ===
```

### What each step is actually doing

**Step 1: `fpga -file ./lpu_zcu102_v<N>.bit`**
Sends the bitstream to the FPGA configuration controller via JTAG. Takes 5–15 seconds. DONE LED turns green when complete.

**Step 2: `rst -dap`**
The DAP (Debug Access Port) is ARM CoreSight's gateway to the PS. A fresh DAP needs a reset before it can enumerate PSU/APU/RPU targets.

**Step 3: `psu_init`**
This is the auto-generated init script from Vivado's PS configuration. It:
- Programs the PLLs (DDR PLL, IO PLL, etc.)
- Configures MIO multiplexing
- Calibrates the PS DDR4 controller
- Sets up clocks and resets for FPD/LPD/PMC

Without this, PS DDR4 reads/writes fail and PL clocks stay at 0 Hz.

**Step 4: `psu_ps_pl_isolation_removal` + `psu_ps_pl_reset_config`**
By default after bitstream load, the PS-PL boundary is isolated and PL is held in reset. These calls release isolation so PS can master PL transactions via `debug_host_axi` (PS 0x4_0000_0000 → NPU 0x0).

**Step 5–6: A53 bootloop + GPIO heartbeat**
A53 cores are parked at a known instruction (typically `b .` self-loop at `0xFFFF0000`). GPIO heartbeat is a Gray-coded counter in PL fabric, clocked by `pl_clk0` — if it advances, the PL clock domain is alive.

**Step 7: PS DDR4 round-trip**
Writes `0xDEADBEEF` to PS DDR4 at `0x800000000`, reads it back. Confirms PS DDR4 is calibrated and accessible from DAP. This is also useful for later: if the NPU's bridge maps to HPC0_DDR_HIGH (offset 0x8_0000_0000), the same `0xDEADBEEF` will be visible to NPU DMA reads.

**Step 8: Lock NPU in reset**
Writes `1` to the NPU's reset register (NPU address `0x00200000`, PS view `0x400200000` via `debug_host_axi`). This keeps the NPU CPU halted so we can safely load the ITCM payload without races.

---

## Loading + running a bare-metal binary

After bringup, the FPGA is configured but the NPU CPU is halted. Two more steps:

### Step A: Load the .bin into ITCM

```bash
DIAG=$(find /data/claude-workspace/sonlm6/cache/bazel -name "<binary>.bin" -not -path "*sandbox*" | head -1)
echo "Loading: $DIAG"

/tools/Xilinx/Vivado/2024.2/bin/xsdb fpga/scripts/fpga_run_v<N>.tcl $DIAG
```

The `fpga_run_v<N>.tcl` script:
1. `dow -data $DIAG 0x400000000` — load bytes to NPU `0x0` (ITCM via `debug_host_axi`)
2. `mwr 0x400200000 1` — assert NPU reset (already was 1, but ensures cg released)
3. `after 100`
4. `mwr 0x400200000 0` — release NPU reset → CPU starts executing from `0x10000000` (ROM) or `0x0` (ITCM) depending on `BootAddr` parameter

The NPU is now running your code.

### Step B: Observe outcome

There are three places to look:

1. **DTCM markers** (xsdb `mrd`) — your code writes diagnostic markers like `0xD7000001..0xD7000009` to known DTCM addresses
2. **UART output** (CP2108 IF2) — `printf` lands here
3. **ILA waveform** (Vivado HW Manager) — if your bitstream has an ILA core

### Reading DTCM markers via xsdb

NPU addresses get mapped to PS addresses by adding `0x4_0000_0000`:

| NPU view | PS view |
|---|---|
| `0x00000000` (ITCM) | `0x400000000` |
| `0x00100000` (DTCM) | `0x400100000` |
| `0x20000000` (SRAM) | `0x420000000` |
| `0x40050000` (DMA CSRs) | `0x440050000` |
| `0xC0000000` (DDR4) | `0x4C0000000` |

Example: read 8 DTCM markers
```bash
/tools/Xilinx/Vivado/2024.2/bin/xsdb -eval '
connect
configparams force-mem-access 1
after 500
targets -set -nocase -filter {name =~ "PSU"}
foreach addr {0x4001001A0 0x4001001A4 0x4001001A8 0x4001001AC
              0x4001001B0 0x4001001B4 0x4001001B8 0x4001001BC} {
  set v [mrd -value -force $addr]
  puts [format "  %s = 0x%08X" $addr $v]
}
disconnect; exit'
```

---

## Capturing waveforms with the ILA

If your bitstream was built with `(* mark_debug = "true" *)` signals (auto-inserted ILA via post-synth hook), you have a `.ltx` probes file alongside the `.bit`.

**Important:** xsdb does NOT have HW Manager commands. ILA work requires `vivado -mode batch`.

### Arm the ILA before kicking your binary

```bash
source /tools/Xilinx/Vivado/2024.2/settings64.sh

cat > /tmp/arm_ila.tcl <<'EOF'
open_hw_manager
connect_hw_server -url localhost:3121
current_hw_target [lindex [get_hw_targets] 0]
open_hw_target
set hw_dev [current_hw_device]
set_property PROBES.FILE ./lpu_zcu102_v<N>.ltx $hw_dev
refresh_hw_device $hw_dev

# List probes
set ila [lindex [get_hw_ilas] 0]
foreach p [get_hw_probes -of_objects $ila] {
    puts "  $p (w=[get_property WIDTH $p])"
}

# Set trigger: e.g., on a "done" signal rising
set p_done [get_hw_probes "<probe_path>/<signal_name>"]
set_property TRIGGER_COMPARE_VALUE eq1'b1 $p_done

set_property CONTROL.DATA_DEPTH 1024 $ila
set_property CONTROL.TRIGGER_POSITION 256 $ila

run_hw_ila $ila
puts "ILA armed @ [clock format [clock seconds]]"
disconnect_hw_server
exit
EOF

vivado -mode batch -nojournal -nolog -source /tmp/arm_ila.tcl
```

### Trigger compare syntax (Verilog literal)

| Compare | Match |
|---|---|
| `eq1'b1` | 1-bit signal == 1 |
| `eq1'b0` | 1-bit signal == 0 |
| `eq1'bX` | 1-bit don't-care (always triggers — useful for "capture current state") |
| `eq3'b001` | 3-bit signal == 1 |
| `eq3'bXXX` | 3-bit don't-care |
| `eq32'hDEADBEEF` | 32-bit signal == 0xDEADBEEF |

### After your code runs, upload the waveform

```bash
cat > /tmp/upload_ila.tcl <<'EOF'
open_hw_manager
connect_hw_server -url localhost:3121
current_hw_target [lindex [get_hw_targets] 0]
open_hw_target
set hw_dev [current_hw_device]
set_property PROBES.FILE ./lpu_zcu102_v<N>.ltx $hw_dev
refresh_hw_device $hw_dev
set ila [lindex [get_hw_ilas] 0]

if {![catch {upload_hw_ila_data $ila} ud]} {
    write_hw_ila_data -force ./capture.csv [current_hw_ila_data]
    puts "WROTE capture.csv"
} else {
    puts "Upload failed: $ud"
}
disconnect_hw_server
exit
EOF

vivado -mode batch -nojournal -nolog -source /tmp/upload_ila.tcl
```

### The `.csv` is actually a ZIP — extract before reading

```bash
unzip -o capture.csv -d /tmp/cap/
wc -l /tmp/cap/waveform.csv
# 1026 lines = 1024 samples + 2 header rows (full capture)
# 2 lines = headers only, trigger never fired
head /tmp/cap/waveform.csv
```

**Critical gotcha:** `upload_hw_ila_data` returns success EVEN IF the trigger never fired — the file gets written with just 2 header lines and no samples. Always check `wc -l waveform.csv`. A successful upload with 0 samples is itself useful diagnostic information ("the event you triggered on never happened").

### Don't-care trigger pattern (capture current state)

If you want to snap the live FPGA state at the current moment, regardless of any specific event:

```tcl
set p [get_hw_probes "<some_probe>"]
set_property TRIGGER_COMPARE_VALUE eqN'bX...X $p   ;# N = probe width, all X = don't care
set_property CONTROL.TRIGGER_POSITION 0 $ila
run_hw_ila $ila
after 2000   ;# wait for the ILA to fill its buffer once
upload_hw_ila_data $ila
```

This is the "what is the FPGA doing right now?" query.

---

## UART monitoring via CP2108

The PL UART output goes to CP2108 IF2. The /dev/ttyUSB* permissions are typically restrictive (mode 000 in containers), but you can read directly via `libusb` against `/dev/bus/usb`.

### Quick CP2108 IF2 sniffer (Python + libusb)

```python
import usb.core
import usb.util

# CP2108: VID 10c4, PID ea71
dev = usb.core.find(idVendor=0x10c4, idProduct=0xea71)
if dev is None: raise SystemExit("CP2108 not found")

dev.set_configuration()
intf = 2  # IF2 = PL UART
usb.util.claim_interface(dev, intf)

# CP210x ctrl setup: enable IFC, set baud to 115200
dev.ctrl_transfer(0x41, 0x00, 0x0001, intf, b'')  # IFC_ENABLE
dev.ctrl_transfer(0x41, 0x1e, 0, intf, b'\x00\xc2\x01\x00')  # 115200 baud LE

ep_in = 0x83  # IF2 IN endpoint (varies; check lsusb -v)
while True:
    try:
        data = dev.read(ep_in, 256, timeout=1000)
        if data:
            print(data.tobytes().decode(errors='replace'), end='', flush=True)
    except usb.core.USBError:
        pass
```

For more detail see `~/.claude/skills/learned/zcu102-cp2108-libusb-bypass.md` (if available).

---

## Troubleshooting

### DAP wedge (`0x30000021`)

**Symptom:**
```
5  DAP (AXI AP transaction error, DAP status 0x30000021)
```
`mrd` of any PS address times out. `rst -dap` returns OK but the wedge persists.

**Root cause:**
An AXI master in PL issued a transaction that the PS-side fabric (HPC0/HP0/SmartConnect) never completed. The DAP times out and locks itself in error state. The state survives `rst -dap`, `rst -system`, `hw_server` restart, and even SW9 (PROG_B) alone.

**Recovery (in order of disruption):**

1. **SW9 + SW4 + SW7 simultaneously** (~3 seconds, no power cycle, JTAG remains connected). This is the canonical fix on ZCU102:
   - SW9 = PROG_B (clears PL config)
   - SW4 = PS-SRST (PS soft reset)
   - SW7 = SYSCTLR RST (system controller reset)
   - All three together clear HPC0/SmartConnect in-flight state.

2. **Wall power cycle** (12V brick disconnect, 10s wait, reconnect). Guaranteed clean state. Loses JTAG enumeration briefly.

Verify recovery:
```bash
/tools/Xilinx/Vivado/2024.2/bin/xsdb -eval 'connect; after 3000; puts [targets]; disconnect; exit'
```
Should show `PSU` selectable (no `0x30000021`).

### Empty JTAG chain (`hw_server` shows no targets)

**Symptom:** `targets` returns empty or only `PS TAP` visible.

**Likely causes:**

1. **`libxftdi.so` not loaded** — `hw_server` was launched without Vivado env. Fix:
   ```bash
   pkill -9 hw_server
   source /tools/Xilinx/Vivado/2024.2/settings64.sh
   nohup hw_server -d -L /tmp/hw_server.log &
   ```

2. **USB-JTAG cable not enumerated** — check `lsusb`:
   ```bash
   lsusb | grep -iE "ftdi|0403:6014"
   ```
   If absent, replug the J2 micro-USB cable. If still absent, the FPGA may have rebooted in a state where the FTDI bridge isn't responding — power cycle.

3. **rst -srst CBR deadlock** — if you accidentally ran `rst -srst`, the PS TAP enters CBR (Chain Break Recovery) mode and corrupts the entire chain. **Only a wall power cycle recovers.** Never use `rst -srst` for routine resets; prefer `rst -dap`.

### Step 1 (`fpga -file`) fails

```
Step 1: Program v<N> bitstream...
  FAILED: no targets found with "name =~ "PL""
```

**Causes:**
- Empty JTAG chain (see above)
- Bitstream file not in cwd (the script uses a relative path `./lpu_zcu102_v<N>.bit`)
- DONE LED doesn't turn green → corrupt bitstream or PL config rejected

### Step 3 (`psu_init`) fails

```
Step 3: psu_init...
  psu_init error (may be non-fatal): ...
```

**Causes:**
- Wrong `psu_init.tcl` path in the bringup script — verify it points to `vivado_v<N>/lpu_v<N>.gen/sources_1/bd/zynq_ps_subsystem/ip/zynq_ps_subsystem_zynq_ultra_ps_e_0_0/psu_init.tcl`
- PS already initialized — usually non-fatal, can continue

### Step 6 (GPIO heartbeat) shows static value

If the Gray counter doesn't advance, `pl_clk0` is dead. Means:
- PSU init didn't complete properly
- Or you forgot Step 4 (isolation removal)
- Or the FCLK0 output isn't wired in the BD

Without `pl_clk0`, the ILA can't capture (sampling clock is dead).

### Step 7 (PS DDR4) fails

```
Step 7: PS DDR4 HIGH access FAILED: Memory read error at 0x800000000. AP transaction timeout
```

Possible causes (in order of likelihood):
- Step 3 didn't actually run psu_init (re-check Step 3 output)
- DDR controller calibration failed (rare, usually a hardware issue)
- DAP got wedged between steps (back to DAP recovery)

### Step 8 (NPU resetReg write) fails

```
Step 8: ... resetReg <- 0x1
  WARN: failed to assert resetReg: AXI AP transaction error, DAP status 0x30000021
```

This means the `debug_host_axi` path is hitting a wedged PS-PL bridge. Recover the DAP and retry from Step 1.

### Routing congestion during build (`route_design failed`)

**Symptom in v<N>_stdout.log:**
```
ERROR: [Route 35-3] Design is not routable as its global congestion level is 6.
```

**Fix strategies (in order of escalation):**

1. **Reduce ILA probe count** — 22 probes ≈ failure threshold; 6 probes typically routes
2. **Change place directive** to `AltSpreadLogic_high` (more aggressive cell spreading)
3. **Change route directive** to `AlternateCLBRouting`
4. **Drop clock frequency** in `set_property generic "ClockFrequencyMhz=50"` from 100 → 50

Avoid the typo `Congestion_SpreadLogic_high` — that directive name does NOT exist in Vivado 2024.2.

### Vivado HW Manager API gotchas

These are not bugs in your code; they're idiosyncrasies of the Xilinx tooling:

| Gotcha | Workaround |
|---|---|
| `xsdb` doesn't have `open_hw_manager`/`get_hw_ilas` | Use `vivado -mode batch` for ILA work |
| Probe width property is `WIDTH`, not `PORT.WIDTH` | `get_property WIDTH $probe` |
| `CORE_STATUS` / `CONTROL.STATUS` don't exist on `hw_ila` | Skip status reads; check `upload_hw_ila_data` return |
| `wait_on_hw_ila` has no `-timeout_in_sec` | Block forever; use don't-care trigger to fire immediately |
| Trigger compare needs apostrophe | `eq3'bXXX` ✓, `eqXXX` ✗ |
| `write_hw_ila_data` writes a ZIP despite `.csv` extension | `unzip -o capture.csv -d /tmp/cap/` |
| `upload_hw_ila_data` returns OK without trigger fire | Always `wc -l waveform.csv` to verify |
| Bus probes split into `_N` entries | E.g., 16-bit probe splits into `_1[0:0]`, `_2[15:10]`, `[9:1]` chunks |

---

## Cookbook

### Recipe: full bringup + canary test (one-shot)

```bash
#!/bin/bash
set -euo pipefail
cd /path/to/lpu

V=101  # current bitstream version (source <vivado>/settings64.sh so xsdb is on PATH)
# Build + locate a payload .bin (here: the single-token golden firmware):
bazel build //sw/systolic:gpt2_inference_hardware_int_fpga
DIAG=$(bazel cquery --output=files //sw/systolic:gpt2_inference_hardware_int_fpga 2>/dev/null | grep '\.bin$')

# Step 0: DAP check
xsdb -eval 'connect; after 3000; puts [targets]; disconnect; exit' 2>&1 | grep -E "PSU|DAP"

# Step 1: bringup
xsdb fpga/scripts/por_bringup_zcu102_v${V}.tcl

# Step 2: kick
xsdb fpga/scripts/fpga_run_read_v${V}.tcl $DIAG

# Step 3: wait, then check status
sleep 8
/tools/Xilinx/Vivado/2024.2/bin/xsdb -eval "
connect; configparams force-mem-access 1; after 500
targets -set -nocase -filter {name =~ \"PSU\"}
puts \"status_local = 0x[format %08X [mrd -value -force 0x4001001B8]]\"
disconnect; exit"
```

### Recipe: capture ILA waveform with always-true trigger

```bash
source /tools/Xilinx/Vivado/2024.2/settings64.sh

cat > /tmp/snap.tcl <<'EOF'
open_hw_manager
connect_hw_server -url localhost:3121
current_hw_target [lindex [get_hw_targets] 0]
open_hw_target
set_property PROBES.FILE ./lpu_zcu102_vN.ltx [current_hw_device]
refresh_hw_device [current_hw_device]
set ila [lindex [get_hw_ilas] 0]
# Use don't-care on a known probe to trigger immediately
set p [lindex [get_hw_probes -of_objects $ila] 0]
set w [get_property WIDTH $p]
set xs ""; for {set i 0} {$i < $w} {incr i} { append xs "X" }
set_property TRIGGER_COMPARE_VALUE "eq${w}'b${xs}" $p
set_property CONTROL.TRIGGER_POSITION 0 $ila
run_hw_ila $ila
after 2000
upload_hw_ila_data $ila
write_hw_ila_data -force ./snap.csv [current_hw_ila_data]
disconnect_hw_server
exit
EOF
vivado -mode batch -nojournal -nolog -source /tmp/snap.tcl
unzip -o snap.csv -d /tmp/snap/
head /tmp/snap/waveform.csv
```

### Recipe: load a fresh payload after a previous run wedged the bridge

If the previous canary wedged the bridge (e.g., DMA-from-DDR4 stuck), you need to:

1. Recover DAP: SW9 + SW4 + SW7
2. Re-run bringup (programs the bitstream fresh, resets everything)
3. Load new payload via `fpga_run_v<N>.tcl`

The DAP wedge state survives `fpga -file` alone — you MUST press the buttons.

### Recipe: check if DMA actually completed (vs hung)

```bash
/tools/Xilinx/Vivado/2024.2/bin/xsdb -eval '
connect; configparams force-mem-access 1; after 500
targets -set -nocase -filter {name =~ "PSU"}

# DMA STATUS register (NPU 0x40050004 → PS 0x440050004)
set st [mrd -value -force 0x440050004]
puts "DMA_STATUS = 0x[format %08X $st]"

# Bit decode:
# bit 0 = BUSY  (1 = transfer in progress)
# bit 1 = DONE  (1 = transfer completed successfully)
# bit 2 = ERROR (1 = error occurred)
if {[expr $st & 0x02]} { puts "  → DONE bit set ✓" }
if {[expr $st & 0x01]} { puts "  → BUSY (still running or hung)" }
if {[expr $st & 0x04]} { puts "  → ERROR" }

disconnect; exit'
```

### Recipe: tail UART output to a file

```bash
# Using picocom (needs ttyUSB perms; in containers, use libusb instead)
sudo picocom -b 115200 /dev/ttyUSB2 | tee /tmp/uart.log
```

Or via libusb (see UART section above for the Python sniffer).

---

## Anti-patterns — things NOT to do

| Don't | Reason |
|---|---|
| Use `rst -srst` for routine PS resets | Triggers CBR deadlock; only wall power cycle recovers |
| Skip `psu_init` (Step 3) | PL clocks stay at 0 Hz; nothing works |
| Load bare-metal payload before Step 8 | Race: NPU may start executing partial ITCM |
| `cd ${cwd}; git` (use cwd-prefix git commands) | The harness blocks `cd <cwd> &&` patterns; just `git` from existing cwd |
| Trust an `upload_hw_ila_data` success | The success means "uploaded SOMETHING" — could be 0 samples. Always `wc -l waveform.csv` |
| Use SW1 (latching power button) for resets | Behavior depends on board firmware state; less predictable than SW7 |
| Forget the apostrophe in trigger compare values | `eq3'bXXX` ✓ vs `eqXXX` ✗ — Vivado errors with "No apostrophe specified" |

---

## Reference paths (this workstation)

| Item | Path |
|---|---|
| Bazel cache | `/data/claude-workspace/sonlm6/cache/bazel/_bazel_sonlm6/110744f3a9844ad7e5d9f9c5daa3fa1d/execroot/lpu_hw/bazel-out/` |
| Bare-metal binaries | `…/bazel-out/k8-fastbuild-ST-<hash>/bin/sw/systolic/*.bin` |
| Chisel SV | `…/bazel-out/k8-fastbuild/bin/hdl/chisel/src/soc/LPUChiselSubsystemHighmem.sv` |
| Vivado | `/tools/Xilinx/Vivado/2024.2/bin/` |
| xsdb | `/tools/Xilinx/Vivado/2024.2/bin/xsdb` |

---

## Related docs

- `doc/tutorials/cosim_gpt2_tutorial.md` — CPU+RTL cosim (no FPGA needed)

## Learned-skill cross-references (Claude memory)

If you have access to `~/.claude/skills/learned/`:

- `zcu102-sw9-sw4-sw7-clears-hpc0-wedge.md` — DAP wedge recovery
- `zynq-rst-srst-cbr-deadlock.md` — Why never use `rst -srst`
- `vivado-ila-hook-needs-write-checkpoint.md` — Auto-ILA pitfalls
- `vivado-hw-manager-xsdb-gotchas.md` — Full list of API quirks
- `vivado-ila-pl-tap-bypass-dap-wedge.md` — ILA capture when DAP is wedged
- `multi-layer-ila-axi-deadlock-localization.md` — Debug method (probe both ends of a deadlock chain)
- `zcu102-cp2108-libusb-bypass.md` — UART access when `/dev/ttyUSB*` perms are locked
- `bare-metal-wfi-spi-halt-detection.md` — Halt detection patterns
