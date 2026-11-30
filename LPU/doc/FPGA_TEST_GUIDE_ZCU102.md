# LPU GPT-2 124M — ZCU102 FPGA Test Guide

**Purpose:** run the validated GPT-2 124M INT8 inference on a ZCU102 board and verify it.
**Audience:** an engineer with board access who did *not* build the design.
**Pass criterion (headline):** UART prints **`Next Token: 11`** for input token `15496`.

> This guide is **machine-independent**: it uses tools from your `PATH` and a few environment
> variables (set them once in §0.1). No path in any command below is tied to a specific host.

---

## 0. Prerequisites

| Need | How to get it |
|---|---|
| Vivado 2024.2 + xsdb | Install Xilinx Vivado 2024.2; `source <vivado>/settings64.sh` puts `vivado`/`xsdb` on `PATH` |
| Bitstream | `lpu_zcu102_v101.bit` + `.ltx` in the **repo root** — built by `build_v101.tcl` (§0.2) or copied in |
| Weights blob | `gpt2_weights.bin` (≈155.8 MB) — packed by `sw/systolic/pack_gpt2_weights.py`; **not in git** |
| Board | ZCU102 (xczu9eg), USB-JTAG + PL-UART (CP2108) connected |
| Working dir | run **everything from the repo root** — scripts use repo-relative paths + the `bazel-bin`/`bazel-out` symlinks |

### 0.1. Set up for your machine (one time per shell)

```bash
cd <repo-root>                                  # all commands below run from here

# 1. Put Vivado/xsdb on PATH (adjust to your install):
source /tools/Xilinx/Vivado/2024.2/settings64.sh   # -> `vivado`, `xsdb` now on PATH

# 2. Point at your weights blob (see §0.2 to produce it):
export WEIGHTS=$HOME/models/gpt2-124m-quantized/gpt2_weights.bin

# 3. (optional) pyusb for the UART reader — the reader auto-installs hint if missing:
pip3 install --target=/tmp/py-uart pyusb pyserial
```

Everything else (firmware `.bin` paths, Vivado-staged RTL, ROM image) is resolved automatically
from Bazel — you never hardcode a cache path. Verify `bazel`, `vivado`, and `xsdb` resolve:

```bash
command -v bazel vivado xsdb || echo "MISSING a tool — fix PATH before continuing"
```

### 0.2. Build the bitstream + its inputs (skip if the `.bit` is already in the repo root)

`build_v101.tcl` resolves its Bazel inputs from the repo-root `bazel-bin`/`bazel-out` symlinks, so
build them first (from the repo root), then run the (long) Vivado build — it writes
`lpu_zcu102_v101.{bit,ltx,mmi}` into the repo root:

```bash
bazel build //fpga:build_chip_zcu102_bitstream_highmem_rom            # stages upstream RTL ($gs)
bazel build //hdl/chisel/src/soc:lpu_chisel_subsystem_highmem_cc_library_emit_verilog
bazel build //hdl/chisel/src/bus:Axi2TLUL.sv
bazel build //sw/systolic:ddr4_smoke_v84_fpga                        # ROM image
vivado -mode batch -source fpga/scripts/build_v101.tcl               # ~hours; .bit -> repo root
```

> Note: the first Bazel build is used **only to stage the upstream RTL** (`$gs`). It is *expected* to
> stop during synthesis at a `ddr4_npu_axi` block-design port mismatch — the real ZCU102 PS block
> design (with MIG/PL-DDR4) is built by `build_v101.tcl`, not by the vanilla FuseSoC flow. That is
> fine: FuseSoC writes the staged sources **before** synthesis and they persist on disk, so
> `build_v101.tcl` (which builds its own PS+MIG block design) has everything it needs.

**Which bitstream:** use **v101**. Both `v98` and `v101` carry the R1 read-out requant feature the
firmware needs, but v98 ran the requant combinationally (setup WNS = −0.460, marginal on this
~91%-congested device); **v101 adds a 1-stage pipeline register and is the routing-clean build.**

> **Baseline note:** `main` now includes the Google upstream sync (FlashAttention kernel, TlulToSram
> refactor). A v101 rebuilt from current `main` is HW-validated **bit-identical and ~3% faster** (the
> TlulToSram latency win), so the on-disk `lpu_zcu102_v101.bit` may be the post-sync build. The
> repo's `.bazelversion` is **8.6.0**; a Bazel **7.4.1** binary also loads the config — the `gpt2_*`
> builds and `build_v101.tcl` work under either.

> ⚠️ **Bitstreams are NOT in git** (only the build *scripts* are). Confirm `lpu_zcu102_v101.bit`
> and `.ltx` are physically present in the repo root before starting. On a fresh clone, build them
> with the §0.2 sequence (long) or copy them in out-of-band.

### 0.3. Produce `gpt2_weights.bin` from a model (skip if you already have a matched blob)

The weights blob is **not in git**. If you have the validated `gpt2_weights.bin` from a
prior run, skip this. To (re)generate it from a float GPT-2 checkpoint, run the **three**
scripts in order (from the repo root) — `pack_gpt2_weights.py` needs the outputs of both
earlier steps:

```bash
MODEL=/path/to/gpt2-124m                 # local HF checkpoint
QDIR=/path/to/gpt2-124m-quantized        # scratch dir

python3 sw/systolic/quantize_weights.py --model "$MODEL" --output-dir "$QDIR"   # INT8 + manifest.json
python3 sw/ref/collect_calib_scales.py  --model "$MODEL" --token 15496          # calib_scales.json
GPT2_PACK_IN_DIR="$QDIR" GPT2_PACK_OUT_BIN="$QDIR/gpt2_weights.bin" \
GPT2_PACK_OUT_H="sw/systolic/gpt2_weights.h" \
  python3 sw/systolic/pack_gpt2_weights.py                                      # .bin + gpt2_weights.h
```

Then point `$WEIGHTS` at the blob (§0.1): `export WEIGHTS="$QDIR/gpt2_weights.bin"`.

> 🚨 **The `.bin` and `sw/systolic/gpt2_weights.h` are a matched pair — always regenerate
> both together, then rebuild the firmware.** `pack_gpt2_weights.py` writes the header in
> the same pass; it hard-codes each tensor's byte offset (`OFF_*`) and scale (`SCL_*`/per-layer
> `scale_act`) *for that exact `.bin`*. If you swap in a `.bin` packed by a different (e.g.
> custom) script but keep the committed header — or repack without rebuilding the firmware —
> every tensor pointer is wrong and the model emits **degenerate, repeating tokens** (e.g.
> `198, 262, 262, 262` instead of golden `11, …`) from the very first token. After step 3,
> `git diff -- sw/systolic/gpt2_weights.h`; if it changed, rebuild the firmware (§2a) before
> flashing. Full contract + custom-flow caveats: **`doc/Quantization.md` §13**.

---

## 1. One-time per power cycle

### 1a. Board bring-up

```bash
cd <repo-root>
xsdb fpga/scripts/por_bringup_zcu102_v101.tcl
```

This programs `./lpu_zcu102_v101.bit`, resets via `rst -dap`, runs `psu_init`, removes PS↔PL
isolation, **waits for MIG/PL-DDR4 calibration** (v101-specific; `ddr_cal_complete_o` → LED **AJ15**),
parks the A53 in a bootloop, and prints a PL heartbeat (AXI GPIO `0xA0000000`, an advancing Gray
counter = `pl_clk0` alive). All throughput numbers assume **100 MHz**.

### 1b. Load the weights into PL-DDR4

```bash
xsdb fpga/scripts/weight_loader.tcl \
  --bin "$WEIGHTS" \
  --verify boundary
```

- Loads to PS debug-host base **`0x4C0000000`**, which the **NPU sees as `0xC0000000`** (PL-DDR4).
- Transfers in **1 MB chunks** (≈156 chunks, ≈12 min), holds the core in reset (CSR `0x400200000` = `0x3`)
  during load, and drains the DAP every 16 chunks.
- **DDR4 persists across NPU resets — run this once per board power cycle**, not per firmware run.

---

## 2. Per firmware run

### 2a. Build the firmware

```bash
# Single-token inference  (golden: "Next Token: 11")
bazel build //sw/systolic:gpt2_inference_hardware_int_fpga

# Multi-token generation   (needs the R1 bitstream — v98/v101); 44-token KV (INT8)
bazel build //sw/systolic:gpt2_generate_hardware_int_fpga

# 88-token context via INT4 KV cache (2x the INT8 44-token limit, same 1 MB SRAM):
#   gpt2_generate_int4_fpga (1+87) · gpt2_generate_int4_22x66_fpga · gpt2_generate_int4_44x44_fpga
bazel build //sw/systolic:gpt2_generate_int4_fpga
```

Locate the built `.bin` portably (it lands under a host-tool `-ST-` Bazel config, not under
`bazel-bin`, so ask Bazel for the exact path):

```bash
BIN=$(bazel cquery --output=files //sw/systolic:gpt2_inference_hardware_int_fpga 2>/dev/null | grep '\.bin$')
echo "$BIN"   # repo-relative bazel-out/... path; resolves from the repo root
```

### 2b. Load + start the payload

The canonical load-and-run sequence (works for any payload) over debug-host AXI:

| Symbol | Address | Meaning |
|---|---|---|
| `DBG` | `0x400000000` | debug-host base = NPU ITCM `0x0` |
| `CSR` | `0x400200000` | Core CSR (bit0=reset, bit1=clock-gate) |
| `PC`  | `0x400200004` | PC_START |

```tcl
# xsdb
connect; configparams force-mem-access 1
targets -set -nocase -filter {name =~ "PSU"}
mwr 0x400200000 0x00000003 ; after 20   ;# hold reset + clock-gate
mwr 0x400200004 0x00000000              ;# PC_START = 0 (boot ITCM 0x0)
dow -data $BIN 0x400000000              ;# load .bin into ITCM ($BIN from §2a; any payload)
mwr 0x400200000 0x00000001 ; after 20   ;# release clock-gate (still in reset)
mwr 0x400200000 0x00000000 ; after 200  ;# release reset -> run
```

**Convenience script (generate path):** `fpga_run_read_v101.tcl` does load + start + poll + decode and
prints tokens, cycles, tok/s, and the 11 per-phase cycle buckets:

```bash
xsdb fpga/scripts/fpga_run_read_v101.tcl \
  "$(bazel cquery --output=files //sw/systolic:gpt2_generate_hardware_int_fpga 2>/dev/null | grep '\.bin$')"
```

(For **single-token**, use the manual ladder above and read the result via UART or the SRAM mirror —
`fpga_run_read_v101.tcl` polls the *generate* done-marker and would time out on a single-token run.)

### 2c. Capture UART

PL UART is **115200 8N1** on **CP2108 IF2**. The reader finds the CP2108 automatically by USB
VID/PID (`0x10C4`/`0xEA71`) via libusb and detaches the kernel driver itself — **no `/dev/ttyUSB*`
path needed**, so it works regardless of how your host enumerates the device. Start it *before*
releasing reset:

```bash
PYTHONPATH=/tmp/py-uart python3 fpga/sw/cp2108_uart_reader.py /tmp/uart.log
```

> Needs `pyusb` (from §0.1) and USB access to the CP2108 — a udev rule, membership in `plugdev`, or
> `sudo`. If it prints `CP2108 not found`, check the USB-JTAG/UART cable and your USB permissions.

---

## 3. Expected output / pass criteria

### Single-token (`gpt2_inference_hardware_int_fpga`)

Input token is baked in: `15496` ("Hello"). UART:

```
--- LPU GPT-2 124M Hardware Inference ---
Input Token: 15496
Next Token: 11
Perf: ...
```

- **PASS = `Next Token: 11`** (the float-static H3-E golden, bit-exact).
- UART-independent check (if UART is silent): `mrd 0x420050008` → next token (NPU `0x20050008`);
  `0x420050004` steps `0x5A5A0001` → `0x5A5A0002` (main entered → inference done).

### Multi-token (`gpt2_generate_hardware_int_fpga`)

Prompt `15496`, generates 4 tokens. UART:

```
--- LPU GPT-2 124M Autoregressive Generation ---
Prompt tokens: 15496
Generating 4 tokens...
Generated IDs: <id> <id> <id> <id>
DONE
```

- **PASS = clean `DONE` + 4 IDs**; done-marker mirror `mrd 0x420035000` == `0x6E000002`.
- NOTE: the integer multi-token *text* is intentionally degenerate (per-tensor static activation
  quant) — the criterion is a clean end-to-end run, not coherent text. Decode IDs with
  `sw/ref/tokenize.py --decode`.
- **INT4 88-token context** (`gpt2_generate_int4_fpga` and the `_22x66` / `_44x44` variants): same
  `DONE` criterion; the INT4 KV cache is **bit-identical to INT8** on the validated path. Measured
  HW tok/s (v101, 100 MHz): single-token **4.5**, seq_len 44 **3.1**, seq_len 88 INT4 **2.4** (1+87) /
  **1.9** (22+66) / **1.3** (44+44). (Per-output-token rate drops with more prompt = more no-output prefill.)

---

## 4. NPU → PS address map (add `0x4_0000_0000`)

| NPU | PS (debug-host) | What |
|---|---|---|
| `0x00000000` | `0x400000000` | ITCM |
| `0x00100000` | `0x400100000` | DTCM *(do not `mrd` — see §5)* |
| `0x00200000` | `0x400200000` | Core CSR (`+0x4` = PC_START) |
| `0x20000000` | `0x420000000` | SRAM (mirrors: `0x420035000`, `0x420050008`) |
| `0x40050000` | `0x440050000` | DMA CSRs |
| `0xC0000000` | `0x4C0000000` | PL-DDR4 (weights) |

---

## 5. DON'T-DO gotchas (each one wedges the board)

- **Don't `dow -data` more than ~1 MB at once** → stalls the PS DAP to error `0x30000021`. (The
  weight loader already chunks at 1 MB.)
- **Don't `mrd` write-only CSRs, DDR4, or external slaves while a DMA is stuck** → an AXI transaction
  the PS fabric never completes wedges the DAP.
- **Don't `mrd` DTCM** (`0x400100000`) directly — it has wedged the DAP historically. Use UART, the
  SRAM mirrors, GPIO, or ILA. (The firmware mirrors results to SRAM `0x20050000`/`0x20035000` for this.)
- **DMA cannot reach DTCM** — don't relink the firmware to move DMA buffers (descriptor, a_tile,
  c_tile, staging) into DTCM; they must stay in SRAM, or Phase-A weight DMA hangs.
- **On-chip SRAM is 1 MB** (`0x20000000..0x20100000`), not 4 MB — don't grow `KV_CACHE_MAX_SEQ` past
  what fits (a `_Static_assert` guards it).
- **Don't use the `0x800000000` PS-DDR-high alias** for weights — it aliases 16 KiB windows and
  corrupts multi-chunk loads. Use `0x4C0000000` only.
- **Don't write the NPU ROM** (`0x410000000`) — it's `prim_rom_adv`; the write times out. Iterate via
  ITCM (`0x400000000`) + Core CSR only.
- **Don't `rst -srst`** for routine resets — it puts the PS TAP into CBR and corrupts the whole JTAG
  chain; only a wall power cycle recovers. Use `rst -dap`.
- **Don't load a payload before the core is held in reset** (CSR = `0x3`).
- **Safe debug-host apertures:** ITCM, Core CSR, SRAM, DMA CSRs, PL-DDR4 — these are the validated reads.

---

## 6. Board recovery (DAP wedge `0x30000021`)

Symptom: `targets` shows `DAP ... status 0x30000021`; every `mrd` times out; `rst -dap` "succeeds" but
the wedge persists (it survives `rst -dap`, `rst -system`, `hw_server` restart, and `fpga -file`).

1. **Press SW9 + SW4 + SW7 simultaneously for ~3 s** (no power cycle, JTAG stays connected):
   - SW9 = PROG_B · SW4 = PS-SRST · SW7 = SYSCTLR RST.
   - Clears HPC0/SmartConnect in-flight state.
2. **Full power-cycle fallback:** remove the 12 V brick (and USB/JTAG), wait ≥10 s (≥60 s to be safe),
   reconnect. *Required* if you accidentally ran `rst -srst` (CBR deadlock — buttons won't fix it).

Verify, then re-run the full bring-up (§1) before reloading any payload:

```bash
xsdb -eval 'connect; after 3000; puts [targets]; disconnect; exit'
# healthy = PSU selectable, no 0x30000021. Then confirm a safe read:
xsdb -eval 'connect; configparams force-mem-access 1; after 500; \
  targets -set -nocase -filter {name =~ "PSU"}; puts [mrd -force 0xA0000000]; disconnect; exit'
```

---

## 7. Known caveats before you start

- **Use `fpga_run_read_v101.tcl`, not the standalone `fpga_read_v101.tcl`** — the standalone reader has
  a stale mirror base (`0x420006000`) and will read garbage; the firmware mirror is `0x420035000`.
- The weight loader's MIG-failure message still says "Re-run por_bringup_zcu102_v84.tcl" — ignore the
  version; re-run **`por_bringup_zcu102_v101.tcl`**.

---

## Quick path (happy case)

```bash
cd <repo-root>
source /tools/Xilinx/Vivado/2024.2/settings64.sh    # vivado/xsdb on PATH (§0.1)
export WEIGHTS=$HOME/models/gpt2-124m-quantized/gpt2_weights.bin
# once per power cycle:
xsdb fpga/scripts/por_bringup_zcu102_v101.tcl
xsdb fpga/scripts/weight_loader.tcl --bin "$WEIGHTS" --verify boundary
# per run (single-token golden):
bazel build //sw/systolic:gpt2_inference_hardware_int_fpga
BIN=$(bazel cquery --output=files //sw/systolic:gpt2_inference_hardware_int_fpga 2>/dev/null | grep '\.bin$')
PYTHONPATH=/tmp/py-uart python3 fpga/sw/cp2108_uart_reader.py /tmp/uart.log &   # UART first
# then load+start via the §2b ladder with "$BIN"
# EXPECT on UART:  Next Token: 11
```
