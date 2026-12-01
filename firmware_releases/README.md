# Prebuilt Firmware Releases (`ws3` -> `ws2`)

Versioned prebuilt RISC-V firmware binaries (`.bin`, `.elf`, `SHA256SUMS.txt`) built on `ws3` via Bazel (`//sw/systolic:gpt2_mdsl_126_fpga`) for direct `git pull` + `no_prog` deployment on `ws2` (VCU118 `v106` @ 100 MHz).

> Note: Large artifacts (`.bit` bitstreams, INT8 weights `.bin`) remain excluded from Git history; only compact firmware binaries (`~500 KB/version`) are tracked here.

## Versions

| Version | Directory | Target Bitstream | `.bin` Size | `.bin` SHA256 (prefix) | Status / Notes |
|---|---|---|---:|---|---|
| **Wave 2 A3** | `v106_wave2_a3/` | `v106` 100 MHz (`65501f79...`) | 57,572 B | `5dd6a025f973793e...` | Verified silicon baseline (`126/126 PASS`, Prefill `8.960 tok/s`, Decode `4.571 tok/s`, E2E `2.357 out-tok/s`) |
| ~~Wave 2 A3.1 (P1)~~ | `v106_wave2_a31/` | `v106` 100 MHz | 59,636 B | `b68d990a6d5477b8...` | **Superseded / Regressed** — 2-pass FC1 doubled GEMM MMIO push + SRAM reads + GELU cost (slower than A3). Do not use. |
| **Wave 2 A3.2 (Redo P1 — v106 Latest)** | `v106_wave2_a32/` | `v106` 100 MHz (`65501f79...`) | **59,924 B** | **`574afc832be01397...`** | **Recommended for `v106` (100% bit-exact, strictly dominant over A3):** 1-pass FC1 with Future-KV SRAM borrowing (`~82%` FC1_f + `92%` V_f moved DDR4->SRAM, 0 extra GEMM/GELU), 0-ULP DTCM bias-tile hoisting across QKV/OutProj/FC1/FC2 (`-138M` SRAM bias reads, `-233M` FP ops), 1x `SRAM_Q_TILE` zero + 32-bit packed Attn & 4-tok `Vt` flush, dead `pref_zero_pad_ktiled` removed, DTCM `g_res` row 0 (`+0 B` `.bss`, 0 stack spills, 0 RVV, 0 `tanhf`) |
| **v107_wp1 (WP1-ONLY — Option 1 on A3.2)** | `v107_wp1/` | `v107_wp1` 100 MHz (`79f98b65...`) | **57,748 B** | **`dff2c43b5e71191d...`** | **Verified `[Alpha] - Optimus` (`126/126 PASS`, `3.600 out-tok/s`, `WNS +0.023 ns`, `WHS +0.010 ns`, `TIMING-14=0`):** Built on top of Wave 2 A3.2 with `-DFSA_V107_SEQ`, `-DFSA_V330_BATCH_K24=8`, `-DFSA_V330_BATCH_K96=4`. Drives HW K-tile Micro-Sequencer (`0x34..0x48`, 5 CSR writes/batch, `-2,176 B` ITCM vs A3.2) + `Queue16_DMAInstruction`. Startup `SEQ_MAGIC == 0x53455107` guard. (`v106` binary `gpt2_mdsl_126_fpga.bin` also runs unchanged on `v107_wp1` via 0-cycle passthrough!) |
| **`[Beta] - Hephaestus` (`v108_beta_hephaestus`)** | `v108_beta_hephaestus/` | `v108_beta_hephaestus` 100 MHz (`99b61dd0...`) | **54,864 B** | **`8efebb50b3fa2411...`** | **Latest `[Beta] - Hephaestus` (`WNS +0.095 ns` overall, `mmcm_clkout1` 100 MHz `WNS +0.211 ns`, `WHS +0.010 ns`, `TNS 0.000 ns`, `0/778,460` failing, Verilator `8/8 PASS 0 ULP`):** Adds 4-lane CVFPU `i_fsa_epilogue` (`EPI_MAGIC = 0x45504908`, Modes 0..4: QKV+`OUT_I8_DIRECT`, FC1+Pade [9/8] GELU LUT, Residual+`CALC_LN_STATS`, RMM Requant K-tiled, 2-Pass LN+`AUTO_REQUANT`), `i_axi_sys_demux` (non-blocking concurrent Sequencer + Epilogue), and `i_fsa_sram_arb` (`axi4_arb2_128`). 0 Chisel rebuild; 100% backwards-compatible with `v106`/`v107_wp1` binaries. `.bss = 229,216 B` (`-2,884 B` ITCM vs `v107_wp1`). Includes `bitstream_v108_beta_hephaestus_100mhz_20261201.tar.gz` (19 MB) for single `git pull` sync. |

## Usage on `ws2`

```bash
cd /path/to/LPUxFSA
git pull origin main
cd firmware_releases/v106_wave2_a32
sha256sum -c SHA256SUMS.txt
# Run on VCU118 (no_prog, reusing loaded v106 100 MHz bitstream + DDR4 weights)
```
