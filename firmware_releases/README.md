# Prebuilt Firmware Releases (`ws3` -> `ws2`)

Versioned prebuilt RISC-V firmware binaries (`.bin`, `.elf`, `SHA256SUMS.txt`) built on `ws3` via Bazel (`//sw/systolic:gpt2_mdsl_126_fpga`) for direct `git pull` + `no_prog` deployment on `ws2` (VCU118 `v106` @ 100 MHz).

> Note: Large artifacts (`.bit` bitstreams, INT8 weights `.bin`) remain excluded from Git history; only compact firmware binaries (`~500 KB/version`) are tracked here.

## Versions

| Version | Directory | Target Bitstream | `.bin` Size | `.bin` SHA256 (prefix) | Status / Notes |
|---|---|---|---:|---|---|
| **Wave 2 A3** | `v106_wave2_a3/` | `v106` 100 MHz (`65501f79...`) | 57,572 B | `5dd6a025f973793e...` | Verified silicon baseline (`126/126 PASS`, Prefill `8.960 tok/s`, Decode `4.571 tok/s`, E2E `2.357 out-tok/s`) |
| ~~Wave 2 A3.1 (P1)~~ | `v106_wave2_a31/` | `v106` 100 MHz | 59,636 B | `b68d990a6d5477b8...` | **Superseded / Regressed** — 2-pass FC1 doubled GEMM MMIO push + SRAM reads + GELU cost (slower than A3). Do not use. |
| **Wave 2 A3.2 (Redo P1 — Latest)** | `v106_wave2_a32/` | `v106` 100 MHz (`65501f79...`) | **59,924 B** | **`574afc832be01397...`** | **Recommended (100% bit-exact, strictly dominant over A3):** 1-pass FC1 with Future-KV SRAM borrowing (`~82%` FC1_f + `92%` V_f moved DDR4->SRAM, 0 extra GEMM/GELU), 0-ULP DTCM bias-tile hoisting across QKV/OutProj/FC1/FC2 (`-138M` SRAM bias reads, `-233M` FP ops), 1x `SRAM_Q_TILE` zero + 32-bit packed Attn & 4-tok `Vt` flush, dead `pref_zero_pad_ktiled` removed, DTCM `g_res` row 0 (`+0 B` `.bss`, 0 stack spills, 0 RVV, 0 `tanhf`) |

## Usage on `ws2`

```bash
cd /path/to/LPUxFSA
git pull origin main
cd firmware_releases/v106_wave2_a32
sha256sum -c SHA256SUMS.txt
# Run on VCU118 (no_prog, reusing loaded v106 100 MHz bitstream + DDR4 weights)
```
