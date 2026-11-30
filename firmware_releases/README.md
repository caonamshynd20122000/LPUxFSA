# Prebuilt Firmware Releases (`ws3` -> `ws2`)

Versioned prebuilt RISC-V firmware binaries (`.bin`, `.elf`, `SHA256SUMS.txt`) built on `ws3` via Bazel (`//sw/systolic:gpt2_mdsl_126_fpga`) for direct `git pull` + `no_prog` deployment on `ws2` (VCU118 `v106` @ 100 MHz).

> Note: Large artifacts (`.bit` bitstreams, INT8 weights `.bin`) remain excluded from Git history; only compact firmware binaries (`~500 KB/version`) are tracked here.

## Versions

| Version | Directory | Target Bitstream | Source Commit | `.bin` Size | `.bin` SHA256 (prefix) | Status / Notes |
|---|---|---|---|---:|---|---|
| **Wave 2 A3** | `v106_wave2_a3/` | `v106` 100 MHz (`65501f79...`) | `4e32d3e` | 57,572 B | `5dd6a025f973793e...` | Verified on silicon (`126/126 PASS`, Prefill `8.960 tok/s`, Decode `4.571 tok/s`, E2E `2.357 out-tok/s`) |
| **Wave 2 A3.1 (P1)** | `v106_wave2_a31/` | `v106` 100 MHz (`65501f79...`) | `667a923` | 59,636 B | `b68d990a6d5477b8...` | 100% bit-exact P1: 2-pass streaming FC1 (0 DDR4 spill), 1x `SRAM_Q_TILE` zero + 32-bit packed Attn output, 4-token aligned 32-bit `Vt` flush (`+0 B` `.bss`, 0 RVV, 0 `tanhf`, 0 refs to `0xCA120000`) |

## Usage on `ws2`

```bash
cd /path/to/LPUxFSA
git pull origin main
cd firmware_releases/v106_wave2_a31
sha256sum -c SHA256SUMS.txt
# Run on VCU118 (no_prog, reusing loaded v106 100 MHz bitstream + DDR4 weights)
```
