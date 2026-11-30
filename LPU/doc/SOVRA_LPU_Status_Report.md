# LPU Status for SOVRA Report

**Date:** 2026-06-24 · **Scope:** Language Processing Unit (LPU) = LPU RV32IMF core + INT8 systolic matrix unit running GPT‑2 124M · **Current phase:** M1 (functional baseline) complete, transitioning into M2 (FPGA demo) and Zebu/SoC handoff.

## Executive Summary
- **End-to-end GPT‑2 124M inference is hardware-validated on FPGA (ZCU102).** Input token `15496` → "Next Token: 11", bit-exact to the float32/INT8 golden reference, reproducible.
- **Multi-token autoregressive generation works on hardware** (KV-cache, up to 88-token sequences) — the LPU is functionally a working transformer accelerator, not a simulation-only result.
- **The full bare-metal software stack exists and is validated**: offline INT8 quantizer, header-only C drivers, tiled DMA weight-streaming, online requantization, and IRQ-driven completion.
- **The LPU is packaged for handoff**: frozen memory/CSR map, a tagged `release/lpu-v1` branch, and a written Zebu integration contract.
- **Main gaps**: no automated LPU compiler/SDK yet (M3), multi-token INT8 accuracy degrades vs float, and the 2 TOPS / 50×50 spec is a design target — current validated silicon-equivalent is a 32×32 array.

## Progress by Area

| Area | Current Status | Main Gap | Next Action |
|------|----------------|----------|-------------|
| LPU RTL / Compute | 32×32 INT8 systolic array (diagonal-skew), weight-stream + DMA engine; HW-validated on ZCU102 (v87→v103; v103 bias-load burst optimization HW-tested 2026-06-24 — functionally correct but perf-neutral, see Completed-items note) | 50×50 / 2 TOPS @ 400 MHz is a *spec estimate*, not built or timing-closed | Decide whether M2 demo uses the proven 32×32 or scales to 50×50 |
| Memory / SoC Integration | Frozen map: systolic `0x30/31/32/33M`, DDR4 weights `0xC0000000`; Model-A loosely-coupled (mailbox + doorbell + IRQ) | DDR backdoor model (≥256 MB) and CVA6↔LPU IRQ source number not yet provided | RTL/SoC team supplies DDR model; agree PLIC source with CPU team |
| Compiler / Runtime / SW | Offline Python quantizer (`quantize_weights.py`) + hand-written header-only INT8 C kernels (linear, attention, LN, GELU, requant); IRQ-driven runtime | No automated importer→quantizer→graph-opt→kernel SDK (this is M3) | Begin M3 SDK scoping; keep manual path as the M2 reference |
| FPGA / Zebu Readiness | FPGA: validated. Zebu: integration contract written, `release/lpu-v1` cut; smoke-test ladder defined | LPU not yet executed on Zebu emulator; needs DDR model + CVA6 orchestration | Run smoke-test ladder on Zebu with tiny model, then 156 MB weights |
| Validation / Golden Ref | cocotb (RTL), cosim (RTL+CPU), and on-FPGA tests all PASS; Python golden mirrors C INT8 arithmetic (`sw/ref/gpt2_int8_ref.py`) | Multi-token quality drops (static per-tensor activation quant saturates) | Move to per-token dynamic / INT16 activation quant |

## Key Completed Items (with evidence)
- **GPT‑2 124M single-token inference on ZCU102** — token 11 output, float-match; bias path HW-validated on v102 (`gpt2_inference_hardware*.c`).
- **Multi-token generation with KV cache** — up to **88-token sequences** (22-token prompt + 66 generated) on v102, using INT4 KV-cache packing to fit the 88-token context in the 1 MB on-chip SRAM (v87 first demonstrated the autoregressive loop at 8 tokens). Note: longer-sequence *output quality* is degenerate under static INT8 activation quant — see Gaps.
- **Full DMA pipeline** (Phase A weights / B activations / C output drain), 256-bit burst, double-buffered; `gpt2_linear_dma` 8/8 cosim PASS.
- **Online INT8 requantization in hardware path** — R1 read-out requant (+12.8% single-token, v101); **R1+bias (Phase A) HW-validated on v102** — biased single-token inference → token 11, bit-exact with the SW-bias golden (lets the *biased* GPT-2 linears use HW requant, not just the bias-free ones).
- **Throughput optimization landed**: weight-stream engine + array-accumulate + auto-sequence (R1/R3/R4/R6) → ≈4.4 tok/s single-token on v101 (from ~0.07 tok/s on v88).
- **Multi-token Phase A perf measured (seq-88 generate, v102→v103)**: R1+bias nets only ~+2–3% over SW requant — R1's ~8.6% requant savings are largely offset by a per-N-tile bias-reload overhead (~6.3%, MMIO-bound). A **bias-load burst optimization** (128B-aligned address-mapped window) was built (v103) and **HW-tested 2026-06-24: functionally correct (single-token → token 11; seq-88 generate tokens match v102) but perf-neutral** — the bias-load overhead stayed at **+6.25%** (R1+bias 1.822 vs R1-NULL 1.936 tok/s@100MHz), versus the targeted ~0.5%. Root cause (confirmed in RTL): the bias writes hit the systolic CTRL port, whose FPGA bridge `tlul128_to_axi4_32bit_bridge.sv` (the v70 single-beat bridge) hardcodes `awlen=0` and does not aggregate the consecutive writes; the M1 burst-aggregation bridge is not on that path. **Phase A's validated net win is therefore the biased single-token forward (+~13%), not the multi-token generate.**
- **Layered, documented C API** (`weight_loader.h`, `gpt2_inference.h`, `gpt2_layer.h`, `systolic_driver.h`) that maps 1:1 onto the spec's generic `lpu_*` calls.
- **Handoff package**: frozen CSR/memory map, reference ELF + linker map, weight blob, IRQ wiring, and 8-step smoke-test ladder.

## Current Gaps / Risks
- **Compiler/runtime maturity (M3) not started** — today's flow is a manual quantizer + hand-coded kernels. This is the gating deliverable for Plan A at the ★ Decision Point; schedule risk if deferred.
- **Multi-token accuracy** — per-tensor static INT8 *activation* quant saturates residuals; single-token is unaffected, but longer generations need per-token/INT16/per-channel quant.
- **Performance ceiling on current FPGA** — RVV does not fit xczu9eg (place_design 146% LUT); scalar elementwise ops (~39% of cycles) dominate. M=1 compute ceiling ≈6.3 tok/s on 32×32 @ 100 MHz; the 2 TOPS spec depends on an unbuilt 50×50 array + 400 MHz timing closure.
- **Zebu execution not yet demonstrated** *(Need confirmation)* — validation to date is FPGA-only; Zebu bring-up depends on the DDR backdoor model and CVA6 orchestrator.
- **Cross-team dependencies open**: RTL/SoC team — DDR4 backdoor memory model ≥256 MB; CPU/CVA6 team — PLIC source number for LPU completion IRQ and confirmation the LPU retains its own RV32 core (Model A); DV team — JSON validator (runs CPU-side, not on LPU).

## Next Steps (1–2 weeks)
1. **Zebu smoke-test ladder** (`dma_sram_test → systolic_driver_test → gpt2_linear_wl → single-token → multi-token`) using the tiny linked-in model (no DDR preload), then swap to the 156 MB weights once the backdoor deposit works.
2. **Close cross-team contract items**: obtain DDR backdoor model spec and the CVA6 PLIC source number; confirm Model-A core ownership.
3. **Stand up the NPU→scene-parser→LPU→validator dataflow** end-to-end with the tiny model to de-risk integration before the full weights.
4. **Scope M3 compiler SDK v0.1** (importer → quantizer → kernel mapping) and decide M2 array size (32×32 proven vs 50×50 target).

## Conclusion
The LPU has cleared its hardest functional bar: **GPT‑2 124M runs end-to-end and bit-exact on real FPGA hardware, with a complete bare-metal stack and a defined handoff contract.** This satisfies the substance of M1 and de-risks M2. Reaching the next milestone requires no new functional breakthrough — it requires **Zebu/SoC integration (DDR model + CVA6 orchestration + IRQ contract)** and the start of the **M3 compiler/runtime track**, which is the true gate for custom-silicon selection at the ★ Decision Point. The 2 TOPS headline figure remains a forward design target, not a delivered result.
