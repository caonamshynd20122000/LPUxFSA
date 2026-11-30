# FSA INT8 Attention Fix

Date: 2026-10-30
Repo: `/data/namcv10/chipyard-fsa/generators/fsa`

## Goal

Make the FSA INT8 path work for both GEMM and attention. The design keeps the
single INT8 systolic array and the existing `P`-in-PE-register pipeline. It
accepts a modest throughput cost and a small PWL approximation error in
exchange for not adding a second FP16 array or a separate attention datapath.

## Observed symptom

- GEMM is correct.
- Attention produces wrong `L` / `O`; debug showed `sram0 = -4096` and
  `sa_in = -47616`.
- The `exp2` PWL was effectively missing from the INT8 MAC/accumulator path.
- `L` was negative, which is impossible for `sum(P)` with `P >= 0`.

## Root causes

1. **8-bit PE register cannot hold `S` or `S - max`.**
   `PE.reg` is `elemType` (INT8). The attention score `S = Q @ K^T` is
   `accType` (INT32). Storing `S` through `viewAasE` saturates/truncates it.
   `S - max` is also often in the thousands, so it collapses to `-128..127`.

2. **The comparator re-streamed `S` through an 8-bit cast.**
   `CMP.d_output` used `cvtAtoE` on the `UPDATE` path. For INT8 this destroyed
   the 32-bit score before the softmax could subtract the row max.

3. **The INT8 MAC/accumulator had no softmax modes.**
   `MacCMD` only had `MAC` and `EXP2`; `Int8MacUnit` had no `EXP_ADD` /
   `EXP_S1`; `Int32AccUnit` had no `ACC_NORM`. `exp2` was not applied to the
   INT8 P path at all.

4. **Q-format mismatch.**
   `attentionScale(dk)` for a 32-bit `SInt` returns Q8.24, while the PE
   softmax needs `log2(e)/sqrt(dk)` in Q1.7. `viewAasE` also did a `>>17`
   scaling that is only valid for one specific representation.

5. **The accumulator used a plain MAC for `ACC` / `ACC_SA`.**
   The INT8 online softmax needs `(s * old) >> 24 + new` in Q8.24, not
   `s * old + new`.

## Design

### INT8 softmax dataflow

The score plan now works on the full 32-bit `S`:

```
S        = Q @ K^T                       (INT32)
max      = row max(S)                    (CMP UPDATE pass)
expReg   = S                             (32-bit, captured while S streams down)
expReg   = S + (-max)                    (EXP_ADD)
expReg   = (S - max) * scale_q7 >> 3     (EXP_S1, Q4.4, clamp [-8, 0])
P_q24    = 2^expReg                      (EXP2, Q8.24, 8-piece PWL)
P8       = round(P_q24 * 128)            (0..127, stored in PE.reg)
L        = sum(P8)                       (row sum)
```

`scale_q7 = round((log2(e) / sqrt(dk)) * 128)`; for `dk = 32` it is `33`
(`0x21`), for `dk = 128` it is `12` (`0x0C`).

### PWL `2^x` on `[-8, 0]` (Q4.4 input, Q8.24 output)

Eight pieces, width 1.0, `x_q4 = expReg` in `[-128, 0]`:

```
u     = x_q4 + 128                 # 0..128
k     = min(u >> 4, 7)             # 0..7
frac  = (u == 128) ? 16 : (u & 15) # 0..16
P_q24 = intercept[k] + ((frac * slope[k]) << 13)
P8    = clamp((P_q24 + 2^16) >> 17, 0, 127)
```

| k | x range | intercept (Q8.24) | slope (Q1.7) |
|---|---------|-------------------|--------------|
| 0 | [-8, -7) | 65536 (2^-8) | 1 |
| 1 | [-7, -6) | 131072 (2^-7) | 1 |
| 2 | [-6, -5) | 262144 (2^-6) | 2 |
| 3 | [-5, -4) | 524288 (2^-5) | 4 |
| 4 | [-4, -3) | 1048576 (2^-4) | 8 |
| 5 | [-3, -2) | 2097152 (2^-3) | 16 |
| 6 | [-2, -1) | 4194304 (2^-2) | 32 |
| 7 | [-1, 0] | 8388608 (2^-1) | 64 |

The low 3 bits of each streamed intercept carry the piece index. The PE
asserts `out_exp2` only when `kStream == k`, so it latches the PWL result
exactly once, using the same handshake as the FP16 path.

### Accumulator Q8.24

- `ACC_NORM`: `out = ((s * old) >> 24) + new`
- `SET_ONE`: `s = 2^24` (Q8.24 1.0); used before `ACC_SA` so
  `ACC_SA` adds `P` to the running `L` / `O` instead of multiplying by 0.
- `ACC_SA_DIRECT` stays a plain MAC for GEMM (`sa_in + sram_in`).
- `EXP_S1` / `EXP_S2` remain available in `Int32AccUnit` but the score plan
  uses the PE path (`exp_add` -> `exp_s1` -> `exp2`).

### FP16 preservation

All new behavior is guarded by `ap.isInt8`:

- `PE.exp_add` / `PE.exp_s1` are only asserted by the INT8 score plan.
- `CMP.accRestream` defaults to identity; `FPArithmeticImpl` overrides it
  with `viewEasA(cvtAtoE(a))`, preserving the old FP16 rounding.
- FP16 keeps the original `PROP_MAX_DIFF` + `update_reg` MAC path.

## Files changed

### `src/main/scala/fsa/arithmetic/Arithmetic.scala`

- `MacCMD.width` 1 -> 3; added `EXP_ADD`, `EXP_S1`, and `ACC_NORM`.
- `MacUnit` gained `in_exp: Input(accType)`.
- `HasArithmeticParams.isInt8` (default `false`).
- `ArithmeticImpl.accRestream` (default identity).
- `ArithmeticImpl.expS1Scale` (default `viewEasA(elemType.attentionScale(dk))`).
- `ArithmeticImpl.accOne` (default `accType.one`).

### `src/main/scala/fsa/arithmetic/FPArithmeticImpl.scala`

- Added `override def accRestream(a) = viewEasA(cvtAtoE(a))`.

### `src/main/scala/fsa/arithmetic/Int8ArithmeticImpl.scala`

- `Int8MacUnit`:
  - `EXP_ADD`: `out = in_c + in_exp` (32-bit).
  - `EXP_S1`: `out = (in_exp * in_b) >> 3`, clamp `[-128, 0]` (Q4.4).
  - `EXP2`: 8-piece PWL over `[-8, 0]`, Q4.4 -> Q8.24, with `out_exp2`
    handshake from the streamed piece index.
  - `out_elemType` for `EXP_S1` is `x_q4`; for `EXP2` is `P8`.
- `Int32AccUnit`:
  - `EXP_S1` / `EXP2` (same PWL, Q8.24 output).
  - `ACC_NORM`: `((in_a * in_b) >> 24) + in_c`.
- `Int8ArithmeticImpl`:
  - `isInt8 = true`.
  - `exp2PwlIntercepts` / `exp2PwlSlopes` updated to the table above.
  - `viewAasE` / `cvtAtoE` are saturating 32 -> 8 casts (no `>>17`).
  - `expS1Scale` returns Q1.7.
  - `accOne` returns `1 << 24` (Q8.24).

### `src/main/scala/fsa/sa/PE.scala`

- `PECtrl` gained `exp_add`, `exp_s1`.
- Added `expReg = Reg(accType)` (32-bit softmax scratch).
- `load_reg_ui` also loads `expReg := u_input`.
- `update_reg` also updates `expReg := out_accType`.
- `macUnit.io.in_exp := expReg`.
- `in_cmd` selects `EXP2` / `EXP_ADD` / `EXP_S1` / `MAC`.

### `src/main/scala/fsa/sa/CMP.scala`

- `downCastDIn = ev.accRestream(d_input)`; INT8 keeps the full 32-bit `S`.

### `src/main/scala/fsa/ExecutionPlan.scala`

- `pe_signals` 9 -> 11; added `exp_add`, `exp_s1`.
- `AttentionScoreExecPlan`:
  - Step 2: INT8 adds `load_reg_ui.flow_down(rows + 1, rows)` to capture
    `S` in `expReg`.
  - Step 3: INT8 skips the `load_reg_ui` that would overwrite `expReg`.
  - Step 4: INT8 uses `PROP_MAX` (re-broadcasts `-max`) instead of
    `PROP_MAX_DIFF`; `exp_add` + `update_reg` produce `S - max` in `expReg`.
  - Step 4b: `AttentionScale` + `exp_s1` + `update_reg` produce Q4.4
    `x_q4` in `expReg`.
  - Step 7: replaced the accumulator `EXP_S1` / `EXP_S2` with `SET_ONE`
    + `ACC_SA`, so the PE-produced `P8` is added into `L`.

### `src/main/scala/fsa/Accumulator.scala`

- New parameter `expS1Scale: A` (Q1.7 for INT8).
- New parameter `accOne: A` (Q8.24 1.0 for INT8).
- `AccumulatorCmd.SET_ONE`.
- `in_cmd` maps `EXP_S1` -> `EXP_S1`, `EXP_S2` -> `EXP2`,
  `ACC` / `ACC_SA` -> `ACC_NORM`, `ACC_SA_DIRECT` -> `MAC`.
- `in_a` / `in_b` routing per mode; `in_exp` tied to zero.
- `SET_ONE` sets `s := accOne`.

### `src/main/scala/fsa/FSA.scala`

- `Accumulator` instantiation passes
  `expS1Scale = ev.expS1Scale(fsaParams.headDim)` and `accOne = ev.accOne`.

## Validation status

**Not yet built or simulated in this session.** The changes are source-level
only. Use the script below from the FSA repo.

### Suggested test

```bash
cd /data/namcv10/chipyard-fsa/generators/fsa/python
python main.py \
  --seq_q 32 --seq_kv 32 \
  --config FSA32x32Int8Config \
  --diff --diff_verbose \
  --output_dir /tmp/fsa_int8_attn
```

Notes:

- Replace `--config` with the exact INT8 config name used in your Chipyard
  build (`Configs.int8MulInt32AddArithmeticImpl` is the INT8 arithmetic impl;
  the top-level config name may differ).
- `d` is inferred from `--seq_q` in `main.py`; if your harness takes `--d`,
  pass `--d 32`.
- A correct run should show non-negative `L`, `P` in `[0, 127]`, and `O`
  close to the PyEasyFloat/reference attention output.

### What to check first if it still fails

1. `expReg` at step 4a: should be `S - max` (negative, thousands).
2. `expReg` at step 5: should be Q4.4 in `[-128, 0]`.
3. `P8` (`reg` after exp2): should be `0..127`, not all `0` or all `127`.
4. `L` (accRAM after `ACC_SA`): should be positive.
5. `exp2` handshake: `out_exp2` should assert once per PE per 8-cycle PWL
   window; if it never asserts, `kStream` and `k` do not match.

## Caveats

- The PWL is an approximation; expect a small logit/attention error, not
  bit-exact FP16 behavior.
- `S - max` is clamped to `[-8, 0]` by `EXP_S1`; scores more than 8 units
  below the row max saturate to `P8 = 1` (2^-8), which is acceptable for
  softmax tails but not exact.
- The FP16 path is intended to be unchanged, but it has not been regression
  tested in this session.
- The extra `exp_add` / `exp_s1` cycles add two cycles per score tile
  (plus the existing 8-cycle PWL); this is the accepted slowdown.
- `accOne` / `SET_ONE` assumes the accumulator `s` is Q8.24 for INT8; GEMM
  still uses `ACC_SA_DIRECT` and is unaffected.
