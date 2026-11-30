#!/usr/bin/env bash
# check_no_fp.sh — detect floating-point opcodes in a RISC-V ELF, attributed
# per function. Instrumentation gate for the integer-only GPT-2 migration
# (see doc/AUDIT.md, "Section I — Tests & acceptance criteria", check #1).
#
# WHY
#   The LPU systolic array does pure INT8xINT8->INT32 MAC. The integer-only
#   goal (I-BERT style) is that the GPT-2 Transformer operators — LayerNorm,
#   GELU, Softmax, residual add, requant, attention — emit NO float instructions
#   on the scalar core. Every such op is FP32 today (gpt2_layer.h / gpt2_kvcache.h).
#   This script disassembles an ELF and reports which functions still use FP, so
#   PR3..PR9 can drive the watched set to zero and CI can gate on it.
#
# USAGE
#   tools/check_no_fp.sh <elf> [watch-regex] [ignore-regex]
#
#     <elf>          path to the RISC-V ELF to inspect
#     watch-regex    egrep regex of function names to GATE on
#                    (default: ^gpt2|^wl_requantize|^wl_dequantize)
#     ignore-regex   egrep regex of watched names to EXCLUDE
#                    (default: ^ref_|init — scalar float reference impls in
#                    tests, and one-time setup/init helpers such as
#                    gpt2_layer_init_qparams, which may use float at setup time;
#                    the gate targets the per-token HOT PATH, not init)
#
# EXIT STATUS
#   0  no watched function emits FP   (integer-only: PASS)
#   1  >=1 watched function emits FP  (FP present: FAIL — expected pre-PR3)
#   2  usage / disassembler-location error
#
# CONFIG
#   RISCV_OBJDUMP=/path/to/riscv32-unknown-elf-objdump   override the detector
#
# An FP instruction is any mnemonic starting with 'f' (or compressed 'c.f'),
# excluding the 'fence' family. This catches RV32F arithmetic (fadd.s, fmul.s,
# fdiv.s, fsqrt.s), conversions (fcvt.*), moves (fmv.*), compares (feq/flt/fle.s),
# FP loads/stores (flw/fsw/fld/fsd), the fflags CSR aliases (fsflags/frflags),
# and Zfbfmin (fcvt.s.bf16) — all without flagging fence/fence.i/fence.tso.
set -u

PROG=$(basename "$0")

if [ "$#" -lt 1 ]; then
    echo "usage: $PROG <elf> [watch-regex] [ignore-regex]" >&2
    exit 2
fi

ELF="$1"
WATCH="${2:-^gpt2|^wl_requantize|^wl_dequantize}"
IGNORE="${3:-^ref_|init}"

if [ ! -f "$ELF" ]; then
    echo "$PROG: ELF not found: $ELF" >&2
    exit 2
fi

# ---- Locate the RISC-V disassembler ------------------------------------------
OBJDUMP="${RISCV_OBJDUMP:-}"
if [ -z "$OBJDUMP" ]; then
    repo_root=$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)
    for cand in \
        "$repo_root/bazel-lpu/external/toolchain_lpu_v2/bin/riscv32-unknown-elf-objdump" \
        "$repo_root/external/toolchain_lpu_v2/bin/riscv32-unknown-elf-objdump"; do
        if [ -x "$cand" ]; then OBJDUMP="$cand"; break; fi
    done
fi
if [ -z "$OBJDUMP" ] && command -v riscv32-unknown-elf-objdump >/dev/null 2>&1; then
    OBJDUMP=riscv32-unknown-elf-objdump
fi
if [ -z "$OBJDUMP" ]; then
    echo "$PROG: could not locate riscv32-unknown-elf-objdump." >&2
    echo "       set RISCV_OBJDUMP=/path/to/riscv32-unknown-elf-objdump" >&2
    exit 2
fi

# ---- Disassemble and attribute FP instructions to functions ------------------
# awk emits one TSV row per function:  FUNC \t <name> \t <fp_count> \t <mnemonics>
report=$("$OBJDUMP" -d "$ELF" | awk -F'\t' '
    /^[0-9a-fA-F]+ <.*>:$/ {
        name = $0
        sub(/^[0-9a-fA-F]+ </, "", name)
        sub(/>:$/, "", name)
        cur = name
        if (!(cur in seen)) { order[++n] = cur; seen[cur] = 1; fp[cur] = 0; mn[cur] = "" }
        next
    }
    NF >= 3 {
        m = $3
        gsub(/[ \t]+/, "", m)
        if (m ~ /^fence/) next
        if (m ~ /^f/ || m ~ /^c\.f/) {
            if (cur == "") next
            fp[cur]++
            if (index("," mn[cur] ",", "," m ",") == 0)
                mn[cur] = (mn[cur] == "" ? m : mn[cur] "," m)
        }
    }
    END {
        for (i = 1; i <= n; i++) {
            c = order[i]
            printf "FUNC\t%s\t%d\t%s\n", c, fp[c], mn[c]
        }
    }
')

if [ -z "$report" ]; then
    echo "$PROG: no functions found in $ELF (empty disassembly?)" >&2
    exit 2
fi

echo "FP-opcode audit"
echo "  elf:     $ELF"
echo "  objdump: $OBJDUMP"
echo "  watch:   /$WATCH/   ignore: /$IGNORE/"
echo

# ---- Full baseline: every function emitting FP, most-FP first ----------------
echo "== All functions emitting FP (baseline) =="
printf '%s\n' "$report" \
    | awk -F'\t' '$3 > 0 { print }' \
    | sort -t"$(printf '\t')" -k3,3 -nr \
    | while IFS="$(printf '\t')" read -r _ fn cnt mns; do
        printf "  %5d  %-34s %s\n" "$cnt" "$fn" "$mns"
      done
total_fp_funcs=$(printf '%s\n' "$report" | awk -F'\t' '$3 > 0' | wc -l | tr -d ' ')
[ "$total_fp_funcs" = "0" ] && echo "  (none)"
echo

# ---- Watched hot-path gate ---------------------------------------------------
echo "== Watched hot-path functions =="
violations=0
watched=0
while IFS="$(printf '\t')" read -r _ fn cnt mns; do
    printf '%s\n' "$fn" | grep -Eq "$WATCH" || continue
    printf '%s\n' "$fn" | grep -Eq "$IGNORE" && continue
    watched=$((watched + 1))
    if [ "$cnt" -gt 0 ]; then
        violations=$((violations + 1))
        printf "  [FP]    %-34s %4d  (%s)\n" "$fn" "$cnt" "$mns"
    else
        printf "  [clean] %-34s %4d\n" "$fn" "$cnt"
    fi
done <<EOF
$report
EOF
[ "$watched" = "0" ] && echo "  (no functions matched the watch regex)"
echo

# ---- Verdict -----------------------------------------------------------------
if [ "$violations" -gt 0 ]; then
    echo "RESULT: FAIL — $violations of $watched watched function(s) emit FP."
    exit 1
fi
echo "RESULT: PASS — $watched watched function(s), none emit FP (integer-only)."
exit 0
