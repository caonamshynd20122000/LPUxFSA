#!/usr/bin/env python3
"""
Visualize all three phases of the Weight-Stationary systolic array:

  Phase 1 — LOAD WEIGHTS  (N cycles)
    weight_row_data → load_weight_row[i] → PE(i,j).weight_reg

  Phase 2 — COMPUTE  (N × 2N cycles)
    For each output row m:
      arr_row_data_in[i] = A[m][i]  (broadcast to every PE in row i)
      PE(i,j):  acc += weight_reg * data_in  (partial sums flow top→bottom)
      After 2N settling cycles: results[j] = C[m][j]  →  output_buf[m][j]

  Phase 3 — OUTPUT CAPTURE  (2 cycles)
    output_buf holds the completed N×N result matrix.

Run after the cocotb test:
  cd hdl/verilog/systolic/sim
  make MODULE=test_simple_matmul
  python3 visualize_matmul.py
"""

import json
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable

# ── load data ─────────────────────────────────────────────────────────────────
try:
    with open("matmul_result.json") as f:
        d = json.load(f)
except FileNotFoundError:
    sys.exit("matmul_result.json not found — run: make MODULE=test_simple_matmul")

K            = d["K"]
N            = d.get("N", 32)
A_small      = np.array(d["A_small"],     dtype=np.int32)
B_small      = np.array(d["B_small"],     dtype=np.int32)
C_ref_small  = np.array(d["C_ref_small"], dtype=np.int32)
C_hw_small   = np.array(d["C_hw_small"],  dtype=np.int32)
step_results = [np.array(r, dtype=np.int32) for r in d["step_results"]]
match        = d["match"]
error        = C_hw_small - C_ref_small

if "A_full" in d:
    A_full = np.array(d["A_full"], dtype=np.int32)
    B_full = np.array(d["B_full"], dtype=np.int32)
else:
    A_full = np.zeros((N, N), dtype=np.int32)
    B_full = np.zeros((N, N), dtype=np.int32)
    A_full[:K, :K] = A_small
    B_full[:K, :K] = B_small

output_buf = np.zeros((N, N), dtype=np.int32)
for m, r in enumerate(step_results):
    output_buf[m, :len(r)] = r

print(f"K={K}, N={N}, match={match}")

# ── colour scheme ─────────────────────────────────────────────────────────────
BG          = '#F4F6F8'
PH1_COLOR   = '#1F618D'   # blue   — load weights
PH2_COLOR   = '#7D3C98'   # purple — compute
PH3_COLOR   = '#1E8449'   # green  — output
STEP_COLORS = ['#E74C3C', '#27AE60', '#2980B9', '#F39C12']
CELL_EDGE   = 'white'

# ── helpers ───────────────────────────────────────────────────────────────────

def _txt(val, vmax):
    return 'white' if abs(val) > 0.50 * max(abs(vmax), 1) else '#1A1A2E'


def draw_small_matrix(ax, mat, title, title_color, cmap='Blues',
                      vmin=None, vmax=None, fmt='d', fs=10):
    """Rounded-cell heatmap for small (K×K) matrices."""
    ax.set_facecolor(BG)
    rows, cols = mat.shape
    vhi = vmax if vmax is not None else max(abs(mat).max(), 1)
    vlo = vmin if vmin is not None else (0 if (mat >= 0).all() else -vhi)
    norm = Normalize(vmin=vlo, vmax=vhi)
    sm   = ScalarMappable(norm=norm, cmap=cmap)
    for i in range(rows):
        for j in range(cols):
            v    = float(mat[i, j])
            rgba = sm.to_rgba(v)
            ax.add_patch(mpatches.FancyBboxPatch(
                (j - 0.43, i - 0.43), 0.86, 0.86,
                boxstyle='round,pad=0.05',
                facecolor=rgba, edgecolor=CELL_EDGE, linewidth=1.6))
            ax.text(j, i, format(int(v), fmt),
                    ha='center', va='center', fontsize=fs, fontweight='bold',
                    color=_txt(v, vhi))
    ax.set_xlim(-0.55, cols - 0.45)
    ax.set_ylim(rows - 0.45, -0.55)
    ax.set_xticks(range(cols)); ax.set_xticklabels([f'j={j}' for j in range(cols)], fontsize=7)
    ax.set_yticks(range(rows)); ax.set_yticklabels([f'i={i}' for i in range(rows)], fontsize=7)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=10, fontweight='bold', pad=5, color=title_color)
    for sp in ax.spines.values(): sp.set_visible(False)


def draw_large_heatmap(ax, mat, title, title_color, cmap, vmin=None, vmax=None,
                       highlight=None):
    """imshow heatmap for large (N×N) matrices, optional K×K highlight box."""
    ax.set_facecolor(BG)
    vhi = vmax if vmax is not None else max(abs(mat).max(), 1)
    vlo = vmin if vmin is not None else 0
    ax.imshow(mat, cmap=cmap, vmin=vlo, vmax=vhi,
              aspect='equal', interpolation='nearest',
              extent=[-0.5, N - 0.5, N - 0.5, -0.5])
    if highlight is not None:
        k = highlight
        ax.add_patch(mpatches.Rectangle(
            (-0.5, -0.5), k, k,
            linewidth=2.5, edgecolor='#E74C3C', facecolor='none',
            linestyle='--', zorder=5))
        ax.text(k / 2 - 0.5, -0.9, f'K={k} active',
                ha='center', va='top', fontsize=7.5,
                color='#E74C3C', fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=10, fontweight='bold', pad=5, color=title_color)
    for sp in ax.spines.values():
        sp.set_color(title_color); sp.set_linewidth(1.5); sp.set_visible(True)


def phase_box(ax, label, sub, color):
    """Draw phase header banner."""
    ax.set_facecolor(color)
    ax.text(0.5, 0.62, label, ha='center', va='center',
            fontsize=13, fontweight='bold', color='white',
            transform=ax.transAxes)
    ax.text(0.5, 0.20, sub, ha='center', va='center',
            fontsize=8.5, color='#D5E8D4' if color == PH3_COLOR else '#D6EAF8',
            transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)


def draw_product_step(ax_act, ax_pe, ax_res, m, color):
    """
    For compute step m draw three panels side by side:
      ax_act — activation row A[m] (broadcast source)
      ax_pe  — K×K PE product grid P[i][j] = A[m][i] * B[i][j]
                (shows what each PE multiplies; column sums = C[m][j])
      ax_res — result row C[m] (captured into output_buf[m])
    """
    A_row   = A_full[m, :K]
    B_blk   = B_full[:K, :K]
    res_row = step_results[m][:K]

    # ── activation bar ────────────────────────────────────────────────────────
    ax_act.set_facecolor(BG)
    vmax_a = max(abs(A_full[:K]).max(), 1)
    norm_a = Normalize(vmin=-vmax_a, vmax=vmax_a)
    sm_a   = ScalarMappable(norm=norm_a, cmap='RdYlGn')
    for j in range(K):
        v    = float(A_row[j])
        rgba = sm_a.to_rgba(v)
        ax_act.add_patch(mpatches.FancyBboxPatch(
            (j - 0.42, 0.08), 0.84, 0.84,
            boxstyle='round,pad=0.05', facecolor=rgba,
            edgecolor=color, linewidth=1.8))
        ax_act.text(j, 0.50, str(int(v)),
                    ha='center', va='center', fontsize=9, fontweight='bold',
                    color=_txt(v, vmax_a))
    ax_act.set_xlim(-0.55, K - 0.45)
    ax_act.set_ylim(0, 1)
    ax_act.set_xticks(range(K))
    ax_act.set_xticklabels([f'[{j}]' for j in range(K)], fontsize=7)
    ax_act.set_yticks([])
    ax_act.tick_params(length=0)
    ax_act.set_title(f'A[{m}]  →  broadcast', fontsize=8,
                     fontweight='bold', pad=3, color=color)
    for sp in ax_act.spines.values():
        sp.set_color(color); sp.set_linewidth(1.2); sp.set_visible(True)

    # ── PE product grid ───────────────────────────────────────────────────────
    P = np.array([[int(A_row[i]) * int(B_blk[i, j])
                   for j in range(K)] for i in range(K)], dtype=np.int32)
    vmax_p = max(abs(P).max(), 1)
    norm_p = Normalize(vmin=-vmax_p, vmax=vmax_p)
    sm_p   = ScalarMappable(norm=norm_p, cmap='RdYlBu_r')

    ax_pe.set_facecolor(BG)
    for i in range(K):
        for j in range(K):
            v    = float(P[i, j])
            rgba = sm_p.to_rgba(v)
            ax_pe.add_patch(mpatches.FancyBboxPatch(
                (j - 0.42, i - 0.42), 0.84, 0.84,
                boxstyle='round,pad=0.05', facecolor=rgba,
                edgecolor=CELL_EDGE, linewidth=1.4))
            ax_pe.text(j, i - 0.18, f'{int(A_row[i])}×{int(B_blk[i,j])}',
                       ha='center', va='center', fontsize=6.5,
                       color=_txt(v, vmax_p))
            ax_pe.text(j, i + 0.22, f'={int(P[i,j])}',
                       ha='center', va='center', fontsize=7, fontweight='bold',
                       color=_txt(v, vmax_p))
    # column sum arrows + values
    for j in range(K):
        ax_pe.annotate('', xy=(j, K - 0.35), xytext=(j, K - 0.55),
                       arrowprops=dict(arrowstyle='->', color=color, lw=1.4))
        ax_pe.text(j, K + 0.05, f'Σ={int(res_row[j])}',
                   ha='center', va='center', fontsize=7.5, fontweight='bold',
                   color=color)
    ax_pe.set_xlim(-0.55, K - 0.45)
    ax_pe.set_ylim(K + 0.35, -0.55)
    ax_pe.set_xticks(range(K)); ax_pe.set_xticklabels([f'j={j}' for j in range(K)], fontsize=7)
    ax_pe.set_yticks(range(K)); ax_pe.set_yticklabels([f'row {i}' for i in range(K)], fontsize=7)
    ax_pe.tick_params(length=0)
    ax_pe.set_title(f'PE grid: A[{m}][i] × B[i][j]  (col-sum → C[{m}])',
                    fontsize=8, fontweight='bold', pad=3, color=PH2_COLOR)
    for sp in ax_pe.spines.values():
        sp.set_color(color); sp.set_linewidth(1.2); sp.set_visible(True)

    # ── result bar ────────────────────────────────────────────────────────────
    ax_res.set_facecolor(BG)
    vmax_r = max(abs(np.array([step_results[i][:K] for i in range(K)])).max(), 1)
    norm_r = Normalize(vmin=0, vmax=vmax_r)
    sm_r   = ScalarMappable(norm=norm_r, cmap='BuPu')
    for j in range(K):
        v    = float(res_row[j])
        rgba = sm_r.to_rgba(v)
        ax_res.add_patch(mpatches.FancyBboxPatch(
            (j - 0.42, 0.08), 0.84, 0.84,
            boxstyle='round,pad=0.05', facecolor=rgba,
            edgecolor=color, linewidth=1.8))
        ax_res.text(j, 0.50, str(int(v)),
                    ha='center', va='center', fontsize=9, fontweight='bold',
                    color=_txt(v, vmax_r))
    ax_res.set_xlim(-0.55, K - 0.45)
    ax_res.set_ylim(0, 1)
    ax_res.set_xticks(range(K))
    ax_res.set_xticklabels([f'[{j}]' for j in range(K)], fontsize=7)
    ax_res.set_yticks([])
    ax_res.tick_params(length=0)
    ax_res.set_title(f'→  C[{m}]  captured → output_buf[{m}]',
                     fontsize=8, fontweight='bold', pad=3, color=color)
    for sp in ax_res.spines.values():
        sp.set_color(color); sp.set_linewidth(1.2); sp.set_visible(True)


def draw_zero_steps_summary(ax, n_zero, K):
    """Compact panel summarising the (N-K) zero-input compute steps."""
    ax.set_facecolor('#EAECEE')
    ax.text(0.5, 0.60,
            f'Steps k = {K} … {K + n_zero - 1}   ({n_zero} cycles × 2N each)',
            ha='center', va='center', fontsize=9, fontweight='bold',
            color='#666', transform=ax.transAxes)
    ax.text(0.5, 0.28,
            'A[k] = all zeros  →  PE products = 0  →  C[k] = 0\n'
            '(RTL still executes; output_buf rows remain zero)',
            ha='center', va='center', fontsize=8,
            color='#888', transform=ax.transAxes, style='italic')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color('#AAAAAA'); sp.set_linewidth(1.0); sp.set_visible(True)


# ── figure layout ─────────────────────────────────────────────────────────────
#
#  3 columns (Phase 1 | Phase 2 | Phase 3), each with a header row.
#  Phase 2 middle column has K active-step triplets + 1 zero-summary row.
#
# Row heights (units):
#   header row  : 1
#   matrix row  : K+1   (K×K matrix)
#   arrow row   : 0.8
#   PE grid row : K+1.5 (product grid with column-sum labels)
#   bar row     : 1.0   (1×K activation / result bar)
#   zero-steps  : 1.4
#   timeline    : 0.8
# ─────────────────────────────────────────────────────────────────────────────

# Phase 2 has K "step triplets", each occupying 3 sub-rows:
#   (act bar, PE grid, result bar) → heights (1.2, K+1.5, 1.2)
# We merge them into per-step groups using separate sub-GridSpecs.

LOAD_CYCLES    = N
COMPUTE_CYCLES = 2 * N * N + 1
TOTAL_CYCLES   = LOAD_CYCLES + COMPUTE_CYCLES + 2

fig = plt.figure(figsize=(26, 6 + (K + 2) * K))
fig.patch.set_facecolor(BG)

status_str = "✓ PASS — RTL matches numpy" if match else "✗ FAIL — mismatch"
status_col = PH3_COLOR if match else '#C0392B'
fig.suptitle(
    f"Weight-Stationary {K}×{K} Matmul on {N}×{N} RTL Systolic Array  ·  {status_str}",
    fontsize=15, fontweight='bold', color='#1A1A2E', y=1.00
)

# ── outer 3-column grid ───────────────────────────────────────────────────────
#  Phase 1 | Phase 2 | Phase 3   width ratio ~ 1 : 1.6 : 1
gs_outer = gridspec.GridSpec(
    1, 3, figure=fig,
    left=0.03, right=0.97, top=0.96, bottom=0.09,
    wspace=0.07, width_ratios=[1, 1.6, 1]
)

# ── inner grids for each phase ────────────────────────────────────────────────
# Phase 1: header, B matrix, arrow, PE grid, A matrix
PH1_ROWS   = [1, K + 0.8, 0.6, N / 4 + 0.5, K + 0.8]
gs_ph1 = gridspec.GridSpecFromSubplotSpec(
    5, 1,
    subplot_spec=gs_outer[0, 0],
    hspace=0.45,
    height_ratios=PH1_ROWS
)

# Phase 2: header + K active triplets (act, pe, res) + zero summary
# Each triplet = 3 rows; heights: [act, pe, res] = [1.0, K+1.2, 1.0]
ph2_heights = [1.0] + [1.0, K + 1.2, 1.0] * K + [1.5]
gs_ph2 = gridspec.GridSpecFromSubplotSpec(
    1 + 3 * K + 1, 3,
    subplot_spec=gs_outer[0, 1],
    hspace=0.55, wspace=0.08,
    height_ratios=ph2_heights
)

# Phase 3: header, output_buf, separator line, C_ref, error
PH3_ROWS = [1, N / 4 + 0.5, 0.3, K + 0.8, K + 0.8]
gs_ph3 = gridspec.GridSpecFromSubplotSpec(
    5, 1,
    subplot_spec=gs_outer[0, 2],
    hspace=0.45,
    height_ratios=PH3_ROWS
)

# ── PHASE 1 ───────────────────────────────────────────────────────────────────
ax_ph1_hdr = fig.add_subplot(gs_ph1[0])
phase_box(ax_ph1_hdr,
          'PHASE 1 — LOAD WEIGHTS',
          f'{LOAD_CYCLES} cycles  ·  one row per cycle\n'
          f'load_weight_row[i] → PE(i,j).weight_reg ← weight_row_data[j]',
          PH1_COLOR)

ax_b = fig.add_subplot(gs_ph1[1])
draw_small_matrix(ax_b, B_small, f'Weight matrix B  ({K}×{K} logical values)',
                  PH1_COLOR, cmap='YlOrRd', fs=11)

ax_arrow1 = fig.add_subplot(gs_ph1[2])
ax_arrow1.set_facecolor(BG)
ax_arrow1.annotate('', xy=(0.5, 0.05), xytext=(0.5, 0.95),
                   xycoords='axes fraction',
                   arrowprops=dict(arrowstyle='->', color=PH1_COLOR, lw=2.5))
ax_arrow1.text(0.52, 0.50,
               f'load B[i][j] → PE(i,j).weight_reg\n'
               f'row i loaded on cycle i   (i = 0 … {N-1})',
               ha='left', va='center', fontsize=7.5, color=PH1_COLOR,
               transform=ax_arrow1.transAxes)
ax_arrow1.set_xticks([]); ax_arrow1.set_yticks([])
for sp in ax_arrow1.spines.values(): sp.set_visible(False)

ax_pe_grid = fig.add_subplot(gs_ph1[3])
draw_large_heatmap(ax_pe_grid, B_full,
                   f'PE array after weight loading  ({N}×{N})\n'
                   f'PE(i,j).weight_reg = B[i][j]',
                   PH1_COLOR, cmap='YlOrRd', highlight=K)

ax_a = fig.add_subplot(gs_ph1[4])
draw_small_matrix(ax_a, A_small, f'Activation matrix A  ({K}×{K}, fed in Phase 2)',
                  PH2_COLOR, cmap='YlGn', fs=11)

# ── PHASE 2 ───────────────────────────────────────────────────────────────────
ax_ph2_hdr = fig.add_subplot(gs_ph2[0, :])
phase_box(ax_ph2_hdr,
          'PHASE 2 — COMPUTE',
          f'{K} active steps  +  {N-K} zero steps  =  {N} steps total  '
          f'({COMPUTE_CYCLES} cycles)\n'
          f'arr_row_data_in[i] = A[m][i]  broadcast  →  '
          f'acc chain top→bottom  →  results[j] = C[m][j]',
          PH2_COLOR)

for m in range(K):
    base = 1 + m * 3   # row index in gs_ph2 for this step's triplet
    color = STEP_COLORS[m % len(STEP_COLORS)]
    ax_act = fig.add_subplot(gs_ph2[base,     0])
    ax_pe  = fig.add_subplot(gs_ph2[base + 1, 0])   # PE grid spans 3 cols below
    ax_res = fig.add_subplot(gs_ph2[base,     2])
    # Arrow in the centre column
    ax_arr = fig.add_subplot(gs_ph2[base, 1])
    ax_arr.set_facecolor(BG)
    ax_arr.annotate('', xy=(0.92, 0.50), xytext=(0.08, 0.50),
                    xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color=color, lw=2.0))
    ax_arr.set_xticks([]); ax_arr.set_yticks([])
    for sp in ax_arr.spines.values(): sp.set_visible(False)
    # PE grid: use col span 0..2 on the middle row of the triplet
    ax_pe_wide = fig.add_subplot(gs_ph2[base + 1, :])

    ax_pe.remove()  # replaced by wide version
    draw_product_step(ax_act, ax_pe_wide, ax_res, m, color)

    # Separator between steps
    ax_sep = fig.add_subplot(gs_ph2[base + 2, :])
    ax_sep.set_facecolor(BG)
    ax_sep.axhline(0.5, color='#CCCCCC', lw=1.0, linestyle='--')
    ax_sep.set_xticks([]); ax_sep.set_yticks([])
    for sp in ax_sep.spines.values(): sp.set_visible(False)

# Zero steps summary
ax_zero = fig.add_subplot(gs_ph2[1 + 3 * K, :])
draw_zero_steps_summary(ax_zero, N - K, K)

# ── PHASE 3 ───────────────────────────────────────────────────────────────────
ax_ph3_hdr = fig.add_subplot(gs_ph3[0])
phase_box(ax_ph3_hdr,
          'PHASE 3 — OUTPUT CAPTURE',
          '2 cycles  ·  done flag asserted\n'
          'output_buf[m][j] = results[j]  for each row m',
          PH3_COLOR)

ax_out = fig.add_subplot(gs_ph3[1])
draw_large_heatmap(ax_out, output_buf,
                   f'output_buf  ({N}×{N})\nRTL result matrix C_hw',
                   PH3_COLOR, cmap='BuPu', highlight=K)

ax_sep3 = fig.add_subplot(gs_ph3[2])
ax_sep3.set_facecolor(BG)
ax_sep3.text(0.5, 0.50, '≡  verify against numpy reference  ≡',
             ha='center', va='center', fontsize=8.5, color='#555',
             transform=ax_sep3.transAxes, style='italic')
ax_sep3.set_xticks([]); ax_sep3.set_yticks([])
for sp in ax_sep3.spines.values(): sp.set_visible(False)

ax_ref = fig.add_subplot(gs_ph3[3])
draw_small_matrix(ax_ref, C_ref_small,
                  f'C_ref = A @ B  (numpy, {K}×{K})',
                  '#555', cmap='BuPu', fs=11)

ax_err = fig.add_subplot(gs_ph3[4])
emax = max(abs(error).max(), 1)
draw_small_matrix(ax_err, error,
                  'Error  (C_hw − C_ref)',
                  status_col, cmap='RdBu_r', vmin=-emax, vmax=emax, fmt='+d', fs=11)
ax_err.text(K / 2 - 0.5, K / 2 - 0.5,
            'ALL ZERO\n✓ PASS' if match else 'NON-ZERO\n✗ FAIL',
            ha='center', va='center', fontsize=11, fontweight='bold',
            color=status_col,
            bbox=dict(boxstyle='round,pad=0.3', fc='white',
                      ec=status_col, alpha=0.9, lw=2))

# ── timeline bar ──────────────────────────────────────────────────────────────
ax_tl = fig.add_axes([0.03, 0.02, 0.94, 0.045])
ax_tl.set_facecolor(BG)
ax_tl.set_xlim(0, TOTAL_CYCLES)
ax_tl.set_ylim(0, 1)
ax_tl.set_yticks([])
ax_tl.set_xlabel('Simulation cycles', fontsize=9, color='#333')

segs = [
    (0,             LOAD_CYCLES,                  PH1_COLOR, f'LOAD  ({LOAD_CYCLES} cyc)'),
    (LOAD_CYCLES,   LOAD_CYCLES + COMPUTE_CYCLES, PH2_COLOR, f'COMPUTE  ({COMPUTE_CYCLES} cyc)'),
    (LOAD_CYCLES + COMPUTE_CYCLES, TOTAL_CYCLES,  PH3_COLOR, f'DONE  (2 cyc)'),
]
for x0, x1, c, lbl in segs:
    ax_tl.add_patch(mpatches.Rectangle((x0, 0.15), x1 - x0, 0.70,
                                       facecolor=c, edgecolor='white', lw=1.5))
    if x1 - x0 > TOTAL_CYCLES * 0.04:
        ax_tl.text((x0 + x1) / 2, 0.50, lbl,
                   ha='center', va='center', fontsize=8.5,
                   fontweight='bold', color='white')
# active step markers
for m in range(K):
    x_m = LOAD_CYCLES + m * (COMPUTE_CYCLES // N)
    ax_tl.axvline(x_m, color='white', lw=0.8, alpha=0.7)
    ax_tl.text(x_m + COMPUTE_CYCLES / N / 2, 0.93, f'k={m}',
               ha='center', va='top', fontsize=6.5,
               color=STEP_COLORS[m % len(STEP_COLORS)], fontweight='bold')

for sp in ax_tl.spines.values(): sp.set_visible(False)

# ── save ──────────────────────────────────────────────────────────────────────
out = 'ws_rtl_matmul.png'
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"Saved: {out}")
plt.show()
