"""
plot_outcome_tag_table.py
=========================
Parses the LaTeX outcome-tag table from thesis_results_output.txt and renders
it as a clean PNG for slides.

Columns: Tag (* = p<0.05) | WG Pair | Brier | BSS | Acc. | Acc.Base | Features

  WG Pair cell: green if > 0.55, red otherwise.
  Acc. cell:    green if Acc > Acc.Base, red otherwise.
  BSS cell:     green if BSS > 0, red otherwise.
  Features:     ↑ names in green, ↓ names in red, both in one column.

Output: src/pipeline/outcome_tag_table.png  (300 DPI)
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent
TXT_PATH  = REPO_ROOT / "thesis_results_output.txt"
OUT_PATH  = REPO_ROOT / "src" / "pipeline" / "outcome_tag_table.png"

# ---------------------------------------------------------------------------
# Parse LaTeX table
# ---------------------------------------------------------------------------

raw = TXT_PATH.read_text(errors="replace")
raw = re.sub(r"\x1b\[[0-9;]*m", "", raw)

pat = re.compile(r"\\begin\{table[^}]*\}", re.DOTALL)
table_tex = None
for m in pat.finditer(raw):
    chunk = raw[m.start(): m.start() + 2000]
    if r"\label{tab:tag_model_results}" in chunk:
        start = m.start()
        end_m = re.search(r"\\end\{table[*]?\}", raw[start:])
        table_tex = raw[start: start + end_m.end()]
        break

if table_tex is None:
    raise RuntimeError("TABLE tab:tag_model_results not found in thesis_results_output.txt")


def _parse_features(feat_str: str) -> tuple[list[str], list[str]]:
    if r"\textemdash" in feat_str:
        return [], []
    pos, neg = [], []
    for m2 in re.finditer(
        r"\\(overrightarrow|overleftarrow)\s*\{\s*\{\\color\[HTML\]\{[0-9A-Fa-f]+\}"
        r"(?:\\text\{([^}]+)\}|([^}]+))\s*\}\s*\}",
        feat_str,
    ):
        direction = m2.group(1)
        name = (m2.group(2) or m2.group(3) or "").strip()
        name = re.sub(r"_(\w)", r"\1", name).strip("{} ")
        if direction == "overrightarrow":
            pos.append(name)
        else:
            neg.append(name)
    return pos, neg


# Build groups list
groups: list[tuple[str, list[dict]]] = []
for gm in re.finditer(r"\\textbf\{([^}]+)\}", table_tex):
    groups.append((gm.group(1).replace("\\&", "&"), []))

group_positions = [m2.start() for m2 in re.finditer(r"\\textbf\{", table_tex)]

row_re = re.compile(
    r"^(.+?) & ([\d.]+) & ([-\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+)"
    r" & .+? & (\d+) & ([+\-\d.]+|None) & (.+?) \\\\",
    re.MULTILINE,
)
for rm in row_re.finditer(table_tex):
    row_pos = rm.start()
    gi = sum(1 for gp in group_positions if gp < row_pos) - 1
    if gi < 0 or gi >= len(groups):
        continue

    TAG_RENAMES = {
        "Funds Cancelled or Unutilized":          "Funds Cancelled or Unused",
        "High Beneficiary Satisfaction or Reach": "High Beneficiary Satisfaction",
        "Improved Financial Performance":         "Improved Financial Perf.",
    }

    tag_raw   = rm.group(1).strip()
    sig       = r"$^{\ast}$" in tag_raw
    tag_name  = re.sub(r"\$\^\{\\ast\}\$", "", tag_raw).strip()
    tag_name  = TAG_RENAMES.get(tag_name, tag_name)
    wg_pair   = float(rm.group(2))
    brier     = float(rm.group(4))
    brier_base = float(rm.group(5))
    acc       = float(rm.group(6))
    acc_base  = float(rm.group(7))
    bss       = 1.0 - brier / brier_base if brier_base > 0 else float("nan")
    pos_f, neg_f = _parse_features(rm.group(10))

    groups[gi][1].append({
        "tag": tag_name, "sig": sig,
        "wg_pair": wg_pair, "brier": brier, "bss": bss,
        "acc": acc, "acc_base": acc_base,
        "pos": pos_f, "neg": neg_f,
    })

# ---------------------------------------------------------------------------
# Build display rows
# ---------------------------------------------------------------------------

COL_HEADERS = ["Tag", "WG\nPair", "Brier", "BSS", "Acc.", "Acc.\nBase", "Features (↑/↓)"]
N_COLS = len(COL_HEADERS)
FEAT_COL = N_COLS - 1

display_rows: list[dict] = []
for group_name, rows in groups:
    if not rows:
        continue
    display_rows.append({"type": "group", "cells": [group_name] + [""] * (N_COLS - 1)})
    for r in rows:
        star = "*" if r["sig"] else ""
        cells = [
            star + r["tag"],
            f"{r['wg_pair']:.2f}",
            f"{r['brier']:.3f}",
            f"{r['bss']:+.3f}" if np.isfinite(r["bss"]) else "—",
            f"{r['acc']:.2f}",
            f"{r['acc_base']:.2f}",
            "",  # filled with colored text later
        ]
        display_rows.append({
            "type": "data", "cells": cells,
            "sig": r["sig"],
            "wg_pair": r["wg_pair"], "bss": r["bss"],
            "acc": r["acc"], "acc_base": r["acc_base"],
            "pos": r["pos"], "neg": r["neg"],
        })

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------

HEADER_BG  = "#1B2A4A"
GROUP_BG   = "#2D5D9B"
ROW_A      = "#FFFFFF"
ROW_B      = "#F3F5F8"
GREEN_CELL = "#C8E6C9"
RED_CELL   = "#FFCDD2"
SIG_HL     = "#EBF5FB"
GREEN_FG   = "#006400"
RED_FG     = "#8B0000"
FEAT_FS    = 7.8

# ---------------------------------------------------------------------------
# Build cell colour grid
# ---------------------------------------------------------------------------

all_cells = [COL_HEADERS] + [r["cells"] for r in display_rows]
all_types = ["header"]    + [r["type"]  for r in display_rows]

cell_colors: list[list[str]] = []
data_idx = 0
for i, rtype in enumerate(all_types):
    if rtype == "header":
        cell_colors.append([HEADER_BG] * N_COLS)
    elif rtype == "group":
        cell_colors.append([GROUP_BG] * N_COLS)
    else:
        dr   = display_rows[i - 1]
        base = ROW_A if data_idx % 2 == 0 else ROW_B
        row_c = []
        for col in range(N_COLS):
            if col == 0:
                row_c.append(SIG_HL if dr["sig"] else base)
            elif col == 1:   # WG Pair
                row_c.append(GREEN_CELL if dr["wg_pair"] > 0.55 else RED_CELL)
            elif col == 3:   # BSS
                bss = dr["bss"]
                if np.isfinite(bss):
                    row_c.append(GREEN_CELL if bss > 0 else RED_CELL)
                else:
                    row_c.append(base)
            elif col == 4:   # Acc.
                row_c.append(GREEN_CELL if dr["acc"] > dr["acc_base"] else RED_CELL)
            else:
                row_c.append(base)
        cell_colors.append(row_c)
        data_idx += 1

# ---------------------------------------------------------------------------
# Draw table
# ---------------------------------------------------------------------------

col_widths = [0.228, 0.072, 0.072, 0.078, 0.065, 0.072, 0.21]
fig_w  = 10.85
row_h  = 0.38
fig_h  = (len(display_rows) + 1.5) * row_h + 0.3

fig, ax = plt.subplots(figsize=(fig_w, fig_h))
ax.axis("off")

table = ax.table(
    cellText=all_cells,
    cellLoc="center",
    loc="center",
    cellColours=cell_colors,
    colWidths=col_widths,
)
table.auto_set_font_size(False)

data_idx = 0
for (row, col), cell in table.get_celld().items():
    rtype = all_types[row]
    cell.set_linewidth(0.4)
    cell.set_edgecolor("#CCCCCC")

    if rtype == "header":
        cell.set_text_props(color="white", fontweight="bold", fontsize=8.5)
        cell.set_height(row_h / fig_h * 1.4)
    elif rtype == "group":
        cell.set_text_props(color="white", fontweight="bold", fontsize=9)
        if col == 0:
            cell.get_text().set_ha("left")
            cell.PAD = 0.05
        cell.set_height(row_h / fig_h * 1.1)
    else:
        dr  = display_rows[row - 1]
        sig = dr["sig"]
        fs  = 8.0
        if col == 0:
            cell.set_text_props(fontsize=fs, fontweight="bold" if sig else "normal")
            cell.get_text().set_ha("left")
            cell.PAD = 0.04
        elif col == FEAT_COL:
            cell.set_text_props(fontsize=FEAT_FS)
        else:
            cell.set_text_props(fontsize=fs)
        cell.set_height(row_h / fig_h)

ax.set_title("Outcome Tag Prediction Results (test set)", fontsize=11,
             fontweight="bold", pad=4)

# ---------------------------------------------------------------------------
# Draw multi-colour feature text over the empty features cells
# ---------------------------------------------------------------------------

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
ax_bbox  = ax.get_window_extent(renderer)


def _draw_feat_text(row_i: int, dr: dict) -> None:
    table_row = row_i + 1
    cell      = table.get_celld()[(table_row, FEAT_COL)]
    cb        = cell.get_window_extent(renderer)

    x_disp = cb.x0 + 5
    y_disp = (cb.y0 + cb.y1) / 2

    items = [(f"↑{f}", GREEN_FG) for f in dr["pos"]] + \
            [(f"↓{f}", RED_FG)   for f in dr["neg"]]

    def _to_ax(xd, yd):
        return (xd - ax_bbox.x0) / ax_bbox.width, (yd - ax_bbox.y0) / ax_bbox.height

    if not items:
        ax.text(*_to_ax(x_disp, y_disp), "—", color="#888888", fontsize=FEAT_FS,
                transform=ax.transAxes, ha="left", va="center", clip_on=True)
        return

    for j, (txt, color) in enumerate(items):
        if j > 0:
            if x_disp >= cb.x1 - 6:
                break
            t = ax.text(*_to_ax(x_disp, y_disp), ", ", color="#444444",
                        fontsize=FEAT_FS, transform=ax.transAxes,
                        ha="left", va="center", clip_on=True)
            fig.canvas.draw()
            x_disp += t.get_window_extent(renderer).width

        if x_disp >= cb.x1 - 6:
            break

        t = ax.text(*_to_ax(x_disp, y_disp), txt, color=color,
                    fontsize=FEAT_FS, transform=ax.transAxes,
                    ha="left", va="center", clip_on=True)
        fig.canvas.draw()
        x_disp += t.get_window_extent(renderer).width


for row_i, dr in enumerate(display_rows):
    if dr["type"] == "data":
        _draw_feat_text(row_i, dr)

# ---------------------------------------------------------------------------
# Console legend
# ---------------------------------------------------------------------------

print(
    "* p < 0.05 (permutation test).  "
    "BSS = Brier Skill Score = 1 − Brier/BrierBase  (green > 0, red ≤ 0).  "
    "WG Pair: green > 0.55, red ≤ 0.55.  "
    "Acc.: green if Acc > Acc.Base, red otherwise.  "
    "↑ features = positive effect; ↓ features = negative effect."
)

fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved → {OUT_PATH}")
