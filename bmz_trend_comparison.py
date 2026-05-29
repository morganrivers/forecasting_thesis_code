#!/usr/bin/env python3
"""
bmz_trend_comparison.py

Side-by-side comparison of the full-data correlation findings against the
BMZ-only subset. For each VariableSet column, reports:

  full_sum_r       aggregate signed correlation across the 15 outcome rows
                   (sign-flipped so positive = good outcome) on full data
  bmz_sum_r        same on the BMZ-only subset
  full_z_corr      row-correlation-corrected z (full)
  bmz_z_corr       row-correlation-corrected z (BMZ)
  bmz_null_z       z under across-activity X shuffle null for BMZ-only
  sign_agree       True if full_sum_r and bmz_sum_r have the same sign
  |bmz_z|>|null_z| True if BMZ raw signal is above its own permutation noise

Reads the aggregate_significance_<set>[_bmz][_shuffled].csv outputs.

Output:
  bmz_trend_comparison_<heatmap>.csv  (one each for raw and partial)
  prints a text table to stdout
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR / "utils"), str(SRC_DIR / "pipeline"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from plot_corr_heatmaps import VARIABLE_SETS


def _load(stem: str) -> pd.DataFrame | None:
    p = REPO_ROOT / f"{stem}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


def compare_one_set(set_name: str) -> dict[str, pd.DataFrame]:
    full = _load(f"aggregate_significance_{set_name}")
    bmz = _load(f"aggregate_significance_{set_name}_bmz")
    full_null = _load(f"aggregate_significance_{set_name}_shuffled")
    bmz_null = _load(f"aggregate_significance_{set_name}_bmz_shuffled")

    if full is None or bmz is None:
        raise FileNotFoundError(
            f"Missing aggregate_significance CSVs for set {set_name}. "
            f"Run plot_corr_heatmaps.py + corr_aggregate_significance.py with and "
            f"without --bmz-only first."
        )

    out: dict[str, pd.DataFrame] = {}
    for hm in ("raw", "partial"):
        f = full[full["heatmap"] == hm].set_index("category")
        b = bmz[bmz["heatmap"] == hm].set_index("category")

        cats = list(f.index)
        rows = []
        for c in cats:
            if c not in b.index:
                continue
            full_s = f.loc[c, "sum_r"]
            bmz_s = b.loc[c, "sum_r"]
            full_z = f.loc[c, "z_corr_rowcorr"]
            bmz_z = b.loc[c, "z_corr_rowcorr"]
            full_p = f.loc[c, "p_corr_rowcorr"]
            bmz_p = b.loc[c, "p_corr_rowcorr"]
            full_sign = b.loc[c, "sign_test_p"]
            bmz_sign = b.loc[c, "sign_test_p"]
            full_null_z = (
                full_null[
                    (full_null["heatmap"] == hm) & (full_null["category"] == c)
                ]["z_corr_rowcorr"].iloc[0]
                if full_null is not None
                else float("nan")
            )
            bmz_null_z = (
                bmz_null[(bmz_null["heatmap"] == hm) & (bmz_null["category"] == c)][
                    "z_corr_rowcorr"
                ].iloc[0]
                if bmz_null is not None
                else float("nan")
            )

            sign_agree = (full_s * bmz_s) > 0
            bmz_above_noise = (
                abs(bmz_z) > abs(bmz_null_z)
                if pd.notna(bmz_null_z)
                else None
            )

            rows.append(
                {
                    "category": c,
                    "full_sum_r": full_s,
                    "bmz_sum_r": bmz_s,
                    "full_z_corr": full_z,
                    "bmz_z_corr": bmz_z,
                    "full_null_z": full_null_z,
                    "bmz_null_z": bmz_null_z,
                    "full_p_corr": full_p,
                    "bmz_p_corr": bmz_p,
                    "bmz_sign_p": bmz_sign,
                    "sign_agree": sign_agree,
                    "bmz_above_noise": bmz_above_noise,
                }
            )
        out[hm] = pd.DataFrame(rows)
    return out


def main() -> None:
    overall_rows = []
    for set_name in VARIABLE_SETS.keys():
        print(f"\n{'=' * 78}")
        print(f"VariableSet: {set_name}")
        print(f"{'=' * 78}")
        try:
            tables = compare_one_set(set_name)
        except FileNotFoundError as e:
            print(f"SKIP: {e}")
            continue

        for hm, table in tables.items():
            out_path = REPO_ROOT / f"bmz_trend_comparison_{set_name}_{hm}.csv"
            table.to_csv(out_path, index=False)

            print(f"\n--- {hm.upper()} heatmap ---")
            cols_show = [
                "category",
                "full_sum_r",
                "bmz_sum_r",
                "full_z_corr",
                "bmz_z_corr",
                "bmz_null_z",
                "bmz_p_corr",
                "sign_agree",
                "bmz_above_noise",
            ]
            with pd.option_context(
                "display.float_format",
                lambda v: f"{v:+.3f}",
                "display.width",
                200,
                "display.max_colwidth",
                40,
            ):
                print(table[cols_show].to_string(index=False))
            print(f"saved {out_path.name}")

            table_with_meta = table.copy()
            table_with_meta.insert(0, "heatmap", hm)
            table_with_meta.insert(0, "var_set", set_name)
            overall_rows.append(table_with_meta)

    if overall_rows:
        big = pd.concat(overall_rows, ignore_index=True)
        big.to_csv(REPO_ROOT / "bmz_trend_comparison_all.csv", index=False)
        print(f"\nsaved bmz_trend_comparison_all.csv ({len(big)} rows)")

        bucks = big[~big["sign_agree"]].copy()
        print("\n" + "=" * 78)
        print("ROWS WHERE BMZ FLIPS SIGN VS FULL DATA")
        print("=" * 78)
        if bucks.empty:
            print("None -- BMZ agrees in direction with full data on every column.")
        else:
            cols_show = [
                "var_set",
                "heatmap",
                "category",
                "full_sum_r",
                "bmz_sum_r",
                "full_z_corr",
                "bmz_z_corr",
                "bmz_null_z",
                "bmz_above_noise",
            ]
            with pd.option_context(
                "display.float_format",
                lambda v: f"{v:+.3f}",
                "display.width",
                200,
                "display.max_colwidth",
                40,
            ):
                print(bucks[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
