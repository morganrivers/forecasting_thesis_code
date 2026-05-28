#!/usr/bin/env python3
"""
corr_aggregate_significance.py

Column-level aggregate significance for the heatmaps produced by
plot_corr_heatmaps.py.

For each VariableSet, each column (e.g. an environmental category or an
LLM grade) is tested as the *aggregate* signal across the 15 sign-flipped
tag/rating rows. More powerful than per-cell Pearson p-values when many
separately-measured rows point in the same direction.

Methodology (per set):
  1. Sign-flip the BAD-outcome rows so a positive correlation always means
     "good outcome" (matches plot_corr_heatmaps.py).
  2. Estimate the row-row correlation matrix R from the activity-level
     observations (15 sign-flipped tags + rating). Compute effective
     independence: n_eff = n / (1' R 1 / n).
  3. For each column, S = sum_i r_i across rows. Naive variance under
     row independence is n / N. Correlation-corrected variance is
     (1' R 1) / N.
  4. Report sum r, naive z, correlation-corrected z, two-sided p, and a
     per-column sign test.

Reads:
  corr_raw_<set>[_permuted].csv
  corr_partial_<set>[_permuted].csv

Writes:
  aggregate_significance_<set>[_permuted].csv

CLI mirrors plot_corr_heatmaps.py:
  --var-set {env_category,grades,tailoring,region,misc,all}
                                         which set(s) (default all)
  --permute                              load the permuted CSVs and rebuild R
                                         with the same set-specific shuffle
  --seed N                               RNG seed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR / "utils"), str(SRC_DIR / "pipeline"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import G_outcome_tag_train as G
from plot_corr_heatmaps import TAG_DIRECTION, VARIABLE_SETS, VariableSet

TAG_FLIP: dict[str, int] = {k: v for k, v in TAG_DIRECTION.items() if v < 0}

# Conservative working N for variance scaling. Ratings dataset is ~1496
# activities; signed tags drop a few hundred via "not applicable" NaNs.
N_EFF_WORKING = 1400


def build_signed_tag_matrix(
    base_data: pd.DataFrame,
    keep_tags: list[str],
    vs: VariableSet,
    permute: bool,
    seed: int,
) -> pd.DataFrame:
    """Activity-level matrix of the 15 sign-flipped tag/rating signals.

    If permute=True, applies the variable set's permutation to a copy of
    base_data before extracting the tag/rating columns.
    """
    data = vs.permute(base_data, keep_tags, seed) if permute else base_data
    Y = pd.DataFrame(index=data.index)
    for t in keep_tags:
        Y[t] = TAG_FLIP.get(t, +1) * data[t].astype(float)
    Y["overall_rating"] = data["rating"].astype(float)
    return Y


def effective_independence(R: pd.DataFrame) -> tuple[float, float]:
    """Return (sum_R, n_eff) where n_eff = n / (1' R 1 / n)."""
    n = R.shape[0]
    ones = np.ones(n)
    sum_R = float(ones @ R.values @ ones)
    ratio = sum_R / n
    return sum_R, n / ratio


def aggregate_significance(
    M: pd.DataFrame,
    R: pd.DataFrame,
    N_eff: int,
    label: str,
) -> pd.DataFrame:
    """Per-column aggregate z / p, with and without row-row correlation correction."""
    sum_R, _ = effective_independence(R)
    n = R.shape[0]

    M = M.copy()
    for k, s in TAG_FLIP.items():
        if k in M.index:
            M.loc[k] = s * M.loc[k]
    M = M.loc[R.index]

    rows = []
    for c in M.columns:
        r_vec = M[c].values.astype(float)
        pos = int((r_vec > 0).sum())
        neg = int((r_vec < 0).sum())
        n_nonzero = pos + neg
        p_binom = (
            binomtest(max(pos, neg), n_nonzero, 0.5, alternative="two-sided").pvalue
            if n_nonzero > 0
            else np.nan
        )

        s = float(np.nansum(r_vec))
        var_indep = n / N_eff
        var_corr = sum_R / N_eff
        z_naive = s / np.sqrt(var_indep)
        z_corr = s / np.sqrt(var_corr)
        p_naive = 2 * (1 - norm.cdf(abs(z_naive)))
        p_corr = 2 * (1 - norm.cdf(abs(z_corr)))

        rows.append(
            {
                "heatmap": label,
                "category": c,
                "pos_cells": pos,
                "neg_cells": neg,
                "sign_test_p": p_binom,
                "sum_r": s,
                "z_naive_indep": z_naive,
                "p_naive_indep": p_naive,
                "z_corr_rowcorr": z_corr,
                "p_corr_rowcorr": p_corr,
            }
        )
    return pd.DataFrame(rows)


def _stem(base: str, set_name: str, permute: bool) -> str:
    parts = [base, set_name]
    if permute:
        parts.append("permuted")
    return "_".join(parts)


def process_variable_set(
    vs: VariableSet,
    base_data: pd.DataFrame,
    keep_tags: list[str],
    permute: bool,
    seed: int,
) -> None:
    raw_csv = REPO_ROOT / (_stem("corr_raw", vs.name, permute) + ".csv")
    partial_csv = REPO_ROOT / (_stem("corr_partial", vs.name, permute) + ".csv")
    out_csv = REPO_ROOT / (_stem("aggregate_significance", vs.name, permute) + ".csv")

    if not raw_csv.exists() or not partial_csv.exists():
        raise FileNotFoundError(
            f"Missing {raw_csv.name} / {partial_csv.name}. Run "
            f"`plot_corr_heatmaps.py --var-set {vs.name}"
            f"{' --permute' if permute else ''}` first."
        )

    print(f"\n=== Variable set: {vs.label} (suffix={vs.name}) ===")

    Y = build_signed_tag_matrix(base_data, keep_tags, vs, permute=permute, seed=seed)
    R = Y.corr()
    sum_R, n_eff = effective_independence(R)
    mean_off = R.values[np.triu_indices_from(R.values, k=1)].mean()
    print(f"Row-row correlation summary (15 sign-flipped tags+rating):")
    print(f"  mean off-diagonal correlation: {mean_off:+.3f}")
    print(f"  1'R1 / n = {sum_R / R.shape[0]:.2f}")
    print(f"  effective number of independent rows: {n_eff:.2f}")

    raw_M = pd.read_csv(raw_csv, index_col=0)
    par_M = pd.read_csv(partial_csv, index_col=0)

    raw_table = aggregate_significance(raw_M, R, N_EFF_WORKING, label="raw")
    par_table = aggregate_significance(par_M, R, N_EFF_WORKING, label="partial")
    table = pd.concat([raw_table, par_table], ignore_index=True)

    print("\n=== Column-level aggregate significance ===")
    print(
        "  (sign test: per-column 15-row binomial; "
        "naive z: assumes independent rows; "
        "corrected z: uses empirical row-row covariance)"
    )
    for hm_label, sub in table.groupby("heatmap", sort=False):
        print(f"\n--- {hm_label.upper()} heatmap ---")
        cols = [
            "category",
            "pos_cells",
            "neg_cells",
            "sign_test_p",
            "sum_r",
            "z_naive_indep",
            "p_naive_indep",
            "z_corr_rowcorr",
            "p_corr_rowcorr",
        ]
        with pd.option_context(
            "display.float_format", lambda v: f"{v:.4g}", "display.width", 160
        ):
            print(sub[cols].to_string(index=False))

    table.to_csv(out_csv, index=False)
    print(f"\nsaved {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--permute",
        action="store_true",
        help=(
            "Read the permuted CSVs produced by `plot_corr_heatmaps.py "
            "--permute` and apply the same set-specific within-activity "
            "permutation when rebuilding Y."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--var-set",
        choices=list(VARIABLE_SETS.keys()) + ["all"],
        default="all",
        help="Which variable set(s) to process (default: all).",
    )
    args = parser.parse_args()

    sets_to_run = (
        list(VARIABLE_SETS.keys()) if args.var_set == "all" else [args.var_set]
    )

    print("Building feature matrix via G_outcome_tag_train.build_feature_matrix() ...")
    base_data = G.build_feature_matrix()
    tag_df, _ = G.load_applied_tags(G.APPLIED_TAGS)
    keep_tags = [t for t in G.HARDCODED_14_TAGS if t in tag_df.columns]
    base_data = base_data.join(tag_df[keep_tags], how="left")

    for set_key in sets_to_run:
        vs = VARIABLE_SETS[set_key]
        process_variable_set(vs, base_data, keep_tags, args.permute, args.seed)


if __name__ == "__main__":
    main()
