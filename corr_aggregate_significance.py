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
from get_codes_we_like import (
    get_activity_to_codes,
    get_good_bad_and_target_codes,
)
from plot_corr_heatmaps import (
    BMZ_REPORTING_ORG,
    TAG_DIRECTION,
    VARIABLE_SETS,
    VariableSet,
    categorize_activities,
    compute_corr_matrices,
)

TAG_FLIP: dict[str, int] = {k: v for k, v in TAG_DIRECTION.items() if v < 0}

ANSI_GREEN = "\033[32m"
ANSI_RED = "\033[31m"
ANSI_DARK_GREEN = "\033[38;5;22m"
ANSI_DARK_RED = "\033[38;5;52m"
ANSI_GREY = "\033[38;5;244m"
ANSI_RESET = "\033[0m"


def _colorize(text: str, sum_r: float, p_corr: float) -> str:
    if not np.isfinite(p_corr):
        return ANSI_GREY + text + ANSI_RESET
    if p_corr < 0.05:
        if sum_r > 0:
            col = ANSI_DARK_GREEN if p_corr < 0.001 else ANSI_GREEN
        else:
            col = ANSI_DARK_RED if p_corr < 0.001 else ANSI_RED
        return col + text + ANSI_RESET
    return ANSI_GREY + text + ANSI_RESET


def build_signed_tag_matrix(
    base_data: pd.DataFrame,
    keep_tags: list[str],
    vs: VariableSet,
    null_mode: str,
    seed: int,
) -> pd.DataFrame:
    """Activity-level matrix of the 15 sign-flipped tag/rating signals.

    null_mode="within" applies the variable set's within-activity permutation
    (which for env_category permutes Y, affecting R). null_mode="across"
    shuffles X across activities, which leaves Y unchanged, so Y here is
    baseline. null_mode="none" is baseline.
    """
    data = (
        vs.permute(base_data, keep_tags, seed)
        if null_mode == "within"
        else base_data
    )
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
    Y: pd.DataFrame,
    X: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    """Per-column aggregate z / p using per-pair sample sizes.

    For each column c the per-row sample size is
        N_i = #{activities with both X[c] and Y[i] non-NaN}
    and the aggregate variance under H0 is
        Var(sum_r) = w' R w   with w_i = 1 / sqrt(N_i)
    which reduces to (1' R 1) / N when all N_i equal N. The naive variant
    treats rows as independent: Var(sum_r) = sum_i 1 / N_i.
    """
    M = M.copy()
    for k, s in TAG_FLIP.items():
        if k in M.index:
            M.loc[k] = s * M.loc[k]
    M = M.loc[R.index]

    Y_aligned = Y[R.index]
    R_vals = R.values
    row_names = list(Y_aligned.columns)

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

        if c in X.columns:
            common_idx = Y_aligned.index.intersection(X.index)
            x_col = X[c].reindex(common_idx)
            y_sub = Y_aligned.reindex(common_idx)
            x_notna = x_col.notna().to_numpy()
            N_vec = np.array(
                [
                    int((x_notna & y_sub[col].notna().to_numpy()).sum())
                    for col in row_names
                ],
                dtype=float,
            )
        else:
            N_vec = np.array(
                [float(Y_aligned[col].notna().sum()) for col in row_names]
            )

        if len(N_vec) == 0 or (N_vec <= 1).any():
            z_naive = z_corr = np.nan
            n_min = int(N_vec.min()) if len(N_vec) else 0
            n_max = int(N_vec.max()) if len(N_vec) else 0
        else:
            inv_sqrt = 1.0 / np.sqrt(N_vec)
            var_indep = float(np.sum(1.0 / N_vec))
            var_corr = float(inv_sqrt @ R_vals @ inv_sqrt)
            z_naive = s / np.sqrt(var_indep) if var_indep > 0 else np.nan
            z_corr = s / np.sqrt(var_corr) if var_corr > 0 else np.nan
            n_min = int(N_vec.min())
            n_max = int(N_vec.max())

        p_naive = 2 * (1 - norm.cdf(abs(z_naive))) if np.isfinite(z_naive) else np.nan
        p_corr = 2 * (1 - norm.cdf(abs(z_corr))) if np.isfinite(z_corr) else np.nan

        rows.append(
            {
                "heatmap": label,
                "category": c,
                "pos_cells": pos,
                "neg_cells": neg,
                "sign_test_p": p_binom,
                "sum_r": s,
                "n_min": n_min,
                "n_max": n_max,
                "z_naive_indep": z_naive,
                "p_naive_indep": p_naive,
                "z_corr_rowcorr": z_corr,
                "p_corr_rowcorr": p_corr,
            }
        )
    return pd.DataFrame(rows)


def _stem(
    base: str, set_name: str, null_mode: str = "none", bmz_only: bool = False
) -> str:
    parts = [base, set_name]
    if bmz_only:
        parts.append("bmz")
    if null_mode == "within":
        parts.append("permuted")
    elif null_mode == "across":
        parts.append("shuffled")
    return "_".join(parts)


def process_variable_set(
    vs: VariableSet,
    base_data: pd.DataFrame,
    multi_df: pd.DataFrame,
    keep_tags: list[str],
    null_mode: str,
    seed: int,
    bmz_only: bool = False,
    quiet: bool = False,
) -> pd.DataFrame:
    out_csv = REPO_ROOT / (_stem("aggregate_significance", vs.name, null_mode, bmz_only) + ".csv")

    if not quiet:
        print(f"\n=== Variable set: {vs.label} (suffix={vs.name}) ===")

    Y = build_signed_tag_matrix(base_data, keep_tags, vs, null_mode=null_mode, seed=seed)
    R = Y.corr()
    n_nan = int(np.isnan(R.values).sum())
    if n_nan > 0:
        if not quiet:
            print(
                f"  R has {n_nan} NaN cells (small-N pairs); filling with 0 for "
                f"variance scaling"
            )
        R = R.fillna(0.0)
        np.fill_diagonal(R.values, 1.0)
    sum_R, n_eff = effective_independence(R)
    if not quiet:
        mean_off = R.values[np.triu_indices_from(R.values, k=1)].mean()
        print(f"Row-row correlation summary (15 sign-flipped tags+rating):")
        print(f"  mean off-diagonal correlation: {mean_off:+.3f}")
        print(f"  1'R1 / n = {sum_R / R.shape[0]:.2f}")
        print(f"  effective number of independent rows: {n_eff:.2f}")

    if null_mode == "none":
        raw_csv = REPO_ROOT / (_stem("corr_raw", vs.name, null_mode, bmz_only) + ".csv")
        partial_csv = REPO_ROOT / (_stem("corr_partial", vs.name, null_mode, bmz_only) + ".csv")
        if not raw_csv.exists() or not partial_csv.exists():
            bmz_flag = " --bmz-only" if bmz_only else ""
            raise FileNotFoundError(
                f"Missing {raw_csv.name} / {partial_csv.name}. Run "
                f"`plot_corr_heatmaps.py --var-set {vs.name}{bmz_flag}` first."
            )
        raw_M = pd.read_csv(raw_csv, index_col=0)
        par_M = pd.read_csv(partial_csv, index_col=0)
        X = vs.build_X(base_data, multi_df)
    else:
        if not quiet:
            print(
                f"  null_mode={null_mode}, seed={seed}: recomputing raw + partial "
                f"correlation matrices in-process (ignoring any on-disk shuffled CSV)"
            )
        raw_M, par_M, _Y_unsigned, X, _controls = compute_corr_matrices(
            vs, base_data, multi_df, keep_tags, null_mode, seed, verbose=False
        )
    raw_table = aggregate_significance(raw_M, R, Y, X, label="raw")
    par_table = aggregate_significance(par_M, R, Y, X, label="partial")
    table = pd.concat([raw_table, par_table], ignore_index=True)

    if not quiet:
        print("\n=== Column-level aggregate significance ===")
        print(
            "  per-pair N from intersection of non-NaN; sign test: per-column "
            "15-row binomial;\n  naive z: independent rows; corrected z: uses "
            "empirical row-row correlation"
        )
        heatmaps_to_show = ["partial"] if bmz_only else ["raw", "partial"]
        for hm_label in heatmaps_to_show:
            sub = table[table["heatmap"] == hm_label]
            if sub.empty:
                continue
            print(f"\n--- {hm_label.upper()} heatmap ---")
            cols = [
                "category",
                "pos_cells",
                "neg_cells",
                "sign_test_p",
                "sum_r",
                "n_min",
                "n_max",
                "z_naive_indep",
                "p_naive_indep",
                "z_corr_rowcorr",
                "p_corr_rowcorr",
            ]
            with pd.option_context(
                "display.float_format", lambda v: f"{v:.4g}", "display.width", 180
            ):
                print(sub[cols].to_string(index=False))

        table.to_csv(out_csv, index=False)
        print(f"\nsaved {out_csv}")
    return table


def _print_summary(
    results: dict[tuple[str, str], pd.DataFrame],
    set_order: list[str],
) -> None:
    print()
    print("=" * 30 + " SUMMARY " + "=" * 30)
    print()
    print("Metrics")
    print()
    print("  sign_test_p")
    print(
        "    Two sided binomial test on the count of positive vs negative "
        "correlations"
    )
    print("    across the 15 sign flipped tag/rating rows.")
    print(
        "    H0: each row's correlation sign is an independent fair coin flip "
        "(p = 0.5)."
    )
    print()
    print("  p_corr_rowcorr  (row correlation corrected aggregate z, two sided)")
    print("    p value of z = sum_r / sqrt(w' R w).")
    print(
        "      sum_r  = aggregate signal for the column (also shown in the table),"
    )
    print(
        "               equal to the sum across the 15 rows of the per cell"
    )
    print(
        "               Pearson correlation r between the column and that row."
    )
    print(
        "      N_i    = per pair sample size for row i, the count of activities"
    )
    print(
        "               with both the column value and tag/rating row i non-NaN."
    )
    print(
        "      w      = 15-vector with w_i = 1 / sqrt(N_i)."
    )
    print(
        "      R      = empirical 15x15 row row correlation matrix of the signed"
    )
    print("               tag/rating signals.")
    print("      z      = standard normal test statistic for the aggregate signal.")
    print("    H0: the column carries no aggregate linear signal, so E[sum_r] = 0.")
    print()
    print("Colour")
    print(
        f"  {ANSI_GREEN}GREEN{ANSI_RESET}       sum_r > 0 and "
        "0.001 <= p_corr_rowcorr < 0.05"
    )
    print(
        f"  {ANSI_DARK_GREEN}DARK GREEN{ANSI_RESET}  sum_r > 0 and "
        "p_corr_rowcorr < 0.001"
    )
    print(
        f"  {ANSI_RED}RED{ANSI_RESET}         sum_r < 0 and "
        "0.001 <= p_corr_rowcorr < 0.05"
    )
    print(
        f"  {ANSI_DARK_RED}DARK RED{ANSI_RESET}    sum_r < 0 and "
        "p_corr_rowcorr < 0.001"
    )
    print(
        f"  {ANSI_GREY}GREY{ANSI_RESET}        p_corr_rowcorr >= 0.05"
    )

    for set_key in set_order:
        full_table = results.get(("full sample", set_key))
        bmz_table = results.get(("BMZ only", set_key))
        if full_table is None and bmz_table is None:
            continue

        label = VARIABLE_SETS[set_key].label
        print()
        print(f"[{label}]")

        blocks: list[tuple[str, pd.DataFrame]] = []
        if full_table is not None:
            raw_sub = full_table[full_table["heatmap"] == "raw"]
            par_sub = full_table[full_table["heatmap"] == "partial"]
            if not raw_sub.empty:
                blocks.append(("RAW", raw_sub))
            if not par_sub.empty:
                blocks.append(("PARTIAL", par_sub))
        if bmz_table is not None:
            bmz_par = bmz_table[bmz_table["heatmap"] == "partial"]
            if not bmz_par.empty:
                blocks.append(("BMZ PARTIAL", bmz_par))

        canonical_order = list(blocks[0][1]["category"])
        seen = set(canonical_order)
        for _, sub in blocks[1:]:
            for c in sub["category"]:
                if c not in seen:
                    canonical_order.append(c)
                    seen.add(c)

        name_w = (max(len(str(c)) for c in canonical_order) if canonical_order else 8) + 2

        for block_label, sub in blocks:
            sub = sub.set_index("category").reindex(canonical_order).reset_index()
            sub = sub.dropna(subset=["sum_r"])
            print(f"  {block_label}")
            header = (
                f"    {'category':<{name_w}}"
                f"{'sum_r':>9}{'sign_p':>10}{'p_corr':>12}"
                f"{'N_min':>8}{'N_max':>8}"
            )
            print(ANSI_GREY + header + ANSI_RESET)
            for _, row in sub.iterrows():
                line = (
                    f"    {str(row['category']):<{name_w}}"
                    f"{row['sum_r']:>9.3f}"
                    f"{row['sign_test_p']:>10.4g}"
                    f"{row['p_corr_rowcorr']:>12.4g}"
                    f"{int(row['n_min']):>8d}"
                    f"{int(row['n_max']):>8d}"
                )
                print(_colorize(line, row["sum_r"], row["p_corr_rowcorr"]))


def _run_fp_calibration(
    sets_to_run: list[str],
    cohorts: list[tuple[str, pd.DataFrame, bool]],
    keep_tags: list[str],
    activity_to_codes: dict,
    good_codes,
    base_seed: int,
    n_trials: int,
    alpha: float,
) -> None:
    cohort_by_kind: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for cohort_label, cohort_data, bmz_flag in cohorts:
        activity_ids = [str(aid) for aid in cohort_data.index]
        multi_df, _ = categorize_activities(activity_ids, activity_to_codes, good_codes)
        multi_df = multi_df.reindex(activity_ids).fillna(0).astype(int)
        multi_df.index.name = "activity_id"
        kind = "bmz" if bmz_flag else "full"
        cohort_by_kind[kind] = (cohort_data, multi_df)

    if "full" not in cohort_by_kind or "bmz" not in cohort_by_kind:
        raise RuntimeError("fp-calibration needs both full sample and BMZ cohorts")

    full_data, full_multi = cohort_by_kind["full"]
    bmz_data, bmz_multi = cohort_by_kind["bmz"]

    records: list[dict] = []
    for i in range(n_trials):
        trial_seed = base_seed + i
        pick_rng = np.random.default_rng(trial_seed)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  trial {i + 1}/{n_trials} (seed={trial_seed})")
        for set_key in sets_to_run:
            vs = VARIABLE_SETS[set_key]
            full_table = process_variable_set(
                vs, full_data, full_multi, keep_tags,
                null_mode="across", seed=trial_seed,
                bmz_only=False, quiet=True,
            )
            bmz_table = process_variable_set(
                vs, bmz_data, bmz_multi, keep_tags,
                null_mode="across", seed=trial_seed,
                bmz_only=True, quiet=True,
            )
            par_full = full_table[full_table["heatmap"] == "partial"]
            par_bmz = bmz_table[bmz_table["heatmap"] == "partial"]
            common = sorted(set(par_full["category"]) & set(par_bmz["category"]))
            if not common:
                continue
            pick = str(pick_rng.choice(common))
            row_full = par_full.loc[par_full["category"] == pick].iloc[0]
            row_bmz = par_bmz.loc[par_bmz["category"] == pick].iloc[0]
            p_full = float(row_full["p_corr_rowcorr"])
            s_full = float(row_full["sum_r"])
            s_bmz = float(row_bmz["sum_r"])
            sgn_full = int(np.sign(s_full)) if np.isfinite(s_full) else 0
            sgn_bmz = int(np.sign(s_bmz)) if np.isfinite(s_bmz) else 0
            sign_agrees = (sgn_full != 0) and (sgn_full == sgn_bmz)
            flagged_at_alpha = bool(np.isfinite(p_full) and p_full < alpha and sign_agrees)
            records.append({
                "trial": i,
                "seed": trial_seed,
                "var_set": set_key,
                "category": pick,
                "p_full_partial": p_full,
                "sum_r_full": s_full,
                "sum_r_bmz": s_bmz,
                "sgn_full": sgn_full,
                "sgn_bmz": sgn_bmz,
                "sign_agrees": sign_agrees,
                f"flagged_at_alpha_{alpha:g}": flagged_at_alpha,
            })

    df = pd.DataFrame(records)
    out_csv = REPO_ROOT / f"fp_calibration_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nsaved {out_csv}")

    print()
    print("=" * 30 + " FP CALIBRATION " + "=" * 30)
    print(
        f"  n_trials={n_trials}, null=across, base_seed={base_seed}, alpha={alpha}"
    )
    print("  'flagged' = (p_corr_partial_full < alpha) AND (sign(sum_r) agrees with BMZ)")
    header = (
        f"  {'var_set':<14}{'n':>5}{'flagged':>9}{'fp_rate':>10}"
        f"{'fp_no_bmz':>12}{'alpha*_5pct':>14}{'alpha*_no_bmz':>16}"
    )
    print(header)
    for set_key in sets_to_run:
        sub = df[df["var_set"] == set_key]
        n = len(sub)
        if n == 0:
            continue
        flagged_col = f"flagged_at_alpha_{alpha:g}"
        n_flag = int(sub[flagged_col].sum())
        fp_rate = n_flag / n
        n_flag_no_bmz = int(
            (sub["p_full_partial"].astype(float) < alpha).sum()
        )
        fp_rate_no_bmz = n_flag_no_bmz / n

        target = max(1, int(round(0.05 * n)))
        p_eff_bmz = np.where(
            sub["sign_agrees"].to_numpy(),
            sub["p_full_partial"].astype(float).to_numpy(),
            np.inf,
        )
        p_eff_bmz_sorted = np.sort(p_eff_bmz)
        if target <= len(p_eff_bmz_sorted) and np.isfinite(p_eff_bmz_sorted[target - 1]):
            alpha_star = p_eff_bmz_sorted[target - 1]
            alpha_star_str = f"{alpha_star:.4g}"
        else:
            alpha_star_str = "n/a"

        p_no_bmz_sorted = np.sort(sub["p_full_partial"].astype(float).to_numpy())
        if target <= len(p_no_bmz_sorted) and np.isfinite(p_no_bmz_sorted[target - 1]):
            alpha_star_no_bmz = p_no_bmz_sorted[target - 1]
            alpha_star_no_bmz_str = f"{alpha_star_no_bmz:.4g}"
        else:
            alpha_star_no_bmz_str = "n/a"

        print(
            f"  {set_key:<14}{n:>5}{n_flag:>9}{fp_rate:>10.3f}"
            f"{fp_rate_no_bmz:>12.3f}{alpha_star_str:>14}{alpha_star_no_bmz_str:>16}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--permute",
        action="store_true",
        help="Legacy alias for --null-mode within.",
    )
    parser.add_argument(
        "--shuffled",
        action="store_true",
        help="Alias for --null-mode across (X row-shuffle across activities).",
    )
    parser.add_argument(
        "--null-mode",
        choices=["none", "within", "across"],
        default=None,
        help=(
            "Null-check mode. 'within' = legacy within-activity shuffle; "
            "'across' = X row-shuffle across activities (preserves X joint "
            "marginal, breaks X-Y link); 'none' = baseline (default)."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--var-set",
        choices=list(VARIABLE_SETS.keys()) + ["all"],
        default="all",
        help="Which variable set(s) to process (default: all).",
    )
    parser.add_argument(
        "--bmz-only",
        action="store_true",
        help="Run only the BMZ-reporting cohort (default runs both).",
    )
    parser.add_argument(
        "--full-only",
        action="store_true",
        help="Run only the full sample (default runs both full and BMZ).",
    )
    parser.add_argument(
        "--fp-calibration",
        action="store_true",
        help=(
            "Monte Carlo calibration: under shuffled (across) null, loop over "
            "n_trials seeds; per trial pick one random partial column per "
            "var-set and record whether p_corr_partial(full) < alpha AND BMZ "
            "sum_r sign agrees. Forces null_mode=across and both cohorts."
        ),
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=100,
        help="Number of seeds for --fp-calibration (default 100).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Threshold for the headline FP-count row under --fp-calibration.",
    )
    args = parser.parse_args()

    if args.bmz_only and args.full_only:
        parser.error("--bmz-only and --full-only are mutually exclusive")

    if args.permute and args.shuffled:
        parser.error("--permute and --shuffled are mutually exclusive")

    if args.fp_calibration:
        if args.bmz_only or args.full_only:
            parser.error("--fp-calibration runs both cohorts; remove --bmz-only/--full-only")
        null_mode = "across"
    elif args.null_mode is None:
        if args.permute:
            null_mode = "within"
        elif args.shuffled:
            null_mode = "across"
        else:
            null_mode = "none"
    else:
        null_mode = args.null_mode

    sets_to_run = (
        list(VARIABLE_SETS.keys()) if args.var_set == "all" else [args.var_set]
    )

    print("Building feature matrix via G_outcome_tag_train.build_feature_matrix() ...")
    base_data_full = G.build_feature_matrix()

    tag_df, _ = G.load_applied_tags(G.APPLIED_TAGS)
    keep_tags = [t for t in G.HARDCODED_14_TAGS if t in tag_df.columns]
    base_data_full = base_data_full.join(tag_df[keep_tags], how="left")

    activity_to_codes = get_activity_to_codes()
    good_codes, _, _ = get_good_bad_and_target_codes()

    cohorts: list[tuple[str, pd.DataFrame, bool]] = []
    if not args.bmz_only:
        cohorts.append(("full sample", base_data_full, False))
    if not args.full_only:
        if "reporting_orgs" not in base_data_full.columns:
            raise RuntimeError(
                "BMZ cohort requested but 'reporting_orgs' not in feature matrix."
            )
        mask = base_data_full["reporting_orgs"] == BMZ_REPORTING_ORG
        print(f"  BMZ filter: {int(mask.sum())} / {len(base_data_full)} rows kept")
        cohorts.append(("BMZ only", base_data_full.loc[mask].copy(), True))

    if args.fp_calibration:
        _run_fp_calibration(
            sets_to_run=sets_to_run,
            cohorts=cohorts,
            keep_tags=keep_tags,
            activity_to_codes=activity_to_codes,
            good_codes=good_codes,
            base_seed=args.seed,
            n_trials=args.n_trials,
            alpha=args.alpha,
        )
        return

    results: dict[tuple[str, str], pd.DataFrame] = {}
    for cohort_label, cohort_data, bmz_flag in cohorts:
        print()
        print("#" * 70)
        print(f"# Cohort: {cohort_label}  (rows={len(cohort_data)})")
        print("#" * 70)

        activity_ids = [str(aid) for aid in cohort_data.index]
        multi_df, _ = categorize_activities(
            activity_ids, activity_to_codes, good_codes
        )
        multi_df = multi_df.reindex(activity_ids).fillna(0).astype(int)
        multi_df.index.name = "activity_id"

        for set_key in sets_to_run:
            vs = VARIABLE_SETS[set_key]
            table = process_variable_set(
                vs, cohort_data, multi_df, keep_tags, null_mode, args.seed,
                bmz_only=bmz_flag,
            )
            results[(cohort_label, set_key)] = table

    _print_summary(results, sets_to_run)


if __name__ == "__main__":
    main()
