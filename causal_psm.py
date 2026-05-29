#!/usr/bin/env python3
"""
causal_psm.py

Causal inference for the effect of each treatment variable on the per-activity
composite outcome score, using either:

  * AIPW  (default) – Augmented Inverse Probability Weighting, doubly robust.
    Uses ALL observations after propensity trimming; SE from influence function.
  * PSM   (--method psm) – 1:1 nearest-neighbour propensity score matching.
    Discards unmatched units; p-value from paired t-test on matched pairs.

Composite outcome (activity-level analogue of sum_r):
  Y_i = mean_t [ direction_t * tag_{i,t} ]  over HARDCODED_14_TAGS
  where direction_t = TAG_DIRECTION[t] (+1 good outcome, -1 bad outcome).

Treatment assignment:
  Binary X column (0/1): used directly as treatment T.
  Continuous X column:   T = 1 if X >= median(X), else T = 0.

Confounders:
  G.get_feature_cols(data) minus the VariableSet's excluded_controls rule,
  plus start_year -- matching compute_corr_matrices in plot_corr_heatmaps.py.
  Imputed to column median; standardized before logistic regression.

AIPW method:
  1. Fit logistic regression for e(Z) = P(T=1|Z).
  2. Trim to activities with e(Z) in (PS_TRIM_LO, PS_TRIM_HI).
  3. Fit outcome models mu1=E[Y|T=1,Z] and mu0=E[Y|T=0,Z] via Ridge on
     treated/control subsets respectively.
  4. DR score: phi_i = (mu1_i - mu0_i)
                       + T_i * (Y_i - mu1_i) / e_i
                       - (1-T_i) * (Y_i - mu0_i) / (1-e_i)
  5. ATE = mean(phi),  SE = std(phi)/sqrt(n),  p = 2-sided normal z-test.
  6. 95% bootstrap CI by resampling phi scores.

PSM method:
  1-3. Same propensity fitting and trimming.
  4. 1:1 nearest-neighbour matching on logit(PS), without replacement,
     caliper = LOGIT_CALIPER SD of logit(PS).
  5. ATE = mean(Y_t - Y_c) on matched pairs.
  6. 95% bootstrap CI (N_BOOT resamples of matched pair differences).
  7. Paired t-test p-value on matched differences.

Colour (terminal output):
  DARK GREEN  ate > 0, p < 0.001
  GREEN       ate > 0, 0.001 <= p < 0.05
  DARK RED    ate < 0, p < 0.001
  RED         ate < 0, 0.001 <= p < 0.05
  GREY        p >= 0.05

Writes:
  causal_<method>_<set>[_bmz].csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.stats import norm, ttest_rel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR / "utils"), str(SRC_DIR / "pipeline"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import G_outcome_tag_train as G
from get_codes_we_like import get_activity_to_codes, get_good_bad_and_target_codes
from plot_corr_heatmaps import (
    BMZ_REPORTING_ORG,
    TAG_DIRECTION,
    VARIABLE_SETS,
    VariableSet,
    categorize_activities,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PS_TRIM_LO = 0.05       # trim propensity scores below this
PS_TRIM_HI = 0.95       # trim propensity scores above this
N_BOOT = 500            # bootstrap resamples for CI
MIN_OBS = 20            # minimum observations (AIPW) or matched pairs (PSM)
LOGIT_CALIPER = 0.25    # PSM caliper: max |logit(PS)| difference in SD units
RIDGE_ALPHA = 1.0       # regularization for outcome models in AIPW

ANSI_GREEN = "\033[32m"
ANSI_RED = "\033[31m"
ANSI_DARK_GREEN = "\033[38;5;22m"
ANSI_DARK_RED = "\033[38;5;52m"
ANSI_GREY = "\033[38;5;244m"
ANSI_RESET = "\033[0m"


def _colorize(text: str, ate: float, p: float) -> str:
    if not np.isfinite(p) or not np.isfinite(ate):
        return ANSI_GREY + text + ANSI_RESET
    if p < 0.05:
        if ate > 0:
            col = ANSI_DARK_GREEN if p < 0.001 else ANSI_GREEN
        else:
            col = ANSI_DARK_RED if p < 0.001 else ANSI_RED
        return col + text + ANSI_RESET
    return ANSI_GREY + text + ANSI_RESET


# ---------------------------------------------------------------------------
# Composite outcome
# ---------------------------------------------------------------------------

def build_outcome(data: pd.DataFrame, keep_tags: list[str]) -> pd.Series:
    """Per-activity mean of sign-flipped binary tag values.

    Activities with no non-NaN tags are set to NaN.
    """
    parts = []
    for t in keep_tags:
        if t not in data.columns:
            continue
        direction = TAG_DIRECTION.get(t, +1)
        parts.append(direction * data[t].astype(float))
    if not parts:
        return pd.Series(np.nan, index=data.index, name="Y_composite")
    Y = pd.concat(parts, axis=1).mean(axis=1, skipna=True)
    all_nan = pd.concat(parts, axis=1).isna().all(axis=1)
    Y[all_nan] = np.nan
    return Y.rename("Y_composite")


# ---------------------------------------------------------------------------
# Shared propensity / pre-processing helpers
# ---------------------------------------------------------------------------

def _fit_propensity(T: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Return P(T=1|Z) for each row; Z must already be imputed and scaled."""
    lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=0)
    lr.fit(Z, T)
    return lr.predict_proba(Z)[:, 1].astype(float)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _base_result(T_raw: np.ndarray) -> dict:
    return {
        "n_raw": int(len(T_raw)),
        "n_treated_raw": int((T_raw == 1).sum()),
        "n_control_raw": int((T_raw == 0).sum()),
        "ate": np.nan,
        "ate_ci_lower": np.nan,
        "ate_ci_upper": np.nan,
        "p_value": np.nan,
        "naive_diff": np.nan,
        "ps_mean_treated": np.nan,
        "ps_mean_control": np.nan,
    }


# ---------------------------------------------------------------------------
# AIPW estimator
# ---------------------------------------------------------------------------

def estimate_ate_aipw(
    T_raw: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    rng: np.random.Generator,
) -> dict:
    """Augmented IPW (doubly-robust) ATE estimate.

    Uses all observations after propensity trimming.  Consistent if either
    the propensity model or the outcome model is correctly specified.

    Returns a dict with 'ate', 'p_value', 'n_used', etc.
    """
    result = _base_result(T_raw)
    result["n_used"] = 0

    ps = _fit_propensity(T_raw.astype(int), Z)
    result["ps_mean_treated"] = float(ps[T_raw == 1].mean()) if (T_raw == 1).any() else np.nan
    result["ps_mean_control"] = float(ps[T_raw == 0].mean()) if (T_raw == 0).any() else np.nan

    keep = (ps > PS_TRIM_LO) & (ps < PS_TRIM_HI)
    T = T_raw[keep]
    Y_k = Y[keep]
    ps_k = ps[keep]
    Z_k = Z[keep]

    n_t = int((T == 1).sum())
    n_c = int((T == 0).sum())
    result["n_treated_trimmed"] = n_t
    result["n_control_trimmed"] = n_c

    if n_t < 5 or n_c < 5:
        return result

    n = int(keep.sum())
    result["n_used"] = n
    result["naive_diff"] = float(Y_k[T == 1].mean() - Y_k[T == 0].mean())
    result["Y_mean_treated"] = float(Y_k[T == 1].mean())
    result["Y_mean_control"] = float(Y_k[T == 0].mean())

    # Outcome models fitted on treated/control subsets separately
    mu1_model = Ridge(alpha=RIDGE_ALPHA)
    mu1_model.fit(Z_k[T == 1], Y_k[T == 1])
    mu1 = mu1_model.predict(Z_k)

    mu0_model = Ridge(alpha=RIDGE_ALPHA)
    mu0_model.fit(Z_k[T == 0], Y_k[T == 0])
    mu0 = mu0_model.predict(Z_k)

    # Doubly-robust influence-function scores
    e = np.clip(ps_k, 1e-6, 1 - 1e-6)
    phi = (
        (mu1 - mu0)
        + T * (Y_k - mu1) / e
        - (1 - T) * (Y_k - mu0) / (1 - e)
    )

    ate = float(np.mean(phi))
    se = float(np.std(phi, ddof=1) / np.sqrt(n))
    result["ate"] = ate

    if se > 0:
        z_stat = ate / se
        result["p_value"] = float(2 * (1 - norm.cdf(abs(z_stat))))

    # Bootstrap CI by resampling phi scores (faster than full bootstrap)
    if n >= 2:
        boot_ates = np.array([
            rng.choice(phi, size=n, replace=True).mean()
            for _ in range(n_boot)
        ])
        result["ate_ci_lower"] = float(np.percentile(boot_ates, 2.5))
        result["ate_ci_upper"] = float(np.percentile(boot_ates, 97.5))

    return result


# ---------------------------------------------------------------------------
# PSM estimator
# ---------------------------------------------------------------------------

def _nn_match(
    logit_ps: np.ndarray,
    T: np.ndarray,
    caliper: float,
) -> tuple[np.ndarray, np.ndarray]:
    """1:1 nearest-neighbour PSM without replacement on logit(PS)."""
    treated_pos = np.where(T == 1)[0]
    control_pos = np.where(T == 0)[0]

    if len(treated_pos) == 0 or len(control_pos) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    ctrl_logit = logit_ps[control_pos].reshape(-1, 1)
    tree = KDTree(ctrl_logit)
    trt_logit = logit_ps[treated_pos].reshape(-1, 1)
    dists, nn_idx = tree.query(trt_logit, k=1, workers=1)
    dists = dists.ravel()
    nn_idx = nn_idx.ravel()

    valid = dists <= caliper
    treated_pos = treated_pos[valid]
    nn_idx = nn_idx[valid]

    used: set[int] = set()
    keep_t, keep_c = [], []
    order = np.argsort(dists[valid])
    for i in order:
        c_local = nn_idx[i]
        if c_local not in used:
            keep_t.append(treated_pos[i])
            keep_c.append(control_pos[c_local])
            used.add(c_local)

    return np.array(keep_t, dtype=int), np.array(keep_c, dtype=int)


def _bootstrap_psm(
    Y_t: np.ndarray, Y_c: np.ndarray, n_boot: int, rng: np.random.Generator
) -> tuple[float, float]:
    """95% bootstrap CI for ATE = mean(Y_t - Y_c) on matched pairs."""
    n = len(Y_t)
    if n < 2:
        return np.nan, np.nan
    diffs = Y_t - Y_c
    boot_ates = np.array([
        rng.choice(diffs, size=n, replace=True).mean() for _ in range(n_boot)
    ])
    return float(np.percentile(boot_ates, 2.5)), float(np.percentile(boot_ates, 97.5))


def estimate_ate_psm(
    T_raw: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    *,
    caliper: float = LOGIT_CALIPER,
    n_boot: int = N_BOOT,
    rng: np.random.Generator,
) -> dict:
    """1:1 nearest-neighbour PSM ATE estimate."""
    result = _base_result(T_raw)
    result["n_matched"] = 0

    ps = _fit_propensity(T_raw.astype(int), Z)
    result["ps_mean_treated"] = float(ps[T_raw == 1].mean()) if (T_raw == 1).any() else np.nan
    result["ps_mean_control"] = float(ps[T_raw == 0].mean()) if (T_raw == 0).any() else np.nan

    keep = (ps > PS_TRIM_LO) & (ps < PS_TRIM_HI)
    T = T_raw[keep]
    Y_trim = Y[keep]
    ps_trim = ps[keep]

    n_t = int((T == 1).sum())
    n_c = int((T == 0).sum())
    result["n_treated_trimmed"] = n_t
    result["n_control_trimmed"] = n_c

    if n_t < 5 or n_c < 5:
        return result

    result["naive_diff"] = float(Y_trim[T == 1].mean() - Y_trim[T == 0].mean())

    logit_ps = _logit(ps_trim)
    sd_logit = float(np.std(logit_ps)) or 1.0
    cal_scaled = caliper * sd_logit

    idx_t, idx_c = _nn_match(logit_ps, T, caliper=cal_scaled)
    result["n_matched"] = int(len(idx_t))

    if result["n_matched"] < MIN_OBS:
        return result

    Y_t = Y_trim[idx_t]
    Y_c = Y_trim[idx_c]
    result["Y_mean_treated_matched"] = float(np.nanmean(Y_t))
    result["Y_mean_control_matched"] = float(np.nanmean(Y_c))
    result["ate"] = float(np.nanmean(Y_t - Y_c))

    lo, hi = _bootstrap_psm(Y_t, Y_c, n_boot=n_boot, rng=rng)
    result["ate_ci_lower"] = lo
    result["ate_ci_upper"] = hi

    diffs = Y_t - Y_c
    valid = np.isfinite(diffs)
    if valid.sum() >= 2:
        _, pval = ttest_rel(Y_t[valid], Y_c[valid])
        result["p_value"] = float(pval)

    return result


# ---------------------------------------------------------------------------
# Per-variable-set runner
# ---------------------------------------------------------------------------

def process_variable_set(
    vs: VariableSet,
    base_data: pd.DataFrame,
    multi_df: pd.DataFrame,
    keep_tags: list[str],
    *,
    method: str = "aipw",
    bmz_only: bool = False,
    seed: int = 42,
    quiet: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    Y_series = build_outcome(base_data, keep_tags)
    feat_cols_all = G.get_feature_cols(base_data)
    X = vs.build_X(base_data, multi_df)

    base_data = base_data.copy()
    base_data["start_year"] = base_data["start_date"].dt.year.astype(float)

    rows = []
    for c in X.columns:
        x_col = X[c]
        x_vals = pd.to_numeric(x_col, errors="coerce")

        unique_vals = x_vals.dropna().unique()
        is_binary = set(unique_vals).issubset({0, 1, 0.0, 1.0})

        if is_binary:
            T_series = x_vals
            threshold_str = "binary"
        else:
            med = float(x_vals.median())
            T_series = (x_vals >= med).astype(float)
            threshold_str = f">=median({med:.3g})"

        excluded = vs.excluded_controls(base_data, feat_cols_all, c)
        ctrl_cols = [
            col
            for col in feat_cols_all + ["start_year"]
            if col not in excluded and col in base_data.columns
        ]

        joint = pd.DataFrame({"T": T_series, "Y": Y_series}, index=base_data.index)
        for col in ctrl_cols:
            joint[col] = pd.to_numeric(base_data[col], errors="coerce")

        joint = joint.dropna(subset=["T", "Y"])
        if len(joint) < MIN_OBS * 2:
            rows.append({"category": c, "threshold": threshold_str, "n_matched": 0})
            continue

        T_arr = joint["T"].to_numpy(dtype=float)
        Y_arr = joint["Y"].to_numpy(dtype=float)

        Z_df = joint[ctrl_cols].apply(pd.to_numeric, errors="coerce")
        col_medians = Z_df.median()
        Z_df = Z_df.fillna(col_medians)
        Z_df = Z_df.loc[:, Z_df.std() > 0]
        if Z_df.shape[1] == 0:
            rows.append({"category": c, "threshold": threshold_str, "n_matched": 0})
            continue

        scaler = StandardScaler()
        Z_arr = scaler.fit_transform(Z_df.to_numpy(dtype=float))

        if not quiet:
            n_t = int((T_arr == 1).sum())
            n_c = int((T_arr == 0).sum())
            print(
                f"  {c:<45s}  T=1:{n_t:>5d}  T=0:{n_c:>5d}  "
                f"controls:{Z_arr.shape[1]:>3d}  threshold:{threshold_str}"
            )

        if method == "aipw":
            est = estimate_ate_aipw(T_arr, Y_arr, Z_arr, rng=rng)
        else:
            est = estimate_ate_psm(T_arr, Y_arr, Z_arr, rng=rng)

        row = {"category": vs.display_col(c), "threshold": threshold_str}
        row.update(est)
        rows.append(row)

    out = pd.DataFrame(rows)
    stem = f"causal_{method}_{vs.name}" + ("_bmz" if bmz_only else "")
    out_csv = REPO_ROOT / f"{stem}.csv"
    out.to_csv(out_csv, index=False)
    if not quiet:
        print(f"\n  saved {out_csv}")
    return out


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def _print_summary(
    results: dict[tuple[str, str], pd.DataFrame],
    set_order: list[str],
    method: str,
) -> None:
    method_label = "AIPW (Augmented Inverse Probability Weighting)" if method == "aipw" else "PSM (1:1 nearest-neighbour propensity score matching)"
    print()
    print("=" * 30 + f" CAUSAL ESTIMATES [{method.upper()}] " + "=" * 30)
    print()
    print(f"Method: {method_label}")
    if method == "aipw":
        print("DR score: phi_i = (mu1-mu0) + T*(Y-mu1)/e - (1-T)*(Y-mu0)/(1-e)")
        print(f"Outcome models: Ridge(alpha={RIDGE_ALPHA}), p-value from normal z-test")
    else:
        print(f"Caliper: {LOGIT_CALIPER} SD of logit(PS)")
        print(f"Min matched pairs to report: {MIN_OBS}")
    print(f"Propensity trim: ({PS_TRIM_LO}, {PS_TRIM_HI})")
    print(f"Bootstrap CI samples: {N_BOOT}")
    print()
    print("Outcome Y_i = mean_t[direction_t * tag_{i,t}] over 14 tags")
    print("ATE = E[Y(T=1)] - E[Y(T=0)]")
    print()
    print("Colour")
    print(f"  {ANSI_GREEN}GREEN{ANSI_RESET}       ATE > 0 and 0.001 <= p < 0.05")
    print(f"  {ANSI_DARK_GREEN}DARK GREEN{ANSI_RESET}  ATE > 0 and p < 0.001")
    print(f"  {ANSI_RED}RED{ANSI_RESET}         ATE < 0 and 0.001 <= p < 0.05")
    print(f"  {ANSI_DARK_RED}DARK RED{ANSI_RESET}    ATE < 0 and p < 0.001")
    print(f"  {ANSI_GREY}GREY{ANSI_RESET}        p >= 0.05 or insufficient data")

    size_col = "n_used" if method == "aipw" else "n_matched"

    for set_key in set_order:
        full_table = results.get(("full sample", set_key))
        bmz_table = results.get(("BMZ only", set_key))
        if full_table is None and bmz_table is None:
            continue

        label = VARIABLE_SETS[set_key].label
        print()
        print(f"[{label}]")

        for cohort_label, tbl in [("Full sample", full_table), ("BMZ only", bmz_table)]:
            if tbl is None or tbl.empty:
                continue
            tbl = tbl.dropna(subset=["ate"])
            if tbl.empty:
                print(f"  {cohort_label}: no estimates (insufficient data)")
                continue

            name_w = max(len(str(x)) for x in tbl["category"]) + 2
            size_hdr = "n_used" if method == "aipw" else "matched"
            print(f"  {cohort_label}")
            header = (
                f"    {'category':<{name_w}}"
                f"{'ATE':>9}{'95%CI_lo':>10}{'95%CI_hi':>10}"
                f"{'p-value':>10}{size_hdr:>8}{'naive':>9}"
            )
            print(ANSI_GREY + header + ANSI_RESET)

            for _, row in tbl.iterrows():
                ate = row.get("ate", np.nan)
                p = row.get("p_value", np.nan)
                ci_lo = row.get("ate_ci_lower", np.nan)
                ci_hi = row.get("ate_ci_upper", np.nan)
                n_sz = row.get(size_col, 0)
                naive = row.get("naive_diff", np.nan)

                if not np.isfinite(ate):
                    line = f"    {str(row['category']):<{name_w}}{'N/A':>9}"
                    print(ANSI_GREY + line + ANSI_RESET)
                    continue

                ci_str = (
                    f"[{ci_lo:+.3f},{ci_hi:+.3f}]"
                    if (np.isfinite(ci_lo) and np.isfinite(ci_hi))
                    else "  [n/a, n/a]"
                )
                p_str = f"{p:.4g}" if np.isfinite(p) else "  n/a"
                naive_str = f"{naive:+.4f}" if np.isfinite(naive) else "   n/a"
                n_sz_int = int(n_sz) if np.isfinite(n_sz) else 0
                line = (
                    f"    {str(row['category']):<{name_w}}"
                    f"{ate:>+9.4f}"
                    f"{ci_lo:>+10.4f}{ci_hi:>+10.4f}"
                    f"{p_str:>10}"
                    f"{n_sz_int:>8d}"
                    f"{naive_str:>9}"
                )
                print(_colorize(line, ate, p))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Causal inference for composite outcome over 14 binary tags.\n"
            "Default method: AIPW (doubly robust, uses all observations).\n"
            "Use --method psm for 1:1 propensity score matching."
        )
    )
    parser.add_argument(
        "--method",
        choices=["aipw", "psm"],
        default="aipw",
        help="Estimation method: aipw (default, doubly robust) or psm (1:1 matching).",
    )
    parser.add_argument(
        "--var-set",
        choices=list(VARIABLE_SETS.keys()) + ["all"],
        default="all",
        help="Which variable set(s) to process (default: all).",
    )
    parser.add_argument(
        "--bmz-only",
        action="store_true",
        help="Run only the BMZ-reporting cohort.",
    )
    parser.add_argument(
        "--full-only",
        action="store_true",
        help="Run only the full sample (default runs both full and BMZ).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.bmz_only and args.full_only:
        parser.error("--bmz-only and --full-only are mutually exclusive")

    sets_to_run = (
        list(VARIABLE_SETS.keys()) if args.var_set == "all" else [args.var_set]
    )

    print(f"Method: {args.method.upper()}")
    print("Building feature matrix ...")
    base_data_full = G.build_feature_matrix()

    tag_df, _ = G.load_applied_tags(G.APPLIED_TAGS)
    keep_tags = [t for t in G.HARDCODED_14_TAGS if t in tag_df.columns]
    base_data_full = base_data_full.join(tag_df[keep_tags], how="left")

    print(
        f"Feature matrix: {base_data_full.shape[0]} activities, "
        f"{len(keep_tags)} tags available"
    )

    activity_to_codes = get_activity_to_codes()
    good_codes, _, _ = get_good_bad_and_target_codes()

    cohorts: list[tuple[str, pd.DataFrame, bool]] = []
    if not args.bmz_only:
        cohorts.append(("full sample", base_data_full, False))
    if not args.full_only:
        mask = base_data_full["reporting_orgs"] == BMZ_REPORTING_ORG
        print(f"BMZ filter: {int(mask.sum())} / {len(base_data_full)} rows")
        cohorts.append(("BMZ only", base_data_full.loc[mask].copy(), True))

    results: dict[tuple[str, str], pd.DataFrame] = {}

    for cohort_label, cohort_data, bmz_flag in cohorts:
        print()
        print("#" * 70)
        print(f"# Cohort: {cohort_label}  (rows={len(cohort_data)})")
        print("#" * 70)

        activity_ids = [str(aid) for aid in cohort_data.index]
        multi_df, _ = categorize_activities(activity_ids, activity_to_codes, good_codes)
        multi_df = multi_df.reindex(activity_ids).fillna(0).astype(int)
        multi_df.index.name = "activity_id"

        for set_key in sets_to_run:
            vs = VARIABLE_SETS[set_key]
            print(f"\n=== Variable set: {vs.label} ===")
            tbl = process_variable_set(
                vs, cohort_data, multi_df, keep_tags,
                method=args.method,
                bmz_only=bmz_flag,
                seed=args.seed,
            )
            results[(cohort_label, set_key)] = tbl

    _print_summary(results, sets_to_run, method=args.method)


if __name__ == "__main__":
    main()
