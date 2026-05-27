"""
plot_sliding_window.py
======================
Standalone script that generates sliding_window_combined.png.

Mirrors the sliding-window section of print_key_results.py:
  - Builds full model data via E_overall_rating_extrapolate_scaling.build_model_data()
  - Runs analysis_18_sliding_window_distance for test-set cohorts 2016+2017 and 2018+2019
  - Saves the combined delta plot to src/pipeline/sliding_window_combined.png

WARNING: slow (~10-20 min) — trains RF+ET for each of 10 sliding windows × 2 cohorts.

Run from: forecasting_thesis_code/ root
  python3 plot_sliding_window.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

REPO_ROOT    = Path(__file__).resolve().parent
UTILS_DIR    = REPO_ROOT / "src" / "utils"
PIPELINE_DIR = REPO_ROOT / "src" / "pipeline"
for _p in [str(UTILS_DIR), str(PIPELINE_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from A_overall_rating_fit_and_evaluate import add_per_org_mode_baseline, NUM_ORGS_KEEP
from E_overall_rating_extrapolate_scaling import build_model_data, _metrics, RF_PARAMS
from ml_models import run_random_forest_median_impute_noclip

OUT_DIR = PIPELINE_DIR

# ---------------------------------------------------------------------------
# Sliding window analysis (from iati use_val_and_train_to_estimate_generalizability_to_test.py)
# ---------------------------------------------------------------------------


def analysis_18_sliding_window_distance(
    data: pd.DataFrame,
    y: pd.Series,
    train_idx,
    val_idx,
    feature_cols: list,
    n_window: int = 450,
    n_windows: int = 10,
    out_suffix: str = "",
    eval_override_idx=None,
) -> pd.DataFrame:
    """
    Sliding window distance analysis.

    Fix N_train=n_window. Slide through pool = train_idx ∪ val_idx sorted by
    start_date. Evaluate RF+ET only on eval_override_idx for each window.

    X-axis: mean start year of training window.
    Y-axis: R² and POP on the fixed eval set.
    """
    data = data.copy()
    if "start_year" not in data.columns:
        data["start_year"] = data["start_date"].dt.year

    if eval_override_idx is not None:
        eval_idx = eval_override_idx
        pool_idx = train_idx.append(val_idx)
        eval_label = "test"
    else:
        raise ValueError("eval_override_idx required")

    print("\n" + "=" * 80)
    print(f"SLIDING WINDOW DISTANCE (RF+ET only, N_train={n_window})")
    print(f"Eval: {eval_label}  |  {n_windows} windows")
    print("=" * 80)

    pool_sorted = data.loc[pool_idx].sort_values("start_date").index
    n_pool      = len(pool_sorted)
    print(f"\nPool: {n_pool}  Eval: {len(eval_idx)}")

    if n_pool < n_window:
        print("  Pool too small — skipping.")
        return pd.DataFrame()

    max_start = n_pool - n_window
    starts    = np.linspace(0, max_start, n_windows).astype(int)
    yt        = y.loc[eval_idx].astype(float).to_numpy()

    rows = []
    for i, start in enumerate(starts):
        window_idx = pool_sorted[start : start + n_window]
        mean_year  = data.loc[window_idx, "start_year"].mean()
        min_year   = int(data.loc[window_idx, "start_year"].min())
        max_year   = int(data.loc[window_idx, "start_year"].max())

        print(f"\n  Window {i+1}/{n_windows}: years {min_year}–{max_year}  "
              f"mean={mean_year:.1f}  training RF+ET (delta)...")

        org_cols = [f"rep_org_{j}" for j in range(NUM_ORGS_KEEP)]
        add_per_org_mode_baseline(
            data, y, window_idx, eval_idx,
            org_cols=org_cols,
            out_col="_win_org_mode",
        )
        _org_win_cols = [c for c in org_cols if c not in feature_cols]
        _feat_win = feature_cols + _org_win_cols
        all_win_idx = window_idx.append(eval_idx)
        y_delta_win = y.copy().astype(float)
        y_delta_win.loc[all_win_idx] -= data.loc[all_win_idx, "_win_org_mode"]
        data["_rating_delta_win"] = y_delta_win

        rf_delta, _ = run_random_forest_median_impute_noclip(
            data=data, feature_cols=_feat_win, target_col="_rating_delta_win",
            train_index=window_idx, rf_params=RF_PARAMS,
            ensemble_with_extratrees=True,
        )
        rf_series = np.clip(
            pd.Series(rf_delta, index=data.index) + data["_win_org_mode"], 1.0, 6.0
        )
        m = _metrics(yt, rf_series.loc[eval_idx].astype(float).to_numpy())

        print(f"    R²={m['R2']:.4f}  POP={m['Pairwise']:.4f}")
        rows.append({
            "window":    i + 1,
            "mean_year": mean_year,
            "min_year":  min_year,
            "max_year":  max_year,
            "R2":        m["R2"],
            "POP":       m["Pairwise"],
        })

    df = pd.DataFrame(rows)
    print(f"\n{'Win':>4}  {'mean_yr':>8}  {'range':>12}  {'R²':>8}  {'POP':>8}")
    print("-" * 48)
    for _, r in df.iterrows():
        print(f"{int(r['window']):>4}  {r['mean_year']:>8.1f}  "
              f"{r['min_year']:>4}–{r['max_year']:<4}  "
              f"{r['R2']:>8.4f}  {r['POP']:>8.4f}")

    # Individual window plot
    x = df["mean_year"].to_numpy(dtype=float)
    def _lin(xarr, yarr):
        mask = np.isfinite(yarr)
        xm, ym = xarr[mask], yarr[mask]
        xbar, ybar = xm.mean(), ym.mean()
        b = np.sum((xm - xbar) * (ym - ybar)) / np.sum((xm - xbar) ** 2)
        return ybar - b * xbar, b

    a_r2,  b_r2  = _lin(x, df["R2"].to_numpy())
    a_pop, b_pop = _lin(x, df["POP"].to_numpy())
    eval_midpoint = float(data.loc[eval_idx, "start_year"].mean())
    x_line = np.linspace(x.min(), x.max(), 200)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    for ax, col, a, b, ylabel, title in [
        (ax1, "R2",  a_r2,  b_r2,  "R²",  f"R² vs mean training year\n(RF+ET, N={n_window})"),
        (ax2, "POP", a_pop, b_pop, "POP", f"POP vs mean training year\n(RF+ET, N={n_window})"),
    ]:
        ax.scatter(x, df[col].to_numpy(), color="steelblue", zorder=5, s=60)
        ax.plot(x_line, a + b * x_line, "r--", linewidth=1.5, label=f"slope {b:+.4f}/yr")
        ax.axvline(eval_midpoint, color="grey", linestyle=":", linewidth=1,
                   label=f"eval midpoint {eval_midpoint:.1f}")
        ax.set_xlabel("Mean training year")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    suffix = f"_{out_suffix}" if out_suffix else ""
    ind_path = OUT_DIR / f"sliding_window_distance{suffix}.png"
    fig.savefig(ind_path, dpi=300)
    plt.close(fig)
    print(f"Plot saved → {ind_path}")
    return df


def plot_sliding_window_combined(
    df1: pd.DataFrame, eval_years1: list,
    df2: pd.DataFrame, eval_years2: list,
) -> None:
    """Combined delta plot for two sliding-window runs (from iati use_val_and_train file)."""
    def _prep(df, eval_years):
        df = df.copy()
        df["gap"] = np.mean(eval_years) - df["mean_year"]
        df = df.sort_values("gap").reset_index(drop=True)
        df["delta_R2"]  = df["R2"]  - df["R2"].iloc[0]
        df["delta_POP"] = df["POP"] - df["POP"].iloc[0]
        return df

    d1 = _prep(df1, eval_years1)
    d2 = _prep(df2, eval_years2)

    label1 = "eval " + "+".join(str(y) for y in eval_years1)
    label2 = "eval " + "+".join(str(y) for y in eval_years2)
    colors = ["steelblue", "darkorange"]

    def _lin(x, y):
        xb, yb = x.mean(), y.mean()
        b = np.sum((x - xb) * (y - yb)) / np.sum((x - xb) ** 2)
        return yb - b * xb, b

    FS = 30

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 14), sharex=True)

    for ax, col, scale, ylabel in [
        (ax1, "delta_R2",  1,   "ΔR²"),
        (ax2, "delta_POP", 100, "ΔPairwise Probability (%)"),
    ]:
        for df, label, color in [(d1, label1, colors[0]), (d2, label2, colors[1])]:
            x  = df["gap"].to_numpy(dtype=float)
            yv = df[col].to_numpy(dtype=float) * scale
            ax.scatter(x, yv, color=color, zorder=5, s=120, label=label)

        x_all  = np.concatenate([d1["gap"].to_numpy(), d2["gap"].to_numpy()])
        yv_all = np.concatenate([d1[col].to_numpy() * scale, d2[col].to_numpy() * scale])
        a, b = _lin(x_all, yv_all)
        x_line = np.linspace(x_all.min(), x_all.max(), 200)
        ax.plot(x_line, a + b * x_line, "k--", linewidth=2.5,
                label=f"combined slope {b:+.4f}/yr")

        ax.axhline(0, color="grey", linewidth=1.0, alpha=0.5)
        ax.set_ylabel(ylabel, fontsize=FS)
        ax.tick_params(axis="both", labelsize=FS - 2)
        ax.legend(fontsize=FS - 2)
        ax.grid(True, alpha=0.3)

    ax2.set_xlabel("Gap: eval year − mean training year  (years)", fontsize=FS)
    fig.suptitle(
        "Sliding window, 450 training points,\nRF+ET performance delta vs train-test gap",
        fontsize=FS + 2,
    )
    fig.tight_layout()
    out_path = OUT_DIR / "sliding_window_combined.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"\nCombined plot saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

print("Building model data (~3-5 min)...")
bmd_data, bmd_y, bmd_train, bmd_val, bmd_held, bmd_feats, _ = build_model_data()

test_syears       = bmd_data.loc[bmd_held, "start_date"].dt.year
test_idx_2016_2017 = bmd_held[test_syears.isin([2016, 2017]).values]
test_idx_2018_2019 = bmd_held[test_syears.isin([2018, 2019]).values]

print(f"\nTest cohort 2016+2017: {len(test_idx_2016_2017)} activities")
print(f"Test cohort 2018+2019: {len(test_idx_2018_2019)} activities")

df_2016_2017 = analysis_18_sliding_window_distance(
    bmd_data, bmd_y, bmd_train, bmd_val, bmd_feats,
    eval_override_idx=test_idx_2016_2017, out_suffix="2016_2017",
)
df_2018_2019 = analysis_18_sliding_window_distance(
    bmd_data, bmd_y, bmd_train, bmd_val, bmd_feats,
    eval_override_idx=test_idx_2018_2019, out_suffix="2018_2019",
)

plot_sliding_window_combined(df_2016_2017, [2016, 2017], df_2018_2019, [2018, 2019])
