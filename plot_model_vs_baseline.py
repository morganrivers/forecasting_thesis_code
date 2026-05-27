"""
plot_model_vs_baseline.py
=========================
Standalone script that generates model_vs_baseline.png — two-panel figure showing:
  Top:    Model Ranking Skill (within-group pairwise ordering probability,
          grouped by reporting_org + start_year, same as A_overall_rating_fit_and_evaluate.py)
  Bottom: Model R²
Both panels compare the risks-column baseline against the RF model (pred_rf),
with 2000-sample bootstrap 95% CIs.

Reads:
  data/rating_model_outputs/predictions.csv
  data/best_model_predictions.csv
  data/info_for_activity_forecasting_old_transaction_types.csv

Output: src/pipeline/model_vs_baseline.png  (300 DPI)
"""

from __future__ import annotations

import argparse
import pickle
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--tag-importances", action="store_true",
                    help="Also save feature-group importance bar charts for the 7 bolded outcome tags")
ARGS = parser.parse_args()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT            = Path(__file__).resolve().parent
MODEL_DIR            = REPO_ROOT / "data" / "rating_model_outputs"
PREDICTIONS_CSV      = MODEL_DIR / "predictions.csv"
BEST_MODEL_PREDS_CSV = REPO_ROOT / "data" / "best_model_predictions.csv"
INFO_CSV             = REPO_ROOT / "data" / "info_for_activity_forecasting_old_transaction_types.csv"
FEAT_IMP_CSV         = MODEL_DIR / "feature_importances.csv"
TAG_MODELS_PKL       = REPO_ROOT / "data" / "outcome_tags" / "tag_models_nolimits_test.pkl"

BOLDED_TAGS: dict[str, str] = {
    "tag_closing_date_extended":        "Closing Date Extended",
    "tag_project_restructured":         "Project Restructured",
    "tag_targets_revised":              "Targets Revised",
    "tag_funds_cancelled_or_unutilized": "Funds Cancelled or Unused",
    "tag_over_budget_success":          "Over Budget",
    "tag_funds_reallocated":            "Funds Reallocated",
    "tag_targets_met_or_exceeded_success": "Targets Met or Exceeded",
}

MODEL_COL   = "pred_rf"
N_BOOTSTRAP = 2000
RNG_SEED    = 42

# ---------------------------------------------------------------------------
# Helpers (inlined from src/utils/scoring_metrics.py and feature_engineering.py)
# ---------------------------------------------------------------------------


def _pick_start_date(row):
    for c in ["actual_start_date", "original_planned_start_date", "txn_first_date"]:
        if c in row and pd.notna(row[c]):
            return row[c]
    return pd.NaT


def _within_group_pairwise_ordering_prob(y_true, y_pred, groups) -> dict:
    """Size-weighted within-group pairwise ordering probability (excl. true and pred ties).
    Groups are reporting_org + start_year strings, matching A_overall_rating_fit_and_evaluate.py."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    groups = np.asarray(groups)

    group_probs: list[float] = []
    group_sizes: list[int] = []
    n_pairs = 0

    for g in np.unique(groups):
        mask = groups == g
        yt, yp = y_true[mask], y_pred[mask]
        valid = np.isfinite(yt) & np.isfinite(yp)
        yt, yp = yt[valid], yp[valid]
        if len(yt) < 2:
            continue
        i_idx, j_idx = np.triu_indices(len(yt), k=1)
        dt = yt[i_idx] - yt[j_idx]
        dp = yp[i_idx] - yp[j_idx]
        nontied_true = dt != 0
        dt, dp = dt[nontied_true], dp[nontied_true]
        nontied_pred = dp != 0
        dt, dp = dt[nontied_pred], dp[nontied_pred]
        if len(dt) == 0:
            continue
        n_pairs += len(dt)
        group_probs.append(int(np.sum(dt * dp > 0)) / len(dt))
        group_sizes.append(len(yt))

    if not group_probs:
        return {"prob": float("nan"), "n_pairs": n_pairs, "n_groups": 0}
    prob = float(np.average(group_probs, weights=np.array(group_sizes, dtype=float)))
    return {"prob": prob, "n_pairs": n_pairs, "n_groups": len(group_probs)}


def _r2(y_true, y_pred) -> float:
    return float(r2_score(y_true, y_pred))


def _bootstrap_ci_wg(y_true, y_pred, groups, n_bootstrap=N_BOOTSTRAP, seed=RNG_SEED):
    """Bootstrap CI for within-group pairwise, resampling individual observations."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    boot = []
    for _ in range(n_bootstrap):
        bi = rng.choice(n, size=n, replace=True)
        val = _within_group_pairwise_ordering_prob(y_true[bi], y_pred[bi], groups[bi])["prob"]
        if np.isfinite(val):
            boot.append(val)
    boot = np.array(boot)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _bootstrap_ci(y_true, y_pred, metric_fn, n_bootstrap=N_BOOTSTRAP, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot = np.empty(n_bootstrap)
    for k in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot[k] = metric_fn(y_true[idx], y_pred[idx])
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _compute_per_org_mode_preds(train_df, target_df):
    org_modes = {}
    for org, grp in train_df.groupby("reporting_orgs"):
        rounded = grp["y_true"].round().dropna()
        if len(rounded):
            org_modes[org] = float(Counter(rounded.astype(int)).most_common(1)[0][0])
    global_mode = float(
        Counter(train_df["y_true"].round().dropna().astype(int)).most_common(1)[0][0]
    )
    return np.array([
        org_modes.get(org, global_mode) if pd.notna(org) else global_mode
        for org in target_df["reporting_orgs"]
    ], dtype=float)


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

print("Loading data...")
preds = pd.read_csv(PREDICTIONS_CSV)

info_cols = ["activity_id", "reporting_orgs",
             "actual_start_date", "original_planned_start_date", "txn_first_date"]
info = pd.read_csv(INFO_CSV, usecols=info_cols)
for c in ["actual_start_date", "original_planned_start_date", "txn_first_date"]:
    info[c] = pd.to_datetime(info[c], errors="coerce")
info["start_year"] = info.apply(_pick_start_date, axis=1).dt.year

preds = preds.merge(
    info[["activity_id", "reporting_orgs", "start_year"]],
    on="activity_id", how="left",
)

train_df = preds[preds["split"] == "train"].copy()
test_df  = preds[preds["split"] == "test"].copy()

bmp_model = pd.read_csv(BEST_MODEL_PREDS_CSV, usecols=["activity_id", MODEL_COL])
bmp_model_map = dict(zip(bmp_model["activity_id"], bmp_model[MODEL_COL]))

y_true_test = test_df["y_true"].to_numpy(dtype=float)
y_pred_test = np.array([bmp_model_map.get(a, np.nan) for a in test_df["activity_id"]], dtype=float)
y_mode_test = _compute_per_org_mode_preds(train_df, test_df)

bmp_risks = pd.read_csv(BEST_MODEL_PREDS_CSV, usecols=["activity_id", "risks"])
bmp_risks_test = test_df[["activity_id"]].merge(bmp_risks, on="activity_id", how="left")
y_risks_test = bmp_risks_test["risks"].to_numpy(dtype=float)

# Groups: reporting_org + "_" + start_year (matches A_overall_rating_fit_and_evaluate.py)
groups_test = (
    test_df["reporting_orgs"].astype(str)
    + "_"
    + test_df["start_year"].astype(str)
).to_numpy()

valid_mask = np.isfinite(y_risks_test) & np.isfinite(y_true_test)

# ---------------------------------------------------------------------------
# Compute metrics + bootstrap CIs
# ---------------------------------------------------------------------------

print("Computing metrics and bootstrap CIs (within-group pairwise, 2000 samples)...")

val_pairwise       = _within_group_pairwise_ordering_prob(y_true_test, y_pred_test, groups_test)["prob"]
pw_lo, pw_hi       = _bootstrap_ci_wg(y_true_test, y_pred_test, groups_test)

val_pairwise_risks = _within_group_pairwise_ordering_prob(
    y_true_test[valid_mask], y_risks_test[valid_mask], groups_test[valid_mask]
)["prob"]
pwr_lo, pwr_hi     = _bootstrap_ci_wg(
    y_true_test[valid_mask], y_risks_test[valid_mask], groups_test[valid_mask]
)

val_r2_best        = _r2(y_true_test, y_pred_test)
r2_lo, r2_hi       = _bootstrap_ci(y_true_test, y_pred_test, _r2)

val_r2_base        = _r2(y_true_test, y_mode_test)
r2b_lo, r2b_hi     = _bootstrap_ci(y_true_test, y_mode_test, _r2)

print(f"  Risks baseline pairwise: {val_pairwise_risks:.4f}  [{pwr_lo:.4f}, {pwr_hi:.4f}]")
print(f"  Model pairwise:          {val_pairwise:.4f}  [{pw_lo:.4f}, {pw_hi:.4f}]")
print(f"  Baseline R²:             {val_r2_base:.4f}  [{r2b_lo:.4f}, {r2b_hi:.4f}]")
print(f"  Model R²:                {val_r2_best:.4f}  [{r2_lo:.4f}, {r2_hi:.4f}]")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

print("Generating plot...")
BASE_FS = 20

fig, (ax_pw, ax_r2) = plt.subplots(2, 1, figsize=(6, 10))

pw_points = [
    (1, val_pairwise_risks, pwr_lo, pwr_hi, "Risks baseline", "#888888"),
    (2, val_pairwise,       pw_lo,  pw_hi,  "Model",          "steelblue"),
]
r2_points = [
    (1, val_r2_base, r2b_lo, r2b_hi, "Baseline", "#888888"),
    (2, val_r2_best, r2_lo,  r2_hi,  "Model",    "steelblue"),
]

for ax, points, ylabel, title, is_bottom in [
    (ax_pw, pw_points, "Ranking Skill", "Model Ranking Skill", False),
    (ax_r2, r2_points, "R²",            "Model R²",            True),
]:
    for x, v, lo, hi, lbl, col in points:
        ax.errorbar(
            x, v,
            yerr=[[v - lo], [hi - v]],
            fmt="o", color=col, markersize=10,
            capsize=8, capthick=2, elinewidth=2,
            label=f"{lbl}: {v:.3f}",
        )
    ax.set_xticks([p[0] for p in points])
    ax.set_xticklabels([p[4] for p in points], fontsize=BASE_FS)
    ax.set_ylabel(ylabel, fontsize=BASE_FS)
    ax.set_title(title, fontsize=BASE_FS)
    all_lo = min(p[2] for p in points)
    all_hi = max(p[3] for p in points)
    pad = (all_hi - all_lo) * 0.25
    ax.set_ylim(all_lo - pad, all_hi + pad)
    ax.set_xlim([0.5, 2.5])
    ax.tick_params(axis="y", labelsize=BASE_FS * 0.85)
    ax.legend(fontsize=BASE_FS * 0.8, loc="upper left")
    ax.grid(True, alpha=0.3, axis="y")
    if not is_bottom:
        ax.tick_params(labelbottom=False)

fig.tight_layout()
out_path = REPO_ROOT / "src" / "pipeline" / "model_vs_baseline.png"
fig.savefig(out_path, dpi=300)
plt.close(fig)
print(f"Saved → {out_path}")

# ---------------------------------------------------------------------------
# Feature importances (from print_key_results.py SLIDE 5)
# ---------------------------------------------------------------------------

print("\nLoading feature importances...")
feat_imp = pd.read_csv(FEAT_IMP_CSV).dropna(subset=["importance"])

EMBEDDING_FEATURES = {"umap3_x", "umap3_y", "umap3_z", "country_distance", "sector_distance"}
LLM_GRADE_FEATURES = {
    "finance", "integratedness", "implementer_performance",
    "targets", "context", "risks", "complexity",
}
GOVERNANCE_FEATURES = {
    "governance_composite",
    "wgi_control_of_corruption_est", "wgi_political_stability_est",
    "wgi_government_effectiveness_est", "wgi_regulatory_quality_est",
    "wgi_rule_of_law_est", "cpia_score", "gdp_percap",
}
STRUCTURAL_FEATURES = {
    "planned_duration", "planned_expenditure", "expenditure_per_year_log",
    "log_planned_expenditure", "activity_scope", "finance_is_loan",
    "expenditure_x_complexity",
}

total_imp  = float(feat_imp["importance"].sum())

def _feat_pct(mask):
    return feat_imp[mask]["importance"].sum() / total_imp * 100

embed_pct  = _feat_pct(feat_imp["feature"].isin(EMBEDDING_FEATURES))
llm_pct    = _feat_pct(feat_imp["feature"].isin(LLM_GRADE_FEATURES))
govern_pct = _feat_pct(feat_imp["feature"].isin(GOVERNANCE_FEATURES))
struct_pct = _feat_pct(feat_imp["feature"].isin(STRUCTURAL_FEATURES))
sector_pct = _feat_pct(feat_imp["feature"].str.startswith("sector_cluster_"))
region_pct = _feat_pct(feat_imp["feature"].str.startswith("region_"))

top5_imp    = feat_imp.nlargest(5, "importance")[["feature", "importance", "delta_r2"]]
top10_shift = feat_imp.nlargest(10, "importance")[["feature", "delta_pred_1sd", "sd_train", "importance"]]

print()
print("--- SLIDE 5: Feature importances (tab-separated for paste into table) ---")
rows = [
    ("Language Model Grades",                  llm_pct),
    ("Planned Expenditure & Duration, Size",   struct_pct),
    ("Geographic Region",                      region_pct),
    ("Language Model Embeddings",              embed_pct),
    ("Governance & GDP per capita",            govern_pct),
    ("Planned per-sector expenditures",        sector_pct),
]
for label, pct in rows:
    print(f"{label}\t{pct:.1f}%")
print()

# Bar chart of feature group importances
labels = [r[0] for r in rows]
pcts   = [r[1] for r in rows]
order  = sorted(range(len(pcts)), key=lambda i: pcts[i])
labels_sorted = [labels[i] for i in order]
pcts_sorted   = [pcts[i]   for i in order]

fig_bar, ax_bar = plt.subplots(figsize=(9, 5))
bars = ax_bar.barh(labels_sorted, pcts_sorted, color="steelblue")
for bar, pct in zip(bars, pcts_sorted):
    ax_bar.text(
        bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
        f"{round(pct)}%", va="center", ha="left", fontsize=13,
    )
ax_bar.set_xlabel("% of model prediction shift", fontsize=13)
ax_bar.set_title("Feature Group Importances", fontsize=14)
ax_bar.set_xlim(0, max(pcts_sorted) * 1.18)
ax_bar.tick_params(axis="y", labelsize=12)
ax_bar.tick_params(axis="x", labelsize=11)
ax_bar.grid(True, axis="x", alpha=0.3)
fig_bar.tight_layout()
bar_path = REPO_ROOT / "src" / "pipeline" / "feature_groups.png"
fig_bar.savefig(bar_path, dpi=300)
plt.close(fig_bar)
print(f"Saved → {bar_path}")


print("  Top 5 features by RF importance:")
for _, row in top5_imp.iterrows():
    dr2 = f"{row['delta_r2']:.4f}" if pd.notna(row.get("delta_r2")) else "---"
    print(f" * {row['feature']:<45}  imp={row['importance']:.4f}  ΔR²={dr2}")
print()
print("  Top 10 features by rating shift per 1 SD (signed):")
print(f"  {'Feature':<45}  {'Δrating/1SD':>12}  {'SD(train)':>10}  {'Direction'}")
print("  " + "-" * 80)
for _, row in top10_shift.iterrows():
    direction = "↑ higher rating" if row["delta_pred_1sd"] > 0 else "↓ lower rating"
    print(f"  {row['feature']:<45}  {row['delta_pred_1sd']:>+12.4f}  {row['sd_train']:>10.3f}  {direction}")

# ---------------------------------------------------------------------------
# Tag feature-group importances  (only with --tag-importances)
# ---------------------------------------------------------------------------

if ARGS.tag_importances:
    print("\nGenerating tag feature-group importance charts...")

    TAG_EMBED_FEATS   = {"umap3_x", "umap3_y", "umap3_z", "country_distance", "sector_distance"}
    TAG_LLM_FEATS     = {
        "finance", "integratedness", "implementer_performance",
        "targets", "context", "risks", "complexity",
    }
    TAG_GOVERN_FEATS  = {
        "governance_composite", "gdp_percap", "gdp_x_duration",
        "governance_x_complexity", "cpia_score",
        "wgi_control_of_corruption_est", "wgi_political_stability_est",
        "wgi_government_effectiveness_est", "wgi_regulatory_quality_est",
        "wgi_rule_of_law_est",
    }
    TAG_STRUCT_FEATS  = {
        "planned_duration", "planned_expenditure", "expenditure_per_year_log",
        "log_planned_expenditure", "activity_scope", "finance_is_loan",
        "expenditure_x_complexity",
    }

    def _tag_group_pcts(feat_cols: list[str], importances: np.ndarray) -> list[tuple[str, float]]:
        feats = np.asarray(feat_cols)
        total = importances.sum()
        if total == 0:
            return []

        def _pct(mask):
            return float(importances[mask].sum() / total * 100)

        llm_m     = np.isin(feats, list(TAG_LLM_FEATS))
        struct_m  = np.isin(feats, list(TAG_STRUCT_FEATS))
        region_m  = np.array([f.startswith("region_") for f in feats])
        embed_m   = np.isin(feats, list(TAG_EMBED_FEATS))
        govern_m  = np.isin(feats, list(TAG_GOVERN_FEATS))
        sector_m  = np.array([f.startswith("sector_cluster_") for f in feats])
        org_m     = np.array([f.startswith("rep_org_") for f in feats])

        rows = [
            ("Language Model Grades",                 _pct(llm_m)),
            ("Planned Expenditure & Duration, Size",  _pct(struct_m)),
            ("Geographic Region",                     _pct(region_m)),
            ("Language Model Embeddings",             _pct(embed_m)),
            ("Governance & GDP per capita",           _pct(govern_m)),
            ("Planned per-sector expenditures",       _pct(sector_m)),
            ("Reporting Org",                         _pct(org_m)),
        ]
        return [(lbl, pct) for lbl, pct in rows if pct > 0]

    with open(TAG_MODELS_PKL, "rb") as _f:
        tag_store = pickle.load(_f)
    tag_model_dict = tag_store["models"]

    for tag_key, tag_label in BOLDED_TAGS.items():
        if tag_key not in tag_model_dict:
            print(f"  WARNING: {tag_key} not found in {TAG_MODELS_PKL.name}, skipping")
            continue

        entry      = tag_model_dict[tag_key]
        feat_cols_ = entry["feature_cols"]
        imp_rf     = entry["rf"].feature_importances_
        imp_et     = entry["extra"].feature_importances_
        imp_avg    = (imp_rf + imp_et) / 2.0

        rows_ = _tag_group_pcts(feat_cols_, imp_avg)
        rows_ = sorted(rows_, key=lambda x: x[1])

        labels_ = [r[0] for r in rows_]
        pcts_   = [r[1] for r in rows_]

        fig_t, ax_t = plt.subplots(figsize=(9, 5))
        bars_ = ax_t.barh(labels_, pcts_, color="steelblue")
        for bar_, pct_ in zip(bars_, pcts_):
            ax_t.text(
                bar_.get_width() + 0.3, bar_.get_y() + bar_.get_height() / 2,
                f"{round(pct_)}%", va="center", ha="left", fontsize=13,
            )
        ax_t.set_xlabel("% of ensemble importance", fontsize=13)
        ax_t.set_title(f"Feature Group Importances — {tag_label}", fontsize=14)
        ax_t.set_xlim(0, max(pcts_) * 1.18)
        ax_t.tick_params(axis="y", labelsize=12)
        ax_t.tick_params(axis="x", labelsize=11)
        ax_t.grid(True, axis="x", alpha=0.3)
        fig_t.tight_layout()

        safe_name = tag_key.replace("tag_", "").replace("_success", "")
        out_t = REPO_ROOT / "src" / "pipeline" / f"tag_importances_{safe_name}.png"
        fig_t.savefig(out_t, dpi=300)
        plt.close(fig_t)
        print(f"  Saved → {out_t}")
