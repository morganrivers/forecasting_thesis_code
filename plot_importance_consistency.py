import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--suffix", default="", help="Suffix appended to tag importances filename")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
RATING_PATH = "data/rating_model_outputs/feature_importances.csv"
TAG_PATH = f"data/outcome_tags/tag_feature_importances{args.suffix}.csv"

rating_df = pd.read_csv(RATING_PATH)
tag_df = pd.read_csv(TAG_PATH)

# ---------------------------------------------------------------------------
# Feature group assignment
# ---------------------------------------------------------------------------
LM_GRADES = {"finance", "integratedness", "implementer_performance", "targets", "context", "risks", "complexity"}
PLAN_EXP = {"planned_duration", "planned_expenditure", "expenditure_per_year_log",
            "log_planned_expenditure", "activity_scope", "finance_is_loan", "expenditure_x_complexity"}
LM_EMBED = {"umap3_x", "umap3_y", "umap3_z", "country_distance", "sector_distance"}
GOV_GDP = {"governance_composite", "cpia_score", "gdp_percap", "gdp_x_duration", "governance_x_complexity"}

GROUP_ORDER = [
    "Language Model Grades",
    "Planned Expenditure & Duration, Size",
    "Language Model Embeddings",
    "Governance & GDP",
    "Geographic Region",
    "Planned per-sector expenditures",
    "Reporting Org",
]

TAG_DISPLAY = {
    "overall_rating": "Overall Rating",
    "tag_closing_date_extended": "Closing Date Extended",
    "tag_funds_cancelled_or_unutilized": "Funds Cancelled or Unutilized",
    "tag_funds_reallocated": "Funds Reallocated",
    "tag_high_disbursement": "High Disbursement",
    "tag_improved_financial_performance": "Improved Financial Performance",
    "tag_over_budget_success": "Over Budget",
    "tag_project_restructured": "Project Restructured",
    "tag_targets_met_or_exceeded_success": "Targets Met or Exceeded",
    "tag_targets_revised": "Targets Revised",
}


def display_name(src: str) -> str:
    return TAG_DISPLAY.get(src, src.replace("tag_", "").replace("_", " ").title())


def assign_group(feat: str) -> str:
    if feat in LM_GRADES:
        return "Language Model Grades"
    if feat in PLAN_EXP:
        return "Planned Expenditure & Duration, Size"
    if feat in LM_EMBED:
        return "Language Model Embeddings"
    if feat in GOV_GDP or feat.startswith("wgi_"):
        return "Governance & GDP"
    if feat.startswith("region_"):
        return "Geographic Region"
    if feat.startswith("sector_cluster_"):
        return "Planned per-sector expenditures"
    if feat.startswith("rep_org_"):
        return "Reporting Org"
    return "Other"


# ---------------------------------------------------------------------------
# Build per-source importance series (abs delta_pred_1sd)
# ---------------------------------------------------------------------------
rating_df["group"] = rating_df["feature"].apply(assign_group)
rating_df["abs_delta"] = rating_df["delta_pred_1sd"].abs()

tag_df["group"] = tag_df["feature"].apply(assign_group)
tag_df["abs_delta"] = tag_df["delta_pred_1sd"].abs()

tags = sorted(tag_df["tag"].unique())

# ---------------------------------------------------------------------------
# Compute group percentages per source
# ---------------------------------------------------------------------------
def group_pcts(df: pd.DataFrame, groups: list[str]) -> pd.Series:
    total = df["abs_delta"].sum()
    result = {}
    for g in groups:
        subset = df.loc[df["group"] == g, "abs_delta"].sum()
        result[g] = 100.0 * subset / total if total > 0 else 0.0
    return pd.Series(result)


rating_pcts = group_pcts(rating_df, GROUP_ORDER)

tag_pcts = {}
for tag in tags:
    tdf = tag_df[tag_df["tag"] == tag]
    tag_pcts[tag] = group_pcts(tdf, GROUP_ORDER)

# ---------------------------------------------------------------------------
# Sort groups by overall_rating % descending (used throughout)
# ---------------------------------------------------------------------------
sorted_groups = rating_pcts.sort_values(ascending=False).index.tolist()

# ---------------------------------------------------------------------------
# Stat 1: Feature count table
# ---------------------------------------------------------------------------
rating_feat_by_group = rating_df.groupby("group")["feature"].nunique()

tag_feat_counts = []
for tag in tags:
    tdf = tag_df[tag_df["tag"] == tag]
    tag_feat_counts.append(tdf.groupby("group")["feature"].nunique())
tag_feat_df = pd.DataFrame(tag_feat_counts, index=tags)

count_table = pd.DataFrame({
    "group": GROUP_ORDER,
    "n_in_rating_model": [rating_feat_by_group.get(g, 0) for g in GROUP_ORDER],
    "n_in_tag_models_median": [tag_feat_df[g].median() if g in tag_feat_df.columns else 0 for g in GROUP_ORDER],
    "n_in_tag_models_min": [tag_feat_df[g].min() if g in tag_feat_df.columns else 0 for g in GROUP_ORDER],
    "n_in_tag_models_max": [tag_feat_df[g].max() if g in tag_feat_df.columns else 0 for g in GROUP_ORDER],
})
print("\n=== 1. Feature count table ===")
print(count_table.to_string(index=False))

# ---------------------------------------------------------------------------
# Stat 2: Per-source group importance % table
# ---------------------------------------------------------------------------
pct_table = pd.DataFrame({"overall_rating": rating_pcts})
for tag in tags:
    pct_table[tag] = tag_pcts[tag]
pct_table.index.name = "group"

print("\n=== 2. Per-source group importance % ===")
print(pct_table.round(1).to_string())

# ---------------------------------------------------------------------------
# Stat 3: Spearman rank correlation vs overall rating
# ---------------------------------------------------------------------------
print("\n=== 3. Spearman rank correlation (tag groups vs overall_rating groups) ===")
print(f"{'tag':<45} {'spearman_r':>10} {'p-value':>10}")
for tag in tags:
    r, p = spearmanr(rating_pcts[GROUP_ORDER], tag_pcts[tag][GROUP_ORDER])
    print(f"{tag:<45} {r:>10.3f} {p:>10.4f}")

# ---------------------------------------------------------------------------
# Stat 4: Per-group summary across tags
# ---------------------------------------------------------------------------
tag_pct_matrix = pd.DataFrame({tag: tag_pcts[tag] for tag in tags})  # rows=groups
summary = pd.DataFrame({
    "overall_rating_pct": rating_pcts,
    "tag_mean_pct": tag_pct_matrix.mean(axis=1),
    "tag_std_pct": tag_pct_matrix.std(axis=1),
    "tag_min_pct": tag_pct_matrix.min(axis=1),
    "tag_max_pct": tag_pct_matrix.max(axis=1),
})
summary = summary.sort_values("overall_rating_pct", ascending=False)

print("\n=== 4. Per-group summary across tags ===")
print(summary.round(2).to_string())

# ---------------------------------------------------------------------------
# Stat 5: Feature count vs importance correlation
# ---------------------------------------------------------------------------
n_feats_rating = np.array([rating_feat_by_group.get(g, 0) for g in GROUP_ORDER], dtype=float)
pct_rating = np.array([rating_pcts[g] for g in GROUP_ORDER])
r_rating, p_rating = pearsonr(n_feats_rating, pct_rating)

tag_mean_pct = np.array([tag_pct_matrix.loc[g].mean() for g in GROUP_ORDER])
r_tag, p_tag = pearsonr(n_feats_rating, tag_mean_pct)

print("\n=== 5. Feature count vs importance correlation ===")
print(f"Rating model:  Pearson r = {r_rating:.3f} (p={p_rating:.4f})")
print(f"  {'Positive' if r_rating > 0 else 'Negative'} correlation — groups with more features "
      f"{'tend to dominate' if r_rating > 0.3 else 'do not strongly dominate'} importance.")
print(f"Tag mean:      Pearson r = {r_tag:.3f} (p={p_tag:.4f})")
print(f"  {'Positive' if r_tag > 0 else 'Negative'} correlation — "
      f"{'size drives importance in tag models too' if r_tag > 0.3 else 'tag models are not dominated by group size'}.")

# ---------------------------------------------------------------------------
# Stat 6 & 7: Top-10 individual features (normalised)
# ---------------------------------------------------------------------------
all_sources = {"overall_rating": rating_df.set_index("feature")["abs_delta"]}
for tag in tags:
    tdf = tag_df[tag_df["tag"] == tag].set_index("feature")["abs_delta"]
    all_sources[tag] = tdf

# Normalise each source to [0,1]
normed = {}
for src, series in all_sources.items():
    mx = series.max()
    normed[src] = series / mx if mx > 0 else series

all_features = set()
for s in normed.values():
    all_features.update(s.index)

rows = []
for feat in all_features:
    vals = [normed[src][feat] for src in normed if feat in normed[src]]
    rows.append({
        "feature": feat,
        "group": assign_group(feat),
        "norm_mean": np.mean(vals),
        "norm_std": np.std(vals),
        "n_sources": len(vals),
    })
feat_df = pd.DataFrame(rows)

print("\n=== 6. Top 10 individual features by mean normalised abs(delta_pred_1sd) ===")
top10_mean = feat_df.nlargest(10, "norm_mean")[["feature", "group", "norm_mean", "norm_std", "n_sources"]]
print(top10_mean.to_string(index=False))

print("\n=== 7. Top 10 most-variable individual features (norm_std) ===")
top10_std = feat_df.nlargest(10, "norm_std")[["feature", "group", "norm_mean", "norm_std", "n_sources"]]
print(top10_std.to_string(index=False))

# ---------------------------------------------------------------------------
# Plot 1 — Heatmap
# ---------------------------------------------------------------------------
all_sources_names = ["overall_rating"] + tags
heatmap_data = pd.DataFrame(
    {src: (rating_pcts if src == "overall_rating" else tag_pcts[src]) for src in all_sources_names},
    index=GROUP_ORDER,
)
heatmap_data = heatmap_data.loc[sorted_groups]

fig, ax = plt.subplots(figsize=(12, 6))
im = ax.imshow(heatmap_data.values, cmap="Blues", aspect="auto", vmin=0)
plt.colorbar(im, ax=ax, label="Importance %")

ax.set_xticks(range(len(all_sources_names)))
ax.set_xticklabels(
    [display_name(src) for src in all_sources_names],
    rotation=45, ha="right", fontsize=9,
)
ax.set_yticks(range(len(sorted_groups)))
ax.set_yticklabels(sorted_groups, fontsize=9)

for i, grp in enumerate(sorted_groups):
    for j, src in enumerate(all_sources_names):
        val = heatmap_data.loc[grp, src]
        ax.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=7,
                color="white" if val > heatmap_data.values.max() * 0.6 else "black")

# Thick vertical line after overall_rating column
ax.axvline(x=0.5, color="black", linewidth=2.5)

ax.set_title("Feature group importance % by model source", fontsize=11)
plt.tight_layout()
plt.savefig("src/pipeline/importance_consistency_heatmap.png", dpi=300)
plt.close()
print("\nSaved src/pipeline/importance_consistency_heatmap.png")

# ---------------------------------------------------------------------------
# Plot 2 — Strip plots
# ---------------------------------------------------------------------------
n_groups = len(GROUP_ORDER)
ncols = 4
nrows = (n_groups + ncols - 1) // ncols  # ceil

fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3))
axes_flat = axes.flatten()

rng = np.random.default_rng(42)

for idx, grp in enumerate(sorted_groups):
    ax = axes_flat[idx]
    tag_vals = [tag_pcts[tag][grp] for tag in tags]
    overall_val = rating_pcts[grp]
    mean_val = np.mean(tag_vals)

    jitter = rng.uniform(-0.2, 0.2, size=len(tag_vals))
    ax.scatter(tag_vals, jitter, s=30, color="steelblue", zorder=3, alpha=0.8)
    ax.axvline(overall_val, color="red", linestyle="--", linewidth=1.5, label="Overall Rating")
    ax.axvline(mean_val, color="navy", linestyle="-", linewidth=1.5, label="tag mean")
    ax.set_yticks([])
    ax.set_title(grp, fontsize=8, wrap=True)
    ax.set_xlabel("Group importance %", fontsize=7)
    ax.tick_params(axis="x", labelsize=7)

# Hide unused subplots
for idx in range(len(sorted_groups), len(axes_flat)):
    axes_flat[idx].set_visible(False)

# Legend in last visible panel
legend_patches = [
    mpatches.Patch(color="red", label="overall rating"),
    mpatches.Patch(color="navy", label="tag mean"),
    plt.scatter([], [], color="steelblue", label="individual tag"),
]
axes_flat[len(sorted_groups) - 1].legend(
    handles=[
        plt.Line2D([0], [0], color="red", linestyle="--", label="Overall Rating"),
        plt.Line2D([0], [0], color="navy", linestyle="-", label="Tag mean"),
        plt.Line2D([0], [0], marker="o", color="steelblue", linestyle="none", label="Individual tag"),
    ],
    fontsize=7, loc="upper right",
)

fig.suptitle("Group importance distribution: tag models vs overall rating", fontsize=11)
plt.tight_layout()
plt.savefig("src/pipeline/importance_consistency_strips.png", dpi=300)
plt.close()
print("Saved src/pipeline/importance_consistency_strips.png")
