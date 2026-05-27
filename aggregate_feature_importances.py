"""
aggregate_feature_importances.py
=================================
Aggregates signed feature importances across outcome tags + overall rating.

Bad tags (sign negated before averaging — higher value → worse outcome):
  tag_closing_date_extended, tag_targets_revised,
  tag_funds_cancelled_or_unutilized, tag_over_budget_success

Good tags (sign kept as-is — higher value → better outcome):
  tag_improved_financial_performance, tag_high_disbursement,
  tag_targets_met_or_exceeded_success, overall rating

Procedure:
  1. Load delta_pred_1sd per feature from each source.
  2. Negate delta_pred_1sd for bad tags.
  3. For each feature, average the sign-adjusted values across all sources
     that contain that feature.
  4. Sort by abs(mean) descending.
  5. Print n_consistent = how many source values share the sign of the mean.

Reads:
  data/outcome_tags/tag_feature_importances[suffix].csv
  data/rating_model_outputs/feature_importances.csv

Usage:
  python aggregate_feature_importances.py
  python aggregate_feature_importances.py --suffix _nolimits_test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument(
    "--suffix",
    default="",
    help="Suffix for tag_feature_importances[suffix].csv (e.g. _nolimits_test)",
)
ARGS = parser.parse_args()

REPO_ROOT        = Path(__file__).resolve().parent
TAG_IMP_CSV      = REPO_ROOT / "data" / "outcome_tags" / f"tag_feature_importances{ARGS.suffix}.csv"
RATING_IMP_CSV   = REPO_ROOT / "data" / "rating_model_outputs" / "feature_importances.csv"

BAD_TAGS = {
    "tag_closing_date_extended",
    "tag_targets_revised",
    "tag_funds_cancelled_or_unutilized",
    "tag_over_budget_success",
}
GOOD_TAGS = {
    "tag_improved_financial_performance",
    "tag_high_disbursement",
    "tag_targets_met_or_exceeded_success",
}
ALL_TAGS = BAD_TAGS | GOOD_TAGS

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

tag_imp = pd.read_csv(TAG_IMP_CSV)
tag_imp = tag_imp[tag_imp["tag"].isin(ALL_TAGS)].copy()

missing = ALL_TAGS - set(tag_imp["tag"].unique())
if missing:
    print(f"WARNING: the following tags are absent from {TAG_IMP_CSV.name}:")
    for t in sorted(missing):
        print(f"  {t}")
    print("Re-run G_outcome_tag_train.py --importances (with updated BOLDED_TAGS) to generate them.\n")

rating_imp = pd.read_csv(RATING_IMP_CSV)

# ---------------------------------------------------------------------------
# Sign-adjust tag importances
# ---------------------------------------------------------------------------

tag_imp["signed_delta"] = tag_imp.apply(
    lambda r: -r["delta_pred_1sd"] if r["tag"] in BAD_TAGS else r["delta_pred_1sd"],
    axis=1,
)

# ---------------------------------------------------------------------------
# Build per-feature, per-source table
# ---------------------------------------------------------------------------
# Each row: feature, source_label, signed_delta

records: list[dict] = []

for _, row in tag_imp.iterrows():
    records.append({
        "feature":       row["feature"],
        "source":        row["tag"],
        "signed_delta":  row["signed_delta"],
    })

for _, row in rating_imp.iterrows():
    records.append({
        "feature":       row["feature"],
        "source":        "overall_rating",
        "signed_delta":  row["delta_pred_1sd"],
    })

df = pd.DataFrame(records)

# ---------------------------------------------------------------------------
# Aggregate per feature
# ---------------------------------------------------------------------------

def _agg(grp):
    vals = grp["signed_delta"].to_numpy()
    mean = float(np.mean(vals))
    n_consistent = int(np.sum(vals * mean > 0))
    return pd.Series({
        "mean_signed":    mean,
        "abs_mean":       abs(mean),
        "n_sources":      len(vals),
        "n_consistent":   n_consistent,
        "sources":        ", ".join(sorted(grp["source"].tolist())),
    })

agg = (
    df.groupby("feature", sort=False)
    .apply(_agg, include_groups=False)
    .reset_index()
    .sort_values("abs_mean", ascending=False)
    .reset_index(drop=True)
)

# ---------------------------------------------------------------------------
# Print
# ---------------------------------------------------------------------------

n_sources_total = len(ALL_TAGS - missing) + 1  # tags present + overall_rating
print(f"Sources used: {n_sources_total}  "
      f"({len(ALL_TAGS - missing)} tags + overall_rating)\n")

hdr = f"{'Feature':<50}  {'MeanSigned':>10}  {'AbsMean':>8}  {'NSrc':>5}  {'NConsistent':>12}"
print(hdr)
print("-" * len(hdr))
for _, row in agg.iterrows():
    print(
        f"{row['feature']:<50}  "
        f"{row['mean_signed']:>+10.4f}  "
        f"{row['abs_mean']:>8.4f}  "
        f"{int(row['n_sources']):>5d}  "
        f"{int(row['n_consistent']):>12d}"
    )
