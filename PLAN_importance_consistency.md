# Plan: `plot_importance_consistency.py`

New standalone script. Visualises and prints statistics on how consistently
the outcome-tag models agree with the overall rating model on *which feature
groups and individual features matter most*.

---

## Prerequisites

The tag importances CSV must include all 9 tags.  If the file on disk was
produced before `BOLDED_TAGS` was updated (it currently lacks
`tag_improved_financial_performance` and `tag_high_disbursement`), re-run:

```
python src/pipeline/G_outcome_tag_train.py \
    --nolimits --use_test --hardcode_tags --importances
```

This produces `data/outcome_tags/tag_feature_importances_nolimits_test.csv`.

---

## Inputs

| File | Description |
|------|-------------|
| `data/rating_model_outputs/feature_importances.csv` | 59 features; columns include `feature`, `delta_pred_1sd`, `importance` |
| `data/outcome_tags/tag_feature_importances[suffix].csv` | Per-tag, per-feature; columns `tag`, `feature`, `delta_pred_1sd`, `importance` |

CLI argument: `--suffix` (string, default `""`) applied to the tag file name.

---

## Tags to include

Use **all tags present** in the tag importances CSV — not just the good/bad
seven used by `aggregate_feature_importances.py`.  This script is about
raw importance magnitude, not directionality, so no sign flipping.

---

## Feature groups

Define these as sets/prefixes.  A feature that matches none of these groups
goes into an **"Other"** bucket (catches missingness flags and any future
additions automatically).

| Group label | Members |
|---|---|
| Language Model Grades | `finance`, `integratedness`, `implementer_performance`, `targets`, `context`, `risks`, `complexity` |
| Planned Expenditure & Duration, Size | `planned_duration`, `planned_expenditure`, `expenditure_per_year_log`, `log_planned_expenditure`, `activity_scope`, `finance_is_loan`, `expenditure_x_complexity` |
| Language Model Embeddings | `umap3_x`, `umap3_y`, `umap3_z`, `country_distance`, `sector_distance` |
| Governance & GDP | `governance_composite`, `cpia_score`, `gdp_percap`, `gdp_x_duration`, `governance_x_complexity`, `wgi_*` (any feature starting with `wgi_`) |
| Geographic Region | any feature starting with `region_` |
| Planned per-sector expenditures | any feature starting with `sector_cluster_` |
| Reporting Org | any feature starting with `rep_org_` |
| Other | everything not matched above (missingness flags, data-quality ratios, etc.) |

Assign each feature a group with a helper `assign_group(feature_name) -> str`.

---

## Importance metric

Use **abs(delta_pred_1sd)** (the signed shift in predicted outcome per +1 SD
of that feature), NOT the raw `importance` column.  Reason: the two model
types (regression for rating, classification for tags) have very different
output scales, but within each model the relative ordering is what matters.
Using abs(delta_pred_1sd) and then normalising within-source to percentages
makes the sources comparable.

For each source `s` and group `g`:

```
group_pct(s, g) = 100 * sum(abs(delta_pred_1sd) for features in g ∩ features_in_s)
                       / sum(abs(delta_pred_1sd) for all features in s)
```

Features absent from a source are simply excluded from that source's
denominator — they are not treated as zero.

---

## Statistics to print

### 1. Feature count table
One row per group.  Columns: `group`, `n_in_rating_model`,
`n_in_tag_models_median`, `n_in_tag_models_min`, `n_in_tag_models_max`.
Purpose: lets the reader judge whether a high group % is partly explained by
the group simply having more features.

### 2. Per-source group importance % table
Rows = groups, columns = `overall_rating` + each tag (sorted by tag name).
Print as a formatted text table.

### 3. Rank correlation of groups vs overall rating
For each tag compute the Spearman rank correlation of its 8 group
importances against the overall_rating's 8 group importances.  Print a
one-line table: `tag | spearman_r | p-value`.  This directly answers
"how consistent is this tag with the overall rating on group ordering?".

### 4. Per-group summary across tags
Rows = groups, columns: `overall_rating_pct`, `tag_mean_pct`, `tag_std_pct`,
`tag_min_pct`, `tag_max_pct`.  Sort by `overall_rating_pct` descending.
High `tag_std_pct` relative to `tag_mean_pct` = inconsistent group.

### 5. Feature-count vs importance correlation
Compute Pearson r between `n_features_in_group` and
`group_pct(overall_rating, g)` across the 8 groups.  Print the r value and a
note interpreting it.  Do the same for tag mean importance.

### 6. Top 10 individual features by mean abs(delta_pred_1sd) across all sources
Normalise each source's values to [0, 1] (divide by that source's max) before
averaging so scale differences don't dominate.  Print: `feature | group |
norm_mean | norm_std | n_sources`.

### 7. Top 10 most-variable individual features
Same normalised values; sort by `norm_std` descending.  These are the
features that matter a lot in some models but not others.

---

## Plots

### Plot 1 — Heatmap: group importance % by source
- Size: ~(12, 6)
- Rows: feature groups (sorted by overall_rating % descending)
- Columns: `overall_rating` first, then tags in alphabetical order
- Cell value: `group_pct(source, group)` formatted as `"XX%"` inside each cell
- Color scale: sequential (e.g. `Blues`), shared across the whole matrix
- Draw a thick vertical line after the `overall_rating` column to visually
  separate it from the tags
- Output: `src/pipeline/importance_consistency_heatmap.png`  300 DPI

### Plot 2 — Strip plot: group importance distribution across tags vs overall rating
- One subplot per feature group (3×3 grid, 8 groups + 1 blank, or 2×4)
- For each group subplot:
  - Horizontal axis: group importance % value
  - Each tag model = one dot (jittered slightly on y for readability)
  - Overall rating value = vertical dashed line labelled "rating"
  - Mean of tag values = vertical solid line
- This makes it immediately obvious which groups have tags clustered near the
  overall rating (consistent) vs scattered (inconsistent)
- Output: `src/pipeline/importance_consistency_strips.png`  300 DPI

---

## Output files

```
src/pipeline/importance_consistency_heatmap.png
src/pipeline/importance_consistency_strips.png
```

No CSV outputs needed — the printed tables carry the numbers.

---

## Implementation notes

- Import pandas, numpy, matplotlib, scipy.stats.spearmanr
- No src/utils imports needed — all logic is self-contained
- The `assign_group` helper should process features in the order listed in the
  table above so that, e.g., a feature starting with `wgi_` is caught by
  Governance before falling through to Other
- When a group has 0 features in a given source its `group_pct` is 0 (not
  NaN) for that source — still show it in the heatmap
- The "Other" group will likely be non-zero only in the rating model (which
  has the missingness flags); that is fine and informative
- Use `matplotlib.use("Agg")` at the top
- Save at 300 DPI (both plots)
