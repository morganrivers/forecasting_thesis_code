#!/usr/bin/env python3
"""
plot_corr_heatmaps.py

Correlation heatmaps of 14 outcome tags + overall rating (rows) against one
or more registered VariableSet column families (cols). For each VariableSet
produces:

  corr_raw_<set>[_permuted].png/.csv
      Raw Pearson correlation. BAD-outcome rows are sign-flipped so positive
      always means "good outcome".

  corr_partial_<set>[_permuted].png/.csv
      Partial correlation controlling for non-leaking features (the set
      decides which features to drop from the control set).

Also writes pie_env_category.png once (env_category set, non-permute).

Add a new column family by appending a VariableSet entry to VARIABLE_SETS.

CLI:
  --var-set {env_category,grades,tailoring,region,misc,all}
                                         which set(s) to process (default all)
  --permute                              within-activity null-check shuffle
                                         (set decides which columns to shuffle)
  --seed N                               RNG seed
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
UTILS_DIR = SRC_DIR / "utils"
PIPELINE_DIR = SRC_DIR / "pipeline"
for p in (str(UTILS_DIR), str(PIPELINE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import G_outcome_tag_train as G
from get_codes_we_like import (
    categorize_good_code,
    get_activity_to_codes,
    get_good_bad_and_target_codes,
)


def permute_columns_within_activity(
    data: pd.DataFrame, cols: list[str], seed: int
) -> pd.DataFrame:
    """Within each activity row, randomly permute the values across `cols`.

    Preserves per-activity multiset of values; breaks per-column identity.
    Useful when the question is "does the column LABEL matter" given a row
    of multiple values (e.g. 5 env_category indicators). Useless when `cols`
    has length <=2 -- a 2-col within-row shuffle is just a coin-flip swap and
    keeps the joint X distribution per activity nearly intact.
    """
    rng = np.random.default_rng(seed)
    arr = data[cols].to_numpy(copy=True)
    for i in range(arr.shape[0]):
        rng.shuffle(arr[i])
    data = data.copy()
    data[cols] = arr
    return data


def shuffle_rows_across_activities(
    data: pd.DataFrame, cols: list[str], seed: int
) -> pd.DataFrame:
    """Permute `cols` across activities as a single block.

    Each row's block of `cols` is reassigned to a random other row. Preserves
    the joint marginal distribution of X (so e.g. region one-hots still sum
    to 1, the (sector_distance, country_distance) joint is intact) but breaks
    every X-Y link. This is the honest null for "does X carry any signal
    about Y": any non-zero correlation under this shuffle is sampling noise.
    """
    rng = np.random.default_rng(seed)
    n = len(data)
    perm = rng.permutation(n)
    data = data.copy()
    data[cols] = data[cols].to_numpy()[perm]
    return data


TAG_14 = G.HARDCODED_14_TAGS

GRADE_COLS = [
    "complexity",
    "context",
    "finance",
    "implementer_performance",
    "integratedness",
    "risks",
    "targets",
]

TAG_DIRECTION: dict[str, int] = {
    "tag_closing_date_extended": -1,
    "tag_project_restructured": -1,
    "tag_targets_revised": -1,
    "tag_funds_cancelled_or_unutilized": -1,
    "tag_over_budget_success": -1,
    "tag_funds_reallocated": -1,
    "tag_improved_financial_performance": +1,
    "tag_high_disbursement": +1,
    "tag_targets_met_or_exceeded_success": +1,
    "tag_capacity_building_delivered_success": +1,
    "tag_gender_equitable_outcomes_success": +1,
    "tag_high_beneficiary_satisfaction_or_reach_success": +1,
    "tag_policy_regulatory_reforms_success_success": +1,
    "tag_private_sector_engagement_success": +1,
    "overall_rating": +1,
}

GOOD_LABEL_COLOR = "#00008B"  # dark blue
BAD_LABEL_COLOR = "#8B0000"   # dark red

DISPLAY_NAMES: dict[str, str] = {
    "tag_closing_date_extended": "NOT Closing date extended",
    "tag_project_restructured": "NOT Project restructured",
    "tag_targets_revised": "NOT Targets revised",
    "tag_funds_cancelled_or_unutilized": "NOT Funds cancelled",
    "tag_over_budget_success": "NOT Over budget",
    "tag_funds_reallocated": "NOT Funds reallocated",
    "tag_improved_financial_performance": "Improved financial perf.",
    "tag_high_disbursement": "High disbursement",
    "tag_targets_met_or_exceeded_success": "Targets met or exceeded",
    "tag_capacity_building_delivered_success": "Capacity building delivered",
    "tag_gender_equitable_outcomes_success": "Gender equitable outcomes",
    "tag_high_beneficiary_satisfaction_or_reach_success": "High beneficiary reach",
    "tag_policy_regulatory_reforms_success_success": "Policy/regulatory reforms",
    "tag_private_sector_engagement_success": "Private sector engagement",
    "overall_rating": "Overall rating",
}

ENV_CATEGORY_LEAK_PREFIXES = ("sector_cluster_", "umap3_")
ENV_CATEGORY_LEAK_EXACT = {
    "country_distance",
    "umap_missing",
    "sector_clusters_missing",
}

TAILORING_COLS = ["sector_distance", "country_distance"]
REGION_COLS = [
    "region_AFE",
    "region_AFW",
    "region_EAP",
    "region_ECA",
    "region_LAC",
    "region_MENA",
    "region_SAS",
]
MISC_COLS = [
    "finance_is_loan",
    "activity_scope",
    "planned_duration",
    "log_planned_expenditure",
]
MISC_INTERACTION_COL = "complexity_x_duration"

TAILORING_DISPLAY: dict[str, str] = {
    "sector_distance": "Sector distance",
    "country_distance": "Country distance",
}
REGION_DISPLAY: dict[str, str] = {
    "region_AFE": "Eastern/Southern Africa (AFE)",
    "region_AFW": "Western/Central Africa (AFW)",
    "region_EAP": "East Asia/Pacific (EAP)",
    "region_ECA": "Europe/Central Asia (ECA)",
    "region_LAC": "Latin America/Caribbean (LAC)",
    "region_MENA": "Middle East/North Africa (MENA)",
    "region_SAS": "South Asia (SAS)",
}
MISC_DISPLAY: dict[str, str] = {
    "finance_is_loan": "Loan (vs grant)",
    "activity_scope": "Activity scope",
    "planned_duration": "Planned duration",
    "log_planned_expenditure": "Log planned expenditure",
    "complexity_x_duration": "Difficulty x duration",
}

LOG_EXPENDITURE_EXTRA_DROP = {
    "planned_expenditure",
    "expenditure_per_year_log",
    "planned_expenditure_missing",
    "planned_duration_missing",
    "finance",
}


# ---------------------------------------------------------------------------
# Variable-set registry
# ---------------------------------------------------------------------------


@dataclass
class VariableSet:
    """One column family for the row=tags+rating heatmaps.

    name              : filename suffix (e.g. "env_category", "grades")
    label             : human-readable label for plot titles
    build_X           : (data, multi_df) -> DataFrame[activity_id, col_names]
    display_col       : (col_name) -> str  display label for heatmap column
    excluded_controls : (data, feat_cols, x_col) -> set[str] feat_cols to drop
                        from partial-correlation controls for X column x_col
    permute           : (data, keep_tags, seed) -> within-activity shuffle of X cols
    permute_axis_label: short token for plot title in null modes
    partial_drop_note : short description of what is dropped from controls
    """

    name: str
    label: str
    build_X: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]
    display_col: Callable[[str], str]
    excluded_controls: Callable[[pd.DataFrame, list[str], str], set[str]]
    permute: Callable[[pd.DataFrame, list[str], int], pd.DataFrame]
    permute_axis_label: str
    partial_drop_note: str


def _build_X_env_category(data: pd.DataFrame, multi_df: pd.DataFrame) -> pd.DataFrame:
    return multi_df.reindex(data.index).fillna(0).astype(int)


def _build_X_grades(data: pd.DataFrame, multi_df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in GRADE_COLS if c in data.columns]
    missing = [c for c in GRADE_COLS if c not in data.columns]
    if missing:
        print(f"  WARNING: {len(missing)} grade cols not in data: {missing}")
    return data[cols].apply(pd.to_numeric, errors="coerce")


def _display_identity(col: str) -> str:
    return col


def _display_titlecase(col: str) -> str:
    return col.replace("_", " ").title()


def _excluded_env_category(
    data: pd.DataFrame, feat_cols: list[str], x_col: str
) -> set[str]:
    return {
        c
        for c in feat_cols
        if c in ENV_CATEGORY_LEAK_EXACT
        or any(c.startswith(p) for p in ENV_CATEGORY_LEAK_PREFIXES)
    }


def _excluded_grades(
    data: pd.DataFrame, feat_cols: list[str], x_col: str
) -> set[str]:
    return set(GRADE_COLS) & set(feat_cols)


def _build_X_tailoring(data: pd.DataFrame, multi_df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in TAILORING_COLS if c in data.columns]
    missing = [c for c in TAILORING_COLS if c not in data.columns]
    if missing:
        print(f"  WARNING: {len(missing)} tailoring cols not in data: {missing}")
    return data[cols].apply(pd.to_numeric, errors="coerce")


def _build_X_region(data: pd.DataFrame, multi_df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in REGION_COLS if c in data.columns]
    missing = [c for c in REGION_COLS if c not in data.columns]
    if missing:
        print(f"  WARNING: {len(missing)} region cols not in data: {missing}")
    return data[cols].apply(pd.to_numeric, errors="coerce")


def _build_X_misc(data: pd.DataFrame, multi_df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in MISC_COLS if c in data.columns]
    missing = [c for c in MISC_COLS if c not in data.columns]
    if missing:
        print(f"  WARNING: {len(missing)} misc cols not in data: {missing}")
    X = data[cols].apply(pd.to_numeric, errors="coerce")
    if "complexity" in data.columns and "planned_duration" in data.columns:
        difficulty = 100.0 - pd.to_numeric(data["complexity"], errors="coerce")
        X[MISC_INTERACTION_COL] = (
            difficulty * pd.to_numeric(data["planned_duration"], errors="coerce")
        )
    else:
        print(
            "  WARNING: cannot build complexity_x_duration "
            "(missing complexity or planned_duration)"
        )
    return X


def _display_tailoring(col: str) -> str:
    return TAILORING_DISPLAY.get(col, col)


def _display_region(col: str) -> str:
    return REGION_DISPLAY.get(col, col)


def _display_misc(col: str) -> str:
    return MISC_DISPLAY.get(col, col)


def _excluded_tailoring(
    data: pd.DataFrame, feat_cols: list[str], x_col: str
) -> set[str]:
    return set(TAILORING_COLS) & set(feat_cols)


def _excluded_region(
    data: pd.DataFrame, feat_cols: list[str], x_col: str
) -> set[str]:
    return set(REGION_COLS) & set(feat_cols)


def _excluded_misc(
    data: pd.DataFrame, feat_cols: list[str], x_col: str
) -> set[str]:
    feat_set = set(feat_cols)
    excluded: set[str] = set()
    if x_col in feat_set:
        excluded.add(x_col)
    if x_col == "log_planned_expenditure":
        excluded |= LOG_EXPENDITURE_EXTRA_DROP & feat_set
    return excluded


def _permute_env_category(
    data: pd.DataFrame, keep_tags: list[str], seed: int
) -> pd.DataFrame:
    return permute_columns_within_activity(data, keep_tags, seed=seed)


def _permute_grades(
    data: pd.DataFrame, keep_tags: list[str], seed: int
) -> pd.DataFrame:
    cols = [c for c in GRADE_COLS if c in data.columns]
    return permute_columns_within_activity(data, cols, seed=seed)


def _permute_tailoring(
    data: pd.DataFrame, keep_tags: list[str], seed: int
) -> pd.DataFrame:
    cols = [c for c in TAILORING_COLS if c in data.columns]
    return permute_columns_within_activity(data, cols, seed=seed)


def _permute_region(
    data: pd.DataFrame, keep_tags: list[str], seed: int
) -> pd.DataFrame:
    cols = [c for c in REGION_COLS if c in data.columns]
    return permute_columns_within_activity(data, cols, seed=seed)


def _permute_misc(
    data: pd.DataFrame, keep_tags: list[str], seed: int
) -> pd.DataFrame:
    cols = [c for c in MISC_COLS if c in data.columns]
    return permute_columns_within_activity(data, cols, seed=seed)


def shuffle_X_across_activities(X: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Across-activity row shuffle of X. Used after build_X so the logic is
    set-independent: X's joint marginal is preserved; X-Y link broken."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    return pd.DataFrame(X.to_numpy()[perm], index=X.index, columns=X.columns)


VARIABLE_SETS: dict[str, VariableSet] = {
    "env_category": VariableSet(
        name="env_category",
        label="environmental category",
        build_X=_build_X_env_category,
        display_col=_display_identity,
        excluded_controls=_excluded_env_category,
        permute=_permute_env_category,
        permute_axis_label="TAGS",
        partial_drop_note="drops sector_cluster_*, umap3_*, country_distance, *_missing",
    ),
    "grades": VariableSet(
        name="grades",
        label="LLM grade",
        build_X=_build_X_grades,
        display_col=_display_titlecase,
        excluded_controls=_excluded_grades,
        permute=_permute_grades,
        permute_axis_label="GRADES",
        partial_drop_note="drops the 7 grade columns themselves",
    ),
    "tailoring": VariableSet(
        name="tailoring",
        label="contextual tailoring",
        build_X=_build_X_tailoring,
        display_col=_display_tailoring,
        excluded_controls=_excluded_tailoring,
        permute=_permute_tailoring,
        permute_axis_label="TAILORING",
        partial_drop_note="drops sector_distance, country_distance",
    ),
    "region": VariableSet(
        name="region",
        label="World Bank region",
        build_X=_build_X_region,
        display_col=_display_region,
        excluded_controls=_excluded_region,
        permute=_permute_region,
        permute_axis_label="REGION",
        partial_drop_note="drops the 7 region dummies themselves",
    ),
    "misc": VariableSet(
        name="misc",
        label="misc activity attributes",
        build_X=_build_X_misc,
        display_col=_display_misc,
        excluded_controls=_excluded_misc,
        permute=_permute_misc,
        permute_axis_label="MISC",
        partial_drop_note=(
            "per-column: drops the column itself; log_planned_expenditure also "
            "drops planned_expenditure, expenditure_per_year_log, "
            "planned_expenditure_missing, planned_duration_missing, finance grade"
        ),
    ),
}


# ---------------------------------------------------------------------------
# env_category-specific activity categorization (also feeds the pie chart)
# ---------------------------------------------------------------------------


def categorize_activities(
    activity_ids,
    activity_to_codes: dict[str, set[str]],
    good_codes: set[str],
) -> tuple[pd.DataFrame, dict[str, str]]:
    aid_to_cats: dict[str, Counter] = {}
    global_counter: Counter = Counter()
    for aid in activity_ids:
        codes = activity_to_codes.get(str(aid), set()) & good_codes
        if not codes:
            continue
        cnt = Counter()
        for code in codes:
            cat = categorize_good_code(code)
            cnt[cat] += 1
        aid_to_cats[str(aid)] = cnt
        global_counter.update(cnt)

    cats_sorted = [c for c, _ in global_counter.most_common()]
    cat_rank = {c: i for i, c in enumerate(cats_sorted)}

    rows = []
    single_map: dict[str, str] = {}
    for aid, cnt in aid_to_cats.items():
        row = {"activity_id": aid}
        for c in cats_sorted:
            row[c] = 1 if cnt[c] > 0 else 0
        rows.append(row)
        best = max(cnt.items(), key=lambda kv: (kv[1], -cat_rank[kv[0]]))
        single_map[aid] = best[0]

    multi_df = pd.DataFrame(rows).set_index("activity_id")
    if not multi_df.empty:
        multi_df = multi_df[cats_sorted]
    return multi_df, single_map


def plot_pie(single_map: dict[str, str], out_path: Path) -> None:
    counts = Counter(single_map.values())
    cats_sorted = [c for c, _ in counts.most_common()]
    sizes = [counts[c] for c in cats_sorted]
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % cmap.N) for i in range(len(cats_sorted))]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(
        sizes,
        labels=cats_sorted,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 10},
    )
    ax.set_title(
        f"Distribution of Activity Topic Categories\n"
        f"(N={sum(sizes)} activities with at least one GOOD DAC5 code)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"saved {out_path}")


# ---------------------------------------------------------------------------
# Correlation helpers
# ---------------------------------------------------------------------------


def pearson_corr_with_nans(y: np.ndarray, x: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(x)
    if mask.sum() < 3:
        return np.nan
    yv = y[mask]
    xv = x[mask]
    if yv.std() == 0 or xv.std() == 0:
        return np.nan
    return float(np.corrcoef(yv, xv)[0, 1])


def partial_corr(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> float:
    """Partial correlation between y and x given Z.

    Pearson correlation of OLS residuals of y~Z and x~Z. NaNs in y or x
    drop rows; Z is median-imputed, constant added.
    """
    mask = np.isfinite(y) & np.isfinite(x)
    if mask.sum() < (Z.shape[1] + 5):
        return np.nan
    yv = y[mask].astype(float)
    xv = x[mask].astype(float)
    Zv = Z[mask, :].astype(float)
    medians = np.nanmedian(Zv, axis=0)
    inds = np.where(np.isnan(Zv))
    Zv[inds] = np.take(medians, inds[1])
    Zc = np.hstack([np.ones((Zv.shape[0], 1)), Zv])

    def _resid(t):
        beta, *_ = np.linalg.lstsq(Zc, t, rcond=None)
        return t - Zc @ beta

    ry = _resid(yv)
    rx = _resid(xv)
    if ry.std() == 0 or rx.std() == 0:
        return np.nan
    return float(np.corrcoef(ry, rx)[0, 1])


# ---------------------------------------------------------------------------
# Plotting + flipping
# ---------------------------------------------------------------------------


def plot_heatmap(
    M: pd.DataFrame,
    title: str,
    out_path: Path,
    vmin: float = -0.4,
    vmax: float = 0.4,
    colorbar_label: str = "signed correlation (blue = good outcome, red = bad)",
) -> None:
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * M.shape[1] + 4), 0.42 * M.shape[0] + 2))
    im = ax.imshow(M.values, aspect="auto", cmap="RdBu", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(M.columns, rotation=30, ha="right")
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(M.index)
    for tick, lbl in zip(ax.get_yticklabels(), M.index):
        is_bad = isinstance(lbl, str) and lbl.startswith("NOT ")
        tick.set_color(BAD_LABEL_COLOR if is_bad else GOOD_LABEL_COLOR)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if np.isnan(v):
                txt = "n/a"
                color = "black"
            else:
                txt = f"{v:+.2f}"
                color = "white" if abs(v) > 0.22 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=color)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(colorbar_label)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"saved {out_path}")


def apply_direction_flip_and_rename(
    M: pd.DataFrame, display_col: Callable[[str], str]
) -> pd.DataFrame:
    """Multiply BAD rows by -1, rename rows via DISPLAY_NAMES, rename cols via display_col."""
    M2 = M.copy()
    new_index = []
    for row in M2.index:
        d = TAG_DIRECTION.get(row)
        if d is None:
            raise KeyError(f"No TAG_DIRECTION entry for row {row!r}")
        if d < 0:
            M2.loc[row] = -M2.loc[row]
        name = DISPLAY_NAMES.get(row)
        if name is None:
            raise KeyError(f"No DISPLAY_NAMES entry for row {row!r}")
        new_index.append(name)
    M2.index = new_index
    M2.columns = [display_col(c) for c in M2.columns]
    return M2


# ---------------------------------------------------------------------------
# Per-set processing
# ---------------------------------------------------------------------------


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


def compute_corr_matrices(
    vs: VariableSet,
    base_data: pd.DataFrame,
    multi_df: pd.DataFrame,
    keep_tags: list[str],
    null_mode: str,
    seed: int,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Raw + partial correlation matrices for a variable set under null_mode.

    Returns (M_raw, M_par, Y, X, controls_per_col). Both M matrices have
    rows = keep_tags + ['overall_rating'] in ORIGINAL sign (not sign-flipped).
    For null_mode == 'within', vs.permute is applied to base_data; for
    'across', X is row-shuffled across activities after build_X.
    """
    data = vs.permute(base_data, keep_tags, seed) if null_mode == "within" else base_data

    row_labels = keep_tags + ["overall_rating"]
    Y = pd.DataFrame(index=data.index)
    for t in keep_tags:
        Y[t] = data[t].astype(float)
    Y["overall_rating"] = data["rating"].astype(float)

    X = vs.build_X(data, multi_df)
    if null_mode == "across":
        X = shuffle_X_across_activities(X, seed=seed)
    if verbose:
        print(f"  Y shape: {Y.shape}, X shape: {X.shape}")

    M_raw = pd.DataFrame(index=row_labels, columns=X.columns, dtype=float)
    for tag in row_labels:
        y = Y[tag].to_numpy(dtype=float)
        for c in X.columns:
            x = X[c].to_numpy(dtype=float)
            M_raw.loc[tag, c] = pearson_corr_with_nans(y, x)

    feat_cols_all = G.get_feature_cols(data)
    controls_per_col: dict[str, list[str]] = {}
    for c in X.columns:
        excluded = vs.excluded_controls(data, feat_cols_all, c)
        controls_per_col[c] = [
            col
            for col in feat_cols_all
            if col not in excluded and col in data.columns
        ]

    if verbose:
        unique_drop_sets = {
            frozenset(set(feat_cols_all) - set(controls_per_col[c])) for c in X.columns
        }
        if len(unique_drop_sets) == 1:
            sample_c = next(iter(X.columns))
            ctrl = controls_per_col[sample_c]
            dropped = sorted(set(feat_cols_all) - set(ctrl))
            print(f"  control features ({len(ctrl)} + start_year)")
            print(f"  dropped from controls ({len(dropped)}): {dropped}")
        else:
            print("  per-column control exclusions:")
            for c in X.columns:
                ctrl = controls_per_col[c]
                dropped = sorted(set(feat_cols_all) - set(ctrl))
                print(
                    f"    [{c}] controls={len(ctrl)} + start_year; "
                    f"dropped ({len(dropped)}): {dropped}"
                )

    Z_per_col: dict[str, np.ndarray] = {}
    for c, ctrl in controls_per_col.items():
        Z_df = data[ctrl].apply(pd.to_numeric, errors="coerce")
        Z_df["start_year"] = data["start_date"].dt.year.astype(float)
        Z_per_col[c] = Z_df.to_numpy(dtype=float)

    M_par = pd.DataFrame(index=row_labels, columns=X.columns, dtype=float)
    for tag in row_labels:
        y = Y[tag].to_numpy(dtype=float)
        for c in X.columns:
            x = X[c].to_numpy(dtype=float)
            M_par.loc[tag, c] = partial_corr(y, x, Z_per_col[c])

    return M_raw, M_par, Y, X, controls_per_col


def process_variable_set(
    vs: VariableSet,
    base_data: pd.DataFrame,
    multi_df: pd.DataFrame,
    keep_tags: list[str],
    null_mode: str,
    seed: int,
    bmz_only: bool = False,
) -> None:
    print(f"\n=== Variable set: {vs.label} (suffix={vs.name}) ===")

    M_raw, M_par, Y, X, controls_per_col = compute_corr_matrices(
        vs, base_data, multi_df, keep_tags, null_mode, seed, verbose=True
    )

    if null_mode == "within":
        title_extra = f" [{vs.permute_axis_label} PERMUTED within activity -- null check]"
    elif null_mode == "across":
        title_extra = f" [X SHUFFLED across activities -- null check]"
    else:
        title_extra = ""
    if bmz_only:
        title_extra = f" [BMZ-only, N={len(base_data)}]" + title_extra

    out_raw_png = REPO_ROOT / (_stem("corr_raw", vs.name, null_mode, bmz_only) + ".png")
    out_raw_csv = REPO_ROOT / (_stem("corr_raw", vs.name, null_mode, bmz_only) + ".csv")
    plot_heatmap(
        apply_direction_flip_and_rename(M_raw, vs.display_col),
        f"Raw correlation: tags / rating vs {vs.label}\n"
        "(BAD-outcome rows sign-flipped; blue = good outcome, red = bad)"
        f"{title_extra}",
        out_raw_png,
    )

    sample_c = next(iter(X.columns))
    n_controls_title = len(controls_per_col[sample_c])

    out_par_png = REPO_ROOT / (_stem("corr_partial", vs.name, null_mode, bmz_only) + ".png")
    out_par_csv = REPO_ROOT / (_stem("corr_partial", vs.name, null_mode, bmz_only) + ".csv")
    plot_heatmap(
        apply_direction_flip_and_rename(M_par, vs.display_col),
        f"Partial correlation: tags / rating vs {vs.label}\n"
        f"(controls = {n_controls_title} features + start_year; {vs.partial_drop_note})\n"
        "BAD-outcome rows sign-flipped; blue = good outcome, red = bad"
        f"{title_extra}",
        out_par_png,
    )

    M_raw.to_csv(out_raw_csv)
    M_par.to_csv(out_par_csv)
    print(f"  saved {out_raw_csv.name} and {out_par_csv.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


BMZ_REPORTING_ORG = (
    "Bundesministerium für wirtschaftliche Zusammenarbeit und Entwicklung (BMZ); "
    "Federal Ministry for Economic Cooperation and Development (BMZ)"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--permute",
        action="store_true",
        help=(
            "Legacy alias for --null-mode within. Within each activity, "
            "permute values across the variable set's column family. Output "
            "filenames get '_permuted' suffix."
        ),
    )
    parser.add_argument(
        "--shuffled",
        action="store_true",
        help=(
            "Alias for --null-mode across. Row-shuffle X across activities "
            "(preserves X joint marginal, breaks X-Y link). Output filenames "
            "get '_shuffled' suffix."
        ),
    )
    parser.add_argument(
        "--null-mode",
        choices=["none", "within", "across"],
        default=None,
        help=(
            "Null-check mode. 'within' = within-activity shuffle of X cols "
            "(legacy --permute; weak when X has <=2 columns). 'across' = "
            "row-shuffle of X block across activities (preserves X joint "
            "marginal, breaks X-Y link; honest null for any X). 'none' = "
            "baseline (default)."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for null modes.")
    parser.add_argument(
        "--var-set",
        choices=list(VARIABLE_SETS.keys()) + ["all"],
        default="all",
        help="Which variable set(s) to process (default: all).",
    )
    parser.add_argument(
        "--bmz-only",
        action="store_true",
        help=(
            "Restrict the feature matrix to BMZ-reporting activities only. "
            "Output filenames get '_bmz' suffix. ~256 activities -- per-tag "
            "N is much smaller after applicability NaNs, so treat individual "
            "p-values cautiously and look for sign agreement with full-set."
        ),
    )
    args = parser.parse_args()

    if args.permute and args.shuffled:
        parser.error("--permute and --shuffled are mutually exclusive")

    if args.null_mode is None:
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
    base_data = G.build_feature_matrix()
    print(f"  feature matrix shape: {base_data.shape}")

    if args.bmz_only:
        if "reporting_orgs" not in base_data.columns:
            raise RuntimeError("BMZ-only requested but 'reporting_orgs' not in feature matrix.")
        mask = base_data["reporting_orgs"] == BMZ_REPORTING_ORG
        print(f"  BMZ-only filter: {int(mask.sum())} / {len(base_data)} rows kept")
        base_data = base_data.loc[mask].copy()

    print("Loading applied tags ...")
    tag_df, _ = G.load_applied_tags(G.APPLIED_TAGS)
    keep_tags = [t for t in TAG_14 if t in tag_df.columns]
    missing_tags = [t for t in TAG_14 if t not in tag_df.columns]
    if missing_tags:
        print(f"  WARNING: {len(missing_tags)} tags not in applied_tags: {missing_tags}")
    base_data = base_data.join(tag_df[keep_tags], how="left")

    print("Computing environmental categories per activity ...")
    activity_to_codes = get_activity_to_codes()
    good_codes, _bad, _target = get_good_bad_and_target_codes()
    activity_ids = [str(aid) for aid in base_data.index]
    multi_df, single_map = categorize_activities(
        activity_ids, activity_to_codes, good_codes
    )
    multi_df = multi_df.reindex(activity_ids).fillna(0).astype(int)
    multi_df.index.name = "activity_id"
    print(f"  activities with at least one GOOD code: {len(single_map)} / {len(base_data)}")
    for c in multi_df.columns:
        print(f"    {c}: {int(multi_df[c].sum())} activities")

    if "env_category" in sets_to_run and null_mode == "none" and not args.bmz_only:
        plot_pie(single_map, REPO_ROOT / "pie_env_category.png")

    for set_key in sets_to_run:
        vs = VARIABLE_SETS[set_key]
        process_variable_set(
            vs, base_data, multi_df, keep_tags, null_mode, args.seed,
            bmz_only=args.bmz_only,
        )


if __name__ == "__main__":
    main()
