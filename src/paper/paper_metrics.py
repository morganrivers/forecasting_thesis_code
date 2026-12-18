"""Test set metrics for the paper draft.

For each of the 14 forecast outcome tags this script reports, for the RF+ET model and for a
logistic size baseline:
  * AUC,
  * within group pairwise ranking (groups are reporting organisation plus start year, as in
    H_outcome_tag_evaluate.py), with a permutation p value (labels permuted within groups),
  * Brier skill against the training base rate,
  * Cohen's kappa between the thresholded prediction (probability >= --threshold) and the label,
    with a permutation p value.
It then takes the --top tags with the highest RF+ET within group pairwise ranking (or the tags
given with --tags) and reports the mean within group pairwise ranking and the mean kappa over
them, with a bootstrap over groups for the confidence interval and a within group permutation
test for the p value.

The size baseline is a logistic regression on activity scope, planned duration, log planned
expenditure and reporting organisation dummies, with the same start year ridge correction
(alpha 50) as the RF+ET model.

RF+ET predictions are read from the committed predictions file, so the trained models are not
needed. Sector clusters are not needed either, so they are skipped (they require an embedding
model download).

Usage, from the repository root:
    python src/paper/paper_metrics.py --name rerun
    python src/paper/paper_metrics.py --name original \
        --labels data/outcome_tags/applied_tags_BEFORE_RERUN.jsonl \
        --preds data/paper/tag_predictions_nolimits_test_first_extraction.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "pipeline"))
sys.path.insert(0, str(REPO / "src" / "utils"))

import G_outcome_tag_train as G  # noqa: E402
from scoring_metrics import within_group_pairwise_ordering_prob  # noqa: E402
from split_constants import (  # noqa: E402
    LATEST_VALIDATION_POINT,
    split_latest_by_date_with_cutoff,
)

TAGS = [
    "tag_closing_date_extended",
    "tag_project_restructured",
    "tag_funds_cancelled_or_unutilized",
    "tag_targets_revised",
    "tag_funds_reallocated",
    "tag_improved_financial_performance",
    "tag_high_disbursement",
    "tag_targets_met_or_exceeded_success",
    "tag_capacity_building_delivered_success",
    "tag_over_budget_success",
    "tag_high_beneficiary_satisfaction_or_reach_success",
    "tag_policy_regulatory_reforms_success_success",
    "tag_private_sector_engagement_success",
    "tag_gender_equitable_outcomes_success",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(REPO / "data/outcome_tags/applied_tags.jsonl"))
    ap.add_argument("--preds", default=str(REPO / "data/outcome_tags/tag_predictions_nolimits_test.csv"))
    ap.add_argument("--name", required=True, help="suffix for the output files")
    ap.add_argument("--out_dir", default=str(REPO / "data/paper"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument(
        "--threshold_rule",
        choices=["fixed", "base_rate"],
        default="fixed",
        help="fixed: positive when p >= --threshold; base_rate: positive when p >= the tag's training base rate",
    )
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--tags", nargs="*", default=None, help="fixed tag list instead of the top tags")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def build_data(labels_path: Path):
    """Reproduce the data and split of G_outcome_tag_train.main() with --use_test."""
    G.data_sector_clusters = lambda *a, **k: pd.DataFrame()
    tags_df, _ = G.load_applied_tags(labels_path)
    train_ids = G.get_train_activity_ids_from_dates(
        str(G.INFO_FOR_ACTIVITY_FORECASTING),
        cutoff_date=LATEST_VALIDATION_POINT,
        keep_orgs=G.KEEP_REPORTING_ORGS,
    )
    data = G.build_feature_matrix(train_activity_ids=train_ids)
    data = data.join(tags_df, how="inner")
    if "start_date" not in data.columns:
        data["start_date"] = data.apply(G.pick_start_date, axis=1)
    data = data[data["is_completed"].fillna(0).astype(int) == 1].copy()
    train_idx, val_idx, test_idx = split_latest_by_date_with_cutoff(data, "start_date")
    if G.EXCLUDE_TEST_LEAKAGE_RISK:
        test_idx = test_idx.difference(pd.Index(list(G.TEST_LEAKAGE_RISK_IDS)))
    return data, train_idx.append(val_idx), test_idx


class PairIndex:
    """All within group pairs of one tag's test set, for fast ranking and permutation."""

    def __init__(self, groups: np.ndarray):
        self.groups = groups
        self.uniq, self.gid = np.unique(groups, return_inverse=True)
        ii, jj = [], []
        for g in range(len(self.uniq)):
            idx = np.flatnonzero(self.gid == g)
            if len(idx) > 1:
                a, b = np.triu_indices(len(idx), 1)
                ii.append(idx[a])
                jj.append(idx[b])
        self.i = np.concatenate(ii) if ii else np.array([], int)
        self.j = np.concatenate(jj) if jj else np.array([], int)
        self.pair_group = self.gid[self.i]
        self.members = [np.flatnonzero(self.gid == g) for g in range(len(self.uniq))]
        self.sizes = np.bincount(self.gid, minlength=len(self.uniq)).astype(float)

    def counts(self, y: np.ndarray, p: np.ndarray):
        """Per group counts of correctly ordered pairs and of usable pairs."""
        dy = np.sign(y[self.i] - y[self.j])
        dp = np.sign(p[self.i] - p[self.j])
        use = (dy != 0) & (dp != 0)
        corr = use & (dy == dp)
        n_g = len(self.uniq)
        return (np.bincount(self.pair_group, corr, n_g), np.bincount(self.pair_group, use, n_g))

    def wgpr_from_counts(self, c, n, w=None) -> float:
        """Each group's share of correctly ordered pairs, weighted by group size (and by bootstrap
        weights w), over groups with at least one usable pair. Matches
        scoring_metrics.within_group_pairwise_ordering_prob."""
        w = np.ones_like(self.sizes) if w is None else w
        has = n > 0
        den = (w * self.sizes)[has].sum()
        return float((w * self.sizes * np.divide(c, n, out=np.zeros_like(c), where=has))[has].sum() / den) if den else np.nan

    def wgpr(self, y, p) -> float:
        return self.wgpr_from_counts(*self.counts(y, p))

    def permute(self, y: np.ndarray, rng) -> np.ndarray:
        yp = y.copy()
        for m in self.members:
            if len(m) > 1:
                yp[m] = y[rng.permutation(m)]
        return yp


def confusion_by_group(gid, n_g, y, yhat):
    out = np.zeros((n_g, 4))
    for k, (a, b) in enumerate([(1, 1), (0, 1), (1, 0), (0, 0)]):
        out[:, k] = np.bincount(gid, (y == a) & (yhat == b), n_g)
    return out  # tp, fp, fn, tn


def kappa_from_conf(c):
    tp, fp, fn, tn = c
    n = tp + fp + fn + tn
    if n == 0:
        return np.nan
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def holm(pvals: pd.Series) -> pd.Series:
    order = pvals.sort_values().index
    m = len(order)
    ok, out = True, {}
    for k, t in enumerate(order):
        ok = ok and pvals[t] <= 0.05 / (m - k)
        out[t] = ok
    return pd.Series(out).reindex(pvals.index)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data, fit_idx, test_idx = build_data(Path(args.labels))
    feature_cols = G.get_feature_cols(data)
    org_cols = sorted(c for c in feature_cols if c.startswith("rep_org_"))
    base_cols = ["activity_scope", "planned_duration", "log_planned_expenditure"] + org_cols
    info = pd.read_csv(
        G.INFO_FOR_ACTIVITY_FORECASTING, usecols=["activity_id", "reporting_orgs"], dtype={"activity_id": str}
    ).set_index("activity_id")
    group_all = (
        info["reporting_orgs"].reindex(test_idx).fillna("unknown").astype(str)
        + "|||"
        + pd.to_datetime(data.loc[test_idx, "start_date"]).dt.year.fillna(-1).astype(int).astype(str)
    )
    preds = pd.read_csv(args.preds, index_col="activity_id", dtype={"activity_id": str})
    print(f"labels={args.labels}\npreds={args.preds}\nfit n={len(fit_idx)}  test n={len(test_idx)}")

    rows, per_tag, pred_rows = [], {}, []
    for tag in TAGS:
        y_all = data[tag]
        fit = fit_idx[y_all.reindex(fit_idx).notna().to_numpy()]
        test = test_idx[y_all.reindex(test_idx).notna().to_numpy()]
        test = test[preds[f"{tag}__rf"].reindex(test).notna().to_numpy()]
        yf = y_all.loc[fit].astype(int).to_numpy()
        yt = y_all.loc[test].astype(int).to_numpy()

        Xf = data.loc[fit, base_cols].astype(float)
        med = Xf.median()
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xf.fillna(med), yf)
        yr_f = pd.to_datetime(data.loc[fit, "start_date"]).dt.year.to_numpy(float).reshape(-1, 1)
        yr_t = pd.to_datetime(data.loc[test, "start_date"]).dt.year.to_numpy(float).reshape(-1, 1)
        resid = yf - clf.predict_proba(Xf.fillna(med))[:, 1]
        p_base = np.clip(
            clf.predict_proba(data.loc[test, base_cols].astype(float).fillna(med))[:, 1]
            + Ridge(alpha=50).fit(yr_f, resid).predict(yr_t),
            0,
            1,
        )
        p_rf = preds.loc[test, f"{tag}__rf"].to_numpy(float)
        g = group_all.reindex(test).to_numpy(str)
        pidx = PairIndex(g)

        wg_rf = pidx.wgpr(yt, p_rf)
        ref = within_group_pairwise_ordering_prob(yt.astype(float), p_rf, g)["prob"]
        assert abs(wg_rf - ref) < 1e-9, (tag, wg_rf, ref)

        base_rate = yf.mean()
        bs_ref = np.mean((base_rate - yt) ** 2)
        cut = base_rate if args.threshold_rule == "base_rate" else args.threshold
        yhat_rf = (p_rf >= cut).astype(int)
        yhat_base = (p_base >= cut).astype(int)
        k_rf = cohen_kappa_score(yt, yhat_rf)

        perm_wg, perm_k = np.empty(args.n_perm), np.empty(args.n_perm)
        for b in range(args.n_perm):
            yp = pidx.permute(yt, rng)
            perm_wg[b] = pidx.wgpr(yp, p_rf)
            perm_k[b] = kappa_from_conf(confusion_by_group(pidx.gid, len(pidx.uniq), yp, yhat_rf).sum(0))

        per_tag[tag] = dict(
            pidx=pidx,
            wg_counts_rf=pidx.counts(yt, p_rf),
            wg_counts_base=pidx.counts(yt, p_base),
            conf_rf=confusion_by_group(pidx.gid, len(pidx.uniq), yt, yhat_rf),
            conf_base=confusion_by_group(pidx.gid, len(pidx.uniq), yt, yhat_base),
            perm_wg=perm_wg,
            perm_k=perm_k,
            se_rf=np.bincount(pidx.gid, (p_rf - yt) ** 2, len(pidx.uniq)),
            se_ref=np.bincount(pidx.gid, (base_rate - yt) ** 2, len(pidx.uniq)),
        )
        rows.append(
            dict(
                tag=tag,
                n=len(yt),
                positives=int(yt.sum()),
                train_base_rate=base_rate,
                auc_rf=roc_auc_score(yt, p_rf),
                auc_base=roc_auc_score(yt, p_base),
                wgpr_rf=wg_rf,
                wgpr_base=pidx.wgpr(yt, p_base),
                wgpr_pairs=int(pidx.counts(yt, p_rf)[1].sum()),
                wgpr_p=(1 + (perm_wg >= wg_rf).sum()) / (args.n_perm + 1),
                bss_rf=1 - np.mean((p_rf - yt) ** 2) / bs_ref,
                bss_base=1 - np.mean((p_base - yt) ** 2) / bs_ref,
                kappa_rf=k_rf,
                kappa_base=cohen_kappa_score(yt, yhat_base),
                kappa_p=(1 + (perm_k >= k_rf).sum()) / (args.n_perm + 1),
                accuracy_rf=(yhat_rf == yt).mean(),
                predicted_positive_rate_rf=yhat_rf.mean(),
            )
        )
        pred_rows.append(pd.DataFrame({"tag": tag, "activity_id": test, "group": g, "y": yt, "p_rf": p_rf, "p_base": p_base}))
        print(f"  {tag:52s} n={len(yt):3d} wgpr={wg_rf:.3f} kappa={k_rf:+.3f}")

    res = pd.DataFrame(rows).set_index("tag")
    res["wgpr_holm"] = holm(res["wgpr_p"])
    res["kappa_holm"] = holm(res["kappa_p"])

    chosen = args.tags if args.tags else list(res["wgpr_rf"].sort_values(ascending=False).index[: args.top])

    # Mean over the chosen tags. Bootstrap: resample all test groups with replacement once per
    # replicate and apply the same group weights to every tag, which keeps the correlation between tags.
    all_groups = np.unique(group_all.to_numpy(str))
    boot = {k: np.empty(args.n_boot) for k in ["wg_rf", "wg_base", "wg_diff", "k_rf", "k_base", "k_diff", "bss_rf"]}
    for b in range(args.n_boot):
        draw = pd.Series(rng.integers(0, len(all_groups), len(all_groups))).value_counts()
        w_all = pd.Series(0.0, index=all_groups)
        w_all.iloc[draw.index] = draw.to_numpy(float)
        vals = {k: [] for k in boot}
        for t in chosen:
            d = per_tag[t]
            w = w_all.reindex(d["pidx"].uniq).to_numpy()
            wr = d["pidx"].wgpr_from_counts(*d["wg_counts_rf"], w)
            wb = d["pidx"].wgpr_from_counts(*d["wg_counts_base"], w)
            kr = kappa_from_conf((w[:, None] * d["conf_rf"]).sum(0))
            kb = kappa_from_conf((w[:, None] * d["conf_base"]).sum(0))
            bss = 1 - (w * d["se_rf"]).sum() / max((w * d["se_ref"]).sum(), 1e-12)
            for k, v in zip(boot, [wr, wb, wr - wb, kr, kb, kr - kb, bss]):
                vals[k].append(v)
        for k in boot:
            boot[k][b] = np.nanmean(vals[k])

    def ci(k):
        return [float(np.nanpercentile(boot[k], 2.5)), float(np.nanpercentile(boot[k], 97.5))]

    # Permutation p value for the mean: tags are permuted independently, so the null distribution
    # of the mean is the element wise mean of the per tag permutation draws.
    mean_wg = float(res.loc[chosen, "wgpr_rf"].mean())
    mean_k = float(res.loc[chosen, "kappa_rf"].mean())
    perm_mean_wg = np.mean([per_tag[t]["perm_wg"] for t in chosen], axis=0)
    perm_mean_k = np.mean([per_tag[t]["perm_k"] for t in chosen], axis=0)
    summary = dict(
        labels=str(args.labels),
        preds=str(args.preds),
        threshold=args.threshold if args.threshold_rule == "fixed" else "training base rate of each tag",
        tags=chosen,
        selected_by="fixed list" if args.tags else f"top {args.top} RF+ET within group pairwise ranking",
        mean_wgpr_rf=mean_wg,
        mean_wgpr_rf_ci=ci("wg_rf"),
        mean_wgpr_rf_p=float((1 + (perm_mean_wg >= mean_wg).sum()) / (args.n_perm + 1)),
        mean_wgpr_base=float(res.loc[chosen, "wgpr_base"].mean()),
        mean_wgpr_base_ci=ci("wg_base"),
        mean_wgpr_diff=float(mean_wg - res.loc[chosen, "wgpr_base"].mean()),
        mean_wgpr_diff_ci=ci("wg_diff"),
        mean_kappa_rf=mean_k,
        mean_kappa_rf_ci=ci("k_rf"),
        mean_kappa_rf_p=float((1 + (perm_mean_k >= mean_k).sum()) / (args.n_perm + 1)),
        mean_kappa_base=float(res.loc[chosen, "kappa_base"].mean()),
        mean_kappa_base_ci=ci("k_base"),
        mean_kappa_diff=float(mean_k - res.loc[chosen, "kappa_base"].mean()),
        mean_kappa_diff_ci=ci("k_diff"),
        mean_bss_rf=float(res.loc[chosen, "bss_rf"].mean()),
        mean_bss_rf_ci=ci("bss_rf"),
        mean_bss_rf_boot_share_le_0=float((boot["bss_rf"] <= 0).mean()),
        mean_bss_base=float(res.loc[chosen, "bss_base"].mean()),
        n_test_groups=int(len(all_groups)),
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed,
    )

    res.round(4).to_csv(out_dir / f"tag_metrics_{args.name}.csv")
    (out_dir / f"top_tags_summary_{args.name}.json").write_text(json.dumps(summary, indent=2))
    pd.concat(pred_rows).to_csv(out_dir / f"test_predictions_{args.name}.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
