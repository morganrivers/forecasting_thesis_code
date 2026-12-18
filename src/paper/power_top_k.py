"""How many of the top tags to average for the confirmatory test on the fresh set.

The fresh set test averages the within group pairwise ranking (H1, null 0.5) and Cohen's kappa of
the binary forecast (H2, null 0) over the k tags with the highest historical ranking skill. Averaging
more tags lowers the noise of the mean and adds weaker tags, so there is a k that maximises power.

Method:
  1. A bootstrap over the 16 test groups gives the standard error of each tag's metric and the
     covariance between tags.
  2. Historical estimates of the top tags are inflated by selection, so each tag's effect is shrunk
     towards the mean of all 14 tags with an empirical Bayes factor tau^2 / (tau^2 + se^2), where
     tau^2 is the variance of the true effects across tags.
  3. For a fresh set of n labelled activities, the covariance is scaled by 190 / n, and the power of
     a one sided test at the 5% level is Phi(effect / se - 1.645), with the mean taken over the top k
     tags by historical ranking.
A pessimistic scenario halves the shrunk effects.

Usage, from the repository root:
    python src/paper/power_top_k.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[2]
PAPER = REPO / "data/paper"
N_HIST = 190
FRESH_N = [75, 100, 150, 200, 300]
N_BOOT = 4000


def kappa(c):
    tp, fp, fn, tn = c
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def main() -> None:
    rng = np.random.default_rng(1)
    preds = pd.read_csv(PAPER / "test_predictions_rerun.csv")
    metrics = pd.read_csv(PAPER / "tag_metrics_rerun.csv", index_col=0)
    groups = np.unique(preds["group"])
    order = list(metrics["wgpr_rf"].sort_values(ascending=False).index)

    per = {}
    for tag, d in preds.groupby("tag"):
        cut = metrics.loc[tag, "train_base_rate"]
        rows = []
        for g in groups:
            x = d[d["group"] == g]
            y, p = x["y"].to_numpy(), x["p_rf"].to_numpy()
            i, j = np.triu_indices(len(y), 1)
            dy, dp = np.sign(y[i] - y[j]), np.sign(p[i] - p[j])
            use = (dy != 0) & (dp != 0)
            yh = (p >= cut).astype(int)
            rows.append(
                dict(
                    size=len(y),
                    corr=float((use & (dy == dp)).sum()),
                    used=float(use.sum()),
                    tp=((y == 1) & (yh == 1)).sum(),
                    fp=((y == 0) & (yh == 1)).sum(),
                    fn=((y == 1) & (yh == 0)).sum(),
                    tn=((y == 0) & (yh == 0)).sum(),
                )
            )
        per[tag] = pd.DataFrame(rows, index=groups)

    def stats(w):
        out_wg, out_k = {}, {}
        for tag, t in per.items():
            has = t["used"] > 0
            ww = w * t["size"]
            out_wg[tag] = float((ww * np.where(has, t["corr"] / t["used"].where(has, 1), 0))[has].sum() / ww[has].sum())
            out_k[tag] = kappa([(w * t[c]).sum() for c in ["tp", "fp", "fn", "tn"]])
        return out_wg, out_k

    obs_wg, obs_k = stats(np.ones(len(groups)))
    boot_wg, boot_k = [], []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups)).astype(float)
        a, b = stats(w)
        boot_wg.append(a)
        boot_k.append(b)
    boot_wg = pd.DataFrame(boot_wg)[order]
    boot_k = pd.DataFrame(boot_k)[order]

    rows = []
    for name, obs, boot, null in [("H1 ranking", obs_wg, boot_wg, 0.5), ("H2 kappa", obs_k, boot_k, 0.0)]:
        eff = pd.Series(obs)[order] - null
        cov = boot.cov()
        se2 = pd.Series(np.diag(cov), index=order)
        tau2 = max(eff.var(ddof=1) - se2.mean(), 0.0)
        shrunk = eff.mean() + tau2 / (tau2 + se2) * (eff - eff.mean())
        for k in range(1, len(order) + 1):
            top = order[:k]
            wv = np.full(k, 1 / k)
            var_hist = float(wv @ cov.loc[top, top].to_numpy() @ wv)
            for scen, mult in [("shrunk", 1.0), ("pessimistic", 0.5)]:
                e = float(shrunk[top].mean()) * mult
                for n in FRESH_N:
                    se = np.sqrt(var_hist * N_HIST / n)
                    rows.append(dict(hypothesis=name, scenario=scen, k=k, n_fresh=n, effect=e, se=se,
                                     power=float(norm.cdf(e / se - norm.ppf(0.95)))))
        print(f"{name}: tau2={tau2:.4f}")
        print(pd.DataFrame({"observed": eff, "se": np.sqrt(se2), "shrunk": shrunk}).round(3).to_string())

    res = pd.DataFrame(rows)
    res.round(4).to_csv(PAPER / "power_top_k.csv", index=False)
    pd.set_option("display.width", 200)
    for (h, s), d in res.groupby(["hypothesis", "scenario"], sort=False):
        print(f"\n{h}, {s}: power by k (rows) and fresh set size (columns)")
        print(d.pivot(index="k", columns="n_fresh", values="power").round(2).to_string())


if __name__ == "__main__":
    main()
