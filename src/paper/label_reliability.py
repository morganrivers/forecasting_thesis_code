"""Agreement between the two extractions of the outcome tags.

The 14 forecast tags were extracted twice from the same evaluation documents. The first run is kept
as data/outcome_tags/applied_tags_BEFORE_RERUN.jsonl and the second is
data/outcome_tags/applied_tags.jsonl. For every tag this script reports raw agreement and Cohen's
kappa over the activities present in both files. A missing value (signed tags are null when the
document does not address the outcome) is treated as its own category.

It also writes the activities that already have labels and started on or after the start of the
planned fresh test window, so they can be excluded from the fresh test set.

Usage, from the repository root:
    python src/paper/label_reliability.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[2]
BEFORE = REPO / "data/outcome_tags/applied_tags_BEFORE_RERUN.jsonl"
AFTER = REPO / "data/outcome_tags/applied_tags.jsonl"
INFO = REPO / "data/info_for_activity_forecasting_old_transaction_types.csv"
OUT_DIR = REPO / "data/paper"
FRESH_WINDOW_START = "2020-01-01"


def load(path: Path) -> dict:
    return {r["activity_id"]: r for r in map(json.loads, path.open())}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a, b = load(BEFORE), load(AFTER)
    common = sorted(set(a) & set(b))
    rows = []
    for kind in ["unsigned_tags", "signed_tags"]:
        keys = sorted({k for i in common for k in (a[i][kind] or {})} | {k for i in common for k in (b[i][kind] or {})})
        for k in keys:
            x = np.array([str((a[i][kind] or {}).get(k)) for i in common])
            y = np.array([str((b[i][kind] or {}).get(k)) for i in common])
            rows.append(
                dict(
                    tag=k,
                    kind=kind.replace("_tags", ""),
                    n=len(common),
                    agreement=float((x == y).mean()),
                    kappa=float(cohen_kappa_score(x, y)) if len(set(x) | set(y)) > 1 else np.nan,
                    true_share_first=float((x == "True").mean()),
                    true_share_second=float((y == "True").mean()),
                    changed=bool((x != y).any()),
                )
            )
    res = pd.DataFrame(rows).sort_values("kappa")
    res.round(4).to_csv(OUT_DIR / "label_reliability.csv", index=False)
    print(f"first run {len(a)} activities, second run {len(b)}, both {len(common)}, only second {len(set(b) - set(a))}")
    print(f"identical records: {sum(a[i] == b[i] for i in common)} of {len(common)}")
    print(res.round(3).to_string(index=False))

    info = pd.read_csv(INFO, usecols=["activity_id", "reporting_orgs", "actual_start_date"], dtype={"activity_id": str})
    info = info.set_index("activity_id")
    tagged = pd.DataFrame(index=pd.Index(sorted(b), name="activity_id"))
    tagged["start"] = pd.to_datetime(info["actual_start_date"].reindex(tagged.index), errors="coerce")
    tagged["reporting_orgs"] = info["reporting_orgs"].reindex(tagged.index)
    tagged["in_first_run"] = tagged.index.isin(list(a))
    late = tagged[tagged["start"] >= FRESH_WINDOW_START].sort_values("start")
    late.to_csv(OUT_DIR / "already_labelled_from_2020.csv")
    print(f"\nlabelled activities starting on or after {FRESH_WINDOW_START}: {len(late)} "
          f"({int((~late['in_first_run']).sum())} added in the second run)")
    print("these are excluded from the fresh test set; all labelled ids are in applied_tags.jsonl")


if __name__ == "__main__":
    main()
