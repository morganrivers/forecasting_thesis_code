# Analyses for the paper draft

These scripts read committed outputs of the pipeline and write to `data/paper/`. They do not need the
trained model files or the sector cluster embedding model.

| Script | Output | Purpose |
|---|---|---|
| `paper_metrics.py` | `tag_metrics_<name>.csv`, `top_tags_summary_<name>.json`, `test_predictions_<name>.csv` | Per tag AUC, within group pairwise ranking, Brier skill and Cohen's kappa of the binary forecast for RF+ET and a logistic size baseline, with permutation p values and Holm correction; mean over the top five tags with a bootstrap over groups |
| `label_reliability.py` | `label_reliability.csv`, `already_labelled_from_2020.csv` | Agreement (Cohen's kappa) between the two extractions of the outcome tags, and the labelled activities that must be excluded from the fresh test set |

Runs used in the paper draft, from the repository root:

```
python src/paper/paper_metrics.py --name rerun
python src/paper/paper_metrics.py --name rerun_baserate_threshold --threshold_rule base_rate
python src/paper/paper_metrics.py --name original \
    --labels data/outcome_tags/applied_tags_BEFORE_RERUN.jsonl \
    --preds data/paper/tag_predictions_nolimits_test_first_extraction.csv
python src/paper/label_reliability.py
```

`tag_predictions_nolimits_test_first_extraction.csv` is the RF+ET test prediction file from `main`
(commit 42c9e8f), which was trained on the first extraction of the labels.

## Means over all 14 tags (descriptive)

The registered hypotheses average over the five tags with the highest historical ranking
(`top_tags_summary_rerun_baserate_threshold.json`). The means over all 14 tags are descriptive,
and `power_top_k.py` compares the power of both choices.

    cd src/pipeline
    python ../paper/paper_metrics.py --name rerun_all14 --threshold_rule base_rate --top 14
    python ../paper/paper_metrics.py --name rerun_all14_threshold05 --threshold 0.5 --top 14
    python ../paper/paper_metrics.py --name original_all14 --threshold_rule base_rate --top 14 \
        --labels ../../data/outcome_tags/applied_tags_BEFORE_RERUN.jsonl \
        --preds ../../data/paper/tag_predictions_nolimits_test_first_extraction.csv
    cd ../..
    python src/paper/power_top_k.py
