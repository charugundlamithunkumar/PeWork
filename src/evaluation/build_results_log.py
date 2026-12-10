"""Build the canonical experiment log from pipeline outputs. Run after transfer."""

import numpy as np
import pandas as pd

from .transfer import HISTORY, ROOT, ablation, read_spec


def build():
    a = pd.read_csv(ROOT / "results/baseline/results_log.csv")
    audit = pd.read_csv(ROOT / "results/baseline/audit/results_log_audit_rows.csv")
    b = pd.read_csv(ROOT / "results/ablation/ablation_results_log_rows.csv")
    legacy = pd.read_csv(ROOT / "results/transfer/legacy_gpu32.csv")
    c = pd.read_csv(ROOT / "results/transfer/transfer_results.csv").drop(columns="positives")
    c["experiment_id"] = "T-transfer-" + c.model
    c["feature_set"] = c.model
    c["train_set"] = "Amazon development folds 1-4, cutoff on fold 0"
    c["fold"] = "frozen"
    c["label_definition"] = np.where(c.test_set.str.startswith("yelp"),
                                     "Yelp filtered review=1", "audited Amazon combined label; fake=1")
    c["rating_family_included"] = c.rating_family_included.map({True: "Y", False: "N"})
    for table in (a, audit, b, legacy):
        table["model_id"] = table.experiment_id
    audit.loc[audit.experiment_id.eq("W1-A-01c"), "model_id"] = "W1-A-01"
    for path in sorted((ROOT / "models/ablation").glob("*.json")):
        spec = read_spec(path)
        mask = b.experiment_id.eq(spec["model_id"]) & b.fold.eq("frozen-style")
        b.loc[mask, "artifact"] = (path.parent / spec["weights"]).relative_to(ROOT).as_posix()
        b.loc[mask, "weights_sha256"] = spec["weights_sha256"]
    rating_path = ROOT / "models/transfer/rating_only_table.json"
    for table, mask, path in [
        (a, a.fold.eq("frozen"), ROOT / "models/baseline/amazon_xgb.ubj"),
        (audit, audit.model_id.eq("W1-A-01"), ROOT / "models/baseline/amazon_xgb.ubj"),
        (audit, audit.model_id.eq("W1-A-03"), HISTORY / "model.joblib"),
        (b, b.experiment_id.eq("W1-B-05") & b.fold.eq("frozen-style"), rating_path),
    ]:
        table.loc[mask, "artifact"] = path.relative_to(ROOT).as_posix()
        table.loc[mask, "weights_sha256"] = ablation.sha256(path)
    b["rating_family_scope"] = b.experiment_id.map({
        "W1-B-01": "full", "W1-B-02": "partial", "W1-B-03": "removed",
        "W1-B-04": "family only", "W1-B-05": "rating only"})
    b["rating_family_included"] = np.where(b.rating_family_scope.eq("removed"), "N", "Y")
    log = pd.concat([a, audit, legacy, b, c], ignore_index=True)
    if log.duplicated(["experiment_id", "test_set", "fold"]).any():
        raise ValueError("Duplicate evaluation key")
    if not log.n.eq(log[["tn", "fp", "fn", "tp"]].sum(axis=1)).all():
        raise ValueError("Confusion counts do not sum to cohort size")
    for relative in log.split_file.unique():
        if not (ROOT / relative).is_file():
            raise FileNotFoundError(relative)
    for path, expected in log[["artifact", "weights_sha256"]].dropna().drop_duplicates().itertuples(index=False):
        if ablation.sha256(ROOT / path) != expected:
            raise ValueError(f"Inconsistent model checksum for {path}")
    output = ROOT / "results/transfer/results_log_unified.csv"
    log.to_csv(output, index=False)
    print(f"{len(log)} evaluations written to {output.relative_to(ROOT).as_posix()}.")


if __name__ == "__main__":
    build()
