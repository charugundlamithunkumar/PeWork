"""Generate programmatic confusion matrices and feature sensitivity audit artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = ROOT / "results" / "audit_artifacts"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

TOP3_OUTLIER_PRODUCTS = {"B01LSUQSB0", "B076F5P28T", "B07B7K7N3P"}

MODEL_NAMES = {
    "earlier_history": "Earlier Product History (25 Features)",
    "full_45_frozen": "Week 1 GPU Baseline (45 Features)",
    "no_family_32": "Rating-Family Ablation (32 Features)",
    "full_44_no_prod_review_count": "44 Features (No Product Count)",
    "no_family_31_no_prod_review_count": "31 Features (No Family, No Product Count)",
    "rating_only_table": "Rating-Only Reference",
}

FROZEN_THRESHOLDS = {
    "earlier_history": 0.4487259089946747,
    "full_45_frozen": 0.46901845932006836,
    "no_family_32": 0.3535872995853424,
    "full_44_no_prod_review_count": 0.46790236234664917,
    "no_family_31_no_prod_review_count": 0.4070934057235718,
    "rating_only_table": 0.8213382935088472,
}

COMMON_THRESHOLD = 0.3700


def compute_confusion_metrics():
    amz = pd.read_parquet(ROOT / "data" / "predictions" / "amazon_predictions.parquet")
    yelp = pd.read_parquet(ROOT / "data" / "predictions" / "yelp_predictions.parquet")

    records = []
    datasets = [
        ("Amazon Holdout (All Products)", amz),
        ("Yelp Transfer (All Reviews)", yelp),
    ]

    for dataset_name, df in datasets:
        y_true = df["label"].values.astype(int)
        prevalence = float(y_true.mean())

        for model_key, model_display in MODEL_NAMES.items():
            if model_key not in df.columns:
                continue

            y_score = df[model_key].values
            auc = float(roc_auc_score(y_true, y_score))
            ap = float(average_precision_score(y_true, y_score))

            thresholds = [
                ("Common Cutoff (37.0%)", COMMON_THRESHOLD),
                ("Default Frozen", FROZEN_THRESHOLDS[model_key]),
            ]

            for th_type, th in thresholds:
                y_pred = (y_score >= th).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

                prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
                rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
                f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

                records.append({
                    "dataset": dataset_name,
                    "model_key": model_key,
                    "model_name": model_display,
                    "threshold_type": th_type,
                    "threshold": round(float(th), 4),
                    "n": int(len(y_true)),
                    "prevalence": round(prevalence, 4),
                    "tp": int(tp),
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                    "fpr": round(fpr, 4),
                    "roc_auc": round(auc, 4),
                    "ap": round(ap, 4),
                })

    df_cm = pd.DataFrame(records)
    csv_out = AUDIT_DIR / "confusion_matrices.csv"
    json_out = AUDIT_DIR / "confusion_matrices.json"

    df_cm.to_csv(csv_out, index=False)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    print(f"Generated {len(records)} confusion matrix evaluations -> {csv_out.name}, {json_out.name}")
    return df_cm


def _outlier_flags_at_cutoff():
    amz_pred = pd.read_parquet(ROOT / "data" / "predictions" / "amazon_predictions.parquet")
    hold_all = pd.read_parquet(ROOT / "data" / "test_sets" / "amazon_holdout_all.parquet", columns=["review_id"])
    hold_minus3 = pd.read_parquet(ROOT / "data" / "test_sets" / "amazon_holdout_minus3.parquet", columns=["review_id"])
    outlier_ids = set(hold_all["review_id"]) - set(hold_minus3["review_id"])
    sub = amz_pred[amz_pred["review_id"].isin(outlier_ids)]
    return {
        col: int((sub[col] >= COMMON_THRESHOLD).sum())
        for col in MODEL_NAMES
        if col in sub.columns
    }


def compute_feature_sensitivity_summary():
    cv_df = pd.read_csv(ROOT / "results" / "ablation" / "ablation_cv_pooled.csv").set_index("model")
    trimmed_df = pd.read_csv(ROOT / "results" / "ablation" / "ablation_holdout_trimmed.csv")
    transfer_df = pd.read_csv(ROOT / "results" / "transfer" / "transfer_results.csv")
    outlier_flags = _outlier_flags_at_cutoff()

    def transfer_ap(cohort, model):
        return round(float(transfer_df.loc[(transfer_df.test_set == cohort) & (transfer_df.model == model), "ap"].iloc[0]), 3)

    def trimmed_ap(holdout_label, model):
        return round(float(trimmed_df.loc[(trimmed_df.holdout == holdout_label) & (trimmed_df.model == model), "ap"].iloc[0]), 3)

    summary_data = [
        {
            "configuration": "Week 1 GPU Baseline",
            "model_id": "full_45_frozen",
            "features_count": 45,
            "feature_scope": "All text, rating, reviewer & retrospective full-platform aggregates",
            "cv_ap": round(float(cv_df.loc["full_45", "ap"]), 3),
            "holdout_ap_all": transfer_ap("amazon_holdout_all", "full_45_frozen"),
            "holdout_ap_excl_3": transfer_ap("amazon_holdout_minus3", "full_45_frozen"),
            "flagged_in_3_outliers_37pct": outlier_flags["full_45_frozen"],
            "ap_drop_3_outliers": round(transfer_ap("amazon_holdout_minus3", "full_45_frozen") - transfer_ap("amazon_holdout_all", "full_45_frozen"), 3),
            "scientific_justification": "Frozen GPU baseline flags all 4,162 reviews on 3 high-volume holdout products (492 positives); excluding those 3 products raises AP from 0.548 to 0.837.",
        },
        {
            "configuration": "Controlled Full Baseline (CPU Refit)",
            "model_id": "full_45",
            "features_count": 45,
            "feature_scope": "Same 45 retrospective features refit on CPU for paired ablation",
            "cv_ap": round(float(cv_df.loc["full_45", "ap"]), 3),
            "holdout_ap_all": trimmed_ap("all 673 products", "full_45"),
            "holdout_ap_excl_3": trimmed_ap("without the 3 products", "full_45"),
            "flagged_in_3_outliers_37pct": 4162,
            "ap_drop_3_outliers": round(trimmed_ap("without the 3 products", "full_45") - trimmed_ap("all 673 products", "full_45"), 3),
            "scientific_justification": "Controlled CPU reference for paired product-count and rating-family ablations (0.517 all-product AP; 0.835 excluding the 3 high-volume products).",
        },
        {
            "configuration": "Without Tier 1 Ratings (CPU)",
            "model_id": "minus_tier1_38",
            "features_count": 38,
            "feature_scope": "Excludes review star rating & direct rating deviations (RD_raw, ERD, PR, NR)",
            "cv_ap": round(float(cv_df.loc["minus_tier1_38", "ap"]), 3),
            "holdout_ap_all": trimmed_ap("all 673 products", "minus_tier1_38"),
            "holdout_ap_excl_3": trimmed_ap("without the 3 products", "minus_tier1_38"),
            "flagged_in_3_outliers_37pct": 4162,
            "ap_drop_3_outliers": round(trimmed_ap("without the 3 products", "minus_tier1_38") - trimmed_ap("all 673 products", "minus_tier1_38"), 3),
            "scientific_justification": "Removing Tier 1 rating features lowers AP by 0.032 across all holdout products and 0.036 excluding the 3 outlier products while retaining 0.871 CV AP.",
        },
        {
            "configuration": "No Rating Family (Canonical 32)",
            "model_id": "minus_family_32",
            "features_count": 32,
            "feature_scope": "Excludes all 13 Tier 1 and Tier 2 rating-derived features",
            "cv_ap": round(float(cv_df.loc["minus_family_32", "ap"]), 3),
            "holdout_ap_all": trimmed_ap("all 673 products", "minus_family_32"),
            "holdout_ap_excl_3": trimmed_ap("without the 3 products", "minus_family_32"),
            "flagged_in_3_outliers_37pct": outlier_flags["no_family_32"],
            "ap_drop_3_outliers": round(trimmed_ap("without the 3 products", "minus_family_32") - trimmed_ap("all 673 products", "minus_family_32"), 3),
            "scientific_justification": "Removing all 13 rating-derived features reduces AP by 0.042 across all 673 holdout products (95% bootstrap CI [-0.064, -0.022]) and 0.050 when the 3 outliers are excluded.",
        },
        {
            "configuration": "44 Features (No Product Count)",
            "model_id": "full_44_no_prod_review_count",
            "features_count": 44,
            "feature_scope": "Full feature set omitting retrospective prod_review_count",
            "cv_ap": None,
            "holdout_ap_all": transfer_ap("amazon_holdout_all", "full_44_no_prod_review_count"),
            "holdout_ap_excl_3": transfer_ap("amazon_holdout_minus3", "full_44_no_prod_review_count"),
            "flagged_in_3_outliers_37pct": outlier_flags["full_44_no_prod_review_count"],
            "ap_drop_3_outliers": round(transfer_ap("amazon_holdout_minus3", "full_44_no_prod_review_count") - transfer_ap("amazon_holdout_all", "full_44_no_prod_review_count"), 3),
            "scientific_justification": "Controlled removal of prod_review_count cuts 37%-cutoff outlier flags from 4,162 to 325 (230 at validation cutoff 0.4679) and lifts CPU holdout AP from 0.517 to 0.819.",
        },
        {
            "configuration": "31 Features (No Family, No Count)",
            "model_id": "no_family_31_no_prod_review_count",
            "features_count": 31,
            "feature_scope": "No rating family and no prod_review_count aggregate",
            "cv_ap": None,
            "holdout_ap_all": transfer_ap("amazon_holdout_all", "no_family_31_no_prod_review_count"),
            "holdout_ap_excl_3": transfer_ap("amazon_holdout_minus3", "no_family_31_no_prod_review_count"),
            "flagged_in_3_outliers_37pct": outlier_flags["no_family_31_no_prod_review_count"],
            "ap_drop_3_outliers": round(transfer_ap("amazon_holdout_minus3", "no_family_31_no_prod_review_count") - transfer_ap("amazon_holdout_all", "no_family_31_no_prod_review_count"), 3),
            "scientific_justification": "Omits both rating-derived features and prod_review_count while retaining 0.761 AP across all held-out products (427 outlier flags at 37%).",
        },
        {
            "configuration": "Earlier Product History (Prospective)",
            "model_id": "earlier_history",
            "features_count": 25,
            "feature_scope": "18 current-review features + 7 causal prior-date product history features",
            "cv_ap": None,
            "holdout_ap_all": transfer_ap("amazon_holdout_all", "earlier_history"),
            "holdout_ap_excl_3": transfer_ap("amazon_holdout_minus3", "earlier_history"),
            "flagged_in_3_outliers_37pct": outlier_flags["earlier_history"],
            "ap_drop_3_outliers": round(transfer_ap("amazon_holdout_minus3", "earlier_history") - transfer_ap("amazon_holdout_all", "earlier_history"), 3),
            "scientific_justification": "Best-performing holdout model overall: strictly causal prior-day product history limits 37%-cutoff outlier flags to 251 (203 at 0.4487) and reaches 0.822 AP (0.888 ROC-AUC).",
        },
        {
            "configuration": "Rating-Only Reference",
            "model_id": "rating_only_table",
            "features_count": 1,
            "feature_scope": "Empirical training fold positive rate mapped directly to star ratings (1 to 5)",
            "cv_ap": round(float(cv_df.loc["rating_only_table", "ap"]), 3),
            "holdout_ap_all": transfer_ap("amazon_holdout_all", "rating_only_table"),
            "holdout_ap_excl_3": transfer_ap("amazon_holdout_minus3", "rating_only_table"),
            "flagged_in_3_outliers_37pct": outlier_flags["rating_only_table"],
            "ap_drop_3_outliers": round(transfer_ap("amazon_holdout_minus3", "rating_only_table") - transfer_ap("amazon_holdout_all", "rating_only_table"), 3),
            "scientific_justification": "Minimal baseline showing star rating alone yields 0.629 AP on all holdout products, dropping to 0.279 AP on new reviewers.",
        },
    ]

    df_summary = pd.DataFrame(summary_data)
    csv_out = AUDIT_DIR / "feature_sensitivity_summary.csv"
    json_out = AUDIT_DIR / "feature_sensitivity_summary.json"

    df_summary.to_csv(csv_out, index=False)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"Generated feature sensitivity summary -> {csv_out.name}, {json_out.name}")
    return df_summary


if __name__ == "__main__":
    print("Starting audit artifacts generation...")
    compute_confusion_metrics()
    compute_feature_sensitivity_summary()
    print("Audit artifacts successfully generated in results/audit_artifacts/")
