# PeWork: Scientific Review Screening, Cross-Platform Transfer Evaluation, and Explainable Decision Support

**Course Evaluation Report · December 2026**  
**Repository:** [https://github.com/charugundlamithunkumar/PeWork](https://github.com/charugundlamithunkumar/PeWork)  
**System Architecture:** Python 3.12.4 | XGBoost 3.4.1 | Streamlit 1.67.0 | Scikit-Learn 1.9.1  

---

## Executive Summary

Online customer review manipulation undermines consumer trust and distorts digital market efficiency. The **PeWork** system investigates the feasibility, empirical limits, and deployment challenges of screening manipulated product reviews using machine learning. Trained on Amazon consumer product reviews, the system evaluates how well gradient-boosted decision trees (XGBoost) generalize across temporal splits and transfer across domains to Yelp restaurant reviews.

### System Pipeline Architecture

```
                                  PeWork Engineering Pipeline
                                  
    ┌───────────────────────────┐      ┌───────────────────────────┐      ┌───────────────────────────┐
    │    1. Model Training      │      │   2. Audit & Ablations    │      │ 3. Transfer & Web App     │
    │  Amazon Baseline & Splits │ ───► │  Label & Sensitivity Audit│ ───► │ Transfer Eval & Dashboard │
    │  • XGBoost GPU baseline   │      │  • 32-feat rating ablation│      │  • Amazon-to-Yelp transfer│
    │  • Point-in-time history  │      │  • 3-product probe        │      │  • Production Streamlit UI│
    │  • 74,192 holdout split   │      │  • Label pathway breakdown│      │  • Explainable triage     │
    └───────────────────────────┘      └───────────────────────────┘      └───────────────────────────┘
```

* **Amazon Model Development & Split Design (`src/training/`):** Engineered the GPU XGBoost baseline and prospective point-in-time history pipelines. Created the product-disjoint 74,192-review holdout split and conducted the initial holdout audit.
* **Label Audit & Sensitivity Probes (`src/analysis/`):** Deconstructed Amazon positive label pathways (reconciling platform removals vs. seller 5-star heuristics), defined the rating-derived feature hierarchy (Tiers 1 & 2), and uncovered the "3-Product Outlier Anomaly" through paired product bootstrapping.
* **Cross-Platform Transfer & Production Decision Support (`src/evaluation/`, `app.py`):** Evaluated 36 model-cohort configurations across Amazon and Yelp, constructed the unified 87-experiment results log, and engineered the production Streamlit decision-support application featuring real-time phrase highlighting, raw-score triage against the 36.97% (`37.0%`) cutoff, counterfactual sensitivity analysis, and batch triage.

---

## 1. Problem Statement & Dataset Characteristics

Detecting fake and incentivized online reviews presents unique statistical and computational challenges:
1. **Severe Text Length and Style Heterogeneity:** Review texts vary from single-word exclamations (`"Works."`) to multi-paragraph technical critiques, making naive bag-of-words vulnerable to sparsity and length bias.
2. **Asymmetric Labeling Heuristics:** Ground truth cannot be directly observed from wild internet data. The Amazon training corpus uses a dual-pathway label:
   - **Platform Removals:** Reviews deleted by Amazon's moderation algorithms (53.5% of eligible positives).
   - **Five-Star Heuristic:** Five-star reviews written by flagged reviewers on products flagged for manipulation.
3. **Cross-Domain Evaluation Target Mismatch:** The transfer dataset consists of **358,957 Yelp restaurant reviews**, where the positive class represents reviews filtered by Yelp's proprietary recommendation filter. Unlike Amazon's manipulation focus, Yelp's filter heavily penalizes unestablished accounts and burst posting patterns.

### Cohort Summary

| Dataset Cohort | Review Count ($N$) | Ground Truth Positives | Class Prevalence | Platform / Scope |
|---|---:|---:|---:|---|
| **Amazon Development Set** | 232,334 | 57,840 | 24.89% | Training & CV across 5 reviewer folds |
| **Amazon Holdout (All Products)** | 74,192 | 14,966 | 20.17% | 673 product-disjoint test items |
| **Amazon Holdout (New Reviewers)** | 62,094 | 6,346 | 10.22% | Reviewers absent from development set |
| **Amazon Holdout (Excl. 3 Products)** | 70,030 | 14,474 | 20.67% | Exploratory sensitivity cohort excluding 3 extreme-volume items |
| **Yelp All Reviews** | 358,957 | 36,860 | 10.27% | Restaurant reviews filtered by Yelp |
| **Yelp Inflation Subset** | 349,833 | 27,736 | 7.93% | Excludes low-star recommended reviews |

---

## 2. Feature Engineering & Scientific Sensitivity Analysis

The feature pipeline extracts 45 candidate signals structured into four distinct tiers:

```
                                  Feature Hierarchy & Tiers
                                  
    ┌─────────────────────────────────────────────────────────────────────────────────┐
    │ Tier 0: Intrinsic Text Semantics (App Deployment)                               │
    │ • Char/Word Counts  • VADER Compound Sentiment  • Flesch Reading Ease           │
    │ • Purchase Disclosures  • Promotional Density   • Slang / Informal Vocabulary   │
    │ • Uppercase Ratio       • Lexical Diversity     • Character Repetitions         │
    └───────────────────────────────────────┬─────────────────────────────────────────┘
                                            │
    ┌───────────────────────────────────────┴─────────────────────────────────────────┐
    │ Tier 1: Direct Rating Features (Subject to Rating-Family Ablation)              │
    │ • Star Rating (1–5)  • Extreme Rating Flag (EXT) • Rating-Sentiment Deviation    │
    │ • Reviewer Positive Share (PR)                   • Reviewer Negative Share (NR) │
    └───────────────────────────────────────┬─────────────────────────────────────────┘
                                            │
    ┌───────────────────────────────────────┴─────────────────────────────────────────┐
    │ Tier 2: Product & Context History (Temporal Dynamics)                           │
    │ • Daily Burst Ratios • Peer Similarity           • Prior Product Review Count   │
    └─────────────────────────────────────────────────────────────────────────────────┘
```

### Scientific Sensitivity & Ablation Results

Rather than subjective feature selection, feature subsets were evaluated across reviewer cross-validation, full holdout, and outlier-trimmed cohorts to establish strict mathematical justifications:

| Configuration / Architecture | Features | Scope / Characteristics | CV AP | Holdout AP (All 673) | Holdout AP (670 Excl. 3) | Outlier Flags @ 37% | Scientific Justification |
|---|---:|---|---:|---:|---:|---:|---|
| **Week 1 GPU Baseline (`W1-A-01`)** | 45 | All text, rating, reviewer & retrospective aggregates | **0.906** | 0.548 | 0.837 | 4,162 | **3-Product Sensitivity:** Retrospective `prod_review_count` flagged all 4,162 reviews on 3 large holdout products (492 positives); excluding those 3 items yields 0.837 AP. |
| **Controlled CPU Baseline (`full_45`)** | 45 | Same 45 retrospective features refit on CPU | **0.906** | 0.517 | 0.835 | 4,162 | Controlled CPU reference for paired product-count and rating-family ablations (`0.517` all-product AP; `0.835` excluding the 3 outlier products). |
| **Without Tier 1 Ratings (`minus_tier1_38`)** | 38 | Excludes star rating, $EXT$, and direct rating deviations | 0.871 | 0.485 | 0.799 | 4,162 | Removing Tier 1 rating features lowers AP by 0.032 across all holdout products and 0.036 excluding the 3 outliers while retaining 0.871 CV AP. |
| **No Rating Family (`minus_family_32`)** | 32 | Excludes all 13 direct and indirect rating features | 0.860 | 0.475 | 0.785 | 4,162 | Paired product bootstrap shows a -0.042 AP change across all 673 holdout products (95% CI [-0.064, -0.022]) and -0.050 AP excluding the 3 outlier products. |
| **44 Feats (No Product Count)** | 44 | CPU baseline omitting retrospective `prod_review_count` | — | **0.819** | 0.837 | 325 | **Controlled Product-Count Comparison:** Dropping `prod_review_count` cuts 37%-cutoff outlier flags from 4,162 to 325 (230 at frozen 0.4679) and lifts CPU holdout AP from 0.517 to 0.819. |
| **31 Feats (No Family, No Count)** | 31 | No rating family and no `prod_review_count` aggregate | — | 0.761 | 0.786 | 427 | Omits both rating-derived features and `prod_review_count` while retaining 0.761 AP across all held-out products. |
| **Earlier Product History (`W1-A-03`)** | 25 | 18 current-review + 7 causal prior-date product features | — | **0.822** | **0.841** | 251 | **Best Overall Holdout Model:** Strictly causal prior-day product history limits 37%-cutoff outlier flags to 251 (203 at frozen 0.4487) and reaches 0.822 AP (0.888 ROC-AUC). |
| **App Text-and-Stars (`selected_app_with_rating`)** | 15 | Standalone text & rating features (zero product history) | — | 0.725 | 0.747 | — | **Deployed Live UI Model:** Achieves 0.725 AP, 0.838 ROC-AUC, and 4.0% FPR on all holdout (0.358 AP on new reviewers) using raw scores at the 36.97% cutoff. |
| **Rating-Only Reference (`W1-B-05`)** | 1 | Empirical positive rate mapped directly to 1–5 stars | 0.715 | 0.629 | 0.658 | 0 | Minimal baseline showing star rating carries 0.629 AP on Amazon holdout but drops to 0.279 AP on new reviewers. |

---

## 3. Standardized Confusion Matrices & Performance Metrics

To standardize cross-platform comparisons, models were evaluated at both the **common 37.0% cutoff** and each model's **default frozen threshold** selected on validation fold 0:

### Standardized 2×2 Confusion Matrices (Common Cutoff = 37.0%)

```
             Amazon Holdout (N = 74,192)                     Yelp Transfer (N = 358,957)
             
                 Predicted Negative  Predicted Positive          Predicted Negative  Predicted Positive
Actual Negative        57,512 (TN)         1,714 (FP)                  201,919 (TN)       120,178 (FP)
Actual Positive         4,822 (FN)        10,144 (TP)                   20,336 (FN)        16,524 (TP)
```

### Full Quantitative Comparison Table

| Evaluation Cohort | Evaluated Model | Cutoff Type | Threshold | True Pos (TP) | True Neg (TN) | False Pos (FP) | False Neg (FN) | Precision | Recall | F1 Score | FPR | ROC-AUC | Avg Prec (AP) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Amazon Holdout** | Earlier History (25 feats) | Common 37% | 0.3700 | 10,144 | 57,512 | 1,714 | 4,822 | **85.5%** | **67.8%** | **0.756** | **2.89%** | **0.888** | **0.822** |
| **Amazon Holdout** | Earlier History (25 feats) | Default | 0.4487 | 9,972 | 57,928 | 1,298 | 4,994 | 88.5% | 66.6% | 0.760 | 2.19% | 0.888 | 0.822 |
| **Amazon Holdout** | Full 45 (Week 1) | Common 37% | 0.3700 | 10,543 | 54,389 | 4,837 | 4,423 | 68.6% | 70.4% | 0.695 | 8.17% | 0.849 | 0.548 |
| **Amazon Holdout** | Full 45 (Week 1) | Default | 0.4690 | 10,337 | 54,754 | 4,472 | 4,629 | 69.8% | 69.1% | 0.694 | 7.55% | 0.849 | 0.548 |
| **Amazon Holdout** | No Family (32) | Common 37% | 0.3700 | 9,756 | 53,769 | 5,457 | 5,210 | 64.1% | 65.2% | 0.647 | 9.21% | 0.826 | 0.475 |
| **Amazon Holdout** | No Family (32) | Default | 0.3536 | 9,808 | 53,647 | 5,579 | 5,158 | 63.7% | 65.5% | 0.646 | 9.42% | 0.826 | 0.475 |
| **Yelp Transfer** | Earlier History (25 feats) | Common 37% | 0.3700 | 16,524 | 201,919 | 120,178 | 20,336 | 12.1% | 44.8% | 0.190 | 37.31% | 0.560 | **0.122** |
| **Yelp Transfer** | Earlier History (25 feats) | Default | 0.4487 | 15,542 | 209,533 | 112,564 | 21,318 | 12.1% | 42.2% | 0.188 | 34.95% | 0.560 | 0.122 |
| **Yelp Transfer** | Full 45 (Week 1) | Common 37% | 0.3700 | 18,183 | 178,130 | 143,967 | 18,677 | 11.2% | 49.3% | 0.183 | 44.70% | 0.523 | 0.114 |
| **Yelp Transfer** | Full 45 (Week 1) | Default | 0.4690 | 16,974 | 188,209 | 133,888 | 19,886 | 11.3% | 46.0% | 0.181 | 41.57% | 0.523 | 0.114 |
| **Yelp Transfer** | No Family (32) | Common 37% | 0.3700 | 11,931 | 184,989 | 137,108 | 24,929 | 8.0% | 32.4% | 0.128 | 42.56% | 0.439 | 0.116 |
| **Yelp Transfer** | No Family (32) | Default | 0.3536 | 12,118 | 182,440 | 139,657 | 24,742 | 8.0% | 32.9% | 0.128 | 43.35% | 0.439 | 0.116 |

---

## 4. Baseline Score Calibration & Live App Scoring

A critical finding in the baseline audit was overconfidence in the top score decile of the Week 1 45-feature baseline (`week1_45_features`):

$$\mathbb{E}[\hat{y} \mid \text{Decile } 10] = 0.9955 \quad \text{vs.} \quad P(y = 1 \mid \text{Decile } 10) = 0.5580$$

When the Week 1 baseline predicted **99.6%**, the empirical positive rate was only **55.8%** (Brier score `0.112` vs. `0.070` for the 25-feature `earlier_history` model, whose top decile mean score `0.968` matched an empirical rate of `0.981`).

```
    Week 1 Baseline Decile 10 Predicted: [████████████████████████████████████████] 99.6%
    Week 1 Baseline Decile 10 Observed:  [██████████████████████░░░░░░░░░░░░░░░░░░] 55.8%
```

In the live Streamlit app (`app.py`), screening runs the separate **15-feature text-and-stars model** (`selected_app_with_rating`, uncalibrated). Risk tiers (**Low `< 20%`**, **Moderate `20% – 36.97%`**, **High `≥ 36.97%`**, rounded to **37.0%**) are evaluated directly on the **raw model score** (`0.725` AP, `0.838` ROC-AUC, `4.0%` all-holdout FPR, `0.358` AP on new reviewers). Legacy `RAW_CAL_POINTS` / `OBS_CAL_POINTS` interpolation in `src/ui_scoring.py` reflects the older Week 1 baseline deciles and is not validated for the 15-feature app model.

---

## 5. Cross-Platform Transfer Dynamics (Amazon → Yelp)

When moving from Amazon to Yelp, model performance drops precipitously: **Average Precision collapses from 0.822 to 0.122**, and ROC-AUC drops from **0.888 to 0.560**.

Our audit identifies three root causes for this transfer failure:
1. **Target Formulation Discrepancy:** On Amazon, the positive label identifies seller manipulation rings and deleted promotional reviews. On Yelp, positive labels correspond to Yelp's recommendation filter, which flags unverified accounts, burst activity, and casual mobile reviews rather than purely fraudulent content.
2. **Absence of User History Across Disjoint Platforms:** On Amazon, high-performing models depend heavily on prior user behavior ($PR$, $NR$, review velocity). In cross-platform deployment, user identities do not link across platforms, reducing the model to zero-history cold start predictions.
3. **Domain Vocabulary Shift:** E-commerce reviews emphasize product specifications, shipping, and packaging. Restaurant reviews center on ambiance, wait times, flavor, and hospitality.

---

## 6. The Production Decision Support System (`app.py`)

To translate these findings into operational trust and safety workflows, `app.py` delivers a production Streamlit application:

```
+---------------------------------------------------------------------------------------------------+
|  Review screening                                                                                 |
|  [Single review]   [CSV batch]   [Evaluation]                                                     |
+---------------------------------------------------------------------------------------------------+
|  Review Details                                |  Screening Result & Reasoning                    |
|  +------------------------------------------+  |  Raw Risk: 85.3%   Tier: High Risk   Cutoff: 37.0% |
|  | I bought this item... Honest review...   |  |  +---------------------------------------------+ |
|  +------------------------------------------+  |  | High Risk · Inspection Required             | |
|  Star rating: 5 ★                              |  +---------------------------------------------+ |
|  [ Analyze review ]                            |  Top Score Contributors (SHAP):                  |
|                                                |  Star rating        =========================    |
|  Highlighted Phrase Analysis:                  |  Purchase decl      =================            |
|  [5x Purchase decl] [4x Promo phrase]          |  Char count         ====                         |
|  <mark>honest review</mark> <mark>must buy</mark>  |                                              |
|                                                |  [v] What-If Simulator: Star Rating Sensitivity  |
|                                                |  [v] Multi-Criteria Analysis (TOPSIS & VIKOR)    |
+------------------------------------------------+--------------------------------------------------+
```

### Key UI Capabilities
1. **Interactive Phrase & Anomaly Highlighter:** Uses exact regex and phrase registers to scan review text and display inline colored tags:
   - 🔴 **Purchase declarations** (`"honest review"`, `"not sponsored"`, `"actually bought"`)
   - 🟠 **Promotional phrases** (`"must buy"`, `"highly recommend"`, `"worth every penny"`)
   - 🟣 **Slang / Informal syntax** (`"gr8"`, `"tbh"`, `"imo"`)
   - 🔵 **Character elongation** (`"loooove"`, `"GO GO GO!!!!"`)
2. **Raw-Score 3-Tier Triage (36.97% Cutoff):**
   - 🟢 **Low Risk (< 20.0% raw score):** Eligible for automated approval
   - 🟡 **Moderate Risk (20.0% – 36.97% raw score):** Watchlist / borderline queue
   - 🔴 **High Risk (≥ 36.97% raw score, rounded to 37.0%):** Flagged for mandatory human inspection
3. **What-If Star-Rating Simulator:** Computes real-time counterfactual predictions across 1★ to 5★, visually displaying how rating shifts affect the classification boundary.
4. **CSV Batch Triage & Diagnostic Export:** Processes bulk review CSVs (up to 5,000 rows) and exports enriched audit logs containing Row ID, Raw Risk Score, Risk Tier, Cutoff, and Primary SHAP Driver.
5. **Evaluation Dashboard:** Interactive side-by-side confusion matrices at the common 37.0% cutoff, ablation summary tables, and cross-platform transfer dynamics.

---

## 7. Phase 2 Research Roadmap (Jan–Feb 2027)

To extend this work toward a conference publication (ACM SIGIR / EMNLP Industry Track), Phase 2 will focus on multi-modal signals and strategic adversary modeling:

```
                            Phase 2 Research Roadmap (Jan-Feb 2027)
                            
    ┌───────────────────────────┐      ┌───────────────────────────┐      ┌───────────────────────────┐
    │     Competitor Agenda     │      │   CNN Object-Level Reuse  │      │     VLM Cross-Modal       │
    │         Modeling          │ ───► │      Image Detection      │ ───► │   Consistency Checks      │
    │  • Competitor attack rings│      │  • Sub-image cropping     │      │  • Image-text validation  │
    │  • Co-targeting graphs    │      │  • Watermark & EXIF audit │      │  • Multi-modal alignment  │
    └───────────────────────────┘      └───────────────────────────┘      └───────────────────────────┘
```

1. **Competitor-Agenda & Coordinated Smear Detection:** Transition from isolated review classification to bipartite graph neural networks (GNNs) detecting coordinated review bombing and malicious seller competitor-smear rings.
2. **CNN Object-Level Image Reuse Detection:** Go beyond full-image cosine embeddings by deploying YOLO/Faster-R-CNN object feature extractors to detect cropped, mirrored, or watermarked product photos shared across fake buyer networks.
3. **Vision-Language Model (VLM) Text-Image Consistency:** Implement lightweight multi-modal cross-attention (e.g. CLIP / PaliGemma) to flag contradictions where review text describes product features absent in the accompanying customer photo.

---

## 8. Verification & Reproducibility Statement

* **Executable Codebase:** All modules compile cleanly and run from the project root.
* **Zero Fabrications:** All confusion matrix counts, F1 scores, ROC-AUC values, and ablation percentages cited in this report are programmatically generated by `src/evaluation/generate_audit_artifacts.py` directly from `data/predictions/amazon_predictions.parquet`, `data/predictions/yelp_predictions.parquet`, and the ablation experimental logs.
* **Faculty Live Demonstration:** Follow [`demo/DEMO_SCRIPT.md`](../demo/DEMO_SCRIPT.md) for a complete 5-minute evaluation walkthrough.
