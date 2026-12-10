# PeWork · Cross-Platform Review Screening & Fraud Detection

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-orange.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.51%2B-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Academic Report:** [`docs/PeWork_Final_Report.md`](docs/PeWork_Final_Report.md) ([Printable HTML](docs/PeWork_Final_Report.html))  
> **UI Screenshot & Case Gallery:** [`images/README.md`](images/README.md)  
> **Faculty Demo Script:** [`demo/DEMO_SCRIPT.md`](demo/DEMO_SCRIPT.md) ([Sample CSV](demo/sample_reviews.csv))  
> **Audit Artifacts:** [`results/audit_artifacts/`](results/audit_artifacts/)

**PeWork** is an end-to-end machine learning pipeline and interactive decision-support web application designed to screen and detect fraudulent, manipulated, or incentivized product reviews. The system trains gradient-boosted decision trees (XGBoost) on Amazon e-commerce product reviews, conducts rating-family ablations and label-pathway audits, evaluates cross-platform transferability to Yelp restaurant reviews, and serves calibrated, explainable screening through a unified Streamlit interface.

---

## Project Structure

```text
PeWork/
├── app.py                          # Main Streamlit web dashboard (Single review, CSV batch, Evaluation)
├── requirements.txt                # Unified Python dependencies
├── .streamlit/
│   └── config.toml                 # Custom theme & upload settings
├── src/
│   ├── features.py                 # Text/rating feature extraction & daily causal history
│   ├── io.py                       # Experiment configuration, artifact I/O, SHA-256 verification
│   ├── models.py                   # XGBoost, TF-IDF, logistic baselines & SHAP helpers
│   ├── rating_family.py            # Tier 1 & Tier 2 rating-derived feature definitions
│   ├── ui_scoring.py               # Live scoring, decile calibration, highlighter, reasoning & MCDM
│   ├── training/                   # Amazon baseline, prospective earlier-history model & holdout audit
│   ├── analysis/                   # Label audit, rating-family ablation & 3-product sensitivity probes
│   └── evaluation/                 # Cross-platform Amazon-to-Yelp transfer & audit artifact builders
├── data/
│   ├── features/                   # Shared Amazon & Yelp feature tables
│   ├── splits/                     # Reviewer-disjoint CV folds & product-disjoint holdout splits
│   ├── test_sets/                  # Six frozen evaluation cohorts (4 Amazon, 2 Yelp)
│   └── predictions/                # Saved OOF, holdout, and cross-platform prediction parquets
├── models/
│   ├── baseline/                   # Frozen 45-feature GPU baseline XGBoost bundle
│   ├── prospective/                # Causal earlier-history model bundle & evaluation outputs
│   ├── ablation/                   # Paired CPU ablation model bundles (45, 38, 32, 13 features)
│   ├── transfer/                   # Count-ablation models (44, 31 features) & rating-only reference
│   └── ui/                         # Frozen 15-feature live app model & TOPSIS/VIKOR references
├── results/
│   ├── baseline/                   # Baseline CV/holdout logs, feature gain & calibration audit
│   ├── ablation/                   # Rating-family ablation, label audit & sensitivity probe tables
│   ├── transfer/                   # 36 transfer evaluations & canonical 87-run unified results log
│   └── audit_artifacts/            # Standardized 37% confusion matrices & sensitivity summary tables
├── notebooks/
│   ├── amazon_baseline.ipynb       # Executed baseline training notebook
│   └── amazon_prospective.ipynb    # Executed prospective temporal-history notebook
├── docs/
│   ├── PeWork_Final_Report.md      # Complete formal evaluation report (plus printable HTML)
│   ├── AUDIT_REPORT.md             # Holdout leakage & reviewer-overlap audit report
│   └── LABEL_AND_ABLATION_REPORT.md# Label-pathway & rating-family ablation report
├── demo/
│   ├── DEMO_SCRIPT.md              # 5-minute structured faculty walkthrough
│   └── sample_reviews.csv          # 10 multi-tier benchmark reviews
└── images/                         # Full-page UI screenshots for all screening cases & views
```

---

## Quickstart & Local Setup

### Prerequisites
* 64-bit Python **3.12** or higher
* Git

### Installation & Launch

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/charugundlamithunkumar/PeWork.git
   cd PeWork
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If script execution is disabled in PowerShell, run: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`)*

3. **Install dependencies and launch the Streamlit app:**
   ```powershell
   pip install -r requirements.txt
   streamlit run app.py
   ```
   Open **`http://localhost:8501`** in your browser.

---

## UI Showcase & Covered Screening Cases

The Streamlit dashboard (`app.py`) includes **7 curated screening cases** covering authentic feedback, borderline watchlist trade-offs, and multi-signal fraud patterns, complete with deterministic SHAP-grounded reasoning, interactive phrase highlighting, and counterfactual rating simulation.

### 1. Low Risk · Authentic Reviews (`< 20%` Raw Score)

| Case | Star Rating | Raw / Calibrated | Reasoning Summary |
|---|---:|---:|---|
| **Genuine Balanced Review** | `4 ★` | **6.0%** / **7.2%** | Concrete usage details (*"heats evenly"*, *"handle gets slightly warm"*), measured VADER tone (`+0.15`), and non-extreme 4★ rating (`-1.21` log-odds) confirm authentic feedback with 0 suspicious phrase markers. |
| **Constructive Defect Report** | `1 ★` | **11.6%** / **12.7%** | Even at 1★, specific defect observations (*"cracked lid"*, *"leaked oil"*) and authentic negative sentiment (`-0.54` compound) keep the review firmly in **Automated Approval** without false alarms. |

![Low Risk Genuine Balanced Review](images/ui_case1_low_risk_genuine.png)

---

### 2. Moderate Risk · Borderline Watchlist (`20% – 37%` Raw Score)

| Case | Star Rating | Raw / Calibrated | Reasoning Summary |
|---|---:|---:|---|
| **Terse Minimal 5★** | `5 ★` | **36.7%** / **35.0%** | Extreme 5★ rating pushes manipulation prior upward, while concise word count (`-0.62` log-odds) and zero purchase declarations keep it just below the 37.0% flag threshold. |
| **Promotional Hype & Elongation** | `5 ★` | **34.2%** / **32.6%** | Promotional phrases (`"must buy"`, `"best purchase"`, `"amazing product"`) and character repetition (`!!!!`) raise suspicion at 5★ (`+1.83` log-odds), counterbalanced by short length (`69` chars, `-0.34` log-odds) and uppercase share (`-0.58` log-odds). |

![Moderate Risk Promotional Hype](images/ui_case4_moderate_risk_promo.png)

---

### 3. High Risk · Flagged for Inspection (`≥ 37.0%` Raw Score)

| Case | Star Rating | Raw / Calibrated | Reasoning Summary |
|---|---:|---:|---|
| **Rating–Sentiment Mismatch** | `5 ★` | **66.9%** / **64.0%** | Sharp contradiction between a 5★ rating and negative text sentiment (`-0.91` VADER compound, mismatch `1.91`) flags misattributed or manipulated praise (`+2.26` log-odds from 5★). |
| **Paid / Astroturfing Template** | `5 ★` | **85.3%** / **81.7%** | Stacked synthetic purchase declarations (`"honest review"`, `"not sponsored"`, `"actually bought"`) and 4 promotional phrases combine with 5★ (`+2.40` log-odds). |
| **Slang, Elongation & Promo Burst** | `5 ★` | **90.5%** / **76.9%** | Triggers all four phrase-highlighter tags (slang `omg`/`tbh`, purchase declaration, 5 promotional phrases, character elongation `loooove`/`!!!`) plus hyperbolic sentiment (`+0.34` log-odds). |

![High Risk Multi-Signal Burst](images/ui_case7_high_risk_multi_signal.png)

> See [`images/README.md`](images/README.md) for full-page screenshots and detailed breakdowns of **all 7 cases**.

---

### 4. CSV Batch Triage & Enriched Export

Upload CSV files with `review_text` and `rating` (up to 5,000 rows) to compute batch KPI metrics (**Scored**, **High Risk**, **Moderate Risk**, **Low Risk**, **Invalid rows**), per-row calibrated probabilities, primary SHAP diagnostic factors, and an enriched CSV export.

![CSV Batch Triage](images/ui_csv_batch_triage.png)

---

### 5. Evaluation & Cross-Platform Transfer Explorer

Interactive comparison of all 6 model architectures across 4 Amazon holdout cohorts and 2 Yelp transfer cohorts, featuring Average Precision bar charts, standardized **37.0%** confusion matrices, and the **Scientific Feature Selection & Sensitivity Audit**.

![Evaluation Dashboard](images/ui_evaluation_amazon.png)

---

## Summary of Cross-Platform Evaluation Findings

| Test Cohort | Review Count | Earlier History AP | Baseline (45 feats) AP | 32-Feat (No Rating Fam) AP |
|---|---:|---:|---:|---:|
| **Amazon · All Held-out Products** | 74,192 | **0.822** | 0.548 | 0.475 |
| **Amazon · New Reviewers Only** | 62,094 | **0.489** | 0.230 | 0.193 |
| **Amazon · 3 Products Excluded** | 70,030 | **0.841** | 0.837 | 0.785 |
| **Amazon · 3 Excluded, New Reviewers** | 58,307 | **0.518** | 0.487 | 0.339 |
| **Yelp · All Restaurant Reviews** | 358,957 | **0.122** | 0.114 | 0.116 |
| **Yelp · Inflation Subset** | 349,833 | **0.118** | 0.095 | 0.086 |

### Core Takeaways
1. **The 3-Product Anomaly:** Three high-volume holdout products on Amazon accounted for 4,162 false-positive flags in the Week 1 baseline due to unclipped `prod_review_count`. Removing `prod_review_count` (`44` features: `0.819` AP) or enforcing causal point-in-time dates (`earlier_history`: `0.822` AP) resolves this collapse.
2. **Rating-Family Independence:** Removing all 13 rating-derived features (`minus_family_32`) causes only a `-0.042` AP difference on clean products (95% paired bootstrap CI `[-0.064, -0.022]`), confirming that linguistic and behavioral signals carry substantial standalone value.
3. **Cross-Platform Transfer Collapse:** Moving from Amazon to Yelp reduces AP to `~0.12` due to ground-truth differences (Amazon manipulation/removal labels vs. Yelp's proprietary recommendation filter), absence of cross-platform reviewer histories, and e-commerce-to-restaurant domain shift.

---

## Reproducing Audits & Evaluation Artifacts

Run any pipeline module directly from the project root:

```powershell
# Regenerate standardized 37% confusion matrices & feature sensitivity audit tables
python -m src.evaluation.generate_audit_artifacts

# Verify baseline splits, holdout metrics, calibration deciles & confusion figure
python -m src.training.baseline_audit

# Run label-pathway audit (package summary)
python -m src.analysis.label_audit

# Rebuild canonical 87-row experiment log
python -m src.evaluation.build_results_log
```
