# PeWork · Faculty Live Evaluation & Demo Script (5 Minutes)

This script provides a structured, time-stamped walkthrough for demonstrating the **PeWork** review screening system during the December 2026 faculty evaluation.

---

## ⏱️ Timeline Overview

| Time | Section | Purpose |
|---|---|---|
| **0:00 – 0:45** | System Launch & Architecture Overview | Introduce the unified PeWork pipeline (`src/`, `app.py`) and launch the app |
| **0:45 – 2:15** | Single Review Analysis & Explainability | Demo curated cases (Low Risk 4★/1★, Moderate Risk Watchlist, High Risk Mismatch/Astroturfing/Burst) + Highlighter + SHAP |
| **2:15 – 3:00** | What-If Star-Rating Simulator | Demonstrate rating sensitivity and counterfactual reasoning |
| **3:00 – 3:45** | CSV Batch Triage & Diagnostic Audit | Upload `demo/sample_reviews.csv`, show 5 KPI cards, download audit log |
| **3:45 – 5:00** | Evaluation Dashboard & Scientific Findings | Show Common 37% Confusion Matrices, Feature Sensitivity Audit & Transfer Drop |

---

## 🚀 Step 1: Launch the Application (0:00 – 0:45)

1. Open PowerShell in the project root directory (`PeWork`):
   ```powershell
   streamlit run app.py
   ```
2. Navigate to **`http://localhost:8501`** in the browser.
3. **Presenter Talking Point:**
   > *"Good morning committee. PeWork is a machine learning system designed to screen fraudulent, incentivized, and manipulated reviews. Our unified codebase integrates three core stages: `src/training/` implements the 45-feature XGBoost baseline and 25-feature causal temporal-history model (0.822 AP, 0.888 ROC-AUC on Amazon holdout); `src/analysis/` implements the label-pathway audit and rating-family ablations; and `src/evaluation/` + `app.py` deliver our cross-platform transfer benchmark and the live 15-feature decision-support dashboard (0.725 AP, 0.838 ROC-AUC on Amazon holdout)."*

---

## 🔍 Step 2: Single Review Screening & Phrase Highlighter (0:45 – 2:15)

Ensure the **Single review** workspace is selected.

### Case A: Clearly Genuine Review (Low Risk < 20.0%)
1. Select **`Low Risk · Genuine Balanced Review (4★)`** and click **Load & analyze**:
   ```text
   I used the non-stick frying pan three times this week. It heats evenly across the surface, though the stainless handle gets slightly warm after fifteen minutes on high heat.
   ```
2. **Expected Score:** Raw Risk: **6.0%** | Cutoff: **37.0%** (`36.97%` exact) | Decision: **Low Risk · Automated Approval** (Green).
3. **Talking Point:**
   > *"Notice that realistic product observations, balanced tone, and a non-extreme 4★ rating pull the SHAP log-odds negative (`-1.21`), resulting in a safe low-risk score eligible for automated approval."*

### Case B: Borderline Promotional Hype 5★ Review (Length vs. Rating Trade-off)
1. Select **`Moderate Risk · Promotional Hype & Elongation (5★)`** and click **Load & analyze**:
   ```text
   AMAZING PRODUCT!!! BEST PURCHASE EVER 10/10 MUST BUY NOW GO GO GO!!!!
   ```
2. **Expected Score:** Raw Risk: **34.2%** | Cutoff: **37.0%** (`36.97%` exact) | Decision: **Moderate Risk · Watchlist** (Amber).
3. **Talking Point:**
   > *"Here is a crucial trade-off discovered in our rating-family ablation audit: the 5-star rating adds +1.83 log-odds toward fraud, while the short text length (69 characters, -0.34) and high uppercase ratio (-0.58) pull log-odds downward because short reviews have lower empirical fraud rates unless accompanied by explicit purchase disclosures. The system correctly triages this to Moderate Risk rather than triggering a false alarm."*

### Case C: High-Risk Manipulated Review (Flags ≥ 36.97%)
1. Select **`High Risk · Paid / Astroturfing Template (5★)`** (or **`High Risk · Rating–Sentiment Mismatch (5★)`**) and click **Load & analyze**:
   ```text
   I bought this item after reading genuine reviews. Honest review, not sponsored, I actually bought this with my own money. Highly recommended, worth every penny, life changing, must buy!
   ```
2. **Expected Score:** Raw Risk: **85.3%** | Cutoff: **37.0%** (`36.97%` exact) | Decision: **High Risk · Inspection Required** (Red).
3. **Point to the Interactive Phrase Highlighter:**
   > *"Look at the real-time Highlighter box: the model detects 5 purchase declarations ('honest review', 'not sponsored', 'actually bought') in red, and 4 promotional phrases ('must buy', 'highly recommended') in amber. These tokens drive SHAP contributions sharply positive, pushing the raw model score to 85.3%."*

---

## ⚡ Step 3: What-If Star-Rating Simulator (2:15 – 3:00)

1. Keep Case C review text in the box and view **"What-If Simulator: Star Rating Sensitivity"**.
2. **Talking Point:**
   > *"Moderators often need counterfactual explainability: 'What if the user had rated this 1 star or 3 stars instead of 5 stars?' Notice the interactive Altair bar chart: at 1★, 2★, 3★, and 4★, the risk stays below 12% (well below our dashed red cutoff). Only at 5★ does the combination of extreme rating and purchase disclosure trigger a fraud alert. This proves the model learns a non-linear interaction between rating extremity and text semantics."*

---

## 📁 Step 4: CSV Batch Triage & Audit Export (3:00 – 3:45)

1. Switch to the **CSV batch** workspace at the top.
2. Drag and drop **`demo/sample_reviews.csv`** into the file uploader.
3. Click **Score reviews**.
4. **Point to the KPI Cards:**
   * **Scored:** 10
   * **High Risk:** 3
   * **Moderate Risk:** 3
   * **Low Risk:** 4
   * **Invalid rows:** 0
5. Click **Download enriched CSV** and open it:
   > *"Notice our enriched triage export: every review is output with its Raw Risk Score, Triage Tier, Cutoff (`37.0%`), and the primary signed SHAP factor (e.g. 'Star rating (-)', 'Star rating (+)'). This provides an end-to-end audit trail for trust and safety operations."*

---

## 🔬 Step 5: Evaluation & Scientific Benchmarks (3:45 – 5:00)

Switch to the **Evaluation** workspace.

### 1. Standardized 37% Confusion Matrices
* Show the **"Holdout Confusion Matrices (Common Cutoff = 37.0%)"** section.
* Select **"Earlier Product History (25 Features)"**:
  * **Amazon Holdout (74,192 reviews):** TP = 10,144 | TN = 57,512 | FP = 1,714 | FN = 4,822 | Precision = **85.5%** | Recall = **67.8%** | F1 = **0.756** | FPR = **2.9%** | AP = **0.822** | ROC-AUC = **0.888**.
  * **Yelp Transfer (358,957 reviews):** Precision = **12.1%** | Recall = **44.8%** | AP = **0.122**.

### 2. Scientific Feature Sensitivity Audit
* Point to the **Ablation & Outlier Sensitivity Table**:
  > *"Our feature selection was driven by empirical sensitivity benchmarks:*
  > *1. **3-Product Sensitivity:** Retrospective `prod_review_count` flagged all 4,162 reviews on 3 outlier Amazon products. In the controlled CPU comparison, removing it (`full_44`) lifts all-holdout AP from 0.517 to 0.819 with 325 outlier flags at the common 37% cutoff (while the separate GPU Week 1 baseline scored 0.548). Enforcing causal prior-day history in the 25-feature `earlier_history` model cuts 37%-cutoff outlier flags to 251 and achieves 0.822 AP.*
  > *2. **Rating-Family Signal Independence:** Removing all 13 rating-derived features (`minus_family_32`) incurs a -0.042 AP loss across all 673 holdout products (-0.050 AP excluding the 3 outlier products), proving textual and behavioral features carry independent manipulation signal.*
  > *3. **Cross-Platform Transfer Collapse:** AP drops from 0.822 on Amazon to 0.122 on Yelp due to ground-truth mismatch (Amazon platform removals/5★ rule vs. Yelp recommendation filter) and domain shift from physical products to restaurants."*

---

## 🏁 Conclusion & Q&A Wrap-Up
> *"To conclude: PeWork demonstrates that review fraud screening requires strict temporal causality and explainable decision support. Our live 15-feature dashboard (0.725 AP, 0.838 ROC-AUC on Amazon holdout; 4.0% all-holdout FPR; 0.358 AP on new reviewers) bridges gradient-boosted screening into actionable moderator workflows. Thank you, and we welcome your questions."*
