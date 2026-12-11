# PeWork UI Showcase & Case Gallery

This folder contains full-page screenshots of the **PeWork** Streamlit application (`app.py`) across all single-review triage cases, CSV batch processing, and cross-platform evaluation views, along with the baseline holdout confusion-matrix figure.

All live UI screening tiers (**Low `< 20.0%`**, **Moderate `20.0%–36.97%`**, **High `≥ 36.97%`**, rounded to **37.0%**) are evaluated directly on the **raw model score** from the standalone 15-feature text-and-stars model (`0.725` AP, `0.838` ROC-AUC, `4.0%` all-holdout FPR, `0.358` AP on new reviewers).

---

## Single Review Screening Cases

### Case 1 · Low Risk — Genuine Balanced Review (`4 ★`)
- **Review Text:** `"I used the non-stick frying pan three times this week. It heats evenly across the surface, though the stainless handle gets slightly warm after fifteen minutes on high heat."`
- **Observed Score:** Raw Risk **6.0%** · Cutoff **37.0%** (`36.97%` exact) → **Low Risk · Automated Approval**
- **Reasoning:** The non-extreme 4★ rating (`-1.21` log-odds), natural average word length (`-0.13` log-odds), and zero suspicious phrase markers confirm authentic, balanced consumer feedback.

![Case 1: Low Risk Genuine Balanced Review](ui_case1_low_risk_genuine.png)

---

### Case 2 · Low Risk — Constructive Defect Report (`1 ★`)
- **Review Text:** `"Arrived with a cracked lid and leaked oil across the shipping box. Requested a replacement twice with photos and received no response after ten days."`
- **Observed Score:** Raw Risk **11.6%** · Cutoff **37.0%** (`36.97%` exact) → **Low Risk · Automated Approval**
- **Reasoning:** Despite the 1★ rating, concrete defect details, negative/authentic VADER sentiment (`-0.54` compound, `-0.11` log-odds), and the absence of purchase-disclosure or promotional templates keep the review well below the 36.97% inspection cutoff.

![Case 2: Low Risk Constructive Defect Report](ui_case2_low_risk_defect.png)

---

### Case 3 · Moderate Risk — Terse Minimal 5★ (`5 ★`)
- **Review Text:** `"Works well so far."`
- **Observed Score:** Raw Risk **36.7%** · Cutoff **37.0%** (`36.97%` exact) → **Moderate Risk · Watchlist**
- **Reasoning:** Demonstrates the rating-vs-length trade-off: the extreme 5★ rating pushes manipulation prior upward, while the ultra-concise word count (`-0.62` log-odds) and absence of purchase declarations anchor it in the 20.0%–36.97% Watchlist band rather than triggering a false flag.

![Case 3: Moderate Risk Terse Minimal 5-Star](ui_case3_moderate_risk_terse.png)

---

### Case 4 · Moderate Risk — Promotional Hype & Elongation (`5 ★`)
- **Review Text:** `"AMAZING PRODUCT!!! BEST PURCHASE EVER 10/10 MUST BUY NOW GO GO GO!!!!"`
- **Observed Score:** Raw Risk **34.2%** · Cutoff **37.0%** (`36.97%` exact) → **Moderate Risk · Watchlist**
- **Reasoning:** Promotional phrases (`"must buy"`, `"best purchase"`, `"amazing product"`) and character repetition (`!!!!`) combine with an extreme 5★ rating (`+1.83` log-odds), while high uppercase ratio (`-0.58` log-odds) and short 69-character length pull the raw score back into the Watchlist band.

![Case 4: Moderate Risk Promotional Hype](ui_case4_moderate_risk_promo.png)

---

### Case 5 · High Risk — Rating–Sentiment Mismatch (`5 ★`)
- **Review Text:** `"Terrible build quality. The hinge snapped on the first day, plastic feels cheap, and it smells awful. Completely useless waste of money."`
- **Observed Score:** Raw Risk **66.9%** · Cutoff **37.0%** (`36.97%` exact) → **High Risk · Inspection Required**
- **Reasoning:** Flags a severe disconnect between the 5★ rating and strongly negative text sentiment (VADER compound `-0.91`, mismatch `1.91`), combined with the 5★ extreme rating prior (`+2.26` log-odds). The What-If simulator shows risk stays around ~10% or below at 1★–4★ and spikes only at 5★.

![Case 5: High Risk Rating-Sentiment Mismatch](ui_case5_high_risk_mismatch.png)

---

### Case 6 · High Risk — Paid / Astroturfing Template (`5 ★`)
- **Review Text:** `"I bought this item after reading genuine reviews. Honest review, not sponsored, I actually bought this with my own money. Highly recommended, worth every penny, life changing, must buy!"`
- **Observed Score:** Raw Risk **85.3%** · Cutoff **37.0%** (`36.97%` exact) → **High Risk · Inspection Required**
- **Reasoning:** Triggers 5 synthetic purchase declarations (`"i bought this"`, `"actually bought"`, `"not sponsored"`, `"honest review"`, `"genuine reviews"`) and 4 promotional phrases (`"highly recommend"`, `"must buy"`, `"worth every penny"`, `"life changing"`) at 5★ (`+2.40` log-odds).

![Case 6: High Risk Astroturfing Template](ui_case6_high_risk_astroturfing.png)

---

### Case 7 · High Risk — Slang, Elongation & Promo Burst (`5 ★`)
- **Review Text:** `"omg tbh this is a must have!! i bought this last week and it is loooove love love, five stars, exceeded my expectations, worth every penny, will definitely buy again!!!"`
- **Observed Score:** Raw Risk **90.5%** · Cutoff **37.0%** (`36.97%` exact) → **High Risk · Inspection Required**
- **Reasoning:** Triggers all four phrase-highlighter categories simultaneously: informal slang (`omg`, `tbh`), purchase declaration (`"i bought this"`), 5 promotional phrases, and 2 character elongations (`loooove`, `!!!`), amplified by hyperbolic positive sentiment (`+0.34` log-odds) and 5★ rating (`+2.44` log-odds).

![Case 7: High Risk Multi-Signal Burst](ui_case7_high_risk_multi_signal.png)

---

## Batch Triage & Cross-Platform Evaluation Views

### CSV Batch Triage (`demo/sample_reviews.csv`)
Scores 10 multi-tier benchmark reviews (`4 Low Risk`, `3 Moderate Risk`, `3 High Risk`, `0 Invalid`), displaying 5 KPI cards, per-row raw model scores, risk tiers at the `37.0%` (`36.97%`) cutoff, primary SHAP driver, and an enriched CSV export.

![CSV Batch Triage](ui_csv_batch_triage.png)

### Evaluation Dashboard — Amazon Holdout & Feature Sensitivity Audit
Compares all 6 PeWork models across held-out Amazon cohorts, standardized common-cutoff (`37.0%`) confusion matrices, and the feature sensitivity & 3-product probe audit.

![Evaluation Dashboard: Amazon Holdout](ui_evaluation_amazon.png)

### Evaluation Dashboard — Yelp Cross-Platform Transfer
Demonstrates cross-domain generalization to 358,957 Yelp restaurant reviews, documenting why Average Precision drops from `0.822` (Amazon) to `0.122` (Yelp).

![Evaluation Dashboard: Yelp Transfer](ui_evaluation_yelp.png)

### Baseline Confusion Matrices Figure
Generated by `python -m src.training.baseline_audit`, comparing reviewer-grouped CV against all-product and new-reviewer Amazon holdout cohorts.

![Baseline Confusion Matrices](baseline_confusion_matrices.png)
