"""PeWork · Interactive Review Screening & Cross-Platform Evaluation Dashboard."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st
from xgboost.core import XGBoostError

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui_scoring import (
    ASSETS, MAX_ROWS, MAX_TEXT,
    analyze_text_spans, generate_verdict_reasoning, get_risk_tier,
    load_model, ranking_details, score_csv, score_review, what_if_ratings,
)

EXAMPLES = {
    "Low Risk · Genuine Balanced Review (4★)": {
        "text": "I used the non-stick frying pan three times this week. It heats evenly across the surface, though the stainless handle gets slightly warm after fifteen minutes on high heat.",
        "rating": 4,
        "case_note": "Balanced everyday product review with specific usage details, mild critique, and non-extreme 4★ rating.",
    },
    "Low Risk · Constructive Defect Report (1★)": {
        "text": "Arrived with a cracked lid and leaked oil across the shipping box. Requested a replacement twice with photos and received no response after ten days.",
        "rating": 1,
        "case_note": "Authentic 1★ complaint with concrete defect details; verifies that genuine negative reviews are not falsely flagged.",
    },
    "Moderate Risk · Terse Minimal 5★ (Watchlist)": {
        "text": "Works well so far.",
        "rating": 5,
        "case_note": "Classic rating-vs-length trade-off: extreme 5★ rating raises baseline risk, while ultra-short text pulls log-odds downward.",
    },
    "Moderate Risk · Promotional Hype & Elongation (5★)": {
        "text": "AMAZING PRODUCT!!! BEST PURCHASE EVER 10/10 MUST BUY NOW GO GO GO!!!!",
        "rating": 5,
        "case_note": "Contains promotional phrases and repeated punctuation at 5★, partially offset by short length and high uppercase share.",
    },
    "High Risk · Rating–Sentiment Mismatch (5★)": {
        "text": "Terrible build quality. The hinge snapped on the first day, plastic feels cheap, and it smells awful. Completely useless waste of money.",
        "rating": 5,
        "case_note": "Sharp contradiction between a 5★ rating and strongly negative VADER sentiment (-0.91), flagging misattributed or manipulated praise.",
    },
    "High Risk · Paid / Astroturfing Template (5★)": {
        "text": "I bought this item after reading genuine reviews. Honest review, not sponsored, I actually bought this with my own money. Highly recommended, worth every penny, life changing, must buy!",
        "rating": 5,
        "case_note": "Stacked synthetic purchase declarations ('honest review', 'not sponsored', 'actually bought') paired with promotional copy at 5★.",
    },
    "High Risk · Slang, Elongation & Promo Burst (5★)": {
        "text": "omg tbh this is a must have!! i bought this last week and it is loooove love love, five stars, exceeded my expectations, worth every penny, will definitely buy again!!!",
        "rating": 5,
        "case_note": "Triggers all four phrase-highlighter categories (purchase declaration, promotional phrases, informal slang, and character elongation).",
    },
}

COHORTS = {
    "amazon_holdout_all": "Amazon · All held-out products",
    "amazon_holdout_new_reviewers": "Amazon · New reviewers",
    "amazon_holdout_minus3": "Amazon · Three products excluded",
    "amazon_holdout_minus3_new": "Amazon · Three products excluded, new reviewers",
    "yelp_all": "Yelp · All reviews",
    "yelp_inflation": "Yelp · Inflation subset",
}

MODELS = {
    "earlier_history": "Earlier history (25 features)",
    "full_45_frozen": "Baseline · 45 features",
    "full_44_no_prod_review_count": "44 feats · No prod count",
    "no_family_32": "32 feats · No rating family",
    "no_family_31_no_prod_review_count": "31 feats · No family/count",
    "rating_only_table": "Rating only reference",
}

MODEL_ERRORS = (OSError, KeyError, XGBoostError)


@st.cache_resource(show_spinner=False)
def app_bundle():
    return load_model()


@st.cache_data(show_spinner=False)
def app_references():
    return json.loads((ASSETS / "ranking_references.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def evaluation_table():
    return pd.read_csv(ROOT / "results" / "transfer" / "transfer_results.csv")


def use_example():
    selected = EXAMPLES[st.session_state.example]
    text, rating = selected["text"], selected["rating"]
    st.session_state.review_text = text
    st.session_state.review_rating = rating
    try:
        st.session_state.review_result = score_review(app_bundle(), text, rating)
    except MODEL_ERRORS + (ValueError,):
        st.session_state.review_result = None


def show_review():
    left, right = st.columns([1, 1.15], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**Case Examples**")
            example, action = st.columns([2.1, 1], vertical_alignment="bottom")
            chosen_name = example.selectbox(
                "Choose a screening case",
                list(EXAMPLES),
                key="example",
                label_visibility="collapsed",
            )
            action.button("Load & analyze", on_click=use_example, type="secondary", width="stretch")
            st.caption(EXAMPLES[chosen_name]["case_note"])

        with st.form("review_form", border=True):
            st.subheader("Review details")
            text = st.text_area(
                "Review text",
                height=125,
                max_chars=MAX_TEXT,
                placeholder="Paste an English product review or select a case example above",
                key="review_text",
            )
            rating = st.select_slider(
                "Star rating",
                options=[1, 2, 3, 4, 5],
                format_func=lambda value: f"{value} ★",
                key="review_rating",
            )
            submitted = st.form_submit_button(
                "Analyze review",
                type="primary",
                width="stretch",
                icon=":material/search:",
            )

        if text.strip():
            highlighted, detected = analyze_text_spans(text)
            with st.container(border=True):
                st.markdown("**Highlighted phrase analysis**")
                if detected:
                    badges = " ".join(
                        f'<span style="background-color:#F3F4F6; color:#374151; padding:3px 9px; border-radius:12px; '
                        f'font-size:0.75rem; font-weight:600; border:1px solid #E5E7EB; display:inline-block; margin-bottom:4px;">'
                        f'{count}× {label}</span>'
                        for label, count in detected.items()
                    )
                    st.markdown(f'<div style="margin-bottom:8px;">{badges}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(
                        '<div style="margin-bottom:8px;"><span style="background-color:#ECFDF5; color:#065F46; '
                        'padding:3px 9px; border-radius:12px; font-size:0.75rem; font-weight:600; border:1px solid #A7F3D0;">'
                        '0 suspicious phrase markers detected</span></div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f'<div style="background-color:#FFFFFF; border:1px solid #E5E7EB; border-radius:8px; '
                    f'padding:12px; font-size:0.9rem; line-height:1.65; max-height:190px; overflow-y:auto;">{highlighted}</div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Signal legend: Purchase declarations (red) · Promotional phrases (amber) · "
                    "Slang / Informal (purple) · Character repetition (blue)."
                )

    with right, st.container(border=True):
        st.subheader("Screening result & reasoning")
        if submitted:
            st.session_state.review_result = None
            if not text.strip():
                st.error("Enter review text to run the analysis.")
            else:
                try:
                    st.session_state.review_result = score_review(app_bundle(), text, rating)
                except MODEL_ERRORS + (ValueError,):
                    st.error("The saved screening model could not be loaded or scored.", icon=":material/error:")
        result = st.session_state.review_result
        if result is None:
            st.caption("Analyze a review or load a case example to view the raw risk score, triage tier, and SHAP reasoning.")
            st.info(
                "Live screening runs the 15-feature text-and-rating XGBoost model (0.725 AP on Amazon holdout). Full-history and cross-platform benchmarks appear in Evaluation.",
                icon=":material/info:",
            )
            return

        if len(result) >= 5:
            score, threshold, factors, data, reasoning = result[:5]
        else:
            score, threshold, factors, data = result[:4]
            reasoning = generate_verdict_reasoning(
                text=text,
                rating=rating,
                raw_score=score,
                calibrated_score=score,
                risk_tier=get_risk_tier(score, threshold)[0],
                shap_contributions=factors,
                spans=None,
            )
        tier_title, tier_action, tier_color, tier_bg = get_risk_tier(score, threshold)

        risk, tier_col, cutoff = st.columns(3)
        risk.metric("Raw risk score", f"{score:.1%}", help="Uncalibrated score from the 15-feature text-and-rating XGBoost model")
        tier_col.metric("Triage tier", tier_title, help="Low < 20.0% · Moderate 20.0%–36.97% · High ≥ 36.97%")
        cutoff.metric("Flag cutoff", f"{threshold:.1%}", help=f"Frozen validation cutoff: {threshold:.2%} (rounded to 37.0%)")

        st.markdown(
            f'<div style="background-color:{tier_bg}; border-left: 4px solid {tier_color}; color:{tier_color}; '
            f'padding:9px 14px; border-radius:6px; font-weight:700; font-size:0.95rem; margin-bottom:12px;">'
            f'{tier_title} · {tier_action}'
            f'</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown("**Model Reasoning & Verdict Explanation**")
            st.markdown(
                f'<div style="background-color:#FFFFFF; border:1px solid #E5E7EB; border-left: 4px solid {tier_color}; '
                f'color:#1F2937; padding:10px 14px; border-radius:6px; font-size:0.88rem; line-height:1.58; margin-bottom:12px;">'
                f'{reasoning["summary"]}'
                f'</div>',
                unsafe_allow_html=True,
            )
            col_drivers, col_mitigate = st.columns(2, gap="medium")
            with col_drivers:
                st.markdown(
                    "<span style='font-size:0.82rem; font-weight:700; color:#991B1B;'>Factors Increasing Risk</span>",
                    unsafe_allow_html=True,
                )
                if reasoning.get("risk_drivers"):
                    for item in reasoning["risk_drivers"]:
                        st.markdown(
                            f"<div style='font-size:0.81rem; line-height:1.45; margin-top:5px; color:#7F1D1D;'>• {item}</div>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("No factors pushed risk upward.")
            with col_mitigate:
                st.markdown(
                    "<span style='font-size:0.82rem; font-weight:700; color:#065F46;'>Factors Reducing Risk</span>",
                    unsafe_allow_html=True,
                )
                if reasoning.get("mitigating_factors"):
                    for item in reasoning["mitigating_factors"]:
                        st.markdown(
                            f"<div style='font-size:0.81rem; line-height:1.45; margin-top:5px; color:#064E3B;'>• {item}</div>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("No mitigating factors detected.")
            st.markdown(
                f'<div style="margin-top:10px; padding-top:8px; border-top:1px solid #E5E7EB; font-size:0.82rem; color:#374151;">'
                f'<strong>Recommended Action:</strong> {reasoning["recommended_action"]}'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("**Top score contributors (SHAP log-odds)**")
        if factors.empty:
            st.caption("No feature had a measurable contribution for this review.")
        else:
            chart = alt.Chart(factors).mark_bar(cornerRadius=3).encode(
                x=alt.X("Contribution:Q", title="Change in raw log-odds"),
                y=alt.Y("Feature:N", sort=factors.Feature.tolist(), title=None),
                color=alt.condition(alt.datum.Contribution > 0, alt.value("#B46736"), alt.value("#248265")),
                tooltip=[
                    "Feature:N",
                    alt.Tooltip("Value:Q", format=".3g"),
                    alt.Tooltip("Contribution:Q", format="+.3f"),
                ],
            ).properties(height=108)
            st.altair_chart(chart, width="stretch")
            st.caption("Amber bars raise manipulation risk; green bars lower it.")

        with st.expander("What-If Simulator: Star Rating Sensitivity", expanded=True):
            st.caption("Counterfactual simulation showing how the raw risk score shifts across star ratings (1 ★ to 5 ★) for this exact text.")
            try:
                wi_data = what_if_ratings(app_bundle(), text)
                wi_chart = alt.Chart(wi_data).mark_bar(cornerRadius=3).encode(
                    x=alt.X("Rating:N", sort=["1 ★", "2 ★", "3 ★", "4 ★", "5 ★"], title=None),
                    y=alt.Y("Risk score:Q", title="Raw risk score", scale=alt.Scale(domain=[0, 1])),
                    color=alt.condition(alt.datum["Risk score"] >= threshold, alt.value("#D9381E"), alt.value("#248265")),
                    tooltip=[
                        "Rating:N",
                        alt.Tooltip("Risk score:Q", title="Raw risk score", format=".1%"),
                    ],
                ).properties(height=135)
                cutoff_line = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(
                    color="#D9381E", strokeDash=[4, 4]
                ).encode(y="threshold:Q")
                st.altair_chart(wi_chart + cutoff_line, width="stretch")
            except Exception:
                st.caption("What-If simulator requires valid model weights.")

        with st.expander("Multi-Criteria Decision Analysis (TOPSIS & VIKOR)"):
            try:
                rankings, criteria = ranking_details(data, app_references())
            except (OSError, ValueError, KeyError):
                st.info("The saved ranking references are unavailable.")
            else:
                st.caption("Independent MCDM ranking scores computed against frozen Amazon development reference bounds.")
                st.dataframe(
                    rankings,
                    hide_index=True,
                    width="stretch",
                    column_config={key: st.column_config.NumberColumn(format="%.3f") for key in ("Score", "Threshold")},
                )
                st.dataframe(criteria, hide_index=True, width="stretch")


def show_batch():
    st.subheader("CSV Batch Triage")
    st.caption(
        f"Upload a UTF-8 CSV containing `review_text` and `rating` columns (up to {MAX_ROWS:,} rows). "
        "Outputs include raw model scores, risk tiers (using the 36.97% cutoff), and the primary SHAP factor per review."
    )
    st.download_button(
        "Download CSV template",
        data="review_text,rating\nThe item arrived as described.,4\n",
        file_name="review_template.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    with st.container(border=True):
        upload = st.file_uploader("Review CSV", type="csv", key="review_csv")
        score = st.button("Score reviews", type="primary", disabled=upload is None, key="score_batch")
        if upload is None:
            st.session_state.batch_result = None
            return
        payload = upload.getvalue()
        fingerprint = sha256(payload).hexdigest()
        if score:
            st.session_state.batch_result = None
            try:
                with st.spinner("Scoring review texts…"):
                    st.session_state.batch_result = (fingerprint, score_csv(app_bundle(), payload))
            except (csv.Error, UnicodeError, ValueError) as error:
                st.error(str(error), icon=":material/warning:")
            except MODEL_ERRORS:
                st.error("The saved screening model could not be loaded.", icon=":material/error:")
        result = st.session_state.batch_result
        if result is None or result[0] != fingerprint:
            return
        frame = result[1]
        scored_col, flagged_col, mod_col, low_col, invalid_col = st.columns(5)
        scored_col.metric("Scored", f"{frame['Risk score'].count():,}", border=True)
        flagged_col.metric("High Risk", f"{frame['Risk tier'].eq('High Risk').sum():,}", border=True)
        mod_col.metric("Moderate Risk", f"{frame['Risk tier'].eq('Moderate Risk').sum():,}", border=True)
        low_col.metric("Low Risk", f"{frame['Risk tier'].eq('Low Risk').sum():,}", border=True)
        invalid_col.metric("Invalid rows", f"{frame.Decision.eq('Invalid input').sum():,}", border=True)

        display_frame = frame.copy()
        for pct_col in ("Risk score", "Threshold"):
            display_frame[pct_col] = display_frame[pct_col] * 100.0
        st.dataframe(
            display_frame,
            hide_index=True,
            width="stretch",
            column_config={
                "Risk score": st.column_config.NumberColumn(format="%.1f%%"),
                "Threshold": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
        st.download_button(
            "Download enriched CSV",
            frame.to_csv(index=False),
            "scored_reviews_enriched.csv",
            "text/csv",
            icon=":material/download:",
        )


def show_evaluation():
    st.subheader("Held-out Evaluation & Cross-Platform Transfer")
    st.caption("Compare the six PeWork model architectures across four Amazon holdout cohorts and two Yelp transfer cohorts at frozen Amazon cutoffs.")
    try:
        data = evaluation_table()
    except (OSError, ValueError):
        st.error("The cross-platform transfer results could not be loaded.")
        return
    cohort_col, model_col = st.columns([1, 1])
    cohort = cohort_col.selectbox("Test cohort", list(COHORTS), format_func=COHORTS.__getitem__, key="cohort")
    model = model_col.selectbox("Model", list(MODELS), format_func=MODELS.__getitem__, key="eval_model")
    rows = data[data.test_set.eq(cohort)]
    row = rows.loc[rows.model.eq(model)].iloc[0]
    if cohort.startswith("yelp"):
        st.info(
            "Yelp measures restaurant reviews filtered by the platform's recommendation system, which differs from Amazon's manipulation label.",
            icon=":material/info:",
        )
    if "minus3" in cohort:
        st.caption("Sensitivity cohort: excludes the three extreme-volume holdout products flagged when retrospective prod_review_count is included.")
    for col, label, value in zip(
        st.columns(4),
        ["Reviews", "Positive rate", "Average precision", "ROC-AUC"],
        [f"{row.n:,}", f"{row.prevalence:.1%}", f"{row.ap:.3f}", f"{row.roc_auc:.3f}"],
    ):
        col.metric(label, value, border=True)

    compare, detail = st.columns([1.25, 1], gap="medium")
    with compare, st.container(border=True):
        st.markdown("**Average precision across models**")
        plot = rows.assign(Model=rows.model.map(MODELS), Selected=rows.model.eq(model))
        bars = alt.Chart(plot).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("ap:Q", title="Average precision", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
            color=alt.condition(alt.datum.Selected, alt.value("#18644C"), alt.value("#9DB8AA")),
            tooltip=["Model:N", alt.Tooltip("ap:Q", title="Average precision", format=".3f")],
        ).properties(height=210)
        baseline = alt.Chart(pd.DataFrame({"prevalence": [row.prevalence]})).mark_rule(
            color="#525E57", strokeDash=[4, 4]
        ).encode(x="prevalence:Q")
        st.altair_chart(bars + baseline, width="stretch")
        st.caption("The dashed line marks the cohort’s positive-class prevalence.")

    with detail, st.container(border=True):
        st.markdown("**Decisions at the frozen threshold**")
        for col, label, value in zip(
            st.columns(3),
            ["Precision", "Recall", "F1"],
            [f"{row.precision:.1%}", f"{row.recall:.1%}", f"{row.f1:.3f}"],
        ):
            col.metric(label, value)
        confusion = pd.DataFrame({
            "Actual label": ["Negative", "Positive"],
            "Predicted negative": [f"{int(row.tn):,}", f"{int(row.fn):,}"],
            "Predicted positive": [f"{int(row.fp):,}", f"{int(row.tp):,}"],
        })
        st.dataframe(confusion, hide_index=True, width="stretch")
        st.caption(f"Frozen threshold {row.threshold:.4f} · Trapezoidal PR-AUC {row.pr_auc:.3f}")

    st.subheader("Holdout Confusion Matrices (Common Cutoff = 37.0%)")
    st.caption("Standardized comparison across platforms at the 37.0% decision cutoff.")
    cm_path = ROOT / "results" / "audit_artifacts" / "confusion_matrices.json"
    if cm_path.exists():
        try:
            with open(cm_path, "r", encoding="utf-8") as f:
                cm_data = json.load(f)

            cm_37 = [item for item in cm_data if item["threshold_type"] == "Common Cutoff (37.0%)"]
            available_models = sorted({item["model_name"] for item in cm_37})

            selected_cm_model = st.selectbox(
                "Model for 37% Confusion Matrix comparison",
                available_models,
                index=available_models.index("Earlier Product History (25 Features)") if "Earlier Product History (25 Features)" in available_models else 0,
                key="cm_model_select",
            )

            amz_cm = next((item for item in cm_37 if item["dataset"].startswith("Amazon") and item["model_name"] == selected_cm_model), None)
            yelp_cm = next((item for item in cm_37 if item["dataset"].startswith("Yelp") and item["model_name"] == selected_cm_model), None)

            col_amz, col_yelp = st.columns(2, gap="medium")
            if amz_cm:
                with col_amz, st.container(border=True):
                    st.markdown("**Amazon Holdout (All 673 Products)**")
                    st.caption(f"N = {amz_cm['n']:,} reviews · Prevalence = {amz_cm['prevalence']:.1%}")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Precision", f"{amz_cm['precision']:.1%}")
                    c2.metric("Recall", f"{amz_cm['recall']:.1%}")
                    c3.metric("F1", f"{amz_cm['f1']:.3f}")
                    c4.metric("FPR", f"{amz_cm['fpr']:.1%}")

                    df_amz_cm = pd.DataFrame({
                        "Actual Label": ["Negative (0)", "Positive (1)"],
                        "Pred Negative (0)": [f"{amz_cm['tn']:,} (TN)", f"{amz_cm['fn']:,} (FN)"],
                        "Pred Positive (1)": [f"{amz_cm['fp']:,} (FP)", f"{amz_cm['tp']:,} (TP)"],
                    })
                    st.dataframe(df_amz_cm, hide_index=True, width="stretch")
                    st.caption(f"ROC-AUC: {amz_cm['roc_auc']:.3f} · AP: {amz_cm['ap']:.3f}")

            if yelp_cm:
                with col_yelp, st.container(border=True):
                    st.markdown("**Yelp Transfer (All Restaurants)**")
                    st.caption(f"N = {yelp_cm['n']:,} reviews · Prevalence = {yelp_cm['prevalence']:.1%}")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Precision", f"{yelp_cm['precision']:.1%}")
                    c2.metric("Recall", f"{yelp_cm['recall']:.1%}")
                    c3.metric("F1", f"{yelp_cm['f1']:.3f}")
                    c4.metric("FPR", f"{yelp_cm['fpr']:.1%}")

                    df_yelp_cm = pd.DataFrame({
                        "Actual Label": ["Negative (0)", "Positive (1)"],
                        "Pred Negative (0)": [f"{yelp_cm['tn']:,} (TN)", f"{yelp_cm['fn']:,} (FN)"],
                        "Pred Positive (1)": [f"{yelp_cm['fp']:,} (FP)", f"{yelp_cm['tp']:,} (TP)"],
                    })
                    st.dataframe(df_yelp_cm, hide_index=True, width="stretch")
                    st.caption(f"ROC-AUC: {yelp_cm['roc_auc']:.3f} · AP: {yelp_cm['ap']:.3f}")

        except Exception as e:
            st.info(f"Audit confusion matrices could not be rendered: {e}")
    else:
        st.info("Run `python -m src.evaluation.generate_audit_artifacts` to populate standardized confusion matrix artifacts.")

    st.subheader("Scientific Feature Selection & Sensitivity Audit")
    st.caption("Empirical ablation and outlier-sensitivity benchmarks justifying the final feature architecture.")
    sens_path = ROOT / "results" / "audit_artifacts" / "feature_sensitivity_summary.csv"
    if sens_path.exists():
        try:
            sens_df = pd.read_csv(sens_path)
            display_cols = {
                "configuration": "Subset / Architecture",
                "features_count": "Features",
                "cv_ap": "CV AP",
                "holdout_ap_all": "Holdout AP (All 673)",
                "holdout_ap_excl_3": "Holdout AP (670 Excl. 3)",
                "flagged_in_3_outliers_37pct": "Outlier Flags @ 37%",
                "scientific_justification": "Scientific Justification",
            }
            st.dataframe(
                sens_df[list(display_cols.keys())].rename(columns=display_cols),
                hide_index=True,
                width="stretch",
                column_config={
                    "CV AP": st.column_config.NumberColumn(format="%.3f"),
                    "Holdout AP (All 673)": st.column_config.NumberColumn(format="%.3f"),
                    "Holdout AP (670 Excl. 3)": st.column_config.NumberColumn(format="%.3f"),
                    "Outlier Flags @ 37%": st.column_config.NumberColumn(format="%d"),
                },
            )

            st.markdown(
                """
                **Key Scientific Takeaways:**
                * **1. 3-Product Sensitivity (`prod_review_count`):** In the controlled CPU comparison, removing `prod_review_count` (`full_44`) lifts all-holdout AP from 0.517 to 0.819 and reduces outlier flags at the common 37% cutoff from 4,162 to 325 (the separate GPU Week 1 baseline scored 0.548). Enforcing strictly causal prior-day history in the 25-feature `earlier_history` model cuts 37%-cutoff outlier flags to 251 and achieves 0.822 AP (0.888 ROC-AUC).
                * **2. Rating-Family Signal Independence:** Ablating all 13 rating-derived features (`minus_family_32`) causes a 0.042 AP drop across all 673 holdout products (paired bootstrap 95% CI [-0.064, -0.022]), and a 0.050 AP drop with the 3 outlier products excluded, showing that linguistic and behavioral features retain substantial signal without rating dependence.
                * **3. Standalone App Model:** Live single-review screening uses the 15-feature text-and-rating model (0.725 AP and 0.838 ROC-AUC on Amazon holdout; 4.0% all-holdout FPR; 0.358 AP on new reviewers). Triage tiers use raw scores against the frozen 36.97% (37.0%) cutoff.
                """
            )
        except Exception as e:
            st.info(f"Feature sensitivity table could not be rendered: {e}")
    else:
        st.info("Run `python -m src.evaluation.generate_audit_artifacts` to populate feature sensitivity audit tables.")

    with st.expander("Research Analysis: Cross-Platform Transfer Dynamics (Amazon vs Yelp)", expanded=False):
        st.markdown(
            """
            **Why does average precision drop from ~0.82 on Amazon to ~0.12 on Yelp?**
            1. **Target Formulation Discrepancy:**
               - **Amazon Ground Truth:** Defined by seller 5-star manipulation heuristics combined with documented platform removals.
               - **Yelp Ground Truth:** Yelp's proprietary recommendation engine filter, which penalizes newer or less active accounts rather than solely malicious fake reviews.
            2. **Feature Coverage & Historical Dependencies:**
               - The top Amazon models (`earlier_history`, `full_45`) rely heavily on prior reviewer rating distributions (`PR`, `NR`) and product volumes. Cross-platform transfer suffers because user history does not bridge across platforms.
            3. **Domain Shift:**
               - Linguistic cues differ between physical consumer products (packaging, delivery, specs) and hospitality/restaurant reviews (service, ambiance, taste).
            """
        )
    st.caption(
        "Live screening uses the standalone 15-feature text-and-rating model. Evaluation models reflect the full holdout and cross-platform benchmarks."
    )


st.set_page_config(page_title="PeWork · Review Screening", page_icon=":material/rule:", layout="wide")
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
            max-width: 1320px;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.55rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

for key in ("review_result", "batch_result"):
    st.session_state.setdefault(key, None)
if "review_text" not in st.session_state:
    first_key = next(iter(EXAMPLES))
    st.session_state.review_text = EXAMPLES[first_key]["text"]
    st.session_state.review_rating = EXAMPLES[first_key]["rating"]
    try:
        st.session_state.review_result = score_review(app_bundle(), st.session_state.review_text, st.session_state.review_rating)
    except MODEL_ERRORS + (ValueError,):
        st.session_state.review_result = None

st.title("PeWork · Review Screening & Fraud Detection")
st.caption("Screen English product reviews using raw model scores, SHAP explanations, and cross-platform evaluation benchmarks.")
view = st.segmented_control(
    "Screening workspace",
    ["Single review", "CSV batch", "Evaluation"],
    default="Single review",
    selection_mode="single",
    key="workspace",
    label_visibility="collapsed",
)
st.space("small")
if view in ("CSV batch", "Evaluation"):
    for key in ("review_text", "review_rating"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
if view == "CSV batch":
    show_batch()
elif view == "Evaluation":
    show_evaluation()
else:
    show_review()
