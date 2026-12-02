"""EduPredict AI — Streamlit Frontend Dashboard."""

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    assess_risk,
    check_health,
    create_student,
    explain_prediction,
    fetch_current_user,
    fetch_models,
    generate_study_plan,
    get_default_backend_url,
    get_recommendations,
    get_student_progress,
    list_students,
    login_user,
    logout_user,
    predict_grade,
    record_student_actual_result,
    register_user,
    save_student_prediction,
    save_study_plan_progress,
    simulate_what_if,
)
from frontend.sample_data import (
    SAMPLE_STUDENTS,
    load_combined_dataset,
    load_evaluation_data,
    load_unseen_test_rows,
)

# ------------------------------------------------------------------------------
# Page Configuration & Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="EduPredict AI — Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-card {
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
        color: #ffffff;
        margin-bottom: 1.2rem;
    }
    .hero-card h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    .hero-card p {
        margin: 0.45rem 0 0 0;
        font-size: 1rem;
        opacity: 0.92;
    }
    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .pill-pass {
        background-color: #dcfce7;
        color: #166534;
    }
    .pill-risk {
        background-color: #fee2e2;
        color: #991b1b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# Session State Initialization
# ------------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize Streamlit session_state keys cleanly on first load."""
    if "backend_url" not in st.session_state:
        st.session_state["backend_url"] = get_default_backend_url()
    if "keras_enabled" not in st.session_state:
        st.session_state["keras_enabled"] = True
    if "student_form" not in st.session_state:
        st.session_state["student_form"] = SAMPLE_STUDENTS["Average Student"].copy()
    if "selected_preset" not in st.session_state:
        st.session_state["selected_preset"] = "Average Student"
    if "subject" not in st.session_state:
        st.session_state["subject"] = "Mathematics"
    if "scenario" not in st.session_state:
        st.session_state["scenario"] = "early"
    if "model_type" not in st.session_state:
        st.session_state["model_type"] = "ml"
    if "latest_payload" not in st.session_state:
        st.session_state["latest_payload"] = None
    if "latest_prediction" not in st.session_state:
        st.session_state["latest_prediction"] = None
    if "latest_recommendation" not in st.session_state:
        st.session_state["latest_recommendation"] = None
    if "latest_explanation" not in st.session_state:
        st.session_state["latest_explanation"] = None
    if "latest_risk" not in st.session_state:
        st.session_state["latest_risk"] = None
    if "latest_simulation" not in st.session_state:
        st.session_state["latest_simulation"] = None
    if "latest_study_plan" not in st.session_state:
        st.session_state["latest_study_plan"] = None
    if "study_plan_completed" not in st.session_state:
        st.session_state["study_plan_completed"] = {}
    if "study_plan_version" not in st.session_state:
        st.session_state["study_plan_version"] = 0
    if "study_plan_student_id" not in st.session_state:
        st.session_state["study_plan_student_id"] = None
    if "active_plan_record_id" not in st.session_state:
        st.session_state["active_plan_record_id"] = None
    if "synced_study_plan_task_ids" not in st.session_state:
        st.session_state["synced_study_plan_task_ids"] = []
    if "auth_token" not in st.session_state:
        # Access tokens live strictly in server-side session_state; never store tokens in URL/query_params
        st.session_state["auth_token"] = None
    if "auth_user" not in st.session_state:
        st.session_state["auth_user"] = None
    if "auth_notice" not in st.session_state:
        st.session_state["auth_notice"] = None
    if "selected_student_id" not in st.session_state:
        qp_sid = st.query_params.get("student_id") if st.session_state.get("auth_token") else None
        st.session_state["selected_student_id"] = str(qp_sid).strip() if qp_sid else None
    if "student_progress_data" not in st.session_state:
        st.session_state["student_progress_data"] = None
    if "live_actual_vs_pred" not in st.session_state:
        st.session_state["live_actual_vs_pred"] = {}


def apply_preset(preset_name: str) -> None:
    """Populate session_state student fields from a named sample profile."""
    if preset_name in SAMPLE_STUDENTS:
        st.session_state["student_form"] = SAMPLE_STUDENTS[preset_name].copy()
        st.session_state["selected_preset"] = preset_name


def build_payload(
    subject: str,
    scenario: str,
    model_type: str,
    student_data: dict,
) -> dict:
    """Construct a valid JSON request payload for FastAPI /predict and /recommendations."""
    student_payload = student_data.copy()
    if scenario == "early":
        student_payload.pop("G1", None)
        student_payload.pop("G2", None)
    return {
        "subject": subject,
        "scenario": scenario,
        "model_type": model_type,
        "student": student_payload,
    }


def validate_student_inputs(student_data: dict, scenario: str) -> list[str]:
    """Perform basic client-side validation before sending HTTP requests."""
    errors = []
    if not (15 <= int(student_data["age"]) <= 22):
        errors.append("Age must be between 15 and 22.")
    if not (0 <= int(student_data["absences"]) <= 93):
        errors.append("Absences must be between 0 and 93.")
    if scenario == "late":
        for grade_key in ["G1", "G2"]:
            val = student_data.get(grade_key)
            if val is None or not (0 <= int(val) <= 20):
                errors.append(f"{grade_key} must be between 0 and 20 for Late prediction.")
    return errors


def render_prediction_cards(pred_response: dict) -> None:
    """Display prediction metrics, band badge, and optional ML vs Keras comparison."""
    primary = pred_response["prediction"]
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        label="Predicted Final Grade (G3)",
        value=f"{primary['predicted_grade']:.2f} / 20",
        delta=f"Raw: {primary['raw_prediction']:.2f}",
    )
    col2.metric(
        label="Performance Band",
        value=primary["performance_band"],
    )
    col3.metric(
        label="Selected Model",
        value=primary["model_name"],
        delta=f"Family: {primary['model_family'].upper()}",
    )
    col4.metric(
        label="Scenario & Subject",
        value=f"{pred_response['subject']}",
        delta=f"{pred_response['scenario'].title()} Prediction",
    )

    if primary["passed"]:
        st.markdown(
            '<span class="status-pill pill-pass">Projected Outcome: PASS (G3 >= 10)</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill pill-risk">Projected Outcome: AT RISK (G3 < 10)</span>',
            unsafe_allow_html=True,
        )

    comparison = pred_response.get("comparison")
    if comparison:
        st.markdown("#### ML vs Keras Neural Network Comparison")
        comp_rows = [
            {
                "Model Family": "Scikit-learn (Default ML)",
                "Model Name": comparison["ml"]["model_name"],
                "Predicted Grade (Clipped)": comparison["ml"]["predicted_grade"],
                "Raw Output": comparison["ml"]["raw_prediction"],
                "Performance Band": comparison["ml"]["performance_band"],
            },
            {
                "Model Family": "TensorFlow / Keras",
                "Model Name": comparison["keras"]["model_name"],
                "Predicted Grade (Clipped)": comparison["keras"]["predicted_grade"],
                "Raw Output": comparison["keras"]["raw_prediction"],
                "Performance Band": comparison["keras"]["performance_band"],
            },
        ]
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        fig_cmp = px.bar(
            comp_df,
            x="Model Family",
            y="Predicted Grade (Clipped)",
            color="Model Family",
            text="Predicted Grade (Clipped)",
            range_y=[0, 20.5],
            title="Predicted Final Grade Comparison (ML vs Keras)",
        )
        fig_cmp.add_hline(y=10, line_dash="dot", line_color="crimson", annotation_text="Pass (10)")
        fig_cmp.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        st.plotly_chart(fig_cmp, use_container_width=True)


def render_explainability_section(backend_url: str, active_payload: dict) -> None:
    """Render SHAP Explainable AI section for the latest predicted student."""
    st.divider()
    st.subheader("🔍 Explainable AI (SHAP Feature Contributions)")

    # /explain accepts 'ml' or 'keras'; when 'both' was run, explain the primary 'ml' model
    explain_mtype = "ml" if active_payload["model_type"] in ("ml", "both") else "keras"
    if active_payload["model_type"] == "both":
        st.caption("Explaining the primary production model (`ml`). Switch Model Selection to `keras` to explain the Neural Network.")

    if st.button("Explain This Prediction (SHAP)", use_container_width=True):
        explain_payload = {
            "subject": active_payload["subject"],
            "scenario": active_payload["scenario"],
            "model_type": explain_mtype,
            "top_n": 5,
            "student": active_payload["student"],
        }
        with st.spinner("Computing SHAP feature contributions..."):
            exp_res = explain_prediction(explain_payload, base_url=backend_url)

        if exp_res.ok and exp_res.data:
            st.session_state["latest_explanation"] = exp_res.data
        else:
            st.session_state["latest_explanation"] = None
            st.error(exp_res.error or "Failed to generate SHAP explanation.")

    exp_data = st.session_state.get("latest_explanation")
    if exp_data:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Baseline Grade (E[f(X)])", f"{exp_data['base_value']:.2f} / 20")
        m2.metric("Predicted Grade", f"{exp_data['predicted_grade']:.2f} / 20", delta=f"Raw: {exp_data['predicted_value']:.2f}")
        m3.metric("Explained Model", exp_data["model_name"])
        m4.metric("Scenario & Explainer", f"{exp_data['scenario'].title()} ({exp_data['explainer_type']})")

        st.info(exp_data["explanation_summary"])

        contrib_df = pd.DataFrame(exp_data["feature_contributions"]).head(12).copy()
        contrib_df["Feature Label"] = contrib_df.apply(
            lambda r: f"{r['feature']} = {r['feature_value']}", axis=1
        )
        contrib_df = contrib_df.sort_values("shap_value", ascending=True)

        fig_shap = px.bar(
            contrib_df,
            x="shap_value",
            y="Feature Label",
            color="direction",
            orientation="h",
            text="shap_value",
            color_discrete_map={
                "positive": "#16a34a",
                "negative": "#dc2626",
                "neutral": "#64748b",
            },
            title=f"Top Feature Contributions — {exp_data['model_name']} ({exp_data['scenario'].title()})",
            labels={"shap_value": "SHAP Contribution to G3", "Feature Label": "Student Feature"},
        )
        fig_shap.add_vline(x=0, line_color="black", line_width=1)
        fig_shap.update_traces(texttemplate="%{text:+.3f}", textposition="outside")
        st.plotly_chart(fig_shap, use_container_width=True)

        pos_col, neg_col = st.columns(2)
        with pos_col:
            st.markdown("#### Top Positive Factors (Pushing Grade Up)")
            if exp_data["top_positive_features"]:
                for item in exp_data["top_positive_features"]:
                    st.markdown(f"- **{item['feature']} = `{item['feature_value']}`**: `{item['shap_value']:+.3f}`")
            else:
                st.caption("No significant positive factors.")

        with neg_col:
            st.markdown("#### Top Negative Factors (Pulling Grade Down)")
            if exp_data["top_negative_features"]:
                for item in exp_data["top_negative_features"]:
                    st.markdown(f"- **{item['feature']} = `{item['feature_value']}`**: `{item['shap_value']:+.3f}`")
            else:
                st.caption("No significant negative factors.")


def render_risk_assessment_section(backend_url: str, active_payload: dict) -> None:
    """Render calibrated Student Risk Assessment section for the latest predicted student."""
    st.divider()
    st.subheader("🛡️ Student Risk Assessment (Estimated)")
    st.caption(
        "Estimates combine the predicted grade, pass threshold (10/20), and held-out split conformal "
        "uncertainty intervals. Results are statistical estimates, not guaranteed academic outcomes."
    )

    risk_mtype = "ml" if active_payload["model_type"] in ("ml", "both") else "keras"
    if st.button("Run Student Risk Assessment", use_container_width=True):
        risk_payload = {
            "subject": active_payload["subject"],
            "scenario": active_payload["scenario"],
            "model_type": risk_mtype,
            "top_n": 5,
            "student": active_payload["student"],
        }
        with st.spinner("Evaluating student risk and conformal interval..."):
            risk_res = assess_risk(risk_payload, base_url=backend_url)

        if risk_res.ok and risk_res.data:
            st.session_state["latest_risk"] = risk_res.data
        else:
            st.session_state["latest_risk"] = None
            st.error(risk_res.error or "Failed to compute student risk assessment.")

    risk_data = st.session_state.get("latest_risk")
    if risk_data:
        r_col1, r_col2, r_col3, r_col4 = st.columns(4)
        r_col1.metric(
            "Estimated Grade",
            f"{risk_data['predicted_grade']:.2f} / 20",
            delta=f"vs Pass ({risk_data['pass_threshold']:.0f}): {risk_data['threshold_comparison']['margin_to_threshold']:+.2f}",
        )
        r_col2.metric("Pass Threshold", f"{risk_data['pass_threshold']:.1f} / 20")

        interval = risk_data.get("prediction_interval")
        if risk_data["calibration_available"] and interval:
            r_col3.metric(
                f"Estimated {int(interval['target_coverage'] * 100)}% Interval",
                f"[{interval['lower_bound']:.2f}, {interval['upper_bound']:.2f}]",
                delta=f"±{interval['half_width']:.2f} (n_cal={interval['calibration_sample_size']})",
            )
        else:
            r_col3.metric("Prediction Interval", "Unavailable", delta="Uncalibrated")

        r_col4.metric("Estimated Risk Category", risk_data["risk_category"])

        cat = risk_data["risk_category"]
        if cat == "Low":
            st.success(risk_data["explanation"])
        elif cat == "Medium":
            st.warning(risk_data["explanation"])
        else:
            st.error(risk_data["explanation"])

        f_col, a_col = st.columns(2)
        with f_col:
            st.markdown("#### Top Contributing Factors")
            if risk_data["shap_available"] and risk_data["top_contributing_factors"]:
                for factor in risk_data["top_contributing_factors"]:
                    st.markdown(
                        f"- **{factor['feature']} = `{factor['feature_value']}`**: "
                        f"`{factor['shap_value']:+.3f}` ({factor['direction']})"
                    )
            else:
                st.caption("Contributing factors unavailable for this request (not fabricated).")

        with a_col:
            st.markdown("#### Recommended Actions")
            for action in risk_data["recommended_actions"]:
                st.markdown(f"- {action}")

        if risk_data.get("limitations"):
            with st.expander("Calibration & Model Limitations"):
                for lim in risk_data["limitations"]:
                    st.markdown(f"- {lim}")

        st.caption(f"**Notice:** {risk_data['disclaimer']}")


def render_what_if_simulator_section(backend_url: str, active_payload: dict) -> None:
    """Render hypothetical What-If simulator powered by POST /simulate."""
    st.divider()
    st.subheader("What-If Simulator")
    st.caption(
        "Explore how hypothetical changes to supported input features shift the "
        "selected model's prediction side-by-side against the current baseline."
    )

    student = dict(active_payload.get("student") or {})
    scenario = active_payload.get("scenario", "late")
    subject = active_payload.get("subject", "Mathematics")
    raw_model_type = active_payload.get("model_type", "ml")
    model_type = "ml" if raw_model_type in ("ml", "both") else "keras"

    with st.form("what_if_simulator_form"):
        st.markdown("**Adjust Supported Scenario Inputs**")
        c1, c2, c3 = st.columns(3)
        with c1:
            sim_studytime = st.slider(
                "Study Time (1–4)",
                min_value=1,
                max_value=4,
                value=int(student.get("studytime", 2)),
            )
            sim_absences = st.slider(
                "Absences (0–93)",
                min_value=0,
                max_value=93,
                value=int(student.get("absences", 4)),
            )
            sim_freetime = st.slider(
                "Free Time (1–5)",
                min_value=1,
                max_value=5,
                value=int(student.get("freetime", 3)),
            )
        with c2:
            sim_goout = st.slider(
                "Going Out (1–5)",
                min_value=1,
                max_value=5,
                value=int(student.get("goout", 3)),
            )
            sim_dalc = st.slider(
                "Workday Alcohol (1–5)",
                min_value=1,
                max_value=5,
                value=int(student.get("Dalc", 1)),
            )
            sim_walc = st.slider(
                "Weekend Alcohol (1–5)",
                min_value=1,
                max_value=5,
                value=int(student.get("Walc", 2)),
            )
        with c3:
            sim_schoolsup = st.selectbox(
                "Extra School Support",
                options=["yes", "no"],
                index=0 if student.get("schoolsup", "no") == "yes" else 1,
            )
            sim_paid = st.selectbox(
                "Extra Paid Classes",
                options=["yes", "no"],
                index=0 if student.get("paid", "no") == "yes" else 1,
            )
            if scenario == "late":
                sim_g1 = st.slider(
                    "G1 Period 1 Grade (0–20)",
                    min_value=0,
                    max_value=20,
                    value=int(student.get("G1", 10)),
                )
                sim_g2 = st.slider(
                    "G2 Period 2 Grade (0–20)",
                    min_value=0,
                    max_value=20,
                    value=int(student.get("G2", 10)),
                )

        run_sim = st.form_submit_button("Run What-If Simulation")

    if run_sim:
        modified_features: dict[str, int | str] = {
            "studytime": sim_studytime,
            "absences": sim_absences,
            "freetime": sim_freetime,
            "goout": sim_goout,
            "Dalc": sim_dalc,
            "Walc": sim_walc,
            "schoolsup": sim_schoolsup,
            "paid": sim_paid,
        }
        if scenario == "late":
            modified_features["G1"] = sim_g1
            modified_features["G2"] = sim_g2

        sim_payload = {
            "subject": subject,
            "scenario": scenario,
            "model_type": model_type,
            "student": student,
            "modified_features": modified_features,
        }
        with st.spinner("Running What-If simulation via FastAPI backend..."):
            sim_res = simulate_what_if(sim_payload, base_url=backend_url)
        if sim_res.ok and sim_res.data:
            st.session_state["latest_simulation"] = sim_res.data
        else:
            st.session_state["latest_simulation"] = None
            st.error(sim_res.error or "What-If simulation failed.")

    sim_data = st.session_state.get("latest_simulation")
    if sim_data:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Baseline Grade",
            f"{sim_data['baseline_predicted_grade']:.2f} / 20",
            f"Raw: {sim_data['baseline_raw_prediction']:.2f}",
        )
        m2.metric(
            "Scenario Grade",
            f"{sim_data['scenario_predicted_grade']:.2f} / 20",
            f"Delta: {sim_data['prediction_difference_grade']:+.2f}",
        )
        m3.metric(
            "Raw Difference",
            f"{sim_data['prediction_difference_raw']:+.2f}",
            f"Scenario raw: {sim_data['scenario_raw_prediction']:.2f}",
        )
        m4.metric(
            "Pass Status Shift",
            "PASS" if sim_data["scenario_passed"] else "FAIL",
            f"Baseline: {'PASS' if sim_data['baseline_passed'] else 'FAIL'}",
        )

        st.caption(
            f"Model used for both baseline and scenario: **{sim_data['model_name']}** "
            f"({sim_data['subject']}, `{sim_data['scenario']}` scenario)"
        )

        comp_df = pd.DataFrame(
            [
                {
                    "Case": "Baseline",
                    "Raw Prediction": sim_data["baseline_raw_prediction"],
                    "Display Grade": sim_data["baseline_predicted_grade"],
                },
                {
                    "Case": "What-If Scenario",
                    "Raw Prediction": sim_data["scenario_raw_prediction"],
                    "Display Grade": sim_data["scenario_predicted_grade"],
                },
            ]
        )
        fig = px.bar(
            comp_df,
            x="Case",
            y="Raw Prediction",
            color="Case",
            text="Display Grade",
            title="Baseline vs What-If Predicted Grade (G3)",
        )
        fig.add_hline(
            y=10,
            line_dash="dash",
            line_color="#16a34a",
            annotation_text="Pass Threshold (10)",
        )
        fig.update_yaxes(range=[0, 20])
        st.plotly_chart(fig, use_container_width=True)

        changed = sim_data.get("changed_features", [])
        if changed:
            st.markdown("**Modified Feature Values**")
            st.dataframe(
                pd.DataFrame(changed).rename(
                    columns={
                        "feature": "Feature",
                        "original_value": "Original Value",
                        "simulated_value": "Simulated Value",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No feature values were changed relative to the baseline input.")

        st.caption(f"**Simulation Notice:** {sim_data['disclaimer']}")


# ------------------------------------------------------------------------------
# Sidebar Navigation & Live Health Check
# ------------------------------------------------------------------------------
def render_sidebar() -> str:
    """Render sidebar navigation and live FastAPI health indicator."""
    with st.sidebar:
        st.title("🎓 EduPredict AI")
        st.caption("Intelligent Student Performance Prediction System")
        st.divider()

        page = st.radio(
            "Navigation",
            options=[
                "Overview",
                "Student Prediction",
                "AI Study Recommendations",
                "Student Progress",
                "Model Comparison",
                "Account",
            ],
        )

        auth_user = st.session_state.get("auth_user")
        if auth_user and st.session_state.get("auth_token"):
            st.caption(f"Account: **{auth_user['display_name']}** (`{auth_user['email']}`)")
        else:
            st.caption("Account: **Not signed in**")

        st.divider()
        st.subheader("Backend Connection")
        backend_url = st.text_input(
            "FastAPI Server URL",
            value=st.session_state["backend_url"],
            help="Address where uvicorn backend.main:app is running.",
        ).rstrip("/")
        st.session_state["backend_url"] = backend_url

        health = check_health(backend_url)
        if health.ok and health.data:
            keras_enabled = health.data.get("keras_enabled", True)
            st.session_state["keras_enabled"] = keras_enabled
            st.success("Backend Online")
            keras_label = (
                f"Keras Models: **{health.data.get('keras_models_loaded', 0)}**"
                if keras_enabled
                else "Mode: **ML-Only**"
            )
            st.caption(
                f"ML Models: **{health.data.get('ml_models_loaded', 0)}** | {keras_label}"
            )
            gemini_ok = health.data.get("gemini_configured", False)
            st.caption(f"Gemini API: **{'Configured' if gemini_ok else 'Not Configured'}**")
        else:
            st.error("Backend Offline")
            st.caption(health.error or "Start backend: `uvicorn backend.main:app --reload`")

    return page


# ------------------------------------------------------------------------------
# Page 1: Overview
# ------------------------------------------------------------------------------
def render_overview_page(backend_url: str) -> None:
    """Render the Overview dashboard page."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>🎓 EduPredict AI</h1>
            <p>Intelligent Student Performance Prediction &amp; Personalized Study Planning powered by Scikit-learn, TensorFlow/Keras, FastAPI, and Google Gemini.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    health = check_health(backend_url)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("UCI Math Records", "395", "33 Attributes")
    col2.metric("UCI Portuguese Records", "649", "33 Attributes")
    col3.metric("Prediction Scenarios", "4 Tasks", "Early & Late")
    if health.ok and health.data:
        mode_note = (
            f"{health.data['ml_models_loaded']} ML + {health.data['keras_models_loaded']} Keras"
            if health.data.get("keras_enabled", True)
            else f"{health.data['ml_models_loaded']} ML (ML-Only Mode)"
        )
        col4.metric(
            "FastAPI Status",
            "Online",
            mode_note,
        )
    else:
        col4.metric("FastAPI Status", "Offline", "Waking up or not running")

    st.markdown("### System Architecture")
    a_col1, a_col2, a_col3 = st.columns(3)
    with a_col1:
        st.info(
            "**1. ML & Deep Learning Engine**\n\n"
            "Trained separate Scikit-learn pipelines and Keras Sequential neural networks "
            "for Mathematics and Portuguese in **Early** (no G1/G2) and **Late** (with G1/G2) modes."
        )
    with a_col2:
        st.info(
            "**2. FastAPI REST Backend**\n\n"
            "Validates student inputs with Pydantic, serves predictions at `/predict`, "
            "exposes model metrics at `/models`, and integrates Gemini at `/recommendations`."
        )
    with a_col3:
        st.info(
            "**3. Interactive Streamlit UI**\n\n"
            "Communicates strictly via HTTP requests without duplicating ML logic or "
            "exposing API keys in the browser."
        )

    # Interactive Plotly visualizations
    combined_df = load_combined_dataset()
    eval_tables = load_evaluation_data()

    v_col1, v_col2 = st.columns(2)
    with v_col1:
        if combined_df is not None:
            fig_dist = px.histogram(
                combined_df,
                x="G3",
                color="subject",
                barmode="overlay",
                nbins=21,
                opacity=0.7,
                title="Final Grade (G3) Distribution Across Subjects",
                labels={"G3": "Final Grade (0-20)", "subject": "Subject"},
            )
            fig_dist.add_vline(x=10, line_dash="dot", line_color="crimson", annotation_text="Pass (10)")
            st.plotly_chart(fig_dist, use_container_width=True)
        else:
            st.warning("Processed dataset `data/processed/student_combined_clean.csv` not found.")

    with v_col2:
        if "comparison" in eval_tables:
            cmp_df = eval_tables["comparison"].copy()
            cmp_df["Task"] = cmp_df["Subject"] + " (" + cmp_df["Scenario"].str.title() + ")"
            melted_r2 = cmp_df.melt(
                id_vars="Task",
                value_vars=["ML_Test_R2", "DL_Test_R2"],
                var_name="Model Family",
                value_name="Test R2",
            ).replace({"ML_Test_R2": "Best Scikit-learn (Day 3)", "DL_Test_R2": "Keras NN (Day 4)"})
            fig_r2 = px.bar(
                melted_r2,
                x="Task",
                y="Test R2",
                color="Model Family",
                barmode="group",
                text="Test R2",
                title="Early vs Late Generalization (Test R2 Score)",
            )
            fig_r2.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            st.plotly_chart(fig_r2, use_container_width=True)
        else:
            st.warning("Evaluation summary `artifacts/dl_vs_ml_comparison.csv` not found.")


# ------------------------------------------------------------------------------
# Page 2: Student Prediction
# ------------------------------------------------------------------------------
def render_prediction_page(backend_url: str) -> None:
    """Render the Student Prediction input form and live FastAPI prediction display."""
    st.header("🎯 Student Performance Prediction")
    st.write("Configure the subject, prediction scenario, and student details to predict final grade (`G3`).")

    # Preset bar (updates session_state cleanly)
    p_col1, p_col2 = st.columns([3, 1])
    with p_col1:
        chosen_preset = st.selectbox(
            "Load Sample Student Profile for Demonstration",
            options=list(SAMPLE_STUDENTS.keys()),
            index=list(SAMPLE_STUDENTS.keys()).index(st.session_state["selected_preset"]),
        )
    with p_col2:
        st.write("")
        st.write("")
        if st.button("Apply Sample Profile", use_container_width=True):
            apply_preset(chosen_preset)
            st.rerun()

    # Scenario & Model Controls
    c_col1, c_col2, c_col3 = st.columns(3)
    with c_col1:
        subject = st.selectbox(
            "Subject",
            options=["Mathematics", "Portuguese"],
            index=0 if st.session_state["subject"] == "Mathematics" else 1,
        )
    with c_col2:
        scenario_label = st.selectbox(
            "Prediction Scenario",
            options=[
                "early — Before term grades (excludes G1 & G2)",
                "late — Mid-year prediction (requires G1 & G2)",
            ],
            index=0 if st.session_state["scenario"] == "early" else 1,
        )
        scenario = "early" if scenario_label.startswith("early") else "late"
    with c_col3:
        model_label = st.selectbox(
            "Model Selection",
            options=[
                "ml — Best Production ML Model (Default)",
                "keras — TensorFlow/Keras Sequential NN",
                "both — Compare ML vs Keras Side-by-Side",
            ],
            index=["ml", "keras", "both"].index(st.session_state["model_type"]),
        )
        model_type = model_label.split(" — ")[0]

    st.session_state["subject"] = subject
    st.session_state["scenario"] = scenario
    st.session_state["model_type"] = model_type

    if not st.session_state.get("keras_enabled", True) and model_type in ("keras", "both"):
        st.info(
            "Connected backend is running in ML-only mode (`ENABLE_KERAS_MODELS=false`). "
            "Switch Model Selection to `ml` for classical ML predictions."
        )

    s = st.session_state["student_form"]

    with st.form("student_prediction_form"):
        st.subheader("Student Academic & Background Information")

        tab1, tab2, tab3 = st.tabs(["Academic & Grades", "Family & Background", "Study Habits & Lifestyle"])

        with tab1:
            col1, col2, col3 = st.columns(3)
            school = col1.selectbox("School", ["GP", "MS"], index=["GP", "MS"].index(s["school"]))
            studytime = col2.selectbox(
                "Weekly Study Time (1:<2h, 2:2-5h, 3:5-10h, 4:>10h)",
                [1, 2, 3, 4],
                index=[1, 2, 3, 4].index(s["studytime"]),
            )
            failures = col3.number_input("Past Class Failures (0-4)", min_value=0, max_value=4, value=int(s["failures"]))

            col4, col5, col6 = st.columns(3)
            absences = col4.number_input("School Absences (0-93)", min_value=0, max_value=93, value=int(s["absences"]))
            schoolsup = col5.selectbox("Extra School Support", ["yes", "no"], index=["yes", "no"].index(s["schoolsup"]))
            famsup = col6.selectbox("Family Educational Support", ["yes", "no"], index=["yes", "no"].index(s["famsup"]))

            col7, col8, col9 = st.columns(3)
            paid = col7.selectbox("Extra Paid Classes", ["yes", "no"], index=["yes", "no"].index(s["paid"]))
            higher = col8.selectbox("Wants Higher Education", ["yes", "no"], index=["yes", "no"].index(s["higher"]))
            reason = col9.selectbox(
                "Reason for Choosing School",
                ["course", "home", "reputation", "other"],
                index=["course", "home", "reputation", "other"].index(s["reason"]),
            )

            if scenario == "late":
                st.markdown("**Prior Period Grades (Required for Late Prediction)**")
                g_col1, g_col2 = st.columns(2)
                g1_val = g_col1.number_input("First Period Grade G1 (0-20)", min_value=0, max_value=20, value=int(s.get("G1", 11)))
                g2_val = g_col2.number_input("Second Period Grade G2 (0-20)", min_value=0, max_value=20, value=int(s.get("G2", 11)))
            else:
                g1_val = s.get("G1", 11)
                g2_val = s.get("G2", 11)
                st.info("Early Prediction mode active: `G1` and `G2` are excluded from features.")

        with tab2:
            col1, col2, col3 = st.columns(3)
            sex = col1.selectbox("Sex", ["F", "M"], index=["F", "M"].index(s["sex"]))
            age = col2.number_input("Age (15-22)", min_value=15, max_value=22, value=int(s["age"]))
            address = col3.selectbox("Home Address ('U' Urban, 'R' Rural)", ["U", "R"], index=["U", "R"].index(s["address"]))

            col4, col5, col6 = st.columns(3)
            famsize = col4.selectbox("Family Size ('GT3' >3, 'LE3' <=3)", ["GT3", "LE3"], index=["GT3", "LE3"].index(s["famsize"]))
            pstatus = col5.selectbox("Parent Cohabitation ('T' Together, 'A' Apart)", ["T", "A"], index=["T", "A"].index(s["Pstatus"]))
            guardian = col6.selectbox("Primary Guardian", ["mother", "father", "other"], index=["mother", "father", "other"].index(s["guardian"]))

            col7, col8, col9 = st.columns(3)
            medu = col7.selectbox("Mother's Education (0-4)", [0, 1, 2, 3, 4], index=int(s["Medu"]))
            fedu = col8.selectbox("Father's Education (0-4)", [0, 1, 2, 3, 4], index=int(s["Fedu"]))
            famrel = col9.selectbox("Family Relationship Quality (1-5)", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(s["famrel"]))

            col10, col11 = st.columns(2)
            mjob = col10.selectbox("Mother's Job", ["teacher", "health", "services", "at_home", "other"], index=["teacher", "health", "services", "at_home", "other"].index(s["Mjob"]))
            fjob = col11.selectbox("Father's Job", ["teacher", "health", "services", "at_home", "other"], index=["teacher", "health", "services", "at_home", "other"].index(s["Fjob"]))

        with tab3:
            col1, col2, col3 = st.columns(3)
            traveltime = col1.selectbox("Travel Time (1:<15m .. 4:>1h)", [1, 2, 3, 4], index=[1, 2, 3, 4].index(s["traveltime"]))
            activities = col2.selectbox("Extra-Curricular Activities", ["yes", "no"], index=["yes", "no"].index(s["activities"]))
            nursery = col3.selectbox("Attended Nursery School", ["yes", "no"], index=["yes", "no"].index(s["nursery"]))

            col4, col5, col6 = st.columns(3)
            internet = col4.selectbox("Internet Access at Home", ["yes", "no"], index=["yes", "no"].index(s["internet"]))
            romantic = col5.selectbox("In a Romantic Relationship", ["yes", "no"], index=["yes", "no"].index(s["romantic"]))
            freetime = col6.selectbox("Free Time After School (1-5)", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(s["freetime"]))

            col7, col8, col9, col10 = st.columns(4)
            goout = col7.selectbox("Going Out with Friends (1-5)", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(s["goout"]))
            dalc = col8.selectbox("Workday Alcohol (1-5)", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(s["Dalc"]))
            walc = col9.selectbox("Weekend Alcohol (1-5)", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(s["Walc"]))
            health = col10.selectbox("Health Status (1-5)", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(s["health"]))

        submitted = st.form_submit_button("Predict Final Grade (G3)", type="primary", use_container_width=True)

    updated_student = {
        "school": school,
        "sex": sex,
        "age": int(age),
        "address": address,
        "famsize": famsize,
        "Pstatus": pstatus,
        "Medu": int(medu),
        "Fedu": int(fedu),
        "Mjob": mjob,
        "Fjob": fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": int(traveltime),
        "studytime": int(studytime),
        "failures": int(failures),
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": int(famrel),
        "freetime": int(freetime),
        "goout": int(goout),
        "Dalc": int(dalc),
        "Walc": int(walc),
        "health": int(health),
        "absences": int(absences),
        "G1": int(g1_val),
        "G2": int(g2_val),
    }

    if submitted:
        st.session_state["student_form"] = updated_student
        val_errors = validate_student_inputs(updated_student, scenario)
        if val_errors:
            for err in val_errors:
                st.error(err)
            return

        payload = build_payload(subject, scenario, model_type, updated_student)
        st.session_state["latest_payload"] = payload

        with st.spinner("Calling FastAPI /predict..."):
            res = predict_grade(payload, base_url=backend_url)

        if res.ok and res.data:
            st.session_state["latest_prediction"] = res.data
            st.session_state["latest_explanation"] = None
            st.session_state["latest_risk"] = None
            st.session_state["latest_simulation"] = None
            st.success("Prediction received from FastAPI backend!")
        else:
            st.error(res.error or "Prediction failed.")

    if st.session_state.get("latest_prediction"):
        st.divider()
        st.subheader("Latest Prediction Result")
        render_prediction_cards(st.session_state["latest_prediction"])
        if st.session_state.get("latest_payload"):
            render_explainability_section(backend_url, st.session_state["latest_payload"])
            render_risk_assessment_section(backend_url, st.session_state["latest_payload"])
            render_what_if_simulator_section(backend_url, st.session_state["latest_payload"])
        render_save_prediction_to_student_section(backend_url, st.session_state["latest_prediction"])


def _set_active_student_query_param(student_id: str | None) -> None:
    """Persist selected student ID in URL query params (never store auth tokens in URL)."""
    try:
        if student_id:
            st.query_params["student_id"] = student_id
        elif "student_id" in st.query_params:
            del st.query_params["student_id"]
    except Exception:
        pass


def _clear_auth_and_student_session(notice: str | None = None) -> None:
    """Clear auth token, user details, form secrets, and student-scoped session data on logout or 401."""
    st.session_state["auth_token"] = None
    st.session_state["auth_user"] = None
    st.session_state["auth_notice"] = notice
    st.session_state["selected_student_id"] = None
    st.session_state["student_progress_data"] = None
    st.session_state["latest_study_plan"] = None
    st.session_state["study_plan_student_id"] = None
    st.session_state["active_plan_record_id"] = None
    st.session_state["synced_study_plan_task_ids"] = []
    st.session_state["study_plan_completed"] = {}
    for k in list(st.session_state.keys()):
        if k.startswith("study_task_") or k in {
            "login_password_input",
            "register_password_input",
            "register_confirm_input",
        }:
            del st.session_state[k]
    _set_active_student_query_param(None)


def _handle_unauthorized_if_needed(res: Any) -> bool:
    """If a backend call returned HTTP 401, clear auth state and return True."""
    if res is not None and res.status_code == 401:
        _clear_auth_and_student_session(
            notice="Your session expired or was revoked. Please sign in again."
        )
        return True
    return False


def render_auth_gate(backend_url: str) -> None:
    """Render Sign In and Create Account forms for protected student progress pages."""
    if st.session_state.get("auth_notice"):
        st.warning(st.session_state["auth_notice"])

    tab_login, tab_register = st.tabs(["🔑 Sign In", "🆕 Create Account"])

    with tab_login:
        with st.form("login_user_form"):
            login_email = st.text_input("Email Address", key="login_email_input")
            login_password = st.text_input(
                "Password",
                type="password",
                key="login_password_input",
            )
            login_btn = st.form_submit_button("Sign In", type="primary", use_container_width=True)

        if login_btn:
            if not login_email.strip() or not login_password:
                st.error("Enter both email and password.")
            else:
                res = login_user(
                    {"email": login_email.strip(), "password": login_password},
                    base_url=backend_url,
                )
                if res.ok and res.data:
                    st.session_state["auth_token"] = res.data["access_token"]
                    st.session_state["auth_user"] = res.data["user"]
                    st.session_state["auth_notice"] = None
                    qp_sid = st.query_params.get("student_id")
                    if qp_sid:
                        st.session_state["selected_student_id"] = str(qp_sid).strip()
                    st.success(f"Signed in as **{res.data['user']['display_name']}**.")
                    st.rerun()
                else:
                    st.error(res.error or "Sign in failed.")

    with tab_register:
        with st.form("register_user_form"):
            reg_name = st.text_input("Full / Display Name", key="register_name_input")
            reg_email = st.text_input("Email Address", key="register_email_input")
            reg_password = st.text_input(
                "Password (minimum 8 characters)",
                type="password",
                key="register_password_input",
            )
            reg_confirm = st.text_input(
                "Confirm Password",
                type="password",
                key="register_confirm_input",
            )
            register_btn = st.form_submit_button(
                "Create Account",
                type="primary",
                use_container_width=True,
            )

        if register_btn:
            if not reg_name.strip() or not reg_email.strip() or not reg_password:
                st.error("Complete name, email, and password to register.")
            elif reg_password != reg_confirm:
                st.error("Passwords do not match.")
            elif len(reg_password) < 8:
                st.error("Password must be at least 8 characters long.")
            else:
                res = register_user(
                    {
                        "display_name": reg_name.strip(),
                        "email": reg_email.strip(),
                        "password": reg_password,
                    },
                    base_url=backend_url,
                )
                if res.ok and res.data:
                    st.session_state["auth_token"] = res.data["access_token"]
                    st.session_state["auth_user"] = res.data["user"]
                    st.session_state["auth_notice"] = None
                    st.success(f"Account created for **{res.data['user']['display_name']}**.")
                    st.rerun()
                else:
                    st.error(res.error or "Registration failed.")


def _hydrate_student_state_from_backend(backend_url: str, student_id: str) -> dict | None:
    """Load progress analytics and latest persisted study plan/checkboxes for student_id."""
    prog_res = get_student_progress(student_id, base_url=backend_url)
    if _handle_unauthorized_if_needed(prog_res):
        return None
    if not prog_res.ok or not prog_res.data:
        return None

    prog = prog_res.data
    st.session_state["student_progress_data"] = prog
    records = prog.get("study_plan_records", [])
    persisted = next((r for r in records if r.get("study_plan")), None)
    if persisted:
        st.session_state["study_plan_version"] += 1
        plan_ver = st.session_state["study_plan_version"]
        pred_grade = persisted.get("predicted_grade")
        if pred_grade is None:
            pred_grade = prog.get("latest_predicted_grade") if prog.get("latest_predicted_grade") is not None else 10.0

        st.session_state["latest_study_plan"] = {
            "subject": persisted["subject"],
            "scenario": persisted["scenario"],
            "plan_duration_days": persisted["plan_duration_days"],
            "daily_study_minutes": (
                persisted["study_plan"]["days"][0]["estimated_study_duration_minutes"]
                if persisted["study_plan"].get("days")
                else 60
            ),
            "model_findings": {
                "subject": persisted["subject"],
                "scenario": persisted["scenario"],
                "predicted_grade": float(pred_grade),
                "raw_prediction": None,
                "model_name": None,
                "pass_threshold": 10.0,
                "passed": float(pred_grade) >= 10.0,
                "risk_category": None,
                "prediction_interval": None,
                "top_shap_factors": [],
                "shap_available": False,
                "risk_available": False,
                "recommendation_context_used": False,
            },
            "gemini_status": "success",
            "gemini_model": "restored-from-profile",
            "study_plan": persisted["study_plan"],
            "message": None,
            "ai_generated_notice": (
                "Restored saved study plan & completion state from student profile storage. "
                "Model predictions remain independent from AI study suggestions."
            ),
        }
        st.session_state["study_plan_student_id"] = student_id
        st.session_state["active_plan_record_id"] = persisted["plan_record_id"]
        restored_ids = list(persisted.get("completed_task_ids", []))
        st.session_state["synced_study_plan_task_ids"] = restored_ids
        restored_set = set(restored_ids)
        completed_map = st.session_state["study_plan_completed"]
        for day in persisted["study_plan"].get("days", []):
            d_num = day["day_number"]
            for t_idx in range(len(day.get("tasks", []))):
                canonical_id = f"d{d_num}_t{t_idx}"
                t_key = f"study_task_v{plan_ver}_d{d_num}_{t_idx}"
                checked = canonical_id in restored_set
                completed_map[t_key] = checked
                st.session_state[t_key] = checked
    else:
        if st.session_state.get("study_plan_student_id") not in (None, student_id):
            st.session_state["latest_study_plan"] = None
        if st.session_state.get("study_plan_student_id") == student_id or st.session_state.get("study_plan_student_id") is not None:
            st.session_state["latest_study_plan"] = None
        st.session_state["study_plan_student_id"] = student_id
        st.session_state["active_plan_record_id"] = None
        st.session_state["synced_study_plan_task_ids"] = []
    return prog


def _sync_study_plan_progress_for_student(
    backend_url: str,
    student_id: str,
    plan_resp: dict,
    completed_task_ids: list[str],
    total_tasks: int,
    existing_record_id: str | None = None,
) -> tuple[bool, str | None]:
    """Persist full study plan or updated task completion list to /students/{id}/study-plan-progress."""
    plan_body = plan_resp.get("study_plan")
    if not plan_body or total_tasks <= 0:
        return False, "No study plan tasks available to persist."
    findings = plan_resp.get("model_findings") or {}
    payload = {
        "plan_record_id": existing_record_id,
        "subject": plan_resp["subject"],
        "scenario": plan_resp["scenario"],
        "plan_duration_days": plan_resp["plan_duration_days"],
        "total_tasks": total_tasks,
        "completed_tasks": len(completed_task_ids),
        "completed_task_ids": completed_task_ids,
        "predicted_grade": findings.get("predicted_grade"),
        "study_plan": plan_body if existing_record_id is None else None,
        "summary": plan_body.get("summary", "")[:450],
    }
    res = save_study_plan_progress(student_id, payload, base_url=backend_url)
    if _handle_unauthorized_if_needed(res):
        return False, "Your session expired or was revoked. Please sign in again."
    if res.ok and res.data:
        st.session_state["active_plan_record_id"] = res.data["plan_record_id"]
        st.session_state["study_plan_student_id"] = student_id
        st.session_state["synced_study_plan_task_ids"] = list(completed_task_ids)
        prog_res = get_student_progress(student_id, base_url=backend_url)
        if _handle_unauthorized_if_needed(prog_res):
            return False, "Your session expired or was revoked. Please sign in again."
        if prog_res.ok and prog_res.data:
            st.session_state["student_progress_data"] = prog_res.data
        return True, None
    return False, res.error or "Failed to sync study plan progress."


def render_save_prediction_to_student_section(backend_url: str, pred_data: dict) -> None:
    """Allow saving the latest model prediction directly to a student profile."""
    st.divider()
    st.subheader("💾 Save Prediction to Student Profile")
    if not st.session_state.get("auth_token"):
        st.info("Sign in on **Student Progress** or **Account** to save predictions to your student profiles.")
        return

    students_res = list_students(base_url=backend_url)
    if _handle_unauthorized_if_needed(students_res):
        st.warning("Your session expired or was revoked. Please sign in again.")
        return
    if not students_res.ok or not students_res.data:
        st.caption("Student profile persistence unavailable while backend `/students` is unreachable.")
        return

    students = students_res.data.get("students", [])
    if not students:
        st.info("Create a student profile in **Student Progress** to save predictions to a student's history.")
        return

    student_ids = [s["student_id"] for s in students]
    labels = {
        s["student_id"]: f"{s['display_name']} ({s['student_id']}) — {s['subject']}"
        for s in students
    }
    cur_sid = st.session_state.get("selected_student_id")
    default_idx = student_ids.index(cur_sid) if cur_sid in student_ids else 0
    c_sel, c_btn = st.columns([3, 2])
    with c_sel:
        target_sid = st.selectbox(
            "Student Profile for Prediction History",
            options=student_ids,
            index=default_idx,
            format_func=lambda sid: labels.get(sid, sid),
        )
    with c_btn:
        st.write("")
        st.write("")
        save_clicked = st.button("Save Prediction to Student History", use_container_width=True)

    if save_clicked:
        p_info = pred_data["prediction"]
        latest_risk = st.session_state.get("latest_risk")
        risk_cat = (
            latest_risk.get("risk_category")
            if latest_risk
            and latest_risk.get("subject") == pred_data["subject"]
            and latest_risk.get("scenario") == pred_data["scenario"]
            else None
        )
        res = save_student_prediction(
            target_sid,
            {
                "model_name": p_info["model_name"],
                "model_family": p_info["model_family"],
                "subject": pred_data["subject"],
                "scenario": pred_data["scenario"],
                "predicted_grade": p_info["predicted_grade"],
                "raw_prediction": p_info.get("raw_prediction"),
                "risk_category": risk_cat,
            },
            base_url=backend_url,
        )
        if res.ok and res.data:
            st.session_state["selected_student_id"] = target_sid
            _set_active_student_query_param(target_sid)
            prog_res = get_student_progress(target_sid, base_url=backend_url)
            if prog_res.ok and prog_res.data:
                st.session_state["student_progress_data"] = prog_res.data
            st.success(
                f"Saved prediction (`{res.data['prediction_id']}`) to **{labels[target_sid]}**."
            )
        else:
            st.error(res.error or "Failed to save prediction to student history.")


# ------------------------------------------------------------------------------
# Page 3: AI Study Recommendations
# ------------------------------------------------------------------------------
def render_recommendations_page(backend_url: str) -> None:
    """Render the Gemini-powered AI Study Recommendations page."""
    st.header("🤖 AI Study Recommendations (Google Gemini)")
    st.write(
        "Combine FastAPI's grade prediction with **Google Gemini** to generate a tailored, "
        "actionable study plan for the active student profile."
    )

    if st.session_state.get("latest_payload"):
        active_payload = st.session_state["latest_payload"]
        st.info(
            f"Using active student profile: **{active_payload['subject']}** | "
            f"**{active_payload['scenario'].title()}** prediction | "
            f"Preset/Edited form ready."
        )
    else:
        st.info("No prediction run yet — using the current preset/form values from `session_state`.")
        active_payload = build_payload(
            st.session_state["subject"],
            st.session_state["scenario"],
            st.session_state["model_type"],
            st.session_state["student_form"],
        )

    c1, c2 = st.columns([2, 1])
    with c1:
        preset_override = st.selectbox(
            "Or quickly switch student profile",
            options=["Keep Current Profile"] + list(SAMPLE_STUDENTS.keys()),
        )
    with c2:
        st.write("")
        st.write("")
        if preset_override != "Keep Current Profile":
            apply_preset(preset_override)
            active_payload = build_payload(
                st.session_state["subject"],
                st.session_state["scenario"],
                st.session_state["model_type"],
                st.session_state["student_form"],
            )

    if st.button("Generate AI Study Plan", type="primary", use_container_width=True):
        with st.spinner("Running prediction and requesting Gemini study plan..."):
            res = get_recommendations(active_payload, base_url=backend_url)

        if res.ok and res.data:
            st.session_state["latest_recommendation"] = res.data
            st.session_state["latest_prediction"] = res.data["prediction_result"]
        else:
            st.error(res.error or "Failed to reach `/recommendations`.")

    rec_data = st.session_state.get("latest_recommendation")
    if rec_data:
        st.divider()
        st.subheader("Predicted Academic Outlook")
        render_prediction_cards(rec_data["prediction_result"])

        st.divider()
        st.subheader("Personalized Study Plan")
        status = rec_data.get("gemini_status")
        plan = rec_data.get("recommendations")

        if status == "success" and plan:
            if rec_data.get("gemini_model"):
                st.caption(f"Generated by Google Gemini (`{rec_data['gemini_model']}`)")
            st.success(plan["summary"])

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### Strengths")
                for item in plan["strengths"]:
                    st.markdown(f"- {item}")

                st.markdown("#### Weekly Study Plan")
                for item in plan["weekly_study_plan"]:
                    st.markdown(f"- {item}")

            with col_b:
                st.markdown("#### Risk Factors")
                for item in plan["risk_factors"]:
                    st.markdown(f"- {item}")

                st.markdown("#### Immediate Action Items")
                for item in plan["action_items"]:
                    st.markdown(f"- {item}")
        else:
            st.warning(
                f"Gemini Study Plan Unavailable (`{status}`): "
                f"{rec_data.get('message', 'Gemini API could not be reached.')} "
                "Note that the ML prediction above still succeeded."
            )

    render_study_planner_section(backend_url, active_payload)


def render_study_planner_section(backend_url: str, active_payload: dict) -> None:
    """Render interactive 7-day / 30-day Personalized Gemini Study Planner section."""
    st.divider()
    st.subheader("📅 Personalized Gemini Study Planner")
    st.write(
        "Build a structured **7-day or 30-day** day-by-day study roadmap tailored to your "
        "available daily study time, predicted grade, and any available SHAP or Risk findings."
    )

    subject = active_payload["subject"]
    scenario = active_payload["scenario"]

    active_student_id = (
        st.session_state.get("selected_student_id")
        if st.session_state.get("auth_token")
        else None
    )
    if active_student_id and st.session_state.get("study_plan_student_id") != active_student_id:
        _hydrate_student_state_from_backend(backend_url, active_student_id)

    # Gather matching diagnostic contexts already generated in this session
    latest_pred = st.session_state.get("latest_prediction")
    matching_pred = (
        latest_pred
        if latest_pred
        and latest_pred.get("subject") == subject
        and latest_pred.get("scenario") == scenario
        else None
    )
    latest_exp = st.session_state.get("latest_explanation")
    matching_shap = (
        latest_exp
        if latest_exp
        and latest_exp.get("subject") == subject
        and latest_exp.get("scenario") == scenario
        else None
    )
    latest_risk = st.session_state.get("latest_risk")
    matching_risk = (
        latest_risk
        if latest_risk
        and latest_risk.get("subject") == subject
        and latest_risk.get("scenario") == scenario
        else None
    )
    latest_rec = st.session_state.get("latest_recommendation")
    matching_rec = (
        latest_rec.get("recommendations")
        if latest_rec
        and latest_rec.get("gemini_status") == "success"
        and latest_rec.get("subject") == subject
        and latest_rec.get("scenario") == scenario
        else None
    )

    c_dur, c_time = st.columns([1, 2])
    with c_dur:
        plan_choice = st.radio(
            "Select Study Plan Duration",
            options=["7-Day Plan", "30-Day Plan"],
            horizontal=True,
        )
        duration_days = 7 if plan_choice.startswith("7") else 30
    with c_time:
        daily_minutes = st.slider(
            "Available Daily Study Time (minutes)",
            min_value=15,
            max_value=240,
            value=60,
            step=15,
        )

    context_badges = [
        f"Subject: {subject} ({scenario})",
        (
            f"Predicted Grade: {matching_pred['prediction']['predicted_grade']:.2f}/20"
            if matching_pred
            else "Predicted Grade: will compute live via /predict"
        ),
        "SHAP: Attached" if matching_shap else "SHAP: Optional (not run yet)",
        "Risk: Attached" if matching_risk else "Risk: Optional (not run yet)",
        "Recommendations: Attached" if matching_rec else "Recommendations: Optional",
    ]
    st.caption(" | ".join(context_badges))

    existing_plan_resp = st.session_state.get("latest_study_plan")
    button_label = (
        "Regenerate Personalized Study Plan"
        if existing_plan_resp and existing_plan_resp.get("gemini_status") == "success"
        else "Generate Personalized Study Plan"
    )

    if st.button(button_label, type="secondary", use_container_width=True):
        pred_to_use = matching_pred
        if pred_to_use is None:
            with st.spinner("Computing current ML grade prediction for the study planner..."):
                pred_res = predict_grade(active_payload, base_url=backend_url)
            if pred_res.ok and pred_res.data:
                pred_to_use = pred_res.data
                st.session_state["latest_prediction"] = pred_to_use
            else:
                st.error(pred_res.error or "Failed to compute model prediction for study planner.")
                pred_to_use = None

        if pred_to_use is not None:
            single_pred = pred_to_use["prediction"]
            planner_payload: dict = {
                "subject": subject,
                "scenario": scenario,
                "predicted_grade": single_pred["predicted_grade"],
                "raw_prediction": single_pred["raw_prediction"],
                "model_name": single_pred["model_name"],
                "plan_duration_days": duration_days,
                "daily_study_minutes": daily_minutes,
                "student": active_payload["student"],
            }
            if matching_shap:
                planner_payload["shap_context"] = {
                    "model_name": matching_shap.get("model_name"),
                    "explainer_type": matching_shap.get("explainer_type"),
                    "top_positive_features": matching_shap.get("top_positive_features", []),
                    "top_negative_features": matching_shap.get("top_negative_features", []),
                    "explanation_summary": matching_shap.get("explanation_summary"),
                }
            if matching_risk:
                planner_payload["risk_context"] = {
                    "risk_category": matching_risk["risk_category"],
                    "pass_threshold": matching_risk.get("pass_threshold", 10.0),
                    "prediction_interval": matching_risk.get("prediction_interval"),
                    "explanation": matching_risk.get("explanation"),
                    "recommended_actions": matching_risk.get("recommended_actions", []),
                }
            if matching_rec:
                planner_payload["recommendation_context"] = matching_rec

            with st.spinner(f"Generating {duration_days}-day study plan via Google Gemini..."):
                plan_res = generate_study_plan(planner_payload, base_url=backend_url)

            if plan_res.ok and plan_res.data:
                st.session_state["latest_study_plan"] = plan_res.data
                if plan_res.data.get("gemini_status") == "success":
                    st.session_state["study_plan_version"] += 1
                    st.session_state["active_plan_record_id"] = None
                    st.session_state["synced_study_plan_task_ids"] = []
                    if active_student_id:
                        new_days = plan_res.data["study_plan"]["days"]
                        new_total = sum(len(d["tasks"]) for d in new_days)
                        _sync_study_plan_progress_for_student(
                            backend_url=backend_url,
                            student_id=active_student_id,
                            plan_resp=plan_res.data,
                            completed_task_ids=[],
                            total_tasks=new_total,
                            existing_record_id=None,
                        )
                    else:
                        st.session_state["study_plan_student_id"] = None
            else:
                st.session_state["latest_study_plan"] = None
                st.session_state["active_plan_record_id"] = None
                st.session_state["synced_study_plan_task_ids"] = []
                st.error(plan_res.error or "Failed to reach `/study-plan`.")

    plan_resp = st.session_state.get("latest_study_plan")
    if plan_resp:
        findings = plan_resp["model_findings"]
        st.markdown("#### Immutable Model & Diagnostic Findings")
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Predicted Grade", f"{findings['predicted_grade']:.2f} / 20")
        f2.metric("Projected Status", "PASS" if findings["passed"] else "AT RISK")
        f3.metric(
            "Risk Tier",
            findings["risk_category"] if findings.get("risk_category") else "Not Run",
        )
        f4.metric(
            "Plan Target",
            f"{plan_resp['plan_duration_days']} Days · {plan_resp['daily_study_minutes']}m/day",
        )
        if findings.get("top_shap_factors"):
            driver_text = ", ".join(
                f"{d['feature']}={d['feature_value']} ({d['shap_value']:+.2f})"
                for d in findings["top_shap_factors"][:4]
            )
            st.caption(f"Model SHAP key drivers: {driver_text}")

        st.markdown("#### AI-Generated Study Roadmap (Google Gemini)")
        st.caption(plan_resp["ai_generated_notice"])

        g_status = plan_resp.get("gemini_status")
        plan_body = plan_resp.get("study_plan")
        if g_status == "success" and plan_body:
            if plan_resp.get("gemini_model"):
                st.caption(f"Generated by Google Gemini (`{plan_resp['gemini_model']}`)")
            st.success(plan_body["summary"])

            plan_ver = st.session_state.get("study_plan_version", 0)
            days_list = plan_body["days"]

            # Compute live completion progress across all tasks in the active plan
            total_tasks = sum(len(day["tasks"]) for day in days_list)
            completed_map = st.session_state["study_plan_completed"]
            completed_count = 0
            completed_task_ids: list[str] = []
            for day in days_list:
                d_num = day["day_number"]
                for t_idx in range(len(day["tasks"])):
                    t_key = f"study_task_v{plan_ver}_d{d_num}_{t_idx}"
                    is_done = bool(st.session_state.get(t_key, completed_map.get(t_key, False)))
                    completed_map[t_key] = is_done
                    if is_done:
                        completed_count += 1
                        completed_task_ids.append(f"d{d_num}_t{t_idx}")

            # Auto-sync task completion toggles with backend student progress API when linked
            linked_sid = st.session_state.get("selected_student_id")
            linked_plan_id = st.session_state.get("active_plan_record_id")
            if (
                linked_sid
                and linked_plan_id
                and st.session_state.get("study_plan_student_id") == linked_sid
                and sorted(completed_task_ids) != sorted(st.session_state.get("synced_study_plan_task_ids", []))
            ):
                _sync_study_plan_progress_for_student(
                    backend_url=backend_url,
                    student_id=linked_sid,
                    plan_resp=plan_resp,
                    completed_task_ids=completed_task_ids,
                    total_tasks=total_tasks,
                    existing_record_id=linked_plan_id,
                )

            progress_ratio = (completed_count / total_tasks) if total_tasks > 0 else 0.0
            p1, p2, p3 = st.columns([3, 1, 1])
            with p1:
                st.markdown("**Overall Study Task Completion Progress**")
                st.progress(progress_ratio)
            with p2:
                st.metric("Tasks Done", f"{completed_count} / {total_tasks}")
            with p3:
                st.metric("Completion", f"{progress_ratio * 100:.0f}%")

            st.markdown("**Measurable Weekly Goals**")
            goal_cols = st.columns(min(len(plan_body["weekly_goals"]), 4) or 1)
            for idx, goal in enumerate(plan_body["weekly_goals"]):
                with goal_cols[idx % len(goal_cols)]:
                    st.info(
                        f"**Week {goal['week_number']}: {goal['goal_title']}**\n\n"
                        f"Target: {goal['measurable_target']}\n\n"
                        f"Focus: {', '.join(goal['focus_areas'])}"
                    )

            st.markdown("**Daily Study Schedule & Task Tracker**")
            if len(days_list) > 7:
                week_options = ["All Days"] + [
                    f"Week {w} (Days {(w - 1) * 7 + 1}–{min(w * 7, len(days_list))})"
                    for w in range(1, ((len(days_list) - 1) // 7) + 2)
                ]
                selected_week = st.selectbox("Filter Daily Schedule by Week", options=week_options)
                if selected_week == "All Days":
                    visible_days = days_list
                else:
                    week_idx = int(selected_week.split()[1])
                    start_d = (week_idx - 1) * 7 + 1
                    end_d = week_idx * 7
                    visible_days = [d for d in days_list if start_d <= d["day_number"] <= end_d]
            else:
                visible_days = days_list

            for idx, day in enumerate(visible_days):
                d_num = day["day_number"]
                expander_label = (
                    f"Day {d_num}: {day['topic']} "
                    f"({day['estimated_study_duration_minutes']} min)"
                )
                with st.expander(expander_label, expanded=(idx < 2)):
                    st.markdown("**Learning Objectives**")
                    for obj in day["learning_objectives"]:
                        st.markdown(f"- {obj}")

                    st.markdown("**Tasks (Mark Complete)**")
                    for t_idx, task_text in enumerate(day["tasks"]):
                        t_key = f"study_task_v{plan_ver}_d{d_num}_{t_idx}"
                        st.session_state.setdefault(
                            t_key,
                            bool(completed_map.get(t_key, False)),
                        )
                        checked = st.checkbox(task_text, key=t_key)
                        completed_map[t_key] = checked

                    act_c1, act_c2 = st.columns(2)
                    with act_c1:
                        st.markdown(f"**Practice Activity:** {day['practice_activity']}")
                    with act_c2:
                        st.markdown(f"**Revision Activity:** {day['revision_activity']}")

            # Associate / Persist plan to a Student Profile (placed below task checkboxes)
            st.markdown("**Student Profile Persistence**")
            if not st.session_state.get("auth_token"):
                st.caption("Sign in on **Student Progress** or **Account** to persist task completion across sessions.")
                return

            students_res = list_students(base_url=backend_url)
            if _handle_unauthorized_if_needed(students_res):
                st.warning("Session expired. Sign in again to sync study plans.")
                return
            if students_res.ok and students_res.data and students_res.data.get("students"):
                all_students = students_res.data["students"]
                s_ids = [s["student_id"] for s in all_students]
                s_labels = {
                    s["student_id"]: f"{s['display_name']} ({s['student_id']}) — {s['subject']}"
                    for s in all_students
                }
                cur_sid = st.session_state.get("selected_student_id")
                def_idx = s_ids.index(cur_sid) if cur_sid in s_ids else 0
                link_c1, link_c2 = st.columns([3, 2])
                with link_c1:
                    chosen_sid = st.selectbox(
                        "Associate Study Plan with Student Profile",
                        options=s_ids,
                        index=def_idx,
                        format_func=lambda sid: s_labels.get(sid, sid),
                    )
                with link_c2:
                    st.write("")
                    st.write("")
                    persist_clicked = st.button("Persist Plan to Student Profile", use_container_width=True)

                if persist_clicked:
                    ok_sync, err_sync = _sync_study_plan_progress_for_student(
                        backend_url=backend_url,
                        student_id=chosen_sid,
                        plan_resp=plan_resp,
                        completed_task_ids=completed_task_ids,
                        total_tasks=total_tasks,
                        existing_record_id=(
                            st.session_state.get("active_plan_record_id")
                            if st.session_state.get("study_plan_student_id") == chosen_sid
                            else None
                        ),
                    )
                    if ok_sync:
                        st.session_state["selected_student_id"] = chosen_sid
                        _set_active_student_query_param(chosen_sid)
                        st.success(f"Study plan & task progress saved for **{s_labels[chosen_sid]}**.")
                    else:
                        st.error(err_sync or "Failed to persist study plan.")

                if (
                    st.session_state.get("active_plan_record_id")
                    and st.session_state.get("study_plan_student_id") == st.session_state.get("selected_student_id")
                ):
                    st.caption(
                        f"Auto-sync enabled for `{st.session_state['selected_student_id']}` "
                        f"(Record `{st.session_state['active_plan_record_id']}`, "
                        f"`{completed_count}/{total_tasks}` tasks saved)."
                    )
            else:
                st.caption("Create a student profile in **Student Progress** to persist task completion across refreshes.")
        else:
            st.warning(
                f"Gemini Study Planner Unavailable (`{g_status}`): "
                f"{plan_resp.get('message', 'Gemini could not generate a structured study plan.')} "
                "Model findings above remain accurate and unaltered."
            )


# ------------------------------------------------------------------------------
# Page 4: Student Progress Tracker
# ------------------------------------------------------------------------------
def render_student_progress_page(backend_url: str) -> None:
    """Render Student Profiles, Prediction History, Actual Grades, and Progress Analytics."""
    st.header("📈 Student Progress Tracker & Profiles")
    st.write(
        "Manage student profiles, store prediction snapshots, record observed actual exam/term grades, "
        "sync Gemini study-plan completion, and track actual improvement over time."
    )

    if not st.session_state.get("auth_token"):
        st.info("Sign in or create an account to manage private student profiles and progress analytics.")
        render_auth_gate(backend_url)
        return

    auth_user = st.session_state.get("auth_user") or {}
    u_col1, u_col2 = st.columns([4, 1])
    with u_col1:
        st.caption(
            f"Signed in as **{auth_user.get('display_name', 'User')}** (`{auth_user.get('email', '')}`)"
        )
    with u_col2:
        if st.button("Log Out", key="progress_logout_btn", use_container_width=True):
            logout_user(token=st.session_state.get("auth_token"), base_url=backend_url)
            _clear_auth_and_student_session(notice="You have been signed out.")
            st.rerun()

    students_res = list_students(base_url=backend_url)
    if _handle_unauthorized_if_needed(students_res):
        render_auth_gate(backend_url)
        return
    if not students_res.ok or not students_res.data:
        st.error(students_res.error or "Could not load student profiles from backend.")
        st.session_state["student_progress_data"] = None
        return

    students = students_res.data.get("students", [])
    prev_selected_id = st.session_state.get("selected_student_id")

    col_sel, col_new = st.columns([3, 2])
    with col_new:
        with st.expander("➕ Create New Student Profile", expanded=(len(students) == 0)):
            with st.form("create_student_profile_form"):
                new_id = st.text_input("Student ID (alphanumeric, e.g., stu_001)")
                new_name = st.text_input("Display Name")
                new_subject = st.selectbox("Primary Subject", options=["Mathematics", "Portuguese"])
                new_grade_level = st.text_input("Grade / Cohort (optional)", value="")
                use_target = st.checkbox("Set target grade (0–20)", value=False)
                new_target = st.number_input("Target Grade", min_value=0.0, max_value=20.0, value=14.0, step=0.5)
                create_btn = st.form_submit_button("Create Student Profile", type="primary")

            if create_btn:
                meta: dict = {}
                if new_grade_level.strip():
                    meta["grade_level"] = new_grade_level.strip()
                if use_target:
                    meta["target_grade"] = float(new_target)
                create_payload = {
                    "student_id": new_id.strip(),
                    "display_name": new_name.strip(),
                    "subject": new_subject,
                    "academic_metadata": meta,
                }
                c_res = create_student(create_payload, base_url=backend_url)
                if _handle_unauthorized_if_needed(c_res):
                    render_auth_gate(backend_url)
                    return
                if c_res.ok and c_res.data:
                    st.session_state["selected_student_id"] = c_res.data["student_id"]
                    _set_active_student_query_param(c_res.data["student_id"])
                    st.success(f"Created profile for **{c_res.data['display_name']}** (`{c_res.data['student_id']}`).")
                    students_res = list_students(base_url=backend_url)
                    if students_res.ok and students_res.data:
                        students = students_res.data.get("students", [])
                else:
                    st.error(c_res.error or "Failed to create student profile.")

    with col_sel:
        if not students:
            st.info(
                "No student profiles created yet. Use **Create New Student Profile** to get started."
            )
            st.session_state["student_progress_data"] = None
            _set_active_student_query_param(None)
            return

        student_ids = [s["student_id"] for s in students]
        labels = {
            s["student_id"]: f"{s['display_name']} ({s['student_id']}) — {s['subject']}"
            for s in students
        }
        current_id = st.session_state.get("selected_student_id")
        default_idx = student_ids.index(current_id) if current_id in student_ids else 0
        selected_id = st.selectbox(
            "Select Active Student Profile",
            options=student_ids,
            index=default_idx,
            format_func=lambda sid: labels.get(sid, sid),
        )
        st.session_state["selected_student_id"] = selected_id
        _set_active_student_query_param(selected_id)

    active_id = st.session_state["selected_student_id"]
    if active_id != prev_selected_id or st.session_state.get("study_plan_student_id") != active_id:
        prog = _hydrate_student_state_from_backend(backend_url, active_id)
    else:
        early_res = get_student_progress(active_id, base_url=backend_url)
        if _handle_unauthorized_if_needed(early_res):
            render_auth_gate(backend_url)
            return
        prog = early_res.data if early_res.ok and early_res.data else None

    if not st.session_state.get("auth_token"):
        render_auth_gate(backend_url)
        return
    if prog is None:
        st.error("Failed to load active student profile analytics.")
        st.session_state["student_progress_data"] = None
        return

    # Quick action panels: Save prediction, Record actual result, Sync study plan progress
    st.divider()
    act_c1, act_c2, act_c3 = st.columns(3)

    needs_refresh = False
    with act_c1:
        st.markdown("#### Save Active Prediction")
        latest_pred = st.session_state.get("latest_prediction")
        if latest_pred and latest_pred.get("prediction"):
            p_info = latest_pred["prediction"]
            latest_risk = st.session_state.get("latest_risk")
            risk_cat = (
                latest_risk.get("risk_category")
                if latest_risk
                and latest_risk.get("subject") == latest_pred["subject"]
                and latest_risk.get("scenario") == latest_pred["scenario"]
                else None
            )
            st.caption(
                f"Active: **{latest_pred['subject']}** ({latest_pred['scenario']}) · "
                f"Grade `{p_info['predicted_grade']:.2f}` · `{p_info['model_name']}`"
            )
            if st.button("Save Current Prediction to History", use_container_width=True):
                sp_res = save_student_prediction(
                    active_id,
                    {
                        "model_name": p_info["model_name"],
                        "model_family": p_info["model_family"],
                        "subject": latest_pred["subject"],
                        "scenario": latest_pred["scenario"],
                        "predicted_grade": p_info["predicted_grade"],
                        "raw_prediction": p_info.get("raw_prediction"),
                        "risk_category": risk_cat,
                    },
                    base_url=backend_url,
                )
                if _handle_unauthorized_if_needed(sp_res):
                    render_auth_gate(backend_url)
                    return
                if sp_res.ok:
                    needs_refresh = True
                    st.success("Saved prediction to student history.")
                else:
                    st.error(sp_res.error or "Failed to save prediction.")
        else:
            st.info("Run a prediction on **Student Prediction** first to save a snapshot here.")

    with act_c2:
        st.markdown("#### Sync Study Plan Progress")
        active_plan_resp = st.session_state.get("latest_study_plan")
        if (
            active_plan_resp
            and active_plan_resp.get("gemini_status") == "success"
            and active_plan_resp.get("study_plan")
        ):
            days = active_plan_resp["study_plan"]["days"]
            ver = st.session_state.get("study_plan_version", 0)
            c_map = st.session_state.get("study_plan_completed", {})
            total_t = sum(len(d["tasks"]) for d in days)
            done_ids = [
                f"d{d['day_number']}_t{idx}"
                for d in days
                for idx in range(len(d["tasks"]))
                if c_map.get(f"study_task_v{ver}_d{d['day_number']}_{idx}", False)
            ]
            st.caption(
                f"Active plan: **{active_plan_resp['subject']}** "
                f"({active_plan_resp['plan_duration_days']}d) — `{len(done_ids)}/{total_t}` tasks done"
            )
            if total_t > 0 and st.button("Save Study Plan Progress", use_container_width=True):
                existing_rec_id = (
                    st.session_state.get("active_plan_record_id")
                    if st.session_state.get("study_plan_student_id") == active_id
                    else None
                )
                ok_sp, err_sp = _sync_study_plan_progress_for_student(
                    backend_url=backend_url,
                    student_id=active_id,
                    plan_resp=active_plan_resp,
                    completed_task_ids=done_ids,
                    total_tasks=total_t,
                    existing_record_id=existing_rec_id,
                )
                if ok_sp:
                    needs_refresh = True
                    st.success("Saved study-plan completion progress.")
                else:
                    st.error(err_sp or "Failed to save study plan progress.")
        else:
            st.info("Generate a Gemini Study Plan first to sync completion metrics here.")

    with act_c3:
        st.markdown("#### Record Actual Grade")
        pred_options = ["AUTO"] + [p["prediction_id"] for p in reversed(prog.get("predictions", []))]
        pred_labels = {
            "AUTO": "Auto-match latest same-subject prediction",
            **{
                p["prediction_id"]: (
                    f"{p['prediction_id']} — {p['subject']} ({p['scenario']}, "
                    f"{p['predicted_grade']:.2f}/20, {p['model_name']})"
                )
                for p in prog.get("predictions", [])
            },
        }
        with st.form("record_actual_result_form"):
            act_subject = st.selectbox("Subject", options=["Mathematics", "Portuguese"])
            act_name = st.text_input("Assessment Name", value="Term Assessment")
            act_grade = st.number_input("Actual Grade (0–20)", min_value=0.0, max_value=20.0, value=12.0, step=0.5)
            linked_choice = st.selectbox(
                "Associate with Saved Prediction (optional)",
                options=pred_options,
                format_func=lambda pid: pred_labels.get(pid, pid),
            )
            act_notes = st.text_input("Notes (optional)", value="")
            record_btn = st.form_submit_button("Record Actual Grade", type="primary")

        if record_btn:
            ar_res = record_student_actual_result(
                active_id,
                {
                    "subject": act_subject,
                    "assessment_name": act_name.strip(),
                    "actual_grade": float(act_grade),
                    "linked_prediction_id": None if linked_choice == "AUTO" else linked_choice,
                    "notes": act_notes.strip() or None,
                },
                base_url=backend_url,
            )
            if _handle_unauthorized_if_needed(ar_res):
                render_auth_gate(backend_url)
                return
            if ar_res.ok:
                needs_refresh = True
                st.success(f"Recorded actual grade `{act_grade:.2f}/20` for {act_name}.")
            else:
                st.error(ar_res.error or "Failed to record actual result.")

    if needs_refresh:
        refreshed_res = get_student_progress(active_id, base_url=backend_url)
        if _handle_unauthorized_if_needed(refreshed_res):
            render_auth_gate(backend_url)
            return
        if refreshed_res.ok and refreshed_res.data:
            prog = refreshed_res.data

    st.session_state["student_progress_data"] = prog

    st.divider()
    st.subheader(f"Progress Summary — {prog['student']['display_name']} (`{active_id}`)")
    st.caption(prog["notice"])

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Latest Actual Grade",
        f"{prog['latest_actual_grade']:.2f} / 20" if prog["latest_actual_grade"] is not None else "No Actuals",
    )
    k2.metric(
        "Latest Predicted Grade",
        f"{prog['latest_predicted_grade']:.2f} / 20" if prog["latest_predicted_grade"] is not None else "No Predictions",
    )
    k3.metric(
        "Actual Trend Status",
        prog["trend_status"].replace("_", " ").upper(),
        delta=f"{prog['latest_actual_change']:+.2f}" if prog["latest_actual_change"] is not None else None,
    )
    k4.metric(
        "Mean Abs. Error",
        f"{prog['mean_absolute_error']:.2f}" if prog["mean_absolute_error"] is not None else "N/A",
    )
    k5.metric(
        "Study Plan Done",
        f"{prog['latest_study_plan_completion_pct']:.1f}%"
        if prog["latest_study_plan_completion_pct"] is not None
        else "No Plan",
    )
    st.info(prog["trend_explanation"])

    # Charts: Actual Grade Trend + Predicted vs Actual
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("#### Actual Grade Trend Over Time")
        trend_rows = prog.get("actual_grade_trend", [])
        if trend_rows:
            trend_df = pd.DataFrame(trend_rows)
            fig_trend = px.line(
                trend_df,
                x="recorded_at",
                y="actual_grade",
                color="subject",
                markers=True,
                hover_data=["assessment_name", "delta_from_previous"],
                title="Recorded Actual Grades Over Time",
                labels={"recorded_at": "Recorded Timestamp", "actual_grade": "Actual Grade (0–20)"},
            )
            fig_trend.add_hline(y=10, line_dash="dash", line_color="crimson", annotation_text="Pass (10)")
            fig_trend.update_yaxes(range=[0, 20.5])
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.info("No actual grades recorded yet. Record at least two actual results to visualize trends.")

    with ch2:
        st.markdown("#### Predicted vs Actual Comparison")
        comp_rows = [r for r in prog.get("predicted_vs_actual", []) if r.get("predicted_grade") is not None]
        if comp_rows:
            comp_df = pd.DataFrame(comp_rows)
            melted = comp_df.melt(
                id_vars=["assessment_name"],
                value_vars=["actual_grade", "predicted_grade"],
                var_name="Source",
                value_name="Grade",
            )
            fig_pva = px.bar(
                melted,
                x="assessment_name",
                y="Grade",
                color="Source",
                barmode="group",
                title="Actual vs Predicted Grade per Assessment",
            )
            fig_pva.update_yaxes(range=[0, 20.5])
            st.plotly_chart(fig_pva, use_container_width=True)
            st.dataframe(
                comp_df[
                    [
                        "assessment_name",
                        "subject",
                        "actual_grade",
                        "predicted_grade",
                        "absolute_error",
                        "match_source",
                        "matched_model_name",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info(
                "No matched prediction-vs-actual pairs yet. Save a prediction and record an actual grade in the same subject."
            )

    # Prediction History & Study-Plan Completion Summary
    t_col1, t_col2 = st.columns(2)
    with t_col1:
        st.markdown("#### Prediction History")
        if prog["predictions"]:
            pred_df = pd.DataFrame(prog["predictions"])
            st.dataframe(
                pred_df[
                    ["recorded_at", "subject", "scenario", "model_name", "predicted_grade", "risk_category"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No saved predictions yet for this student.")

    with t_col2:
        st.markdown("#### Study-Plan Completion History")
        if prog["study_plan_records"]:
            latest_sp = prog["study_plan_records"][0]
            st.progress(min(max(latest_sp["completion_percentage"] / 100.0, 0.0), 1.0))
            st.dataframe(
                pd.DataFrame(prog["study_plan_records"])[
                    ["subject", "scenario", "plan_duration_days", "completed_tasks", "total_tasks", "completion_percentage", "updated_at"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No study-plan completion progress linked to this student yet.")


# ------------------------------------------------------------------------------
# Page 5: Model Comparison
# ------------------------------------------------------------------------------
def render_model_comparison_page(backend_url: str) -> None:
    """Render evaluation metrics (MAE, RMSE, R2), live /models catalog, and Plotly charts."""
    st.header("📊 Model Comparison & Evaluation Results")

    # 1. Live FastAPI /models catalog
    st.subheader("1. Registered Models in FastAPI (`GET /models`)")
    catalog_res = fetch_models(backend_url)
    if catalog_res.ok and catalog_res.data:
        tasks_df = pd.DataFrame(catalog_res.data["tasks"])
        display_cols = [
            "subject",
            "scenario",
            "default_ml_model",
            "ml_test_mae",
            "ml_test_rmse",
            "ml_test_r2",
            "keras_model_name",
            "keras_test_mae",
            "keras_test_rmse",
            "keras_test_r2",
        ]
        st.dataframe(tasks_df[display_cols], use_container_width=True, hide_index=True)
    else:
        st.warning(catalog_res.error or "Backend offline — start FastAPI to view live `/models` registry.")

    # 2. Full Day 3 + Day 4 Evaluation Tables & Plotly Model Comparison Chart
    eval_tables = load_evaluation_data()
    if "ml" in eval_tables and "dl" in eval_tables:
        ml_df = eval_tables["ml"].copy()
        dl_df = eval_tables["dl"].copy()
        dl_df["Model"] = "Keras Sequential NN"

        combined_eval = pd.concat(
            [
                ml_df[["Subject", "Scenario", "Model", "Test_MAE", "Test_RMSE", "Test_R2"]],
                dl_df[["Subject", "Scenario", "Model", "Test_MAE", "Test_RMSE", "Test_R2"]],
            ],
            ignore_index=True,
        )
        combined_eval["Task"] = combined_eval["Subject"] + " (" + combined_eval["Scenario"].str.title() + ")"

        st.subheader("2. Unseen Test Performance Comparison (MAE, RMSE, R2)")
        metric_choice = st.selectbox(
            "Select Evaluation Metric to Plot",
            options=["Test_RMSE", "Test_MAE", "Test_R2"],
            index=0,
        )

        fig_models = px.bar(
            combined_eval,
            x="Task",
            y=metric_choice,
            color="Model",
            barmode="group",
            text=metric_choice,
            title=f"All Models Across All 4 Tasks — {metric_choice}",
        )
        fig_models.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        if metric_choice == "Test_R2":
            fig_models.add_hline(y=0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_models, use_container_width=True)

        with st.expander("View Complete Day 3 (ML) & Day 4 (Keras) Evaluation Tables"):
            st.markdown("**Day 3 — Classical ML Evaluation (`ml_evaluation_results.csv`)**")
            st.dataframe(ml_df, use_container_width=True, hide_index=True)
            st.markdown("**Day 4 — Keras Neural Network Evaluation (`dl_evaluation_results.csv`)**")
            st.dataframe(dl_df, use_container_width=True, hide_index=True)
    else:
        st.warning("Evaluation CSV files not found in `artifacts/`.")

    # 3. Live Actual vs Predicted Plotly Chart via POST /predict
    st.subheader("3. Live Actual vs Predicted Final Grades (Unseen Test Samples via `POST /predict`)")
    st.write(
        "This chart sends real unseen test student records to the FastAPI `/predict` endpoint "
        "and plots actual `G3` vs live predicted `G3` without duplicating any ML logic in the frontend."
    )

    f_col1, f_col2, f_col3, f_col4 = st.columns([1.2, 1, 1, 1.3])
    eval_subj = f_col1.selectbox("Subject", ["Mathematics", "Portuguese"], key="cmp_subj")
    eval_scen = f_col2.selectbox("Scenario", ["late", "early"], key="cmp_scen")
    eval_mtype = f_col3.selectbox("Model", ["ml", "keras"], key="cmp_mtype")
    n_samples = f_col4.slider("Unseen Test Samples", min_value=10, max_value=40, value=20, step=5)

    if st.button("Run Live Actual vs Predicted Evaluation", type="primary"):
        loaded = load_unseen_test_rows(eval_subj, limit=n_samples)
        if loaded is None:
            st.error("Raw dataset files not found in `data/raw/`.")
        else:
            X_sample, y_sample = loaded
            rows_out = []
            failed_msg = None
            with st.spinner(f"Querying FastAPI `/predict` for {len(X_sample)} unseen test students..."):
                for (_, row), actual_g3 in zip(X_sample.iterrows(), y_sample.values):
                    payload = build_payload(eval_subj, eval_scen, eval_mtype, row.to_dict())
                    res = predict_grade(payload, base_url=backend_url)
                    if not res.ok or not res.data:
                        failed_msg = res.error or "Request failed."
                        break
                    pred_info = res.data["prediction"]
                    rows_out.append({
                        "Actual_G3": float(actual_g3),
                        "Predicted_G3": float(pred_info["predicted_grade"]),
                        "Abs_Error": abs(float(actual_g3) - float(pred_info["predicted_grade"])),
                        "Model": pred_info["model_name"],
                    })

            if failed_msg:
                st.error(failed_msg)
            else:
                st.session_state["live_actual_vs_pred"][(eval_subj, eval_scen, eval_mtype)] = pd.DataFrame(rows_out)

    cached_df = st.session_state["live_actual_vs_pred"].get((eval_subj, eval_scen, eval_mtype))
    if cached_df is not None and not cached_df.empty:
        sample_mae = float(cached_df["Abs_Error"].mean())
        sample_rmse = float(np.sqrt(np.mean((cached_df["Actual_G3"] - cached_df["Predicted_G3"]) ** 2)))
        m1, m2, m3 = st.columns(3)
        m1.metric("Samples Evaluated", len(cached_df))
        m2.metric("Sample MAE", f"{sample_mae:.2f}")
        m3.metric("Sample RMSE", f"{sample_rmse:.2f}")

        fig_ap = px.scatter(
            cached_df,
            x="Actual_G3",
            y="Predicted_G3",
            hover_data=["Abs_Error", "Model"],
            title=f"Live Actual vs Predicted G3 — {eval_subj} ({eval_scen.title()}, {cached_df['Model'].iloc[0]})",
            labels={"Actual_G3": "Actual Final Grade (G3)", "Predicted_G3": "Predicted Final Grade (G3)"},
        )
        fig_ap.add_trace(
            go.Scatter(
                x=[0, 20],
                y=[0, 20],
                mode="lines",
                name="Ideal (Actual = Predicted)",
                line=dict(color="crimson", dash="dash"),
            )
        )
        fig_ap.update_xaxes(range=[-0.5, 20.5])
        fig_ap.update_yaxes(range=[-0.5, 20.5])
        st.plotly_chart(fig_ap, use_container_width=True)


# ------------------------------------------------------------------------------
# Main Application Entry
# ------------------------------------------------------------------------------
def render_account_page(backend_url: str) -> None:
    """Render account authentication (Sign In, Registration, active user verification, Logout)."""
    st.header("🔐 Account & Authentication")
    token = st.session_state.get("auth_token")
    if token:
        me_res = fetch_current_user(token=token, base_url=backend_url)
        if _handle_unauthorized_if_needed(me_res):
            render_auth_gate(backend_url)
            return
        user = me_res.data if me_res.ok and me_res.data else (st.session_state.get("auth_user") or {})
        st.session_state["auth_user"] = user
        st.success(f"Authenticated as **{user.get('display_name', '')}** (`{user.get('email', '')}`)")
        st.caption(f"User ID: `{user.get('user_id', '')}` · Token stored strictly in server-side session state.")
        if st.button("Log Out", key="account_logout_btn", type="primary"):
            logout_user(token=token, base_url=backend_url)
            _clear_auth_and_student_session(notice="You have been signed out.")
            st.rerun()
    else:
        st.write("Sign in or create an account to access protected student profiles and progress tracking.")
        render_auth_gate(backend_url)


def main() -> None:
    init_session_state()
    page = render_sidebar()
    backend_url = st.session_state["backend_url"]

    if page == "Overview":
        render_overview_page(backend_url)
    elif page == "Student Prediction":
        render_prediction_page(backend_url)
    elif page == "AI Study Recommendations":
        render_recommendations_page(backend_url)
    elif page == "Student Progress":
        render_student_progress_page(backend_url)
    elif page == "Account":
        render_account_page(backend_url)
    else:
        render_model_comparison_page(backend_url)


if __name__ == "__main__":
    main()

