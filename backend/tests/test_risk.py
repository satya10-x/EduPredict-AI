"""Automated pytest suite for Student Risk Detection (POST /risk-assessment)."""

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.schemas import StudentFeatures
from backend.services.model_service import ModelService
from backend.services.risk_service import RiskService
from backend.services.shap_service import ShapService, ShapUnavailableError
from backend.tests.test_api import sample_student_payload


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "subject,scenario",
    [
        ("Mathematics", "early"),
        ("Mathematics", "late"),
        ("Portuguese", "early"),
        ("Portuguese", "late"),
    ],
)
def test_risk_assessment_all_four_ml_tasks(client, subject, scenario):
    """Verify POST /risk-assessment works across all 4 ML tasks with calibration & SHAP."""
    payload = {
        "subject": subject,
        "scenario": scenario,
        "model_type": "ml",
        "top_n": 5,
        "student": sample_student_payload(include_grades=(scenario == "late")),
    }
    resp = client.post("/risk-assessment", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    assert body["subject"] == subject
    assert body["scenario"] == scenario
    assert body["model_family"] == "ml"
    assert body["pass_threshold"] == 10.0
    assert body["calibration_available"] is True
    assert body["prediction_interval"] is not None
    iv = body["prediction_interval"]
    assert 0.0 <= iv["lower_bound"] <= body["predicted_grade"] <= iv["upper_bound"] <= 20.0
    assert iv["target_coverage"] == 0.8
    assert iv["calibration_sample_size"] in (39, 65)
    assert body["risk_category"] in {"Low", "Medium", "High"}
    assert body["shap_available"] is True
    assert len(body["top_contributing_factors"]) == 5
    assert len(body["recommended_actions"]) >= 1
    assert len(body["limitations"]) >= 1
    assert "not a guaranteed academic outcome" in body["disclaimer"]


def test_risk_classification_rules_low_medium_high(client):
    """Verify Low, Medium, and High risk boundaries on Portuguese Late (q_hat=1.20)."""
    # High-achieving -> >= 14 -> lower >= 12.8 >= 10 -> Low
    low_student = sample_student_payload(include_grades=True)
    low_student["G1"], low_student["G2"] = 16, 17
    r_low = client.post(
        "/risk-assessment",
        json={"subject": "Portuguese", "scenario": "late", "student": low_student},
    )
    assert r_low.status_code == 200
    assert r_low.json()["risk_category"] == "Low"

    # Borderline -> ~10.6 -> passes >= 10, lower < 10 -> Medium
    med_student = sample_student_payload(include_grades=True)
    med_student["G1"], med_student["G2"] = 10, 10
    r_med = client.post(
        "/risk-assessment",
        json={"subject": "Portuguese", "scenario": "late", "student": med_student},
    )
    assert r_med.status_code == 200
    assert r_med.json()["predicted_grade"] >= 10.0
    assert r_med.json()["prediction_interval"]["lower_bound"] < 10.0
    assert r_med.json()["risk_category"] == "Medium"

    # At-risk -> < 10 -> High
    high_student = sample_student_payload(include_grades=True)
    high_student["G1"], high_student["G2"] = 6, 6
    high_student["failures"] = 2
    r_high = client.post(
        "/risk-assessment",
        json={"subject": "Portuguese", "scenario": "late", "student": high_student},
    )
    assert r_high.status_code == 200
    assert r_high.json()["predicted_grade"] < 10.0
    assert r_high.json()["risk_category"] == "High"


def test_risk_assessment_calibration_unavailable_never_fabricates_interval(tmp_path):
    """Missing calibration artifact must omit interval and explicitly report limitation."""
    ms = ModelService()
    ms.load_all()
    ss = ShapService()
    rs = RiskService(calibration_path=tmp_path / "missing_cal.json")

    student = StudentFeatures(**sample_student_payload(include_grades=True))
    res = rs.assess_risk(ms, ss, "Portuguese", "late", student, model_type="ml")

    assert res.calibration_available is False
    assert res.prediction_interval is None
    assert res.threshold_comparison.interval_crosses_threshold is None
    assert any("calibration artifact is missing" in lim.lower() for lim in res.limitations)


def test_risk_assessment_shap_unavailable_never_fabricates_factors(monkeypatch):
    """If SHAP fails, risk assessment succeeds with empty top_contributing_factors."""
    ms = ModelService()
    ms.load_all()
    ss = ShapService()
    rs = RiskService()

    def broken_explain(*args, **kwargs):
        raise ShapUnavailableError("SHAP missing")

    monkeypatch.setattr(ss, "explain", broken_explain)
    student = StudentFeatures(**sample_student_payload(include_grades=True))
    res = rs.assess_risk(ms, ss, "Mathematics", "late", student, model_type="ml")

    assert res.shap_available is False
    assert res.top_contributing_factors == []
    assert any("SHAP contributing factors unavailable" in lim for lim in res.limitations)


def test_risk_assessment_validation_and_keras_disabled(client, monkeypatch):
    """Invalid inputs return HTTP 422 and Keras request while disabled returns HTTP 400."""
    # Missing G1/G2 on late scenario -> 422
    bad_late = client.post(
        "/risk-assessment",
        json={
            "subject": "Mathematics",
            "scenario": "late",
            "student": sample_student_payload(include_grades=False),
        },
    )
    assert bad_late.status_code == 422

    # Keras disabled -> 400
    monkeypatch.setenv("ENABLE_KERAS_MODELS", "false")
    bad_keras = client.post(
        "/risk-assessment",
        json={
            "subject": "Mathematics",
            "scenario": "late",
            "model_type": "keras",
            "student": sample_student_payload(include_grades=True),
        },
    )
    assert bad_keras.status_code == 400
    assert "ENABLE_KERAS_MODELS=false" in bad_keras.json()["detail"]
