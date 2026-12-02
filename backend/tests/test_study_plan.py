"""Automated pytest suite for Personalized Gemini Study Planner (POST /study-plan)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

from backend.main import app
from backend.services.gemini_service import GeminiService
from backend.services.study_plan_service import StudyPlanService
from backend.tests.test_api import sample_student_payload


def make_valid_generated_plan(num_days: int) -> dict:
    """Construct a valid structured GeneratedStudyPlan JSON payload for tests."""
    num_weeks = 1 if num_days == 7 else 4
    weekly_goals = [
        {
            "week_number": w,
            "goal_title": f"Week {w} Core Mastery",
            "measurable_target": f"Complete 100% of Week {w} practice sets at >= 80% accuracy.",
            "focus_areas": ["Algebra fundamentals", "Timed problem sets"],
        }
        for w in range(1, num_weeks + 1)
    ]
    days = [
        {
            "day_number": d,
            "topic": f"Mathematics Focus Topic Day {d}",
            "learning_objectives": [
                f"Review core concepts for unit {d}",
                "Apply formulas to exam-style questions",
            ],
            "tasks": [
                f"Read summary notes for Day {d}",
                f"Solve 5 targeted exercises for Day {d}",
            ],
            "estimated_study_duration_minutes": 60,
            "practice_activity": f"Timed 20-minute worksheet #{d}",
            "revision_activity": f"10-minute active recall flashcards for Day {d}",
        }
        for d in range(1, num_days + 1)
    ]
    return {
        "summary": f"Structured {num_days}-day Mathematics improvement plan built around 60 min/day.",
        "weekly_goals": weekly_goals,
        "days": days,
    }


@pytest.fixture(autouse=True)
def fast_retry_service():
    """Keep StudyPlanService retries fast during unit/API tests and restore afterward."""
    original = app.state.study_plan_service
    app.state.study_plan_service = StudyPlanService(
        gemini_service=app.state.gemini_service,
        timeout_seconds=10.0,
        max_retries=2,
        retry_delay_seconds=0.0,
    )
    yield
    app.state.study_plan_service = original


@pytest.mark.parametrize("duration_days", [7, 30])
def test_study_plan_7_and_30_days_success_with_full_context(monkeypatch, duration_days):
    """POST /study-plan supports both 7-day and 30-day plans with SHAP, risk, and rec context."""
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-valid-study-plan-key")
    captured_prompts: list[str] = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            captured_prompts.append(contents)
            return SimpleNamespace(text=json.dumps(make_valid_generated_plan(duration_days)))

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("backend.services.gemini_service.genai.Client", FakeClient)

    payload = {
        "subject": "Mathematics",
        "scenario": "late",
        "predicted_grade": 11.45,
        "raw_prediction": 11.4512,
        "model_name": "Random Forest Regressor",
        "plan_duration_days": duration_days,
        "daily_study_minutes": 60,
        "student": sample_student_payload(include_grades=True),
        "shap_context": {
            "model_name": "Random Forest Regressor",
            "explainer_type": "TreeExplainer",
            "top_positive_features": [
                {
                    "feature": "G2",
                    "feature_value": 12,
                    "shap_value": 1.35,
                    "abs_impact": 1.35,
                    "direction": "positive",
                }
            ],
            "top_negative_features": [
                {
                    "feature": "absences",
                    "feature_value": 4,
                    "shap_value": -0.62,
                    "abs_impact": 0.62,
                    "direction": "negative",
                }
            ],
            "explanation_summary": "G2 pushes prediction up; absences pull prediction down.",
        },
        "risk_context": {
            "risk_category": "Medium",
            "pass_threshold": 10.0,
            "explanation": "Prediction interval crosses pass threshold.",
            "recommended_actions": ["Reduce absences and consolidate G2 topics."],
        },
        "recommendation_context": {
            "summary": "Maintain steady practice.",
            "strengths": ["Consistent attendance trend"],
            "risk_factors": ["Margin near threshold"],
            "weekly_study_plan": ["Review algebra daily"],
            "action_items": ["Attend office hours"],
        },
    }

    with TestClient(app) as client:
        resp = client.post("/study-plan", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["gemini_status"] == "success"
    assert body["plan_duration_days"] == duration_days
    assert body["daily_study_minutes"] == 60

    # Numerical predictions and diagnostics remain strictly unaltered
    findings = body["model_findings"]
    assert findings["predicted_grade"] == 11.45
    assert findings["raw_prediction"] == pytest.approx(11.4512, abs=1e-4)
    assert findings["passed"] is True
    assert findings["risk_category"] == "Medium"
    assert findings["shap_available"] is True
    assert findings["risk_available"] is True
    assert findings["recommendation_context_used"] is True
    assert "AI-generated suggestions" in body["ai_generated_notice"]

    plan = body["study_plan"]
    assert plan is not None
    assert len(plan["days"]) == duration_days
    assert [d["day_number"] for d in plan["days"]] == list(range(1, duration_days + 1))
    assert len(plan["weekly_goals"]) >= 1
    assert "absences" in captured_prompts[0]
    assert "Medium" in captured_prompts[0]


def test_study_plan_without_shap_risk_or_student_context(monkeypatch):
    """POST /study-plan works cleanly when optional SHAP, risk, recommendation, and student fields are omitted."""
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-valid-study-plan-key")

    class FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=json.dumps(make_valid_generated_plan(7)))

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("backend.services.gemini_service.genai.Client", FakeClient)

    with TestClient(app) as client:
        resp = client.post(
            "/study-plan",
            json={
                "subject": "Portuguese",
                "scenario": "early",
                "predicted_grade": 8.5,
                "plan_duration_days": 7,
                "daily_study_minutes": 45,
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["gemini_status"] == "success"
    assert body["model_findings"]["predicted_grade"] == 8.5
    assert body["model_findings"]["passed"] is False
    assert body["model_findings"]["shap_available"] is False
    assert body["model_findings"]["risk_available"] is False
    assert body["model_findings"]["recommendation_context_used"] is False
    assert len(body["study_plan"]["days"]) == 7


@pytest.mark.parametrize(
    "bad_response_text",
    [
        "NOT_VALID_JSON",
        json.dumps({"summary": "Missing days list"}),
        json.dumps(make_valid_generated_plan(7) | {"days": make_valid_generated_plan(7)["days"][:3]}),
        json.dumps(
            make_valid_generated_plan(7)
            | {
                "days": [
                    {**d, "day_number": 1}
                    for d in make_valid_generated_plan(7)["days"]
                ]
            }
        ),
    ],
)
def test_study_plan_invalid_gemini_output_fails_without_fabrication(monkeypatch, bad_response_text):
    """Malformed JSON or incomplete/misnumbered Gemini plans trigger retries and return error without fabrication."""
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-valid-study-plan-key")
    call_count = {"n": 0}

    class FakeModels:
        def generate_content(self, model, contents, config):
            call_count["n"] += 1
            return SimpleNamespace(text=bad_response_text)

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("backend.services.gemini_service.genai.Client", FakeClient)

    with TestClient(app) as client:
        resp = client.post(
            "/study-plan",
            json={
                "subject": "Mathematics",
                "scenario": "early",
                "predicted_grade": 9.2,
                "plan_duration_days": 7,
                "daily_study_minutes": 60,
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert call_count["n"] == 3  # 1 initial + 2 retries
    assert body["gemini_status"] == "error"
    assert body["study_plan"] is None
    assert body["model_findings"]["predicted_grade"] == 9.2
    assert "No fabricated plan" in body["message"] or "invalid" in body["message"].lower()


def test_study_plan_timeout_and_transient_retry_recovery(monkeypatch):
    """Transient timeouts/503s retry up to max_retries; persistent timeout returns safe error without leaking key."""
    secret_key = "secret-gemini-timeout-key-999"
    monkeypatch.setenv("GEMINI_API_KEY", secret_key)

    # 1. Transient timeout on first attempt, valid response on second attempt
    attempts = {"count": 0}

    class RecoveringModels:
        def generate_content(self, model, contents, config):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise httpx.ReadTimeout(f"Read timed out with key={secret_key}")
            return SimpleNamespace(text=json.dumps(make_valid_generated_plan(7)))

    class RecoveringClient:
        def __init__(self, api_key: str):
            self.models = RecoveringModels()

    monkeypatch.setattr("backend.services.gemini_service.genai.Client", RecoveringClient)
    with TestClient(app) as client:
        ok_resp = client.post(
            "/study-plan",
            json={
                "subject": "Mathematics",
                "scenario": "early",
                "predicted_grade": 12.0,
                "plan_duration_days": 7,
                "daily_study_minutes": 60,
            },
        )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["gemini_status"] == "success"
    assert attempts["count"] == 2

    # 2. Persistent timeout exhausts retries and returns sanitized error
    class AlwaysTimeoutModels:
        def generate_content(self, model, contents, config):
            raise TimeoutError(f"Timed out calling Gemini using {secret_key}")

    class AlwaysTimeoutClient:
        def __init__(self, api_key: str):
            self.models = AlwaysTimeoutModels()

    monkeypatch.setattr("backend.services.gemini_service.genai.Client", AlwaysTimeoutClient)
    with TestClient(app) as client:
        timeout_resp = client.post(
            "/study-plan",
            json={
                "subject": "Mathematics",
                "scenario": "early",
                "predicted_grade": 12.0,
                "plan_duration_days": 30,
                "daily_study_minutes": 90,
            },
        )
    assert timeout_resp.status_code == 200
    body = timeout_resp.json()
    assert body["gemini_status"] == "error"
    assert body["study_plan"] is None
    assert "timed out" in body["message"].lower()
    assert secret_key not in timeout_resp.text


def test_study_plan_api_error_and_unavailable_key(monkeypatch):
    """Non-retryable 401/403 API error does not retry needlessly, and missing key returns unavailable."""
    secret_key = "secret-api-error-key-777"
    monkeypatch.setenv("GEMINI_API_KEY", secret_key)
    call_count = {"n": 0}

    class AuthErrorModels:
        def generate_content(self, model, contents, config):
            call_count["n"] += 1
            raise genai_errors.APIError(
                403,
                {"error": {"code": 403, "message": f"Denied {secret_key}", "status": "PERMISSION_DENIED"}},
            )

    class AuthErrorClient:
        def __init__(self, api_key: str):
            self.models = AuthErrorModels()

    monkeypatch.setattr("backend.services.gemini_service.genai.Client", AuthErrorClient)
    with TestClient(app) as client:
        err_resp = client.post(
            "/study-plan",
            json={
                "subject": "Portuguese",
                "scenario": "early",
                "predicted_grade": 13.0,
                "plan_duration_days": 7,
                "daily_study_minutes": 60,
            },
        )
    assert err_resp.status_code == 200
    err_body = err_resp.json()
    assert call_count["n"] == 1
    assert err_body["gemini_status"] == "error"
    assert err_body["study_plan"] is None
    assert "403" in err_body["message"]
    assert secret_key not in err_resp.text

    # Missing API key returns unavailable without fabricating any plan
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    # Use a fresh StudyPlanService with a fresh GeminiService pointing away from local .env if present
    isolated_gemini = GeminiService(project_root=app.state.gemini_service.project_root / "nonexistent_dir")
    app.state.study_plan_service = StudyPlanService(
        gemini_service=isolated_gemini,
        retry_delay_seconds=0.0,
    )
    with TestClient(app) as client:
        unavail_resp = client.post(
            "/study-plan",
            json={
                "subject": "Portuguese",
                "scenario": "early",
                "predicted_grade": 13.0,
                "plan_duration_days": 7,
                "daily_study_minutes": 60,
            },
        )
    assert unavail_resp.status_code == 200
    unavail_body = unavail_resp.json()
    assert unavail_body["gemini_status"] == "unavailable"
    assert unavail_body["study_plan"] is None
    assert unavail_body["model_findings"]["predicted_grade"] == 13.0


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"subject": "Mathematics", "scenario": "early", "predicted_grade": 10.0, "plan_duration_days": 14, "daily_study_minutes": 60},
        {"subject": "Mathematics", "scenario": "early", "predicted_grade": 10.0, "plan_duration_days": 7, "daily_study_minutes": 5},
        {"subject": "Mathematics", "scenario": "early", "predicted_grade": 25.0, "plan_duration_days": 7, "daily_study_minutes": 60},
        {"subject": "History", "scenario": "early", "predicted_grade": 10.0, "plan_duration_days": 7, "daily_study_minutes": 60},
        {
            "subject": "Mathematics",
            "scenario": "late",
            "predicted_grade": 10.0,
            "plan_duration_days": 7,
            "daily_study_minutes": 60,
            "student": sample_student_payload(include_grades=False),
        },
    ],
)
def test_study_plan_malformed_requests_return_422(bad_payload):
    """Invalid duration, study time, grade range, subject, or late-mode missing G1/G2 return HTTP 422."""
    with TestClient(app) as client:
        resp = client.post("/study-plan", json=bad_payload)
    assert resp.status_code == 422
