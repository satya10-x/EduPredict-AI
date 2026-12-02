"""Automated pytest suite for the What-If Simulator (POST /simulate)."""

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.model_service import ModelService
from backend.services.simulation_service import SimulationService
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
def test_simulate_all_four_ml_tasks(client, subject, scenario):
    """Verify POST /simulate works across all 4 classical ML tasks and preserves unmodified fields."""
    student = sample_student_payload(include_grades=(scenario == "late"))
    modified = {"studytime": 4, "absences": 0}
    if scenario == "late":
        modified["G2"] = 18

    payload = {
        "subject": subject,
        "scenario": scenario,
        "model_type": "ml",
        "student": student,
        "modified_features": modified,
    }
    resp = client.post("/simulate", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    # Cross-check against direct /predict calls to guarantee identical model pipeline & values
    baseline_pred = client.post(
        "/predict",
        json={"subject": subject, "scenario": scenario, "model_type": "ml", "student": student},
    ).json()
    modified_student = {**student, **modified}
    scenario_pred = client.post(
        "/predict",
        json={
            "subject": subject,
            "scenario": scenario,
            "model_type": "ml",
            "student": modified_student,
        },
    ).json()

    assert body["subject"] == subject
    assert body["scenario"] == scenario
    assert body["model_family"] == "ml"
    assert (
        body["model_name"]
        == baseline_pred["prediction"]["model_name"]
        == scenario_pred["prediction"]["model_name"]
    )
    assert body["baseline_raw_prediction"] == pytest.approx(
        baseline_pred["prediction"]["raw_prediction"], abs=1e-6
    )
    assert body["scenario_raw_prediction"] == pytest.approx(
        scenario_pred["prediction"]["raw_prediction"], abs=1e-6
    )
    assert body["baseline_predicted_grade"] == baseline_pred["prediction"]["predicted_grade"]
    assert body["scenario_predicted_grade"] == scenario_pred["prediction"]["predicted_grade"]
    assert body["prediction_difference_raw"] == pytest.approx(
        body["scenario_raw_prediction"] - body["baseline_raw_prediction"], abs=1e-4
    )
    assert body["prediction_difference_grade"] == pytest.approx(
        body["scenario_predicted_grade"] - body["baseline_predicted_grade"], abs=1e-4
    )
    changed_names = [item["feature"] for item in body["changed_features"]]
    assert "studytime" in changed_names
    assert "absences" in changed_names
    if scenario == "late":
        assert "G2" in changed_names
    else:
        assert "G1" not in body["supported_features"]
        assert "G2" not in body["supported_features"]
    assert "Hypothetical model simulation only" in body["disclaimer"]
    assert "not guaranteed or causal" in body["disclaimer"]


def test_simulate_identical_inputs_zero_difference(client):
    """Empty or identical modified_features produce zero prediction delta and no changes."""
    student = sample_student_payload(include_grades=True)

    for modified in ({}, {"studytime": student["studytime"], "absences": student["absences"]}):
        resp = client.post(
            "/simulate",
            json={
                "subject": "Mathematics",
                "scenario": "late",
                "model_type": "ml",
                "student": student,
                "modified_features": modified,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["baseline_raw_prediction"] == body["scenario_raw_prediction"]
        assert body["baseline_predicted_grade"] == body["scenario_predicted_grade"]
        assert body["prediction_difference_raw"] == 0.0
        assert body["prediction_difference_grade"] == 0
        assert body["changed_features"] == []


@pytest.mark.parametrize(
    "bad_modified",
    [
        {"studytime": 10},
        {"absences": -1},
        {"G1": 25},
        {"schoolsup": "maybe"},
    ],
)
def test_simulate_rejects_invalid_feature_ranges(client, bad_modified):
    """Dataset bounds from StudentFeatures reject out-of-range simulation values."""
    resp = client.post(
        "/simulate",
        json={
            "subject": "Mathematics",
            "scenario": "late",
            "model_type": "ml",
            "student": sample_student_payload(include_grades=True),
            "modified_features": bad_modified,
        },
    )
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "scenario,unsupported",
    [
        ("early", {"G1": 15}),
        ("early", {"G2": 16}),
        ("late", {"G3": 18}),
        ("late", {"age": 19}),
        ("late", {"unknown_feature": 3}),
    ],
)
def test_simulate_rejects_unsupported_features(client, scenario, unsupported):
    """Only scenario-appropriate allowed features may be modified."""
    resp = client.post(
        "/simulate",
        json={
            "subject": "Portuguese",
            "scenario": scenario,
            "model_type": "ml",
            "student": sample_student_payload(include_grades=(scenario == "late")),
            "modified_features": unsupported,
        },
    )
    assert resp.status_code == 422


def test_simulate_rejects_missing_or_none_values(client):
    """Null, boolean-as-int, and missing late-scenario G1/G2 inputs fail validation cleanly."""
    for bad_mod in ({"studytime": None}, {"studytime": True}):
        resp = client.post(
            "/simulate",
            json={
                "subject": "Mathematics",
                "scenario": "early",
                "model_type": "ml",
                "student": sample_student_payload(include_grades=False),
                "modified_features": bad_mod,
            },
        )
        assert resp.status_code == 422

    # Late scenario requires G1 and G2 on student
    resp_missing_grades = client.post(
        "/simulate",
        json={
            "subject": "Mathematics",
            "scenario": "late",
            "model_type": "ml",
            "student": sample_student_payload(include_grades=False),
            "modified_features": {"studytime": 3},
        },
    )
    assert resp_missing_grades.status_code == 422


def test_simulate_baseline_and_scenario_model_consistency(monkeypatch):
    """When Keras is enabled or disabled, both baseline and scenario respect the exact requested model."""
    monkeypatch.setenv("ENABLE_KERAS_MODELS", "true")
    with TestClient(app) as local_client:
        resp_keras = local_client.post(
            "/simulate",
            json={
                "subject": "Mathematics",
                "scenario": "late",
                "model_type": "keras",
                "student": sample_student_payload(include_grades=True),
                "modified_features": {"studytime": 4, "G2": 17},
            },
        )
        assert resp_keras.status_code == 200
        body = resp_keras.json()
        assert body["model_family"] == "keras"
        assert body["model_name"] == "Keras Sequential NN"

    monkeypatch.setenv("ENABLE_KERAS_MODELS", "false")
    app.state.model_service = ModelService()
    app.state.simulation_service = SimulationService()
    with TestClient(app) as ml_only_client:
        resp_disabled = ml_only_client.post(
            "/simulate",
            json={
                "subject": "Mathematics",
                "scenario": "late",
                "model_type": "keras",
                "student": sample_student_payload(include_grades=True),
                "modified_features": {"studytime": 4},
            },
        )
        assert resp_disabled.status_code == 400
        assert "disabled" in resp_disabled.json()["detail"].lower()
