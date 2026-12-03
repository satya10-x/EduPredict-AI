"""Automated pytest suite for SHAP Explainable AI endpoint and service."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.tests.test_api import sample_student_payload


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "subject,scenario,expected_model,expected_explainer,expected_feat_count",
    [
        ("Mathematics", "early", "Random Forest Regressor", "TreeExplainer", 30),
        ("Mathematics", "late", "Random Forest Regressor", "TreeExplainer", 32),
        ("Portuguese", "early", "Random Forest Regressor", "TreeExplainer", 30),
        ("Portuguese", "late", "Linear Regression", "LinearExplainer", 32),
    ],
)
def test_explain_all_four_ml_tasks_and_additivity(
    client, subject, scenario, expected_model, expected_explainer, expected_feat_count
):
    """Verify /explain matches /predict model output and satisfies SHAP additivity."""
    include_grades = scenario == "late"
    student = sample_student_payload(include_grades=include_grades)

    pred_resp = client.post(
        "/predict",
        json={"subject": subject, "scenario": scenario, "model_type": "ml", "student": student},
    )
    assert pred_resp.status_code == 200
    pred_raw = pred_resp.json()["prediction"]["raw_prediction"]

    exp_resp = client.post(
        "/explain",
        json={"subject": subject, "scenario": scenario, "model_type": "ml", "top_n": 5, "student": student},
    )
    assert exp_resp.status_code == 200
    body = exp_resp.json()

    assert body["model_family"] == "ml"
    assert body["model_name"] == expected_model
    assert body["explainer_type"] == expected_explainer
    assert len(body["feature_contributions"]) == expected_feat_count
    assert body["predicted_value"] == pytest.approx(pred_raw, abs=1e-3)

    # Verify additive SHAP consistency: base_value + sum(contributions) == predicted_value
    shap_sum = sum(item["shap_value"] for item in body["feature_contributions"])
    assert (body["base_value"] + shap_sum) == pytest.approx(body["predicted_value"], abs=0.02)

    assert len(body["top_positive_features"]) <= 5
    assert len(body["top_negative_features"]) <= 5
    assert expected_model in body["explanation_summary"]


def test_explain_does_not_reuse_cached_explanations_across_students(client):
    """Different student inputs must produce distinct SHAP explanations."""
    student_high = sample_student_payload(include_grades=True)
    student_low = sample_student_payload(include_grades=True)
    student_low["G1"] = 5
    student_low["G2"] = 5
    student_low["failures"] = 3
    student_low["absences"] = 22

    r_high = client.post(
        "/explain",
        json={"subject": "Mathematics", "scenario": "late", "model_type": "ml", "student": student_high},
    )
    r_low = client.post(
        "/explain",
        json={"subject": "Mathematics", "scenario": "late", "model_type": "ml", "student": student_low},
    )
    assert r_high.status_code == 200 and r_low.status_code == 200
    assert r_high.json()["predicted_value"] > r_low.json()["predicted_value"]
    assert r_high.json()["feature_contributions"] != r_low.json()["feature_contributions"]


def test_explain_keras_when_enabled_and_disabled(client, monkeypatch):
    """Verify Keras explanation works when enabled and returns controlled 400 when disabled."""
    student = sample_student_payload(include_grades=True)

    # Enabled mode
    monkeypatch.setenv("ENABLE_KERAS_MODELS", "true")
    pred_keras = client.post(
        "/predict",
        json={"subject": "Mathematics", "scenario": "late", "model_type": "keras", "student": student},
    )
    assert pred_keras.status_code == 200
    keras_raw = pred_keras.json()["prediction"]["raw_prediction"]

    exp_keras = client.post(
        "/explain",
        json={"subject": "Mathematics", "scenario": "late", "model_type": "keras", "student": student},
    )
    assert exp_keras.status_code == 200
    k_body = exp_keras.json()
    assert k_body["model_family"] == "keras"
    assert k_body["model_name"] == "Keras Sequential NN"
    assert k_body["explainer_type"] == "KernelExplainer"
    assert k_body["predicted_value"] == pytest.approx(keras_raw, abs=1e-3)
    shap_sum = sum(c["shap_value"] for c in k_body["feature_contributions"])
    assert (k_body["base_value"] + shap_sum) == pytest.approx(k_body["predicted_value"], abs=0.05)

    # Disabled mode: ML works, Keras returns HTTP 400 (never silently falls back to ML)
    monkeypatch.setenv("ENABLE_KERAS_MODELS", "false")
    assert (
        client.post(
            "/explain",
            json={"subject": "Mathematics", "scenario": "late", "model_type": "ml", "student": student},
        ).status_code
        == 200
    )
    disabled_resp = client.post(
        "/explain",
        json={"subject": "Mathematics", "scenario": "late", "model_type": "keras", "student": student},
    )
    assert disabled_resp.status_code == 400
    assert "ENABLE_KERAS_MODELS=false" in disabled_resp.json()["detail"]


def test_explain_ml_does_not_import_tensorflow():
    """Explaining all 4 ML models with ENABLE_KERAS_MODELS=false must never import TensorFlow."""
    script = """
import os, sys
os.environ["ENABLE_KERAS_MODELS"] = "false"
from fastapi.testclient import TestClient
from backend.main import app
from backend.tests.test_api import sample_student_payload

with TestClient(app) as client:
    for subj, scen in [("Mathematics", "early"), ("Mathematics", "late"), ("Portuguese", "early"), ("Portuguese", "late")]:
        r = client.post("/explain", json={"subject": subj, "scenario": scen, "model_type": "ml", "student": sample_student_payload(scen == "late")})
        assert r.status_code == 200

assert "tensorflow" not in sys.modules
assert "keras" not in sys.modules
print("SHAP_ML_NO_TF_OK")
"""
    env = os.environ.copy()
    env["ENABLE_KERAS_MODELS"] = "false"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parent.parent.parent),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SHAP_ML_NO_TF_OK" in proc.stdout


def test_explain_graceful_errors_when_shap_missing_or_fails(client, monkeypatch):
    """Missing SHAP library returns HTTP 503 and runtime failure returns HTTP 500 cleanly."""
    from backend.services.shap_service import ShapExplanationError, ShapUnavailableError

    student = sample_student_payload(include_grades=False)

    def raise_unavailable(*args, **kwargs):
        raise ShapUnavailableError("SHAP library is not installed on the server.")

    monkeypatch.setattr(app.state.shap_service, "explain", raise_unavailable)
    r503 = client.post(
        "/explain",
        json={"subject": "Mathematics", "scenario": "early", "model_type": "ml", "student": student},
    )
    assert r503.status_code == 503
    assert "SHAP library" in r503.json()["detail"]

    def raise_failed(*args, **kwargs):
        raise ShapExplanationError("Simulated SHAP failure")

    monkeypatch.setattr(app.state.shap_service, "explain", raise_failed)
    r500 = client.post(
        "/explain",
        json={"subject": "Mathematics", "scenario": "early", "model_type": "ml", "student": student},
    )
    assert r500.status_code == 500
    assert "Simulated SHAP failure" in r500.json()["detail"]


def test_shap_missing_background_fails_explicitly_without_zero_fallback(tmp_path):
    """Missing versioned background artifact must raise ShapBackgroundError (no zero-vector fallback)."""
    from backend.schemas import StudentFeatures
    from backend.services.model_service import ModelService
    from backend.services.shap_service import ShapBackgroundError, ShapService

    ms = ModelService()
    ms.load_all()
    missing_bg = tmp_path / "does_not_exist.json"
    shap_svc = ShapService(background_path=missing_bg)
    student = StudentFeatures(**sample_student_payload(include_grades=True))

    with pytest.raises(ShapBackgroundError):
        shap_svc.explain(ms, "Portuguese", "late", student, model_type="ml")


def test_shap_bounded_explainer_cache_eviction():
    """Bounded LRU cache must never exceed max_explainers across all 4 ML tasks."""
    from backend.schemas import StudentFeatures
    from backend.services.model_service import ModelService
    from backend.services.shap_service import ShapService

    ms = ModelService()
    ms.load_all()
    shap_svc = ShapService(max_explainers=2)

    for subj, scen in [
        ("Mathematics", "early"),
        ("Mathematics", "late"),
        ("Portuguese", "early"),
        ("Portuguese", "late"),
    ]:
        student = StudentFeatures(**sample_student_payload(include_grades=(scen == "late")))
        shap_svc.explain(ms, subj, scen, student, model_type="ml")
        assert len(shap_svc._explainers) <= 2

    assert list(shap_svc._explainers.keys()) == [
        ("Portuguese", "early", "ml"),
        ("Portuguese", "late", "ml"),
    ]


def test_shap_works_without_matplotlib_in_render_ml_only():
    """Ensure SHAP ML explanations work when matplotlib is not installed."""
    script = """
import sys
class NoMpl:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == "matplotlib":
            raise ImportError("matplotlib excluded on Render ML-only")
sys.meta_path.insert(0, NoMpl())

from backend.schemas import StudentFeatures
from backend.services.model_service import ModelService
from backend.services.shap_service import ShapService
from backend.tests.test_api import sample_student_payload

ms = ModelService()
ms.load_all()
ss = ShapService()
for subj, scen in [("Mathematics", "early"), ("Mathematics", "late"), ("Portuguese", "early"), ("Portuguese", "late")]:
    st_obj = StudentFeatures(**sample_student_payload(scen == "late"))
    res = ss.explain(ms, subj, scen, st_obj, model_type="ml")
    assert res.predicted_value is not None
print("NO_MATPLOTLIB_SHAP_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parent.parent.parent),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "NO_MATPLOTLIB_SHAP_OK" in proc.stdout
