"""Automated Streamlit frontend tests using AppTest and FastAPI TestClient."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.main import app as fastapi_app

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _bridge_requests_to_test_client(monkeypatch):
    """Route frontend requests.request calls through an in-process FastAPI TestClient."""
    client = TestClient(fastapi_app)
    client.__enter__()

    def fake_request(method: str, url: str, json=None, timeout=15, headers=None):
        path = "/" + url.split("://", 1)[1].split("/", 1)[1] if "://" in url else url
        resp = client.request(method=method, url=path, json=json, headers=headers)
        return SimpleNamespace(
            ok=resp.is_success,
            status_code=resp.status_code,
            text=resp.text,
            json=resp.json,
        )

    monkeypatch.setattr("frontend.api_client.requests.request", fake_request)
    return client


def test_overview_page_when_backend_offline(monkeypatch):
    """Overview page displays Backend Offline status cleanly without crashing."""
    import requests as real_requests

    def offline_request(*args, **kwargs):
        raise real_requests.exceptions.ConnectionError("Connection refused")

    monkeypatch.setattr("frontend.api_client.requests.request", offline_request)

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    assert any("Backend Offline" in err.value for err in at.error)


def test_full_frontend_flow_with_fastapi_backend(monkeypatch):
    """Verify Overview, Student Prediction (all 4 scenarios), Recommendations, and Model Comparison."""
    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()
        assert not at.exception
        assert any("Backend Online" in s.value for s in at.sidebar.success)

        # 1. Navigate to Student Prediction
        at.sidebar.radio[0].set_value("Student Prediction").run()
        assert not at.exception

        # Test all 4 (subject, scenario) combinations through the live FastAPI /predict endpoint
        for subj in ["Mathematics", "Portuguese"]:
            for scen_label in [
                "early — Before term grades (excludes G1 & G2)",
                "late — Mid-year prediction (requires G1 & G2)",
            ]:
                at.selectbox[1].set_value(subj).run()
                at.selectbox[2].set_value(scen_label).run()
                at.selectbox[3].set_value("both — Compare ML vs Keras Side-by-Side").run()
                at.button[1].click().run()  # Form submit button ('Predict Final Grade (G3)')
                assert not at.exception
                assert at.session_state["latest_prediction"] is not None
                pred = at.session_state["latest_prediction"]
                assert pred["subject"] == subj
                assert "ml" in pred["comparison"] and "keras" in pred["comparison"]

        # Trigger SHAP Explainable AI button for the active prediction
        at.button[2].click().run()  # 'Explain This Prediction (SHAP)'
        assert not at.exception
        assert at.session_state["latest_explanation"] is not None
        assert at.session_state["latest_explanation"]["model_name"] == "Linear Regression"

        # Trigger Student Risk Assessment button for the active prediction
        at.button[3].click().run()  # 'Run Student Risk Assessment'
        assert not at.exception
        assert at.session_state["latest_risk"] is not None
        assert at.session_state["latest_risk"]["risk_category"] in {"Low", "Medium", "High"}

        # Trigger What-If Simulator form submit button for the active prediction
        at.button[4].click().run()  # 'Run What-If Simulation'
        assert not at.exception
        assert at.session_state["latest_simulation"] is not None
        assert at.session_state["latest_simulation"]["model_name"] == "Linear Regression"
        assert at.session_state["latest_simulation"]["prediction_difference_raw"] == 0.0

        # 2. Navigate to AI Study Recommendations and call /recommendations
        at.sidebar.radio[0].set_value("AI Study Recommendations").run()
        assert not at.exception
        at.button[0].click().run()  # 'Generate AI Study Plan'
        assert not at.exception
        assert at.session_state["latest_recommendation"] is not None
        assert at.session_state["latest_recommendation"]["prediction_result"] is not None

        # 3. Navigate to Model Comparison and verify /models + live Actual vs Predicted button
        at.sidebar.radio[0].set_value("Model Comparison").run()
        assert not at.exception
        at.button[0].click().run()  # 'Run Live Actual vs Predicted Evaluation'
        assert not at.exception
        assert len(at.session_state["live_actual_vs_pred"]) >= 1
    finally:
        client.__exit__(None, None, None)


def test_backend_url_resolution_env_and_secrets(monkeypatch):
    """Verify BACKEND_URL resolves from env, st.secrets, or localhost fallback."""
    from frontend.api_client import LOCAL_FALLBACK_URL, get_default_backend_url

    monkeypatch.delenv("BACKEND_URL", raising=False)
    monkeypatch.setattr("frontend.api_client.st.secrets", {"BACKEND_URL": "https://edupredict-ai-vfnx.onrender.com/"})
    assert get_default_backend_url() == "https://edupredict-ai-vfnx.onrender.com"

    monkeypatch.setenv("BACKEND_URL", "http://127.0.0.1:9000/")
    assert get_default_backend_url() == "http://127.0.0.1:9000"

    monkeypatch.delenv("BACKEND_URL", raising=False)
    monkeypatch.setattr("frontend.api_client.st.secrets", {})
    assert get_default_backend_url() == LOCAL_FALLBACK_URL


def test_cold_start_timeout_and_gateway_errors(monkeypatch):
    """Render cold-start timeouts and 502/503 HTML errors produce understandable messages."""
    import requests as real_requests
    from frontend.api_client import check_health, predict_grade

    def timeout_request(*args, **kwargs):
        raise real_requests.exceptions.Timeout("Read timed out")

    monkeypatch.setattr("frontend.api_client.requests.request", timeout_request)
    res_timeout = predict_grade({"dummy": 1}, base_url="https://edupredict-ai-vfnx.onrender.com")
    assert not res_timeout.ok
    assert "Render Free Tier" in res_timeout.error

    def gateway_503(*args, **kwargs):
        return SimpleNamespace(
            ok=False,
            status_code=503,
            text="<html>Service Unavailable</html>",
            json=lambda: (_ for _ in ()).throw(ValueError("not json")),
        )

    monkeypatch.setattr("frontend.api_client.requests.request", gateway_503)
    res_503 = check_health(base_url="https://edupredict-ai-vfnx.onrender.com")
    assert not res_503.ok
    assert "HTTP 503" in res_503.error
    assert "waking up from sleep" in res_503.error


def test_frontend_with_ml_only_backend(monkeypatch):
    """Frontend handles ENABLE_KERAS_MODELS=false backend cleanly."""
    monkeypatch.setenv("ENABLE_KERAS_MODELS", "false")
    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()
        assert not at.exception
        assert any("Backend Online" in s.value for s in at.sidebar.success)
        assert at.session_state["keras_enabled"] is False

        at.sidebar.radio[0].set_value("Student Prediction").run()
        assert not at.exception
        at.button[1].click().run()
        assert not at.exception
        assert at.session_state["latest_prediction"]["prediction"]["model_family"] == "ml"
    finally:
        client.__exit__(None, None, None)


def test_explainability_error_never_fabricates_explanation(monkeypatch):
    """If /explain fails, UI displays an error and does not fabricate SHAP values."""
    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        from backend.services.shap_service import ShapUnavailableError

        def fail_explain(*args, **kwargs):
            raise ShapUnavailableError("SHAP unavailable")

        monkeypatch.setattr(fastapi_app.state.shap_service, "explain", fail_explain)

        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()
        at.sidebar.radio[0].set_value("Student Prediction").run()
        at.button[1].click().run()  # Predict
        assert not at.exception
        assert at.session_state["latest_prediction"] is not None

        at.button[2].click().run()  # Explain
        assert not at.exception
        assert at.session_state["latest_explanation"] is None
        assert any("SHAP unavailable" in err.value for err in at.error)
    finally:
        client.__exit__(None, None, None)


def test_what_if_simulator_error_handled_gracefully(monkeypatch):
    """If /simulate fails, UI shows an error and does not fabricate simulation output."""
    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        def fail_simulate(*args, **kwargs):
            raise RuntimeError("Simulation engine error")

        monkeypatch.setattr(fastapi_app.state.simulation_service, "simulate", fail_simulate)

        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()
        at.sidebar.radio[0].set_value("Student Prediction").run()
        at.button[1].click().run()  # Predict
        assert not at.exception
        assert at.session_state["latest_prediction"] is not None

        at.button[4].click().run()  # Run What-If Simulation
        assert not at.exception
        assert at.session_state["latest_simulation"] is None
        assert any("Simulation failed" in err.value or "HTTP 500" in err.value for err in at.error)
    finally:
        client.__exit__(None, None, None)


def test_study_planner_interactive_7_and_30_day_flow(monkeypatch):
    """Verify 7-day plan generation, interactive task completion tracking, and 30-day regeneration."""
    import json
    from backend.tests.test_study_plan import make_valid_generated_plan

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-frontend-study-plan-key")

    class FakeModels:
        def generate_content(self, model, contents, config):
            days = 30 if '"plan_duration_days": 30' in contents else 7
            return SimpleNamespace(text=json.dumps(make_valid_generated_plan(days)))

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("backend.services.gemini_service.genai.Client", FakeClient)

    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()
        at.sidebar.radio[0].set_value("AI Study Recommendations").run()
        assert not at.exception

        # Generate 7-day plan directly (also computes ML predicted grade via /predict)
        at.button[1].click().run()  # 'Generate Personalized Study Plan'
        assert not at.exception
        plan_resp = at.session_state["latest_study_plan"]
        assert plan_resp is not None
        assert plan_resp["gemini_status"] == "success"
        assert plan_resp["plan_duration_days"] == 7
        assert len(plan_resp["study_plan"]["days"]) == 7

        # Mark first daily task completed and confirm progress updates
        assert len(at.checkbox) >= 2
        at.checkbox[0].check().run()
        assert not at.exception
        assert any(v is True for v in at.session_state["study_plan_completed"].values())

        # Switch to 30-Day Plan, change daily study time, and regenerate
        at.main.radio[0].set_value("30-Day Plan").run()
        at.main.slider[0].set_value(90).run()
        at.button[1].click().run()  # 'Regenerate Personalized Study Plan'
        assert not at.exception
        regen_resp = at.session_state["latest_study_plan"]
        assert regen_resp["gemini_status"] == "success"
        assert regen_resp["plan_duration_days"] == 30
        assert regen_resp["daily_study_minutes"] == 90
        assert len(regen_resp["study_plan"]["days"]) == 30
    finally:
        client.__exit__(None, None, None)


def test_study_planner_unavailable_never_fabricates_plan(monkeypatch, tmp_path):
    """When Gemini is unavailable, Study Planner shows warning with model findings and no fabricated days."""
    from backend.services.gemini_service import GeminiService
    from backend.services.study_plan_service import StudyPlanService

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    orig_service = fastapi_app.state.study_plan_service
    fastapi_app.state.study_plan_service = StudyPlanService(
        gemini_service=GeminiService(project_root=tmp_path),
        retry_delay_seconds=0.0,
    )
    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()
        at.sidebar.radio[0].set_value("AI Study Recommendations").run()
        at.button[1].click().run()  # 'Generate Personalized Study Plan'
        assert not at.exception
        plan_resp = at.session_state["latest_study_plan"]
        assert plan_resp is not None
        assert plan_resp["gemini_status"] == "unavailable"
        assert plan_resp["study_plan"] is None
        assert any("Unavailable" in w.value for w in at.warning)
    finally:
        fastapi_app.state.study_plan_service = orig_service
        client.__exit__(None, None, None)


def _bind_isolated_auth_and_student_db(tmp_path):
    """Isolate repository, AuthService, and StudentService to a temp SQLite file for one test."""
    from backend.services.auth_service import AuthService
    from backend.services.student_repository import SqliteStudentRepository
    from backend.services.student_service import StudentService

    db_path = tmp_path / "fe_isolated.sqlite3"
    repo = SqliteStudentRepository(db_path=db_path)
    originals = (
        fastapi_app.state.student_repository,
        fastapi_app.state.auth_service,
        fastapi_app.state.student_service,
    )
    fastapi_app.state.student_repository = repo
    fastapi_app.state.auth_service = AuthService(repository=repo, secret_key="fe-test-secret-key")
    fastapi_app.state.student_service = StudentService(repository=repo)
    return originals


def _restore_auth_and_student_db(originals):
    repo, auth_svc, stud_svc = originals
    fastapi_app.state.student_repository = repo
    fastapi_app.state.auth_service = auth_svc
    fastapi_app.state.student_service = stud_svc


def _ui_register_in_auth_gate(at, name: str, email: str, password: str) -> None:
    """Fill and submit the Create Account form inside the currently visible auth gate."""
    next(w for w in at.main.text_input if "Display Name" in w.label).set_value(name)
    reg_emails = [w for w in at.main.text_input if "Email Address" in w.label]
    reg_emails[-1].set_value(email)
    next(w for w in at.main.text_input if "minimum 8" in w.label).set_value(password)
    next(w for w in at.main.text_input if "Confirm Password" in w.label).set_value(password)
    next(b for b in at.main.button if "Create Account" in b.label).click().run()


def test_frontend_auth_gate_login_register_logout_and_errors(monkeypatch, tmp_path):
    """Protected Student Progress blocks unauthenticated access, handles errors, and supports logout."""
    originals = _bind_isolated_auth_and_student_db(tmp_path)
    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()

        # 1. Protected Student Progress shows Sign In / Create Account gate cleanly when unauthenticated
        at.sidebar.radio[0].set_value("Student Progress").run()
        assert not at.exception
        assert at.session_state["auth_token"] is None
        assert any("Sign in or create an account" in i.value for i in at.info)

        # 2. Bad login credentials display an understandable error without crashing
        login_email = next(w for w in at.main.text_input if w.label == "Email Address")
        login_pw = next(w for w in at.main.text_input if w.label == "Password")
        login_email.set_value("nobody@example.com")
        login_pw.set_value("WrongPassword1!")
        next(b for b in at.main.button if "Sign In" in b.label).click().run()
        assert not at.exception
        assert at.session_state["auth_token"] is None
        assert any("HTTP 401" in e.value or "Invalid" in e.value for e in at.error)

        # 3. Register new user; verify Bearer token stays strictly in session_state (never query_params)
        _ui_register_in_auth_gate(at, "Prof. Rivera", "rivera@edu.org", "RiveraPass123!")
        assert not at.exception
        issued_token = at.session_state["auth_token"]
        assert issued_token is not None
        assert "auth_token" not in at.query_params
        assert "token" not in at.query_params
        assert any("No student profiles created yet" in i.value for i in at.info)

        # 4. Log Out revokes token on backend and re-blocks Student Progress
        next(b for b in at.main.button if "Log Out" in b.label).click().run()
        assert not at.exception
        assert at.session_state["auth_token"] is None
        assert any("Sign in or create an account" in i.value for i in at.info)

        # Confirm revoked token is rejected with 401 on backend /auth/me
        me_check = client.get("/auth/me", headers={"Authorization": f"Bearer {issued_token}"})
        assert me_check.status_code == 401
    finally:
        _restore_auth_and_student_db(originals)
        client.__exit__(None, None, None)


def test_student_progress_empty_state_and_end_to_end_flow(monkeypatch, tmp_path):
    """Verify Student Progress empty state, profile creation, prediction save, and actual grade analytics."""
    originals = _bind_isolated_auth_and_student_db(tmp_path)
    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()

        # Authenticate via UI registration first
        at.sidebar.radio[0].set_value("Student Progress").run()
        _ui_register_in_auth_gate(at, "Maya Teacher", "maya_t@edu.org", "MayaPass123!")
        assert not at.exception
        assert any("No student profiles created yet" in i.value for i in at.info)

        # Create a new student profile
        next(w for w in at.main.text_input if "Student ID" in w.label).set_value("stu_fe_01")
        next(w for w in at.main.text_input if "Display Name" in w.label).set_value("Maya Lin")
        next(b for b in at.main.button if "Create Student Profile" in b.label).click().run()
        assert not at.exception
        assert at.session_state["selected_student_id"] == "stu_fe_01"
        assert at.session_state["student_progress_data"]["trend_status"] == "insufficient_data"
        assert any("No saved predictions yet" in i.value for i in at.info)

        # Run a live prediction on Student Prediction, then return and save it
        at.sidebar.radio[0].set_value("Student Prediction").run()
        at.button[1].click().run()  # Predict Final Grade (G3)
        assert not at.exception

        at.sidebar.radio[0].set_value("Student Progress").run()
        assert not at.exception
        next(b for b in at.main.button if "Save Current Prediction to History" in b.label).click().run()
        assert not at.exception
        assert at.session_state["student_progress_data"]["prediction_count"] == 1
        assert at.session_state["student_progress_data"]["trend_status"] == "insufficient_data"

        # Record two actual grades and verify trend status + MAE calculation
        next(w for w in at.main.text_input if "Assessment Name" in w.label).set_value("Midterm Exam")
        next(w for w in at.main.number_input if "Actual Grade" in w.label).set_value(11.0)
        next(b for b in at.main.button if "Record Actual Grade" in b.label).click().run()
        assert not at.exception
        assert at.session_state["student_progress_data"]["actual_result_count"] == 1
        assert at.session_state["student_progress_data"]["trend_status"] == "insufficient_data"

        next(w for w in at.main.text_input if "Assessment Name" in w.label).set_value("Final Exam")
        next(w for w in at.main.number_input if "Actual Grade" in w.label).set_value(15.0)
        next(b for b in at.main.button if "Record Actual Grade" in b.label).click().run()
        assert not at.exception
        prog = at.session_state["student_progress_data"]
        assert prog["actual_result_count"] == 2
        assert prog["trend_status"] == "improving"
        assert prog["latest_actual_change"] == 4.0
        assert prog["mean_absolute_error"] is not None
    finally:
        _restore_auth_and_student_db(originals)
        client.__exit__(None, None, None)


def test_student_progress_backend_error_handled_gracefully(monkeypatch):
    """If /students fails while authenticated, Student Progress shows an error cleanly without fabricating data."""
    import requests as real_requests

    def broken_get(*args, **kwargs):
        raise real_requests.exceptions.ConnectionError("Connection refused")

    monkeypatch.setattr("frontend.api_client.requests.request", broken_get)
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    at.session_state["auth_token"] = "dummy-token-for-offline-test"
    at.session_state["auth_user"] = {"display_name": "Tester", "email": "t@edu.org"}
    at.sidebar.radio[0].set_value("Student Progress").run()
    assert not at.exception
    assert at.session_state["student_progress_data"] is None
    assert any("Cannot connect" in e.value or "Could not load" in e.value for e in at.error)


def test_end_to_end_student_workflow_and_refresh_persistence(monkeypatch, tmp_path):
    """Register -> create student -> predict -> save -> study plan -> toggle tasks -> refresh -> login -> exact link."""
    import json
    from backend.tests.test_study_plan import make_valid_generated_plan

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-e2e-fe-key")

    class FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=json.dumps(make_valid_generated_plan(7)))

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("backend.services.gemini_service.genai.Client", FakeClient)

    originals = _bind_isolated_auth_and_student_db(tmp_path)
    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        # 1. Register user and create student profile
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()
        at.sidebar.radio[0].set_value("Student Progress").run()
        _ui_register_in_auth_gate(at, "Sam Coach", "sam_coach@edu.org", "CoachPass123!")
        assert not at.exception

        next(w for w in at.main.text_input if "Student ID" in w.label).set_value("stu_e2e_fe")
        next(w for w in at.main.text_input if "Display Name" in w.label).set_value("Sam Rivera")
        next(b for b in at.main.button if "Create Student Profile" in b.label).click().run()
        assert not at.exception
        assert at.session_state["selected_student_id"] == "stu_e2e_fe"

        # 2. Run prediction on Student Prediction and save directly to student profile
        at.sidebar.radio[0].set_value("Student Prediction").run()
        at.button[1].click().run()  # Predict Final Grade (G3)
        assert not at.exception
        save_pred_btn = next(b for b in at.main.button if "Save Prediction to Student History" in b.label)
        save_pred_btn.click().run()
        assert not at.exception
        assert at.session_state["student_progress_data"]["prediction_count"] == 1
        saved_pred_id = at.session_state["student_progress_data"]["predictions"][0]["prediction_id"]

        # 3. Generate study plan (auto-persisted!) and toggle task checkboxes (auto-synced!)
        at.sidebar.radio[0].set_value("AI Study Recommendations").run()
        at.button[1].click().run()  # Generate Personalized Study Plan
        assert not at.exception
        assert at.session_state["active_plan_record_id"] is not None
        assert at.session_state["study_plan_student_id"] == "stu_e2e_fe"

        at.checkbox[0].check().run()
        assert not at.exception
        assert at.session_state["synced_study_plan_task_ids"] == ["d1_t0"]
        assert at.session_state["student_progress_data"]["study_plan_records"][0]["completed_tasks"] == 1

        at.checkbox[1].check().run()
        assert not at.exception
        assert set(at.session_state["synced_study_plan_task_ids"]) == {"d1_t0", "d1_t1"}

        at.checkbox[1].uncheck().run()
        assert not at.exception
        assert at.session_state["synced_study_plan_task_ids"] == ["d1_t0"]

        # 4. Simulate browser refresh: fresh AppTest signs back in cleanly and restores saved plan + tasks
        at_refreshed = AppTest.from_file(APP_PATH, default_timeout=25)
        at_refreshed.query_params["student_id"] = "stu_e2e_fe"
        at_refreshed.run()
        at_refreshed.sidebar.radio[0].set_value("Student Progress").run()
        assert at_refreshed.session_state["auth_token"] is None  # No token leaked via query_params

        next(w for w in at_refreshed.main.text_input if w.label == "Email Address").set_value("sam_coach@edu.org")
        next(w for w in at_refreshed.main.text_input if w.label == "Password").set_value("CoachPass123!")
        next(b for b in at_refreshed.main.button if "Sign In" in b.label).click().run()
        assert not at_refreshed.exception
        assert at_refreshed.session_state["selected_student_id"] == "stu_e2e_fe"

        at_refreshed.sidebar.radio[0].set_value("AI Study Recommendations").run()
        assert not at_refreshed.exception
        assert at_refreshed.session_state["latest_study_plan"] is not None
        assert at_refreshed.session_state["synced_study_plan_task_ids"] == ["d1_t0"]
        assert at_refreshed.checkbox[0].value is True
        assert at_refreshed.checkbox[1].value is False

        # 5. Record actual grade linked to exact prediction_id & verify explicit_link match + MAE
        at_refreshed.sidebar.radio[0].set_value("Student Progress").run()
        assert not at_refreshed.exception
        link_box = next(
            s for s in at_refreshed.main.selectbox if "Associate with Saved Prediction" in s.label
        )
        link_box.set_value(saved_pred_id)
        next(w for w in at_refreshed.main.text_input if "Assessment Name" in w.label).set_value("Midterm Exact Match")
        next(w for w in at_refreshed.main.number_input if "Actual Grade" in w.label).set_value(13.0)
        next(b for b in at_refreshed.main.button if "Record Actual Grade" in b.label).click().run()
        assert not at_refreshed.exception
        prog = at_refreshed.session_state["student_progress_data"]
        assert prog["actual_result_count"] == 1
        assert prog["predicted_vs_actual"][0]["match_source"] == "explicit_link"
        assert prog["predicted_vs_actual"][0]["matched_prediction_id"] == saved_pred_id
        assert prog["mean_absolute_error"] is not None
    finally:
        _restore_auth_and_student_db(originals)
        client.__exit__(None, None, None)


def test_frontend_401_session_revocation_clears_sensitive_state_and_isolates_profiles(monkeypatch, tmp_path):
    """When backend returns 401 mid-session, all sensitive auth/student keys are cleared cleanly."""
    originals = _bind_isolated_auth_and_student_db(tmp_path)
    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()
        at.sidebar.radio[0].set_value("Student Progress").run()
        _ui_register_in_auth_gate(at, "Expire Tester", "expire@edu.org", "ExpirePass123!")
        assert not at.exception

        next(w for w in at.main.text_input if "Student ID" in w.label).set_value("stu_exp_01")
        next(w for w in at.main.text_input if "Display Name" in w.label).set_value("Expire Student")
        next(b for b in at.main.button if "Create Student Profile" in b.label).click().run()
        assert at.session_state["selected_student_id"] == "stu_exp_01"

        # Revoke the token directly on the backend to simulate external expiry/revocation
        token = at.session_state["auth_token"]
        assert client.post("/auth/logout", headers={"Authorization": f"Bearer {token}"}).status_code == 200

        # Trigger another Student Progress load -> 401 clears all sensitive session state cleanly
        at.sidebar.radio[0].set_value("Overview").run()
        at.sidebar.radio[0].set_value("Student Progress").run()
        assert not at.exception
        assert at.session_state["auth_token"] is None
        assert at.session_state["auth_user"] is None
        assert at.session_state["selected_student_id"] is None
        assert at.session_state["student_progress_data"] is None
        assert any("expired or was revoked" in w.value for w in at.warning)
    finally:
        _restore_auth_and_student_db(originals)
        client.__exit__(None, None, None)


def test_phase3_frontend_cross_user_isolation_profile_switching_and_expired_token(monkeypatch, tmp_path):
    """Verify cross-user logout cleanup, profile switching isolation, and expired-token redirect."""
    import json
    from backend.tests.test_study_plan import make_valid_generated_plan

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-phase3-fe-key")

    class FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=json.dumps(make_valid_generated_plan(7)))

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("backend.services.gemini_service.genai.Client", FakeClient)

    originals = _bind_isolated_auth_and_student_db(tmp_path)
    client = _bridge_requests_to_test_client(monkeypatch)
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()

        # User A registers, creates stu_a1, generates plan, checks task d1_t0, then logs out
        at.sidebar.radio[0].set_value("Student Progress").run()
        _ui_register_in_auth_gate(at, "User Alpha", "alpha@edu.org", "AlphaPass123!")
        next(w for w in at.main.text_input if "Student ID" in w.label).set_value("stu_a1")
        next(w for w in at.main.text_input if "Display Name" in w.label).set_value("Alpha Student")
        next(b for b in at.main.button if "Create Student Profile" in b.label).click().run()
        assert not at.exception

        at.sidebar.radio[0].set_value("AI Study Recommendations").run()
        at.button[1].click().run()
        at.checkbox[0].check().run()
        assert at.session_state["study_plan_student_id"] == "stu_a1"
        assert "auth_token" not in at.query_params

        at.sidebar.radio[0].set_value("Student Progress").run()
        next(b for b in at.main.button if "Log Out" in b.label).click().run()
        assert at.session_state["auth_token"] is None
        assert at.session_state["latest_study_plan"] is None
        assert at.session_state["study_plan_completed"] == {}
        with pytest.raises(KeyError):
            _ = at.session_state["study_task_v1_d1_0"]

        # User B registers in the same session: sees zero Alpha profiles or plans
        _ui_register_in_auth_gate(at, "User Beta", "beta@edu.org", "BetaPass123!")
        assert not at.exception
        assert any("No student profiles created yet" in i.value for i in at.info)

        # Create stu_b1 with a plan, then stu_b2 without a plan, and switch between them
        next(w for w in at.main.text_input if "Student ID" in w.label).set_value("stu_b1")
        next(w for w in at.main.text_input if "Display Name" in w.label).set_value("Beta One")
        next(b for b in at.main.button if "Create Student Profile" in b.label).click().run()

        at.sidebar.radio[0].set_value("AI Study Recommendations").run()
        at.button[1].click().run()
        assert at.session_state["study_plan_student_id"] == "stu_b1"

        at.sidebar.radio[0].set_value("Student Progress").run()
        next(w for w in at.main.text_input if "Student ID" in w.label).set_value("stu_b2")
        next(w for w in at.main.text_input if "Display Name" in w.label).set_value("Beta Two")
        next(b for b in at.main.button if "Create Student Profile" in b.label).click().run()
        assert at.session_state["selected_student_id"] == "stu_b2"
        assert at.session_state["latest_study_plan"] is None

        # Switching back to stu_b1 restores stu_b1's plan
        sel_box = next(s for s in at.main.selectbox if "Select Active Student Profile" in s.label)
        sel_box.set_value("stu_b1").run()
        assert at.session_state["selected_student_id"] == "stu_b1"
        assert at.session_state["latest_study_plan"] is not None

        # Inject expired token -> next Student Progress access clears session and redirects cleanly
        user_b_rec = fastapi_app.state.student_repository.get_user_by_email("beta@edu.org")
        expired_tok, _ = fastapi_app.state.auth_service.create_access_token(user_b_rec, ttl_seconds=-10)
        at.session_state["auth_token"] = expired_tok
        at.sidebar.radio[0].set_value("Overview").run()
        at.sidebar.radio[0].set_value("Student Progress").run()
        assert not at.exception
        assert at.session_state["auth_token"] is None
        assert at.session_state["latest_study_plan"] is None
        assert any("expired or was revoked" in w.value for w in at.warning)
    finally:
        _restore_auth_and_student_db(originals)
        client.__exit__(None, None, None)

