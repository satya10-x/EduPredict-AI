"""Automated pytest suite for Student Profiles & Progress Tracker."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.auth_service import AuthService
from backend.services.student_repository import SqliteStudentRepository
from backend.services.student_service import StudentService


@pytest.fixture()
def student_client(tmp_path):
    """Provide an isolated SQLite-backed, authenticated FastAPI TestClient per test."""
    db_file = tmp_path / "test_students.sqlite3"
    repo = SqliteStudentRepository(db_path=db_file)
    orig_repo = app.state.student_repository
    orig_auth = app.state.auth_service
    original_service = app.state.student_service

    app.state.student_repository = repo
    app.state.auth_service = AuthService(repository=repo, secret_key="student-suite-test-secret")
    app.state.student_service = StudentService(repo)
    with TestClient(app) as client:
        reg = client.post(
            "/auth/register",
            json={
                "email": "student_suite@example.com",
                "display_name": "Student Suite Tester",
                "password": "TestPassword123!",
            },
        )
        assert reg.status_code == 201
        body = reg.json()
        client.headers.update({"Authorization": f"Bearer {body['access_token']}"})
        yield client, db_file, body["user"]["user_id"]

    app.state.student_repository = orig_repo
    app.state.auth_service = orig_auth
    app.state.student_service = original_service


def test_profile_creation_retrieval_and_sqlite_persistence(student_client):
    """POST /students creates profile persisted across repository reloads; GET lists and fetches it."""
    client, db_file, owner_id = student_client

    create_resp = client.post(
        "/students",
        json={
            "student_id": "stu_alice_01",
            "display_name": "Alice Johnson",
            "subject": "Mathematics",
            "academic_metadata": {
                "grade_level": "11th Grade",
                "school": "GP",
                "target_grade": 15.5,
            },
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["student_id"] == "stu_alice_01"
    assert created["display_name"] == "Alice Johnson"
    assert created["subject"] == "Mathematics"
    assert created["academic_metadata"]["target_grade"] == 15.5
    assert created["created_at"]
    assert created["updated_at"]

    # Retrieve single & list endpoints
    get_resp = client.get("/students/stu_alice_01")
    assert get_resp.status_code == 200
    assert get_resp.json()["display_name"] == "Alice Johnson"

    list_resp = client.get("/students?subject=Mathematics")
    assert list_resp.status_code == 200
    assert list_resp.json()["total_students"] == 1
    assert client.get("/students?subject=Portuguese").json()["total_students"] == 0

    # Verify persistence across a brand-new repository instance pointing to the same SQLite file
    reloaded = StudentService(SqliteStudentRepository(db_path=db_file)).get_student(
        "stu_alice_01",
        owner_user_id=owner_id,
    )
    assert reloaded.display_name == "Alice Johnson"


def test_duplicate_invalid_and_missing_student_ids(student_client):
    """Duplicate student_id returns 409, malformed IDs return 422, missing IDs return 404."""
    client, _, _ = student_client

    assert (
        client.post(
            "/students",
            json={"student_id": "stu_dup_01", "display_name": "First", "subject": "Portuguese"},
        ).status_code
        == 201
    )

    dup = client.post(
        "/students",
        json={"student_id": "stu_dup_01", "display_name": "Second", "subject": "Portuguese"},
    )
    assert dup.status_code == 409

    for bad_id in ("", " ", "bad/id", "bad id!", "a"):
        bad = client.post(
            "/students",
            json={"student_id": bad_id, "display_name": "Test", "subject": "Mathematics"},
        )
        assert bad.status_code == 422

    assert client.get("/students/nonexistent_stu").status_code == 404
    assert client.get("/students/nonexistent_stu/predictions").status_code == 404
    assert client.get("/students/nonexistent_stu/progress").status_code == 404


def test_empty_state_and_predictions_never_fake_improvement(student_client):
    """Student with 0 or 1 actual grade never gets labeled 'improving' from predictions alone."""
    client, _, _ = student_client
    client.post(
        "/students",
        json={"student_id": "stu_empty_01", "display_name": "Bob", "subject": "Mathematics"},
    )

    # Empty state check
    empty_prog = client.get("/students/stu_empty_01/progress")
    assert empty_prog.status_code == 200
    ep = empty_prog.json()
    assert ep["prediction_count"] == 0
    assert ep["actual_result_count"] == 0
    assert ep["study_plan_count"] == 0
    assert ep["mean_absolute_error"] is None
    assert ep["latest_actual_grade"] is None
    assert ep["trend_status"] == "insufficient_data"

    # Save two increasing predictions ONLY (still 0 actual grades)
    p1 = client.post(
        "/students/stu_empty_01/predictions",
        json={
            "model_name": "Random Forest Regressor",
            "model_family": "ml",
            "subject": "Mathematics",
            "scenario": "early",
            "predicted_grade": 10.5,
            "risk_category": "Medium",
            "recorded_at": "2026-01-10T10:00:00Z",
        },
    )
    p2 = client.post(
        "/students/stu_empty_01/predictions",
        json={
            "model_name": "Random Forest Regressor",
            "model_family": "ml",
            "subject": "Mathematics",
            "scenario": "late",
            "predicted_grade": 15.0,
            "risk_category": "Low",
            "recorded_at": "2026-02-10T10:00:00Z",
        },
    )
    assert p1.status_code == 201 and p2.status_code == 201

    hist = client.get("/students/stu_empty_01/predictions").json()
    assert hist["total_predictions"] == 2
    assert hist["predictions"][0]["predicted_grade"] == 10.5

    prog_preds_only = client.get("/students/stu_empty_01/progress").json()
    assert prog_preds_only["prediction_count"] == 2
    assert prog_preds_only["actual_result_count"] == 0
    assert prog_preds_only["latest_predicted_grade"] == 15.0
    assert prog_preds_only["trend_status"] == "insufficient_data"

    # Add 1 actual grade -> still insufficient_data for improvement/decline
    client.post(
        "/students/stu_empty_01/actual-results",
        json={
            "subject": "Mathematics",
            "assessment_name": "Midterm 1",
            "actual_grade": 12.0,
            "recorded_at": "2026-02-15T10:00:00Z",
        },
    )
    prog_one_actual = client.get("/students/stu_empty_01/progress").json()
    assert prog_one_actual["actual_result_count"] == 1
    assert prog_one_actual["trend_status"] == "insufficient_data"
    assert prog_one_actual["latest_actual_change"] is None


def test_progress_calculations_improving_declining_and_errors(student_client):
    """Progress accurately computes actual trend, predicted vs actual error, and MAE."""
    client, _, _ = student_client
    client.post(
        "/students",
        json={"student_id": "stu_trend_01", "display_name": "Clara", "subject": "Portuguese"},
    )

    pred = client.post(
        "/students/stu_trend_01/predictions",
        json={
            "model_name": "Linear Regression",
            "model_family": "ml",
            "subject": "Portuguese",
            "scenario": "late",
            "predicted_grade": 13.5,
            "raw_prediction": 13.48,
            "risk_category": "Low",
            "recorded_at": "2026-03-01T09:00:00Z",
        },
    ).json()

    r1 = client.post(
        "/students/stu_trend_01/actual-results",
        json={
            "subject": "Portuguese",
            "assessment_name": "Exam 1",
            "actual_grade": 11.5,
            "linked_prediction_id": pred["prediction_id"],
            "recorded_at": "2026-03-05T09:00:00Z",
        },
    )
    r2 = client.post(
        "/students/stu_trend_01/actual-results",
        json={
            "subject": "Portuguese",
            "assessment_name": "Final Exam",
            "actual_grade": 14.5,
            "linked_prediction_id": pred["prediction_id"],
            "recorded_at": "2026-04-05T09:00:00Z",
        },
    )
    assert r1.status_code == 201 and r2.status_code == 201

    prog = client.get("/students/stu_trend_01/progress").json()
    assert prog["trend_status"] == "improving"
    assert prog["latest_actual_grade"] == 14.5
    assert prog["latest_actual_change"] == 3.0
    assert prog["overall_actual_change"] == 3.0
    # Matched errors: |13.5 - 11.5| = 2.0, |13.5 - 14.5| = 1.0 => MAE = 1.5
    assert prog["mean_absolute_error"] == 1.5
    assert prog["predicted_vs_actual"][0]["prediction_error"] == 2.0
    assert prog["predicted_vs_actual"][1]["absolute_error"] == 1.0

    # Adding a lower grade shifts trend_status to declining
    client.post(
        "/students/stu_trend_01/actual-results",
        json={
            "subject": "Portuguese",
            "assessment_name": "Makeup Assessment",
            "actual_grade": 12.0,
            "recorded_at": "2026-05-05T09:00:00Z",
        },
    )
    prog_decline = client.get("/students/stu_trend_01/progress").json()
    assert prog_decline["trend_status"] == "declining"
    assert prog_decline["latest_actual_change"] == -2.5
    assert prog_decline["overall_actual_change"] == 0.5


def test_actual_result_validation_and_bad_references(student_client):
    """Out-of-range grades, booleans, blank names return 422; bad linked prediction returns 400."""
    client, _, _ = student_client
    client.post(
        "/students",
        json={"student_id": "stu_val_01", "display_name": "Dan", "subject": "Mathematics"},
    )
    client.post(
        "/students",
        json={"student_id": "stu_val_02", "display_name": "Eve", "subject": "Mathematics"},
    )
    other_pred = client.post(
        "/students/stu_val_02/predictions",
        json={
            "model_name": "Random Forest Regressor",
            "model_family": "ml",
            "subject": "Mathematics",
            "scenario": "early",
            "predicted_grade": 12.0,
        },
    ).json()

    for bad_body in (
        {"subject": "Mathematics", "assessment_name": "Final", "actual_grade": 22.0},
        {"subject": "Mathematics", "assessment_name": "Final", "actual_grade": -1.0},
        {"subject": "Mathematics", "assessment_name": "Final", "actual_grade": True},
        {"subject": "Mathematics", "assessment_name": "   ", "actual_grade": 12.0},
    ):
        resp = client.post("/students/stu_val_01/actual-results", json=bad_body)
        assert resp.status_code == 422

    # Missing linked prediction or prediction belonging to another student returns 400
    assert (
        client.post(
            "/students/stu_val_01/actual-results",
            json={
                "subject": "Mathematics",
                "assessment_name": "Final",
                "actual_grade": 14.0,
                "linked_prediction_id": "pred_does_not_exist",
            },
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/students/stu_val_01/actual-results",
            json={
                "subject": "Mathematics",
                "assessment_name": "Final",
                "actual_grade": 14.0,
                "linked_prediction_id": other_pred["prediction_id"],
            },
        ).status_code
        == 400
    )


def test_study_plan_progress_tracking_and_validation(student_client):
    """Study-plan completion records upsert cleanly and reject completed_tasks > total_tasks."""
    client, _, _ = student_client
    client.post(
        "/students",
        json={"student_id": "stu_plan_01", "display_name": "Fay", "subject": "Mathematics"},
    )

    bad = client.post(
        "/students/stu_plan_01/study-plan-progress",
        json={
            "subject": "Mathematics",
            "scenario": "early",
            "plan_duration_days": 7,
            "total_tasks": 10,
            "completed_tasks": 12,
        },
    )
    assert bad.status_code == 422

    first = client.post(
        "/students/stu_plan_01/study-plan-progress",
        json={
            "subject": "Mathematics",
            "scenario": "early",
            "plan_duration_days": 7,
            "total_tasks": 14,
            "completed_tasks": 7,
            "summary": "Halfway through 7-day plan.",
        },
    )
    assert first.status_code == 201
    record_id = first.json()["plan_record_id"]
    assert first.json()["completion_percentage"] == 50.0

    # Upsert update same plan_record_id
    updated = client.post(
        "/students/stu_plan_01/study-plan-progress",
        json={
            "plan_record_id": record_id,
            "subject": "Mathematics",
            "scenario": "early",
            "plan_duration_days": 7,
            "total_tasks": 14,
            "completed_tasks": 14,
            "summary": "Completed all 7-day tasks.",
        },
    )
    assert updated.status_code == 201
    assert updated.json()["completion_percentage"] == 100.0

    prog = client.get("/students/stu_plan_01/progress").json()
    assert prog["study_plan_count"] == 1
    assert prog["latest_study_plan_completion_pct"] == 100.0
