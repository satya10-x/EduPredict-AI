"""End-to-end integration and database reliability tests."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.auth_service import AuthService
from backend.services.postgres_repository import PostgresStudentRepository
from backend.services.student_repository import (
    DatabaseConfig,
    SqliteStudentRepository,
    create_student_repository,
)
from backend.services.student_service import StudentService
from backend.tests.test_api import sample_student_payload
from backend.tests.test_study_plan import make_valid_generated_plan


@pytest.fixture()
def isolated_env(tmp_path):
    """Isolate SQLite DB per integration test and restore original app state afterward."""
    db_path = tmp_path / "integration_hardening.sqlite3"
    repo = SqliteStudentRepository(db_path=db_path)
    orig_repo = app.state.student_repository
    orig_auth = app.state.auth_service
    orig_student_service = app.state.student_service

    app.state.student_repository = repo
    app.state.auth_service = AuthService(repository=repo, secret_key="hardening-test-secret")
    app.state.student_service = StudentService(repo)
    with TestClient(app) as client:
        reg = client.post(
            "/auth/register",
            json={
                "email": "hardening@example.com",
                "display_name": "Hardening User",
                "password": "HardeningPass123!",
            },
        )
        assert reg.status_code == 201
        body = reg.json()
        client.headers.update({"Authorization": f"Bearer {body['access_token']}"})
        yield client, db_path, body["user"]["user_id"]

    app.state.student_repository = orig_repo
    app.state.auth_service = orig_auth
    app.state.student_service = orig_student_service


def test_database_config_and_non_destructive_legacy_upgrade(monkeypatch, tmp_path):
    """DatabaseConfig resolves SQLite/Postgres URLs explicitly; existing SQLite data upgrades non-destructively."""
    sqlite_target = tmp_path / "env_configured.sqlite3"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{sqlite_target}")
    cfg = DatabaseConfig.from_env()
    assert cfg.backend == "sqlite"
    assert cfg.sqlite_path == sqlite_target
    repo = create_student_repository()
    assert isinstance(repo, SqliteStudentRepository)

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/edupredict")
    pg_cfg = DatabaseConfig.from_env()
    assert pg_cfg.backend == "postgresql"
    assert isinstance(create_student_repository(), PostgresStudentRepository)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    # Create a pre-existing legacy DB missing the newer study_plan_progress columns and verify preservation
    legacy_db = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE students (
            student_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            subject TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE prediction_history (
            prediction_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            model_family TEXT NOT NULL,
            subject TEXT NOT NULL,
            scenario TEXT NOT NULL,
            predicted_grade REAL NOT NULL,
            raw_prediction REAL,
            risk_category TEXT,
            notes TEXT,
            recorded_at TEXT NOT NULL
        );
        CREATE TABLE actual_results (
            result_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            subject TEXT NOT NULL,
            assessment_name TEXT NOT NULL,
            actual_grade REAL NOT NULL,
            linked_prediction_id TEXT,
            notes TEXT,
            recorded_at TEXT NOT NULL
        );
        CREATE TABLE study_plan_progress (
            plan_record_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            subject TEXT NOT NULL,
            scenario TEXT NOT NULL,
            plan_duration_days INTEGER NOT NULL,
            total_tasks INTEGER NOT NULL,
            completed_tasks INTEGER NOT NULL,
            completion_percentage REAL NOT NULL,
            summary TEXT,
            updated_at TEXT NOT NULL
        );
        INSERT INTO students VALUES ('legacy_stu', 'Legacy Student', 'Mathematics', '{}', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        INSERT INTO study_plan_progress VALUES ('legacy_plan', 'legacy_stu', 'Mathematics', 'early', 7, 10, 4, 40.0, 'Old record', '2026-01-02T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    upgraded_repo = SqliteStudentRepository(db_path=legacy_db)
    rec = upgraded_repo.get_student("legacy_stu")
    assert rec is not None
    assert rec.owner_user_id == ""  # Unowned legacy rows stay preserved cleanly without fake attribution
    assert rec.display_name == "Legacy Student"
    plans = upgraded_repo.list_study_plan_progress("legacy_stu")
    assert len(plans) == 1
    assert plans[0].completed_tasks == 4
    assert plans[0].completed_task_ids == []


def test_sqlite_concurrent_writes_and_reads(tmp_path):
    """Multiple concurrent threads writing predictions & actuals succeed without lock failures or data loss."""
    db_file = tmp_path / "concurrent.sqlite3"
    svc = StudentService(SqliteStudentRepository(db_path=db_file))
    from backend.schemas import ActualResultCreateRequest, PredictionRecordCreateRequest, StudentCreateRequest

    svc.create_student(
        StudentCreateRequest(
            student_id="stu_conc_01",
            display_name="Concurrent User",
            subject="Mathematics",
        ),
        owner_user_id="usr_conc_owner",
    )

    def write_prediction(i: int) -> str:
        rec = svc.record_prediction(
            "stu_conc_01",
            PredictionRecordCreateRequest(
                model_name="Random Forest Regressor",
                model_family="ml",
                subject="Mathematics",
                scenario="early",
                predicted_grade=min(20.0, 10.0 + (i % 8)),
                risk_category="Medium",
            ),
            owner_user_id="usr_conc_owner",
        )
        return rec.prediction_id

    def write_actual(i: int) -> str:
        rec = svc.record_actual_result(
            "stu_conc_01",
            ActualResultCreateRequest(
                subject="Mathematics",
                assessment_name=f"Quiz {i}",
                actual_grade=min(20.0, 11.0 + (i % 7)),
            ),
            owner_user_id="usr_conc_owner",
        )
        return rec.result_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        pred_futures = [pool.submit(write_prediction, idx) for idx in range(12)]
        act_futures = [pool.submit(write_actual, idx) for idx in range(8)]
        pred_ids = [f.result() for f in pred_futures]
        act_ids = [f.result() for f in act_futures]

    assert len(set(pred_ids)) == 12
    assert len(set(act_ids)) == 8
    summary = svc.get_progress("stu_conc_01", owner_user_id="usr_conc_owner")
    assert summary.prediction_count == 12
    assert summary.actual_result_count == 8


def test_end_to_end_student_prediction_study_plan_and_actual_workflow(isolated_env, monkeypatch):
    """Full lifecycle: create -> predict -> risk -> save -> study plan -> toggle tasks -> reload -> actual link."""
    client, db_path, owner_id = isolated_env
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-integration-key")

    class FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=json.dumps(make_valid_generated_plan(7)))

    class FakeClient:
        def __init__(self, api_key: str):
            self.models = FakeModels()

    monkeypatch.setattr("backend.services.gemini_service.genai.Client", FakeClient)

    # 1. Create student profile
    assert (
        client.post(
            "/students",
            json={"student_id": "stu_e2e_01", "display_name": "E2E Learner", "subject": "Mathematics"},
        ).status_code
        == 201
    )

    # 2. Run live /predict and /risk-assessment, then save prediction
    student_features = sample_student_payload(include_grades=True)
    pred_resp = client.post(
        "/predict",
        json={"subject": "Mathematics", "scenario": "late", "model_type": "ml", "student": student_features},
    ).json()
    risk_resp = client.post(
        "/risk-assessment",
        json={"subject": "Mathematics", "scenario": "late", "model_type": "ml", "student": student_features},
    ).json()
    pred_val = pred_resp["prediction"]["predicted_grade"]

    saved_pred = client.post(
        "/students/stu_e2e_01/predictions",
        json={
            "model_name": pred_resp["prediction"]["model_name"],
            "model_family": pred_resp["prediction"]["model_family"],
            "subject": "Mathematics",
            "scenario": "late",
            "predicted_grade": pred_val,
            "raw_prediction": pred_resp["prediction"]["raw_prediction"],
            "risk_category": risk_resp["risk_category"],
        },
    )
    assert saved_pred.status_code == 201
    saved_pred_id = saved_pred.json()["prediction_id"]

    # 3. Generate study plan and persist full body + task progress
    sp_gen = client.post(
        "/study-plan",
        json={
            "subject": "Mathematics",
            "scenario": "late",
            "predicted_grade": pred_val,
            "model_name": pred_resp["prediction"]["model_name"],
            "plan_duration_days": 7,
            "daily_study_minutes": 60,
            "student": student_features,
        },
    ).json()
    assert sp_gen["gemini_status"] == "success"
    total_tasks = sum(len(d["tasks"]) for d in sp_gen["study_plan"]["days"])

    persisted_plan = client.post(
        "/students/stu_e2e_01/study-plan-progress",
        json={
            "subject": "Mathematics",
            "scenario": "late",
            "plan_duration_days": 7,
            "total_tasks": total_tasks,
            "completed_tasks": 2,
            "completed_task_ids": ["d1_t0", "d1_t1"],
            "predicted_grade": pred_val,
            "study_plan": sp_gen["study_plan"],
            "summary": sp_gen["study_plan"]["summary"],
        },
    )
    assert persisted_plan.status_code == 201
    plan_rec_id = persisted_plan.json()["plan_record_id"]

    # 4. Uncheck one task via partial update without resending study_plan; verify plan body is preserved
    toggled_plan = client.post(
        "/students/stu_e2e_01/study-plan-progress",
        json={
            "plan_record_id": plan_rec_id,
            "subject": "Mathematics",
            "scenario": "late",
            "plan_duration_days": 7,
            "total_tasks": total_tasks,
            "completed_tasks": 1,
            "completed_task_ids": ["d1_t0"],
        },
    )
    assert toggled_plan.status_code == 201
    assert toggled_plan.json()["completed_task_ids"] == ["d1_t0"]
    assert toggled_plan.json()["study_plan"] is not None
    assert len(toggled_plan.json()["study_plan"]["days"]) == 7

    # 5. Record actual result explicitly linked to saved_pred_id and reload via fresh StudentService
    actual_grade = 14.0
    act_resp = client.post(
        "/students/stu_e2e_01/actual-results",
        json={
            "subject": "Mathematics",
            "assessment_name": "Term Final G3",
            "actual_grade": actual_grade,
            "linked_prediction_id": saved_pred_id,
        },
    )
    assert act_resp.status_code == 201

    reloaded_prog = StudentService(SqliteStudentRepository(db_path=db_path)).get_progress(
        "stu_e2e_01",
        owner_user_id=owner_id,
    )
    assert reloaded_prog.prediction_count == 1
    assert reloaded_prog.actual_result_count == 1
    assert reloaded_prog.study_plan_count == 1
    assert reloaded_prog.study_plan_records[0].completed_task_ids == ["d1_t0"]
    assert reloaded_prog.study_plan_records[0].study_plan is not None
    comp = reloaded_prog.predicted_vs_actual[0]
    assert comp.match_source == "explicit_link"
    assert comp.matched_prediction_id == saved_pred_id
    assert comp.absolute_error == pytest.approx(abs(pred_val - actual_grade), abs=1e-2)

    # 6. Cross-student study_plan_progress update is rejected with HTTP 400
    assert (
        client.post(
            "/students",
            json={"student_id": "stu_e2e_02", "display_name": "Other Learner", "subject": "Mathematics"},
        ).status_code
        == 201
    )
    cross_err = client.post(
        "/students/stu_e2e_02/study-plan-progress",
        json={
            "plan_record_id": plan_rec_id,
            "subject": "Mathematics",
            "scenario": "late",
            "plan_duration_days": 7,
            "total_tasks": total_tasks,
            "completed_tasks": 1,
            "completed_task_ids": ["d1_t0"],
        },
    )
    assert cross_err.status_code == 400
