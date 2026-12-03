"""
Opt-in integration test suite verifying PostgresStudentRepository against a real
PostgreSQL database ONLY when EDUPREDICT_TEST_POSTGRES_URL is explicitly configured.

Never falls back to SQLite and never runs destructive commands against existing data.
"""

from __future__ import annotations

import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from dotenv import load_dotenv

from backend.schemas import UserLoginRequest, UserRegisterRequest
from backend.services.auth_service import AuthService, AuthenticationError
from backend.services.postgres_repository import PostgresStudentRepository
from backend.services.student_repository import (
    DuplicateStudentError,
    DuplicateUserError,
    InvalidReferenceError,
    StudentNotFoundError,
)

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=False)
LIVE_PG_URL = os.getenv("EDUPREDICT_TEST_POSTGRES_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not LIVE_PG_URL,
    reason="Opt-in real PostgreSQL validation skipped (EDUPREDICT_TEST_POSTGRES_URL not set).",
)


def _cleanup_test_user(repo: PostgresStudentRepository, user_id: str) -> None:
    """Remove only records owned by this test run's temporary user."""
    with repo._connect() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM users WHERE user_id = %s", (user_id,))


def _count_rows(
    repo: PostgresStudentRepository,
    table: str,
    column: str,
    value: str,
) -> int:
    """Safely count leftover rows for cleanup verification without requiring student existence."""
    allowed_tables = {
        "prediction_history": "student_id",
        "actual_results": "student_id",
        "study_plan_progress": "student_id",
        "revoked_tokens": "user_id",
    }
    if allowed_tables.get(table) != column:
        raise ValueError(f"Unsupported count lookup: {table}.{column}")
    with repo._connect() as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) AS cnt FROM {table} WHERE {column} = %s", (value,))
            row = cur.fetchone()
            return int(row["cnt"]) if row is not None else 0


def test_live_postgres_repository_crud_isolation_and_rollback(monkeypatch):
    """Verify real PostgreSQL DDL, ownership isolation, AuthService persistence, FKs, and rollback."""
    monkeypatch.setenv("AUTH_SECRET_KEY", "live-pg-integration-secret-key-at-least-32-chars")
    repo = PostgresStudentRepository(database_url=LIVE_PG_URL)
    auth = AuthService(repository=repo)
    suffix = uuid.uuid4().hex[:8]
    user_a = None
    user_b = None
    stu_a_id = f"pg_stu_a_{suffix}"
    stu_b_id = f"pg_stu_b_{suffix}"
    test_passed = False

    try:
        reg_a = auth.register(
            UserRegisterRequest(
                email=f"pg_live_a_{suffix}@example.com",
                display_name="Live PG User A",
                password="StrongPassA123!",
            )
        )
        reg_b = auth.register(
            UserRegisterRequest(
                email=f"pg_live_b_{suffix}@example.com",
                display_name="Live PG User B",
                password="StrongPassB123!",
            )
        )
        user_a = reg_a.user
        user_b = reg_b.user
        with pytest.raises(DuplicateUserError):
            repo.create_user(f"pg_live_a_{suffix}@example.com", "Dup PG", "$argon2id$dummy")

        # Verify Argon2id password verification + JWT issuance/verification
        login_a = auth.login(
            UserLoginRequest(email=f"pg_live_a_{suffix}@example.com", password="StrongPassA123!")
        )
        token_a = login_a.access_token
        principal_a = auth.decode_and_verify_token(token_a)
        assert principal_a.user.user_id == user_a.user_id

        created_a = repo.create_student(
            student_id=stu_a_id,
            display_name="Live PG Student A",
            subject="Mathematics",
            academic_metadata={"cohort": "2026"},
            owner_user_id=user_a.user_id,
        )
        repo.create_student(
            student_id=stu_b_id,
            display_name="Live PG Student B",
            subject="Portuguese",
            academic_metadata={"cohort": "2026"},
            owner_user_id=user_b.user_id,
        )
        assert created_a.owner_user_id == user_a.user_id

        # Ownership isolation across two real PostgreSQL users
        listed_a = [s.student_id for s in repo.list_students(owner_user_id=user_a.user_id)]
        listed_b = [s.student_id for s in repo.list_students(owner_user_id=user_b.user_id)]
        assert listed_a == [stu_a_id]
        assert listed_b == [stu_b_id]

        with pytest.raises(DuplicateStudentError):
            repo.create_student(stu_a_id, "Dup Stu", "Mathematics", {}, owner_user_id=user_a.user_id)

        pred = repo.add_prediction(
            student_id=stu_a_id,
            model_name="Random Forest Regressor",
            model_family="ml",
            subject="Mathematics",
            scenario="late",
            predicted_grade=13.25,
            raw_prediction=13.251,
            risk_category="Low",
            notes=None,
            recorded_at="2026-12-01T10:00:00+00:00",
        )
        actual = repo.add_actual_result(
            student_id=stu_a_id,
            subject="Mathematics",
            assessment_name="Term 1",
            actual_grade=14.0,
            linked_prediction_id=pred.prediction_id,
            notes=None,
            recorded_at="2026-12-02T10:00:00+00:00",
        )
        assert actual.linked_prediction_id == pred.prediction_id

        # Verify study-plan JSON & completed task persistence + partial update preservation
        sp_saved = repo.upsert_study_plan_progress(
            student_id=stu_a_id,
            subject="Mathematics",
            scenario="late",
            plan_duration_days=7,
            total_tasks=4,
            completed_tasks=1,
            completion_percentage=25.0,
            summary="Live PG Study Plan",
            completed_task_ids=["d1_t0"],
            predicted_grade=13.25,
            study_plan_data={"summary": "Live PG Study Plan", "weekly_goals": [], "days": []},
        )
        sp_updated = repo.upsert_study_plan_progress(
            student_id=stu_a_id,
            subject="Mathematics",
            scenario="late",
            plan_duration_days=7,
            total_tasks=4,
            completed_tasks=2,
            completion_percentage=50.0,
            summary=None,
            plan_record_id=sp_saved.plan_record_id,
            completed_task_ids=["d1_t0", "d1_t1"],
        )
        assert sp_updated.completed_task_ids == ["d1_t0", "d1_t1"]
        assert sp_updated.study_plan_data is not None
        assert sp_updated.summary == "Live PG Study Plan"
        persisted_plans = repo.list_study_plan_progress(stu_a_id)
        assert len(persisted_plans) == 1
        assert persisted_plans[0].summary == "Live PG Study Plan"
        assert persisted_plans[0].completed_task_ids == ["d1_t0", "d1_t1"]
        assert persisted_plans[0].predicted_grade == pytest.approx(13.25)
        assert persisted_plans[0].study_plan_data == {"summary": "Live PG Study Plan", "weekly_goals": [], "days": []}

        # Repository guard and PostgreSQL foreign-key constraints reject invalid references & roll back
        with pytest.raises(StudentNotFoundError):
            repo.add_prediction(
                student_id=f"missing_stu_{suffix}",
                model_name="Random Forest Regressor",
                model_family="ml",
                subject="Mathematics",
                scenario="early",
                predicted_grade=11.0,
                raw_prediction=11.0,
                risk_category="Moderate",
                notes=None,
                recorded_at="2026-12-03T09:00:00+00:00",
            )

        import psycopg
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            with repo._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO prediction_history (
                            prediction_id, student_id, model_name, model_family,
                            subject, scenario, predicted_grade, recorded_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            f"pred_fk_{suffix}",
                            f"missing_stu_{suffix}",
                            "Random Forest Regressor",
                            "ml",
                            "Mathematics",
                            "early",
                            11.0,
                            "2026-12-03T09:00:00+00:00",
                        ),
                    )
        assert _count_rows(repo, "prediction_history", "student_id", f"missing_stu_{suffix}") == 0

        with pytest.raises(InvalidReferenceError):
            repo.add_actual_result(
                student_id=stu_a_id,
                subject="Mathematics",
                assessment_name="Invalid Link",
                actual_grade=15.0,
                linked_prediction_id="pred_nonexistent",
                notes=None,
                recorded_at="2026-12-03T10:00:00+00:00",
            )
        assert len(repo.list_actual_results(stu_a_id)) == 1

        # Logout revocation persists across fresh repository & AuthService instances
        auth.logout(principal_a)
        fresh_repo = PostgresStudentRepository(database_url=LIVE_PG_URL)
        fresh_auth = AuthService(repository=fresh_repo)
        with pytest.raises(AuthenticationError):
            fresh_auth.decode_and_verify_token(token_a)
        test_passed = True
    finally:
        cleanup_errors: list[Exception] = []
        for temp_user in (user_a, user_b):
            if temp_user is not None:
                try:
                    _cleanup_test_user(repo, temp_user.user_id)
                except Exception as exc:
                    cleanup_errors.append(exc)

        if test_passed:
            if cleanup_errors:
                raise cleanup_errors[0]
            assert repo.get_student(stu_a_id) is None
            assert repo.get_student(stu_b_id) is None
            assert _count_rows(repo, "prediction_history", "student_id", stu_a_id) == 0
            assert _count_rows(repo, "actual_results", "student_id", stu_a_id) == 0
            assert _count_rows(repo, "study_plan_progress", "student_id", stu_a_id) == 0
            assert _count_rows(repo, "revoked_tokens", "user_id", user_a.user_id) == 0


def test_live_postgres_concurrent_writes():
    """Verify multi-threaded concurrent writes against real PostgreSQL succeed cleanly."""
    repo = PostgresStudentRepository(database_url=LIVE_PG_URL)
    suffix = uuid.uuid4().hex[:8]
    user = repo.create_user(f"pg_conc_{suffix}@example.com", "PG Concurrent", "$argon2id$dummy")
    stu_id = f"pg_conc_stu_{suffix}"
    test_passed = False
    try:
        repo.create_student(stu_id, "PG Conc Student", "Portuguese", {}, owner_user_id=user.user_id)
        def insert_pred(i: int) -> str:
            return repo.add_prediction(
                student_id=stu_id,
                model_name="Linear Regression",
                model_family="ml",
                subject="Portuguese",
                scenario="late",
                predicted_grade=12.0 + (i % 5),
                raw_prediction=12.0 + (i % 5),
                risk_category="Low",
                notes=None,
                recorded_at=f"2026-12-01T10:00:{i:02d}+00:00",
            ).prediction_id

        with ThreadPoolExecutor(max_workers=6) as pool:
            ids = [f.result() for f in [pool.submit(insert_pred, idx) for idx in range(10)]]

        assert len(set(ids)) == 10
        assert len(repo.list_predictions(stu_id)) == 10
        test_passed = True
    finally:
        try:
            _cleanup_test_user(repo, user.user_id)
        except Exception:
            if test_passed:
                raise
        if test_passed:
            assert repo.get_student(stu_id) is None
            assert _count_rows(repo, "prediction_history", "student_id", stu_id) == 0
