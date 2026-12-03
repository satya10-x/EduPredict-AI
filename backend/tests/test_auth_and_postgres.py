"""Security, authentication, ownership authorization, and Postgres repository tests."""

from __future__ import annotations

import sqlite3
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.auth_service import AuthService
from backend.services.postgres_repository import PostgresStudentRepository
from backend.services.student_repository import (
    DatabaseConfigurationError,
    DuplicateUserError,
    SqliteStudentRepository,
    create_student_repository,
)
from backend.services.student_service import StudentService
from scripts.migrate_sqlite_to_postgres import migrate_sqlite_to_postgres


@pytest.fixture()
def auth_client(tmp_path):
    """Provide an isolated SQLite DB shared by AuthService and StudentService."""
    db_file = tmp_path / "auth_test.sqlite3"
    repo = SqliteStudentRepository(db_path=db_file)
    orig_repo = app.state.student_repository
    orig_auth = app.state.auth_service
    orig_student = app.state.student_service

    app.state.student_repository = repo
    app.state.auth_service = AuthService(repository=repo, secret_key="unit-test-hmac-secret-key", token_ttl_seconds=60)
    app.state.student_service = StudentService(repository=repo)
    with TestClient(app) as client:
        yield client, repo, db_file

    app.state.student_repository = orig_repo
    app.state.auth_service = orig_auth
    app.state.student_service = orig_student


def _register_and_headers(client: TestClient, email: str, name: str, password: str = "StrongPass123!") -> tuple[dict[str, str], dict]:
    resp = client.post(
        "/auth/register",
        json={"email": email, "display_name": name, "password": password},
    )
    assert resp.status_code == 201
    body = resp.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body


def test_registration_argon2_hashing_and_duplicate_email(auth_client):
    """POST /auth/register stores Argon2id hash (never plaintext) and rejects duplicates with 409."""
    client, _, db_file = auth_client
    headers, reg = _register_and_headers(client, "Teacher@Example.com", "Prof. Taylor", "MySecretPass99!")
    assert reg["user"]["email"] == "teacher@example.com"
    assert reg["token_type"] == "bearer"
    assert "password" not in str(reg)

    # Inspect raw SQLite row to confirm plaintext password was NEVER persisted
    conn = sqlite3.connect(db_file)
    row = conn.execute(
        "SELECT password_hash FROM users WHERE email = ?",
        ("teacher@example.com",),
    ).fetchone()
    conn.close()
    assert row is not None
    assert row[0].startswith("$argon2id$")
    assert "MySecretPass99!" not in row[0]

    # Duplicate email returns 409 Conflict
    dup = client.post(
        "/auth/register",
        json={"email": "teacher@example.com", "display_name": "Duplicate", "password": "AnotherPassword1!"},
    )
    assert dup.status_code == 409

    # Protected /auth/me succeeds with returned token
    me = client.get("/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == "teacher@example.com"


def test_login_incorrect_password_expired_tampered_and_revoked_tokens(auth_client):
    """Login validates password, rejects bad passwords/unknown users, expires and revokes tokens cleanly."""
    client, repo, _ = auth_client
    headers, _ = _register_and_headers(client, "alice@edu.org", "Alice", "CorrectHorse1!")

    # Bad password & nonexistent account both fail with generic 401
    bad_pw = client.post("/auth/login", json={"email": "alice@edu.org", "password": "WrongPassword!"})
    assert bad_pw.status_code == 401
    assert bad_pw.json()["detail"] == "Invalid email or password."

    bad_user = client.post("/auth/login", json={"email": "nobody@edu.org", "password": "WrongPassword!"})
    assert bad_user.status_code == 401
    assert bad_user.json()["detail"] == "Invalid email or password."

    # Valid login issues fresh working Bearer token
    ok_login = client.post("/auth/login", json={"email": "alice@edu.org", "password": "CorrectHorse1!"})
    assert ok_login.status_code == 200
    login_token = ok_login.json()["access_token"]
    login_headers = {"Authorization": f"Bearer {login_token}"}
    assert client.get("/auth/me", headers=login_headers).status_code == 200

    # Tampered signature fails cleanly with 401
    tampered = login_token[:-4] + ("AAAA" if not login_token.endswith("AAAA") else "BBBB")
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {tampered}"}).status_code == 401

    # Expired token fails with 401
    user_rec = repo.get_user_by_email("alice@edu.org")
    assert user_rec is not None
    expired_tok, _ = app.state.auth_service.create_access_token(user_rec, ttl_seconds=-5)
    exp_resp = client.get("/auth/me", headers={"Authorization": f"Bearer {expired_tok}"})
    assert exp_resp.status_code == 401
    assert "expired" in exp_resp.json()["detail"].lower()

    # Logout revokes token jti immediately; subsequent calls return 401
    logout_resp = client.post("/auth/logout", headers=login_headers)
    assert logout_resp.status_code == 200
    assert logout_resp.json()["status"] == "logged_out"

    after_logout = client.get("/auth/me", headers=login_headers)
    assert after_logout.status_code == 401
    assert "revoked" in after_logout.json()["detail"].lower()

    # Initial registration token (different jti) remains valid until logged out
    assert client.get("/auth/me", headers=headers).status_code == 200


def test_all_student_endpoints_require_authentication(auth_client):
    """Every /students* endpoint denies unauthenticated requests with 401 Unauthorized."""
    client, _, _ = auth_client
    protected_calls = [
        ("GET", "/students", None),
        ("POST", "/students", {"student_id": "stu_unauth", "display_name": "X", "subject": "Mathematics"}),
        ("GET", "/students/stu_unauth", None),
        ("POST", "/students/stu_unauth/predictions", {"model_name": "LR", "model_family": "ml", "subject": "Mathematics", "scenario": "early", "predicted_grade": 11.0}),
        ("GET", "/students/stu_unauth/predictions", None),
        ("POST", "/students/stu_unauth/actual-results", {"subject": "Mathematics", "assessment_name": "Exam", "actual_grade": 12.0}),
        ("GET", "/students/stu_unauth/progress", None),
        ("POST", "/students/stu_unauth/study-plan-progress", {"subject": "Mathematics", "scenario": "early", "plan_duration_days": 7, "total_tasks": 5, "completed_tasks": 1}),
    ]
    for method, path, body in protected_calls:
        resp = client.request(method, path, json=body)
        assert resp.status_code == 401, f"{method} {path} returned {resp.status_code} instead of 401"


def test_student_ownership_isolation_prevents_cross_user_idor(auth_client):
    """Users can only list/read/write their own student profiles, predictions, actuals, and progress."""
    client, _, _ = auth_client
    headers_a, user_a = _register_and_headers(client, "usera@edu.org", "User A")
    headers_b, user_b = _register_and_headers(client, "userb@edu.org", "User B")

    # User A creates profile, prediction, actual grade, and study plan progress
    create_a = client.post(
        "/students",
        headers=headers_a,
        json={"student_id": "stu_owned_a", "display_name": "Student A1", "subject": "Mathematics"},
    )
    assert create_a.status_code == 201
    assert create_a.json()["owner_user_id"] == user_a["user"]["user_id"]

    assert (
        client.post(
            "/students/stu_owned_a/predictions",
            headers=headers_a,
            json={"model_name": "Random Forest Regressor", "model_family": "ml", "subject": "Mathematics", "scenario": "early", "predicted_grade": 14.0},
        ).status_code
        == 201
    )

    # User B lists students -> empty (does NOT see User A's student)
    list_b = client.get("/students", headers=headers_b)
    assert list_b.status_code == 200
    assert list_b.json()["total_students"] == 0

    # User B attempts direct IDOR reads & writes against User A's student -> 403 Forbidden
    idor_attempts = [
        ("GET", "/students/stu_owned_a", None),
        ("GET", "/students/stu_owned_a/predictions", None),
        ("GET", "/students/stu_owned_a/progress", None),
        ("POST", "/students/stu_owned_a/predictions", {"model_name": "LR", "model_family": "ml", "subject": "Mathematics", "scenario": "early", "predicted_grade": 5.0}),
        ("POST", "/students/stu_owned_a/actual-results", {"subject": "Mathematics", "assessment_name": "Hack", "actual_grade": 1.0}),
        ("POST", "/students/stu_owned_a/study-plan-progress", {"subject": "Mathematics", "scenario": "early", "plan_duration_days": 7, "total_tasks": 5, "completed_tasks": 5}),
    ]
    for method, path, payload in idor_attempts:
        resp = client.request(method, path, headers=headers_b, json=payload)
        assert resp.status_code == 403, f"Cross-user {method} {path} returned {resp.status_code}"

    # User B creates their own profile cleanly and only sees theirs
    assert (
        client.post(
            "/students",
            headers=headers_b,
            json={"student_id": "stu_owned_b", "display_name": "Student B1", "subject": "Portuguese"},
        ).status_code
        == 201
    )
    list_b_after = client.get("/students", headers=headers_b).json()
    assert list_b_after["total_students"] == 1
    assert list_b_after["students"][0]["student_id"] == "stu_owned_b"
    assert list_b_after["students"][0]["owner_user_id"] == user_b["user"]["user_id"]


def test_postgres_repository_sql_contract_and_transactions(monkeypatch):
    """Verify PostgresStudentRepository SQL queries, %s bindings, schema DDL, and transaction rollback."""
    executed: list[tuple[str, tuple]] = []

    class FakePsycopgUniqueError(Exception):
        sqlstate = "23505"

    class FakeCursor:
        def __init__(self, state):
            self.state = state
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def execute(self, sql, params=()):
            executed.append((" ".join(sql.split()), params))
            norm = " ".join(sql.split())
            if norm.startswith("INSERT INTO users"):
                user_id, email, display_name, password_hash, created_at, updated_at = params
                if any(u["email"] == email for u in self.state["users"].values()):
                    raise FakePsycopgUniqueError("duplicate email")
                self.state["users"][user_id] = {
                    "user_id": user_id,
                    "email": email,
                    "display_name": display_name,
                    "password_hash": password_hash,
                    "is_active": True,
                    "created_at": created_at,
                    "updated_at": updated_at,
                }
            elif norm.startswith("SELECT * FROM users WHERE email"):
                self._rows = [u for u in self.state["users"].values() if u["email"] == params[0]]
            elif norm.startswith("INSERT INTO revoked_tokens"):
                jti, uid, exp, rev_at = params
                self.state["revoked"][jti] = {"jti": jti, "user_id": uid, "expires_at": exp, "revoked_at": rev_at}
            elif norm.startswith("SELECT 1 FROM revoked_tokens"):
                self._rows = [{"ok": 1}] if params[0] in self.state["revoked"] else []
            elif norm.startswith("INSERT INTO students"):
                sid, owner_id, name, subj, meta_json, c_at, u_at = params
                self.state["students"][sid] = {
                    "student_id": sid,
                    "owner_user_id": owner_id,
                    "display_name": name,
                    "subject": subj,
                    "metadata_json": meta_json,
                    "created_at": c_at,
                    "updated_at": u_at,
                }
            elif norm.startswith("SELECT * FROM students WHERE owner_user_id = %s"):
                self._rows = [s for s in self.state["students"].values() if s["owner_user_id"] == params[0]]

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    shared_state = {"users": {}, "revoked": {}, "students": {}}
    commit_count = {"n": 0}
    rollback_count = {"n": 0}

    class FakeConn:
        def cursor(self):
            return FakeCursor(shared_state)

        def commit(self):
            commit_count["n"] += 1

        def rollback(self):
            rollback_count["n"] += 1

        def close(self):
            pass

    pg_repo = PostgresStudentRepository(
        database_url="postgres://user:pass@db.example.com:5432/edupredict",
        connect_fn=FakeConn,
    )
    assert pg_repo.database_url.startswith("postgresql://")

    u = pg_repo.create_user("pguser@edu.org", "PG User", "$argon2id$hash")
    assert pg_repo.get_user_by_email("pguser@edu.org") is not None

    with pytest.raises(DuplicateUserError):
        pg_repo.create_user("pguser@edu.org", "Dup PG User", "$argon2id$hash")
    assert rollback_count["n"] >= 1

    pg_repo.revoke_token("jti_pg_1", u.user_id, int(time.time()) + 300)
    assert pg_repo.is_token_revoked("jti_pg_1") is True

    stu = pg_repo.create_student(
        student_id="pg_stu_1",
        display_name="PG Student",
        subject="Mathematics",
        academic_metadata={"grade_level": "10"},
        owner_user_id=u.user_id,
    )
    assert stu.owner_user_id == u.user_id
    listed = pg_repo.list_students(owner_user_id=u.user_id)
    assert len(listed) == 1
    assert listed[0].student_id == "pg_stu_1"
    assert commit_count["n"] >= 4

    # Factory resolves PostgresStudentRepository from DATABASE_URL (normalized)
    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@db.example.com:5432/edupredict")
    created_repo = create_student_repository()
    assert isinstance(created_repo, PostgresStudentRepository)
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_postgres_study_plan_upsert_preserves_summary_when_none():
    """Verify None summary on PostgreSQL study-plan update preserves stored and returned summary."""
    executed_sql: list[str] = []
    state: dict[str, Any] = {
        "students": {"pg_stu_sp": {"student_id": "pg_stu_sp"}},
        "study_plans": {},
    }

    class FakeStudyPlanCursor:
        def __init__(self):
            self._rows: list[dict[str, Any]] = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def execute(self, sql, params=()):
            norm = " ".join(sql.split())
            executed_sql.append(norm)
            if norm.startswith("SELECT 1 FROM students WHERE student_id = %s"):
                self._rows = [{"ok": 1}] if params[0] in state["students"] else []
            elif norm.startswith("SELECT student_id, predicted_grade, plan_json, summary FROM study_plan_progress"):
                rec = state["study_plans"].get(params[0])
                self._rows = [dict(rec)] if rec is not None else []
            elif norm.startswith("INSERT INTO study_plan_progress"):
                (
                    plan_record_id,
                    student_id,
                    subject,
                    scenario,
                    plan_duration_days,
                    total_tasks,
                    completed_tasks,
                    completion_percentage,
                    completed_task_ids_json,
                    predicted_grade,
                    plan_json,
                    summary,
                    updated_at,
                ) = params
                existing = state["study_plans"].get(plan_record_id)
                if existing is None:
                    state["study_plans"][plan_record_id] = {
                        "plan_record_id": plan_record_id,
                        "student_id": student_id,
                        "subject": subject,
                        "scenario": scenario,
                        "plan_duration_days": plan_duration_days,
                        "total_tasks": total_tasks,
                        "completed_tasks": completed_tasks,
                        "completion_percentage": completion_percentage,
                        "completed_task_ids_json": completed_task_ids_json,
                        "predicted_grade": predicted_grade,
                        "plan_json": plan_json,
                        "summary": summary,
                        "updated_at": updated_at,
                    }
                else:
                    # Mirror PostgreSQL ON CONFLICT DO UPDATE COALESCE semantics
                    existing.update(
                        {
                            "subject": subject,
                            "scenario": scenario,
                            "plan_duration_days": plan_duration_days,
                            "total_tasks": total_tasks,
                            "completed_tasks": completed_tasks,
                            "completion_percentage": completion_percentage,
                            "completed_task_ids_json": completed_task_ids_json,
                            "predicted_grade": (
                                predicted_grade if predicted_grade is not None else existing["predicted_grade"]
                            ),
                            "plan_json": plan_json if plan_json is not None else existing["plan_json"],
                            "summary": summary if summary is not None else existing["summary"],
                            "updated_at": updated_at,
                        }
                    )
            elif norm.startswith("SELECT * FROM study_plan_progress WHERE student_id = %s"):
                self._rows = [
                    dict(r) for r in state["study_plans"].values() if r["student_id"] == params[0]
                ]

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class FakeConn:
        def cursor(self):
            return FakeStudyPlanCursor()

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    pg_repo = PostgresStudentRepository(
        database_url="postgresql://user:pass@db.example.com:5432/edupredict",
        connect_fn=FakeConn,
    )

    saved = pg_repo.upsert_study_plan_progress(
        student_id="pg_stu_sp",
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
    assert saved.summary == "Live PG Study Plan"

    updated = pg_repo.upsert_study_plan_progress(
        student_id="pg_stu_sp",
        subject="Mathematics",
        scenario="late",
        plan_duration_days=7,
        total_tasks=4,
        completed_tasks=2,
        completion_percentage=50.0,
        summary=None,
        plan_record_id=saved.plan_record_id,
        completed_task_ids=["d1_t0", "d1_t1"],
    )
    assert updated.summary == "Live PG Study Plan"
    assert updated.completed_task_ids == ["d1_t0", "d1_t1"]
    assert updated.predicted_grade == pytest.approx(13.25)
    assert updated.study_plan_data == {"summary": "Live PG Study Plan", "weekly_goals": [], "days": []}

    listed = pg_repo.list_study_plan_progress("pg_stu_sp")
    assert len(listed) == 1
    assert listed[0].summary == "Live PG Study Plan"
    assert any(
        "summary = COALESCE(EXCLUDED.summary, study_plan_progress.summary)" in sql
        for sql in executed_sql
    )


def test_migration_script_dry_run_is_non_destructive(tmp_path):
    """Dry-run migration reports accurate counts without altering source SQLite database."""
    db_file = tmp_path / "source.sqlite3"
    repo = SqliteStudentRepository(db_path=db_file)
    u = repo.create_user("mig@edu.org", "Migrator", "$argon2id$hash")
    repo.create_student("stu_mig_1", "Mig Student", "Portuguese", {}, owner_user_id=u.user_id)

    counts = migrate_sqlite_to_postgres(
        sqlite_path=db_file,
        postgres_url="postgresql://unused",
        dry_run=True,
    )
    assert counts["users"] == 1
    assert counts["students"] == 1
    assert repo.get_student("stu_mig_1") is not None


def test_strict_auth_secret_required_in_production_and_login_rate_limit(auth_client, monkeypatch):
    """Strict mode rejects missing/short AUTH_SECRET_KEY; 5 failed logins trigger HTTP 429 cooldown."""
    client, _, _ = auth_client
    _register_and_headers(client, "lockout@edu.org", "Lockout User", "LockoutPass123!")

    # Simulate production flag without AUTH_SECRET_KEY
    prod_auth = AuthService(repository=app.state.student_repository, max_failed_attempts=5, lockout_window_seconds=60)
    monkeypatch.setattr(app.state, "auth_service", prod_auth)
    monkeypatch.setenv("REQUIRE_AUTH_SECRET", "true")
    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    res_missing = client.post("/auth/login", json={"email": "lockout@edu.org", "password": "LockoutPass123!"})
    assert res_missing.status_code == 500
    assert "AUTH_SECRET_KEY" in res_missing.json()["detail"]

    monkeypatch.setenv("AUTH_SECRET_KEY", "short-key")
    res_short = client.post("/auth/login", json={"email": "lockout@edu.org", "password": "LockoutPass123!"})
    assert res_short.status_code == 500

    monkeypatch.delenv("REQUIRE_AUTH_SECRET", raising=False)
    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)

    # Brute-force throttling: 5 failed logins -> 6th blocked with 429 Too Many Requests
    for _ in range(5):
        bad = client.post("/auth/login", json={"email": "lockout@edu.org", "password": "WrongPassword!"})
        assert bad.status_code == 401
    throttled = client.post("/auth/login", json={"email": "lockout@edu.org", "password": "LockoutPass123!"})
    assert throttled.status_code == 429
    assert "Retry-After" in throttled.headers


def test_postgres_url_redaction_and_ssl_defaults(monkeypatch):
    """Postgres URL redaction masks credentials and Render hosts default to sslmode=require."""
    pg = PostgresStudentRepository("postgres://admin:SuperSecretPass@dpg-1234.oregon-postgres.render.com:5432/edupredict")
    redacted = pg.redact_url(pg.database_url)
    assert "SuperSecretPass" not in redacted
    assert "***:***" in redacted

    monkeypatch.delenv("POSTGRES_SSLMODE", raising=False)
    kwargs = pg._resolve_connect_kwargs()
    assert kwargs["sslmode"] == "require"

    local_pg = PostgresStudentRepository("postgresql://user:pass@localhost:5432/localdb")
    assert "sslmode" not in local_pg._resolve_connect_kwargs()


def test_e2e_12_step_auth_and_backend_restart_persistence(tmp_path):
    """
    Execute the complete 12-step authentication + persistence + restart workflow across two
    separate OS backend processes:
    Register A -> Login A -> Create Student -> Save Prediction -> Save Study Plan -> Record Actual
    -> Logout -> Restart Backend -> Verify revoked token still rejected -> Login A -> Verify all
    records persist -> Register B -> Verify B cannot access A's records.
    """
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    db_file = tmp_path / "restart_persistence.sqlite3"
    token_record_file = tmp_path / "phase1_tokens.json"
    repo_root = str(Path(__file__).resolve().parent.parent.parent)

    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file}"
    env["EDUPREDICT_DB_PATH"] = str(db_file)
    env["AUTH_SECRET_KEY"] = "restart-test-fixed-hmac-secret-32chars"
    env["ENABLE_KERAS_MODELS"] = "false"

    phase1_script = f"""
import json
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.main import app
from backend.tests.test_api import sample_student_payload
from backend.tests.test_study_plan import make_valid_generated_plan

class FakeModels:
    def generate_content(self, model, contents, config):
        return SimpleNamespace(text=json.dumps(make_valid_generated_plan(7)))

class FakeClient:
    def __init__(self, api_key: str):
        self.models = FakeModels()

with TestClient(app) as client:
    # 1. Register user A
    reg = client.post("/auth/register", json={{"email": "usera@restart.org", "display_name": "User A", "password": "RestartPassA1!"}})
    assert reg.status_code == 201

    # 2. Log in as user A
    login = client.post("/auth/login", json={{"email": "usera@restart.org", "password": "RestartPassA1!"}})
    assert login.status_code == 200
    tok_a = login.json()["access_token"]
    hdr_a = {{"Authorization": f"Bearer {{tok_a}}"}}

    # 3. Create student profile
    stu = client.post("/students", headers=hdr_a, json={{"student_id": "stu_restart_01", "display_name": "Restart Learner", "subject": "Mathematics"}})
    assert stu.status_code == 201

    # 4. Predict & save prediction
    stud_payload = sample_student_payload(include_grades=True)
    pred = client.post("/predict", json={{"subject": "Mathematics", "scenario": "late", "model_type": "ml", "student": stud_payload}}).json()
    saved_pred = client.post(
        "/students/stu_restart_01/predictions",
        headers=hdr_a,
        json={{
            "model_name": pred["prediction"]["model_name"],
            "model_family": "ml",
            "subject": "Mathematics",
            "scenario": "late",
            "predicted_grade": pred["prediction"]["predicted_grade"],
            "raw_prediction": pred["prediction"]["raw_prediction"],
            "risk_category": "Low",
        }},
    )
    assert saved_pred.status_code == 201
    pred_id = saved_pred.json()["prediction_id"]

    # 5. Generate & save study plan
    with patch.dict("os.environ", {{"GEMINI_API_KEY": "dummy-restart-key"}}), patch("backend.services.gemini_service.genai.Client", FakeClient):
        sp = client.post("/study-plan", json={{"subject": "Mathematics", "scenario": "late", "predicted_grade": pred["prediction"]["predicted_grade"], "plan_duration_days": 7, "daily_study_minutes": 60, "student": stud_payload}}).json()
    assert sp["gemini_status"] == "success"
    sp_save = client.post(
        "/students/stu_restart_01/study-plan-progress",
        headers=hdr_a,
        json={{
            "subject": "Mathematics",
            "scenario": "late",
            "plan_duration_days": 7,
            "total_tasks": 14,
            "completed_tasks": 1,
            "completed_task_ids": ["d1_t0"],
            "predicted_grade": pred["prediction"]["predicted_grade"],
            "study_plan": sp["study_plan"],
            "summary": sp["study_plan"]["summary"],
        }},
    )
    assert sp_save.status_code == 201

    # 6. Record actual grade
    act = client.post(
        "/students/stu_restart_01/actual-results",
        headers=hdr_a,
        json={{
            "subject": "Mathematics",
            "assessment_name": "Final Exam G3",
            "actual_grade": 15.0,
            "linked_prediction_id": pred_id,
        }},
    )
    assert act.status_code == 201

    # 7. Log out
    lo = client.post("/auth/logout", headers=hdr_a)
    assert lo.status_code == 200
    assert client.get("/auth/me", headers=hdr_a).status_code == 401

    with open({json.dumps(str(token_record_file))}, "w") as fh:
        json.dump({{"revoked_tok": tok_a, "pred_id": pred_id}}, fh)
print("PHASE1_OK")
"""
    p1 = subprocess.run([sys.executable, "-c", phase1_script], cwd=repo_root, env=env, capture_output=True, text=True, check=True)
    assert "PHASE1_OK" in p1.stdout

    # 8. Brand-new process restart against same persisted DB & AUTH_SECRET_KEY
    phase2_script = f"""
import json
from fastapi.testclient import TestClient
from backend.main import app

with open({json.dumps(str(token_record_file))}) as fh:
    state = json.load(fh)

with TestClient(app) as client:
    # Logged-out token from previous process stays revoked after restart
    assert client.get("/auth/me", headers={{"Authorization": f"Bearer {{state['revoked_tok']}}"}}).status_code == 401

    # 9. Log in again after backend restart
    login2 = client.post("/auth/login", json={{"email": "usera@restart.org", "password": "RestartPassA1!"}})
    assert login2.status_code == 200
    hdr_a2 = {{"Authorization": f"Bearer {{login2.json()['access_token']}}"}}

    # 10. Verify ALL records persist cleanly across restart
    prog = client.get("/students/stu_restart_01/progress", headers=hdr_a2)
    assert prog.status_code == 200
    pbody = prog.json()
    assert pbody["prediction_count"] == 1
    assert pbody["actual_result_count"] == 1
    assert pbody["study_plan_count"] == 1
    assert pbody["study_plan_records"][0]["completed_task_ids"] == ["d1_t0"]
    assert pbody["study_plan_records"][0]["study_plan"] is not None
    assert pbody["predicted_vs_actual"][0]["match_source"] == "explicit_link"
    assert pbody["predicted_vs_actual"][0]["matched_prediction_id"] == state["pred_id"]

    # 11. Register user B
    reg_b = client.post("/auth/register", json={{"email": "userb@restart.org", "display_name": "User B", "password": "RestartPassB1!"}})
    assert reg_b.status_code == 201
    hdr_b = {{"Authorization": f"Bearer {{reg_b.json()['access_token']}}"}}

    # 12. Confirm user B cannot list or access user A's records
    assert client.get("/students", headers=hdr_b).json()["total_students"] == 0
    assert client.get("/students/stu_restart_01", headers=hdr_b).status_code == 403
    assert client.get("/students/stu_restart_01/predictions", headers=hdr_b).status_code == 403
    assert client.get("/students/stu_restart_01/progress", headers=hdr_b).status_code == 403
    assert client.post("/students/stu_restart_01/actual-results", headers=hdr_b, json={{"subject": "Mathematics", "assessment_name": "Tamper", "actual_grade": 1.0}}).status_code == 403
print("PHASE2_RESTART_OK")
"""
    p2 = subprocess.run([sys.executable, "-c", phase2_script], cwd=repo_root, env=env, capture_output=True, text=True, check=True)
    assert "PHASE2_RESTART_OK" in p2.stdout
