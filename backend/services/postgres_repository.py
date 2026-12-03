"""PostgreSQL implementation of StudentRepository using psycopg (v3)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Iterator
from urllib.parse import urlparse

from backend.services.student_repository import (
    ActualResultRecord,
    DatabaseConfigurationError,
    DuplicateStudentError,
    DuplicateUserError,
    InvalidReferenceError,
    PredictionHistoryRecord,
    StudentNotFoundError,
    StudentProfileRecord,
    StudentRepository,
    StudyPlanProgressRecord,
    UserAccountRecord,
    utc_now_iso,
)

POSTGRES_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY,
        email TEXT NOT NULL UNIQUE,
        display_name TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        is_active BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_users_email ON users (email)",
    """
    CREATE TABLE IF NOT EXISTS revoked_tokens (
        jti TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        expires_at BIGINT NOT NULL,
        revoked_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_revoked_tokens_expires ON revoked_tokens (expires_at)",
    """
    CREATE TABLE IF NOT EXISTS students (
        student_id TEXT PRIMARY KEY,
        owner_user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        display_name TEXT NOT NULL,
        subject TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_students_owner ON students (owner_user_id, updated_at)",
    """
    CREATE TABLE IF NOT EXISTS prediction_history (
        prediction_id TEXT PRIMARY KEY,
        student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
        model_name TEXT NOT NULL,
        model_family TEXT NOT NULL,
        subject TEXT NOT NULL,
        scenario TEXT NOT NULL,
        predicted_grade DOUBLE PRECISION NOT NULL,
        raw_prediction DOUBLE PRECISION,
        risk_category TEXT,
        notes TEXT,
        recorded_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_prediction_student_time ON prediction_history (student_id, recorded_at)",
    """
    CREATE TABLE IF NOT EXISTS actual_results (
        result_id TEXT PRIMARY KEY,
        student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
        subject TEXT NOT NULL,
        assessment_name TEXT NOT NULL,
        actual_grade DOUBLE PRECISION NOT NULL,
        linked_prediction_id TEXT REFERENCES prediction_history(prediction_id) ON DELETE SET NULL,
        notes TEXT,
        recorded_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_actual_student_time ON actual_results (student_id, recorded_at)",
    """
    CREATE TABLE IF NOT EXISTS study_plan_progress (
        plan_record_id TEXT PRIMARY KEY,
        student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
        subject TEXT NOT NULL,
        scenario TEXT NOT NULL,
        plan_duration_days INTEGER NOT NULL,
        total_tasks INTEGER NOT NULL,
        completed_tasks INTEGER NOT NULL,
        completion_percentage DOUBLE PRECISION NOT NULL,
        completed_task_ids_json TEXT NOT NULL DEFAULT '[]',
        predicted_grade DOUBLE PRECISION,
        plan_json TEXT,
        summary TEXT,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_study_plan_student_time ON study_plan_progress (student_id, updated_at)",
)


class PostgresStudentRepository(StudentRepository):
    """
    PostgreSQL-backed repository for authentication tokens, user accounts,
    student profiles, predictions, actual academic grades, and study progress.
    """

    def __init__(
        self,
        database_url: str,
        connect_fn: Callable[[], Any] | None = None,
    ) -> None:
        normalized = database_url.strip()
        if normalized.startswith("postgres://"):
            normalized = "postgresql://" + normalized[len("postgres://") :]
        if not normalized.startswith("postgresql://"):
            raise DatabaseConfigurationError(
                "PostgresStudentRepository requires a valid 'postgresql://...' DATABASE_URL."
            )
        self.database_url = normalized
        self._custom_connect_fn = connect_fn
        self._schema_lock = threading.Lock()
        self._initialized = False

    @staticmethod
    def redact_url(url: str) -> str:
        """Strip embedded credentials before logging or formatting diagnostics."""
        return re.sub(r"://[^@]+@", "://***:***@", url)

    def _resolve_connect_kwargs(self) -> dict[str, Any]:
        """Determine safe connection parameters including SSL defaults for external cloud Postgres."""
        kwargs: dict[str, Any] = {"connect_timeout": 10}
        parsed = urlparse(self.database_url)
        query_lower = (parsed.query or "").lower()
        explicit_env_ssl = os.getenv("POSTGRES_SSLMODE", "").strip()
        if "sslmode=" not in query_lower:
            if explicit_env_ssl:
                kwargs["sslmode"] = explicit_env_ssl
            else:
                host = (parsed.hostname or "").lower()
                if host.endswith(".render.com") or host.endswith(".amazonaws.com") or host.endswith(".neon.tech"):
                    kwargs["sslmode"] = "require"
        return kwargs

    def _open_connection(self) -> Any:
        if self._custom_connect_fn is not None:
            return self._custom_connect_fn()
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise DatabaseConfigurationError(
                "PostgreSQL driver 'psycopg' is not installed. Install psycopg[binary] "
                "from backend/requirements-render.txt or requirements.txt when using DATABASE_URL=postgresql://..."
            ) from exc

        conn_kwargs = self._resolve_connect_kwargs()
        try:
            return psycopg.connect(self.database_url, row_factory=dict_row, **conn_kwargs)
        except Exception as exc:
            raise DatabaseConfigurationError(
                f"Failed to connect to PostgreSQL ({self.redact_url(self.database_url)}): {type(exc).__name__}"
            ) from exc

    def _ensure_schema(self) -> None:
        if self._initialized:
            return
        with self._schema_lock:
            if self._initialized:
                return
            conn = self._open_connection()
            try:
                with conn.cursor() as cur:
                    for stmt in POSTGRES_SCHEMA_STATEMENTS:
                        cur.execute(stmt)
                conn.commit()
                self._initialized = True
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        self._ensure_schema()
        conn = self._open_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _is_unique_violation(exc: Exception) -> bool:
        sqlstate = getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)
        if sqlstate == "23505":
            return True
        name = type(exc).__name__.lower()
        return "unique" in name or "integrity" in name

    @staticmethod
    def _row_to_user(row: dict[str, Any]) -> UserAccountRecord:
        return UserAccountRecord(
            user_id=row["user_id"],
            email=row["email"],
            display_name=row["display_name"],
            password_hash=row["password_hash"],
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_student(row: dict[str, Any]) -> StudentProfileRecord:
        return StudentProfileRecord(
            student_id=row["student_id"],
            owner_user_id=row["owner_user_id"],
            display_name=row["display_name"],
            subject=row["subject"],
            academic_metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_prediction(row: dict[str, Any]) -> PredictionHistoryRecord:
        return PredictionHistoryRecord(
            prediction_id=row["prediction_id"],
            student_id=row["student_id"],
            model_name=row["model_name"],
            model_family=row["model_family"],
            subject=row["subject"],
            scenario=row["scenario"],
            predicted_grade=float(row["predicted_grade"]),
            raw_prediction=float(row["raw_prediction"]) if row["raw_prediction"] is not None else None,
            risk_category=row["risk_category"],
            notes=row["notes"],
            recorded_at=row["recorded_at"],
        )

    @staticmethod
    def _row_to_actual(row: dict[str, Any]) -> ActualResultRecord:
        return ActualResultRecord(
            result_id=row["result_id"],
            student_id=row["student_id"],
            subject=row["subject"],
            assessment_name=row["assessment_name"],
            actual_grade=float(row["actual_grade"]),
            linked_prediction_id=row["linked_prediction_id"],
            notes=row["notes"],
            recorded_at=row["recorded_at"],
        )

    @staticmethod
    def _row_to_study_plan(row: dict[str, Any]) -> StudyPlanProgressRecord:
        raw_task_ids = row.get("completed_task_ids_json", "[]")
        raw_plan = row.get("plan_json")
        raw_grade = row.get("predicted_grade")
        return StudyPlanProgressRecord(
            plan_record_id=row["plan_record_id"],
            student_id=row["student_id"],
            subject=row["subject"],
            scenario=row["scenario"],
            plan_duration_days=int(row["plan_duration_days"]),
            total_tasks=int(row["total_tasks"]),
            completed_tasks=int(row["completed_tasks"]),
            completion_percentage=float(row["completion_percentage"]),
            completed_task_ids=json.loads(raw_task_ids or "[]"),
            predicted_grade=float(raw_grade) if raw_grade is not None else None,
            study_plan_data=json.loads(raw_plan) if raw_plan else None,
            summary=row["summary"],
            updated_at=row["updated_at"],
        )

    def _require_student_exists(self, cur: Any, student_id: str) -> None:
        cur.execute("SELECT 1 FROM students WHERE student_id = %s", (student_id,))
        if cur.fetchone() is None:
            raise StudentNotFoundError(f"Student profile '{student_id}' was not found.")

    def create_user(
        self,
        email: str,
        display_name: str,
        password_hash: str,
    ) -> UserAccountRecord:
        user_id = f"usr_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        normalized_email = email.strip().lower()
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO users (user_id, email, display_name, password_hash, is_active, created_at, updated_at)
                        VALUES (%s, %s, %s, %s, TRUE, %s, %s)
                        """,
                        (user_id, normalized_email, display_name, password_hash, now, now),
                    )
        except Exception as exc:
            if self._is_unique_violation(exc):
                raise DuplicateUserError(
                    f"An account with email '{normalized_email}' already exists."
                ) from exc
            raise

        return UserAccountRecord(
            user_id=user_id,
            email=normalized_email,
            display_name=display_name,
            password_hash=password_hash,
            is_active=True,
            created_at=now,
            updated_at=now,
        )

    def get_user_by_email(self, email: str) -> UserAccountRecord | None:
        normalized_email = email.strip().lower()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM users WHERE email = %s",
                    (normalized_email,),
                )
                row = cur.fetchone()
        return self._row_to_user(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> UserAccountRecord | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM users WHERE user_id = %s", (user_id,))
                row = cur.fetchone()
        return self._row_to_user(row) if row is not None else None

    def revoke_token(self, jti: str, user_id: str, expires_at: int) -> None:
        now = utc_now_iso()
        now_ts = int(time.time())
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM revoked_tokens WHERE expires_at < %s", (now_ts,))
                cur.execute(
                    """
                    INSERT INTO revoked_tokens (jti, user_id, expires_at, revoked_at)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT(jti) DO NOTHING
                    """,
                    (jti, user_id, int(expires_at), now),
                )

    def is_token_revoked(self, jti: str) -> bool:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM revoked_tokens WHERE jti = %s", (jti,))
                return cur.fetchone() is not None

    def create_student(
        self,
        student_id: str,
        display_name: str,
        subject: str,
        academic_metadata: dict[str, Any],
        owner_user_id: str = "",
    ) -> StudentProfileRecord:
        now = utc_now_iso()
        metadata_json = json.dumps(academic_metadata or {})
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO students (student_id, owner_user_id, display_name, subject, metadata_json, created_at, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (student_id, owner_user_id, display_name, subject, metadata_json, now, now),
                    )
        except Exception as exc:
            if self._is_unique_violation(exc):
                raise DuplicateStudentError(
                    f"Student profile '{student_id}' already exists."
                ) from exc
            raise

        return StudentProfileRecord(
            student_id=student_id,
            owner_user_id=owner_user_id,
            display_name=display_name,
            subject=subject,
            academic_metadata=dict(academic_metadata or {}),
            created_at=now,
            updated_at=now,
        )

    def get_student(self, student_id: str) -> StudentProfileRecord | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM students WHERE student_id = %s", (student_id,))
                row = cur.fetchone()
        return self._row_to_student(row) if row is not None else None

    def list_students(
        self,
        subject: str | None = None,
        owner_user_id: str | None = None,
    ) -> list[StudentProfileRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if owner_user_id is not None:
            clauses.append("owner_user_id = %s")
            params.append(owner_user_id)
        if subject:
            clauses.append("subject = %s")
            params.append(subject)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM students {where_sql} ORDER BY updated_at DESC, student_id ASC"
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()
        return [self._row_to_student(r) for r in rows]

    def add_prediction(
        self,
        student_id: str,
        model_name: str,
        model_family: str,
        subject: str,
        scenario: str,
        predicted_grade: float,
        raw_prediction: float | None,
        risk_category: str | None,
        notes: str | None,
        recorded_at: str,
    ) -> PredictionHistoryRecord:
        pred_id = f"pred_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._require_student_exists(cur, student_id)
                cur.execute(
                    """
                    INSERT INTO prediction_history (
                        prediction_id, student_id, model_name, model_family, subject,
                        scenario, predicted_grade, raw_prediction, risk_category, notes, recorded_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        pred_id,
                        student_id,
                        model_name,
                        model_family,
                        subject,
                        scenario,
                        float(predicted_grade),
                        float(raw_prediction) if raw_prediction is not None else None,
                        risk_category,
                        notes,
                        recorded_at,
                    ),
                )
                cur.execute(
                    "UPDATE students SET updated_at = %s WHERE student_id = %s",
                    (now, student_id),
                )

        return PredictionHistoryRecord(
            prediction_id=pred_id,
            student_id=student_id,
            model_name=model_name,
            model_family=model_family,
            subject=subject,
            scenario=scenario,
            predicted_grade=float(predicted_grade),
            raw_prediction=float(raw_prediction) if raw_prediction is not None else None,
            risk_category=risk_category,
            notes=notes,
            recorded_at=recorded_at,
        )

    def list_predictions(self, student_id: str) -> list[PredictionHistoryRecord]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._require_student_exists(cur, student_id)
                cur.execute(
                    """
                    SELECT * FROM prediction_history
                    WHERE student_id = %s
                    ORDER BY recorded_at ASC, prediction_id ASC
                    """,
                    (student_id,),
                )
                rows = cur.fetchall()
        return [self._row_to_prediction(r) for r in rows]

    def add_actual_result(
        self,
        student_id: str,
        subject: str,
        assessment_name: str,
        actual_grade: float,
        linked_prediction_id: str | None,
        notes: str | None,
        recorded_at: str,
    ) -> ActualResultRecord:
        result_id = f"act_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._require_student_exists(cur, student_id)
                if linked_prediction_id is not None:
                    cur.execute(
                        "SELECT student_id FROM prediction_history WHERE prediction_id = %s",
                        (linked_prediction_id,),
                    )
                    pred_row = cur.fetchone()
                    if pred_row is None:
                        raise InvalidReferenceError(
                            f"Linked prediction '{linked_prediction_id}' was not found."
                        )
                    if pred_row["student_id"] != student_id:
                        raise InvalidReferenceError(
                            f"Linked prediction '{linked_prediction_id}' does not belong to student '{student_id}'."
                        )

                cur.execute(
                    """
                    INSERT INTO actual_results (
                        result_id, student_id, subject, assessment_name,
                        actual_grade, linked_prediction_id, notes, recorded_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        result_id,
                        student_id,
                        subject,
                        assessment_name,
                        float(actual_grade),
                        linked_prediction_id,
                        notes,
                        recorded_at,
                    ),
                )
                cur.execute(
                    "UPDATE students SET updated_at = %s WHERE student_id = %s",
                    (now, student_id),
                )

        return ActualResultRecord(
            result_id=result_id,
            student_id=student_id,
            subject=subject,
            assessment_name=assessment_name,
            actual_grade=float(actual_grade),
            linked_prediction_id=linked_prediction_id,
            notes=notes,
            recorded_at=recorded_at,
        )

    def list_actual_results(self, student_id: str) -> list[ActualResultRecord]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._require_student_exists(cur, student_id)
                cur.execute(
                    """
                    SELECT * FROM actual_results
                    WHERE student_id = %s
                    ORDER BY recorded_at ASC, result_id ASC
                    """,
                    (student_id,),
                )
                rows = cur.fetchall()
        return [self._row_to_actual(r) for r in rows]

    def upsert_study_plan_progress(
        self,
        student_id: str,
        subject: str,
        scenario: str,
        plan_duration_days: int,
        total_tasks: int,
        completed_tasks: int,
        completion_percentage: float,
        summary: str | None,
        plan_record_id: str | None = None,
        completed_task_ids: list[str] | None = None,
        predicted_grade: float | None = None,
        study_plan_data: dict[str, Any] | None = None,
    ) -> StudyPlanProgressRecord:
        now = utc_now_iso()
        record_id = plan_record_id or f"plan_{uuid.uuid4().hex[:12]}"
        task_ids_list = list(dict.fromkeys(completed_task_ids or []))
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._require_student_exists(cur, student_id)
                resolved_grade = predicted_grade
                resolved_plan_data = study_plan_data
                resolved_summary = summary
                if plan_record_id:
                    cur.execute(
                        """
                        SELECT student_id, predicted_grade, plan_json, summary
                        FROM study_plan_progress
                        WHERE plan_record_id = %s
                        """,
                        (plan_record_id,),
                    )
                    existing = cur.fetchone()
                    if existing is not None:
                        if existing["student_id"] != student_id:
                            raise InvalidReferenceError(
                                f"Study plan record '{plan_record_id}' belongs to another student."
                            )
                        if resolved_grade is None and existing["predicted_grade"] is not None:
                            resolved_grade = float(existing["predicted_grade"])
                        if resolved_plan_data is None and existing["plan_json"]:
                            resolved_plan_data = json.loads(existing["plan_json"])
                        if resolved_summary is None and existing.get("summary") is not None:
                            resolved_summary = existing["summary"]

                cur.execute(
                    """
                    INSERT INTO study_plan_progress (
                        plan_record_id, student_id, subject, scenario, plan_duration_days,
                        total_tasks, completed_tasks, completion_percentage,
                        completed_task_ids_json, predicted_grade, plan_json, summary, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(plan_record_id) DO UPDATE SET
                        subject = EXCLUDED.subject,
                        scenario = EXCLUDED.scenario,
                        plan_duration_days = EXCLUDED.plan_duration_days,
                        total_tasks = EXCLUDED.total_tasks,
                        completed_tasks = EXCLUDED.completed_tasks,
                        completion_percentage = EXCLUDED.completion_percentage,
                        completed_task_ids_json = EXCLUDED.completed_task_ids_json,
                        predicted_grade = COALESCE(EXCLUDED.predicted_grade, study_plan_progress.predicted_grade),
                        plan_json = COALESCE(EXCLUDED.plan_json, study_plan_progress.plan_json),
                        summary = COALESCE(EXCLUDED.summary, study_plan_progress.summary),
                        updated_at = EXCLUDED.updated_at
                    """,
                    (
                        record_id,
                        student_id,
                        subject,
                        scenario,
                        int(plan_duration_days),
                        int(total_tasks),
                        int(completed_tasks),
                        float(completion_percentage),
                        json.dumps(task_ids_list),
                        float(resolved_grade) if resolved_grade is not None else None,
                        json.dumps(resolved_plan_data) if resolved_plan_data is not None else None,
                        resolved_summary,
                        now,
                    ),
                )
                cur.execute(
                    "UPDATE students SET updated_at = %s WHERE student_id = %s",
                    (now, student_id),
                )

        return StudyPlanProgressRecord(
            plan_record_id=record_id,
            student_id=student_id,
            subject=subject,
            scenario=scenario,
            plan_duration_days=int(plan_duration_days),
            total_tasks=int(total_tasks),
            completed_tasks=int(completed_tasks),
            completion_percentage=float(completion_percentage),
            completed_task_ids=task_ids_list,
            predicted_grade=float(resolved_grade) if resolved_grade is not None else None,
            study_plan_data=resolved_plan_data,
            summary=resolved_summary,
            updated_at=now,
        )

    def list_study_plan_progress(self, student_id: str) -> list[StudyPlanProgressRecord]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._require_student_exists(cur, student_id)
                cur.execute(
                    """
                    SELECT * FROM study_plan_progress
                    WHERE student_id = %s
                    ORDER BY updated_at DESC, plan_record_id DESC
                    """,
                    (student_id,),
                )
                rows = cur.fetchall()
        return [self._row_to_study_plan(r) for r in rows]
