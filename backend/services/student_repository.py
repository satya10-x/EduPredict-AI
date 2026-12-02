"""Persistence abstraction and SQLite/PostgreSQL repository factory for EduPredict AI."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "edupredict_students.sqlite3"


class DuplicateStudentError(Exception):
    """Raised when creating a student profile with an already existing student_id."""


class StudentNotFoundError(Exception):
    """Raised when referencing a student_id that does not exist."""


class InvalidReferenceError(Exception):
    """Raised when a linked prediction or resource reference is invalid for a student."""


class DuplicateUserError(Exception):
    """Raised when registering an account with an already registered email."""


class ForbiddenStudentAccessError(Exception):
    """Raised when an authenticated user attempts to access another user's student record."""


class DatabaseConfigurationError(RuntimeError):
    """Raised when database environment configuration is invalid or unsupported."""


@dataclass(frozen=True)
class DatabaseConfig:
    """Environment-driven database configuration supporting SQLite now and PostgreSQL in production."""

    backend: Literal["sqlite", "postgresql"]
    database_url: str
    sqlite_path: Path | None = None

    @classmethod
    def from_env(cls, db_path_override: Path | str | None = None) -> "DatabaseConfig":
        if db_path_override is not None:
            p = Path(db_path_override)
            return cls(backend="sqlite", database_url=f"sqlite:///{p}", sqlite_path=p)

        raw_url = os.getenv("DATABASE_URL", "").strip()
        if raw_url:
            lower = raw_url.lower()
            if lower.startswith("postgresql://") or lower.startswith("postgres://"):
                normalized = (
                    "postgresql://" + raw_url[len("postgres://") :]
                    if lower.startswith("postgres://")
                    else raw_url
                )
                return cls(backend="postgresql", database_url=normalized, sqlite_path=None)
            if lower.startswith("sqlite:///"):
                raw_sqlite = raw_url[len("sqlite:///") :]
                sqlite_p = Path(":memory:") if raw_sqlite == ":memory:" else Path(raw_sqlite)
                return cls(backend="sqlite", database_url=raw_url, sqlite_path=sqlite_p)
            raise DatabaseConfigurationError(
                "Unsupported DATABASE_URL scheme. Expected 'sqlite:///...' or 'postgresql://...'."
            )

        env_path = os.getenv("EDUPREDICT_DB_PATH", "").strip()
        resolved = Path(env_path) if env_path else DEFAULT_DB_PATH
        return cls(backend="sqlite", database_url=f"sqlite:///{resolved}", sqlite_path=resolved)


@dataclass(frozen=True)
class UserAccountRecord:
    user_id: str
    email: str
    display_name: str
    password_hash: str
    is_active: bool
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StudentProfileRecord:
    student_id: str
    owner_user_id: str
    display_name: str
    subject: str
    academic_metadata: dict[str, Any]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class PredictionHistoryRecord:
    prediction_id: str
    student_id: str
    model_name: str
    model_family: str
    subject: str
    scenario: str
    predicted_grade: float
    raw_prediction: float | None
    risk_category: str | None
    notes: str | None
    recorded_at: str


@dataclass(frozen=True)
class ActualResultRecord:
    result_id: str
    student_id: str
    subject: str
    assessment_name: str
    actual_grade: float
    linked_prediction_id: str | None
    notes: str | None
    recorded_at: str


@dataclass(frozen=True)
class StudyPlanProgressRecord:
    plan_record_id: str
    student_id: str
    subject: str
    scenario: str
    plan_duration_days: int
    total_tasks: int
    completed_tasks: int
    completion_percentage: float
    completed_task_ids: list[str]
    predicted_grade: float | None
    study_plan_data: dict[str, Any] | None
    summary: str | None
    updated_at: str


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def normalize_timestamp(ts: datetime | str | None) -> str:
    """Normalize an optional datetime or ISO string to UTC ISO-8601 text."""
    if ts is None:
        return utc_now_iso()
    if isinstance(ts, str):
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    else:
        parsed = ts
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.isoformat()


class StudentRepository(ABC):
    """Abstract persistence interface shared by SQLite (dev) and PostgreSQL (production)."""

    @abstractmethod
    def create_user(
        self,
        email: str,
        display_name: str,
        password_hash: str,
    ) -> UserAccountRecord:
        """Create and persist a new user account."""

    @abstractmethod
    def get_user_by_email(self, email: str) -> UserAccountRecord | None:
        """Fetch user account by normalized email address."""

    @abstractmethod
    def get_user_by_id(self, user_id: str) -> UserAccountRecord | None:
        """Fetch user account by user_id."""

    @abstractmethod
    def revoke_token(self, jti: str, user_id: str, expires_at: int) -> None:
        """Record a revoked access token identifier (jti) until its expiration."""

    @abstractmethod
    def is_token_revoked(self, jti: str) -> bool:
        """Return True if a token jti has been revoked."""

    @abstractmethod
    def create_student(
        self,
        student_id: str,
        display_name: str,
        subject: str,
        academic_metadata: dict[str, Any],
        owner_user_id: str = "",
    ) -> StudentProfileRecord:
        """Create and persist a new student profile owned by owner_user_id."""

    @abstractmethod
    def get_student(self, student_id: str) -> StudentProfileRecord | None:
        """Fetch a single student profile by ID, or None if missing."""

    @abstractmethod
    def list_students(
        self,
        subject: str | None = None,
        owner_user_id: str | None = None,
    ) -> list[StudentProfileRecord]:
        """List student profiles filtered optionally by owner and subject."""

    @abstractmethod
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
        """Persist a prediction event for a student."""

    @abstractmethod
    def list_predictions(self, student_id: str) -> list[PredictionHistoryRecord]:
        """Return chronological prediction history for a student."""

    @abstractmethod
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
        """Persist a recorded actual academic grade for a student."""

    @abstractmethod
    def list_actual_results(self, student_id: str) -> list[ActualResultRecord]:
        """Return chronological actual academic grades for a student."""

    @abstractmethod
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
        """Insert or update study-plan completion progress linked to a student."""

    @abstractmethod
    def list_study_plan_progress(self, student_id: str) -> list[StudyPlanProgressRecord]:
        """List study-plan completion records for a student ordered newest first."""


class SqliteStudentRepository(StudentRepository):
    """Thread-safe SQLite repository storing users, revoked tokens, students, and progress."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.config = DatabaseConfig.from_env(db_path_override=db_path)
        if self.config.backend != "sqlite" or self.config.sqlite_path is None:
            raise DatabaseConfigurationError(
                "SqliteStudentRepository requires a SQLite configuration."
            )
        self.db_path = self.config.sqlite_path
        self._lock = threading.Lock()
        self._initialized = False

    def _open_connection(self) -> sqlite3.Connection:
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    def _ensure_schema(self) -> None:
        if self._initialized:
            return
        setup_conn = self._open_connection()
        try:
            if str(self.db_path) != ":memory:":
                setup_conn.execute("PRAGMA journal_mode = WAL;")
                setup_conn.execute("PRAGMA synchronous = NORMAL;")
            setup_conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);

                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    jti TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    expires_at INTEGER NOT NULL,
                    revoked_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_revoked_tokens_expires
                    ON revoked_tokens (expires_at);

                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL DEFAULT '',
                    display_name TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS prediction_history (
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
                    recorded_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_prediction_student_time
                    ON prediction_history (student_id, recorded_at);

                CREATE TABLE IF NOT EXISTS actual_results (
                    result_id TEXT PRIMARY KEY,
                    student_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    assessment_name TEXT NOT NULL,
                    actual_grade REAL NOT NULL,
                    linked_prediction_id TEXT,
                    notes TEXT,
                    recorded_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
                    FOREIGN KEY (linked_prediction_id) REFERENCES prediction_history(prediction_id) ON DELETE SET NULL
                );

                CREATE INDEX IF NOT EXISTS idx_actual_student_time
                    ON actual_results (student_id, recorded_at);

                CREATE TABLE IF NOT EXISTS study_plan_progress (
                    plan_record_id TEXT PRIMARY KEY,
                    student_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    plan_duration_days INTEGER NOT NULL,
                    total_tasks INTEGER NOT NULL,
                    completed_tasks INTEGER NOT NULL,
                    completion_percentage REAL NOT NULL,
                    completed_task_ids_json TEXT NOT NULL DEFAULT '[]',
                    predicted_grade REAL,
                    plan_json TEXT,
                    summary TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_study_plan_student_time
                    ON study_plan_progress (student_id, updated_at);
                """
            )
            # Non-destructive additive column checks for legacy local SQLite DBs
            student_cols = {
                row["name"]
                for row in setup_conn.execute("PRAGMA table_info(students);").fetchall()
            }
            if "owner_user_id" not in student_cols:
                setup_conn.execute(
                    "ALTER TABLE students ADD COLUMN owner_user_id TEXT NOT NULL DEFAULT '';"
                )
            setup_conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_students_owner ON students (owner_user_id, updated_at);"
            )

            plan_cols = {
                row["name"]
                for row in setup_conn.execute("PRAGMA table_info(study_plan_progress);").fetchall()
            }
            if "completed_task_ids_json" not in plan_cols:
                setup_conn.execute(
                    "ALTER TABLE study_plan_progress ADD COLUMN completed_task_ids_json TEXT NOT NULL DEFAULT '[]';"
                )
            if "predicted_grade" not in plan_cols:
                setup_conn.execute("ALTER TABLE study_plan_progress ADD COLUMN predicted_grade REAL;")
            if "plan_json" not in plan_cols:
                setup_conn.execute("ALTER TABLE study_plan_progress ADD COLUMN plan_json TEXT;")
            setup_conn.commit()
            self._initialized = True
        finally:
            setup_conn.close()

    @contextmanager
    def _connect(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._ensure_schema()
            conn = self._open_connection()
            try:
                if write:
                    conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> UserAccountRecord:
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
    def _row_to_student(row: sqlite3.Row) -> StudentProfileRecord:
        return StudentProfileRecord(
            student_id=row["student_id"],
            owner_user_id=row["owner_user_id"] if "owner_user_id" in row.keys() else "",
            display_name=row["display_name"],
            subject=row["subject"],
            academic_metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_prediction(row: sqlite3.Row) -> PredictionHistoryRecord:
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
    def _row_to_actual(row: sqlite3.Row) -> ActualResultRecord:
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
    def _row_to_study_plan(row: sqlite3.Row) -> StudyPlanProgressRecord:
        raw_task_ids = row["completed_task_ids_json"] if "completed_task_ids_json" in row.keys() else "[]"
        raw_plan = row["plan_json"] if "plan_json" in row.keys() else None
        raw_grade = row["predicted_grade"] if "predicted_grade" in row.keys() else None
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

    def _require_student_exists(self, conn: sqlite3.Connection, student_id: str) -> None:
        row = conn.execute(
            "SELECT 1 FROM students WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        if row is None:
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
            with self._connect(write=True) as conn:
                conn.execute(
                    """
                    INSERT INTO users (user_id, email, display_name, password_hash, is_active, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 1, ?, ?)
                    """,
                    (user_id, normalized_email, display_name, password_hash, now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateUserError(
                f"An account with email '{normalized_email}' already exists."
            ) from exc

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
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (normalized_email,),
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> UserAccountRecord | None:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def revoke_token(self, jti: str, user_id: str, expires_at: int) -> None:
        now = utc_now_iso()
        now_ts = int(time.time())
        with self._connect(write=True) as conn:
            conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (now_ts,))
            conn.execute(
                """
                INSERT INTO revoked_tokens (jti, user_id, expires_at, revoked_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(jti) DO NOTHING
                """,
                (jti, user_id, int(expires_at), now),
            )

    def is_token_revoked(self, jti: str) -> bool:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT 1 FROM revoked_tokens WHERE jti = ?",
                (jti,),
            ).fetchone()
        return row is not None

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
            with self._connect(write=True) as conn:
                conn.execute(
                    """
                    INSERT INTO students (student_id, owner_user_id, display_name, subject, metadata_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (student_id, owner_user_id, display_name, subject, metadata_json, now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateStudentError(
                f"Student profile '{student_id}' already exists."
            ) from exc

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
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM students WHERE student_id = ?",
                (student_id,),
            ).fetchone()
        return self._row_to_student(row) if row is not None else None

    def list_students(
        self,
        subject: str | None = None,
        owner_user_id: str | None = None,
    ) -> list[StudentProfileRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if owner_user_id is not None:
            clauses.append("owner_user_id = ?")
            params.append(owner_user_id)
        if subject:
            clauses.append("subject = ?")
            params.append(subject)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM students {where_sql} ORDER BY updated_at DESC, student_id ASC"
        with self._connect(write=False) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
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
        with self._connect(write=True) as conn:
            self._require_student_exists(conn, student_id)
            conn.execute(
                """
                INSERT INTO prediction_history (
                    prediction_id, student_id, model_name, model_family, subject,
                    scenario, predicted_grade, raw_prediction, risk_category, notes, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            conn.execute(
                "UPDATE students SET updated_at = ? WHERE student_id = ?",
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
        with self._connect(write=False) as conn:
            self._require_student_exists(cur_conn := conn, student_id)
            rows = cur_conn.execute(
                """
                SELECT * FROM prediction_history
                WHERE student_id = ?
                ORDER BY recorded_at ASC, rowid ASC
                """,
                (student_id,),
            ).fetchall()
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
        with self._connect(write=True) as conn:
            self._require_student_exists(conn, student_id)
            if linked_prediction_id is not None:
                pred_row = conn.execute(
                    "SELECT student_id FROM prediction_history WHERE prediction_id = ?",
                    (linked_prediction_id,),
                ).fetchone()
                if pred_row is None:
                    raise InvalidReferenceError(
                        f"Linked prediction '{linked_prediction_id}' was not found."
                    )
                if pred_row["student_id"] != student_id:
                    raise InvalidReferenceError(
                        f"Linked prediction '{linked_prediction_id}' does not belong to student '{student_id}'."
                    )

            conn.execute(
                """
                INSERT INTO actual_results (
                    result_id, student_id, subject, assessment_name,
                    actual_grade, linked_prediction_id, notes, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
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
            conn.execute(
                "UPDATE students SET updated_at = ? WHERE student_id = ?",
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
        with self._connect(write=False) as conn:
            self._require_student_exists(conn, student_id)
            rows = conn.execute(
                """
                SELECT * FROM actual_results
                WHERE student_id = ?
                ORDER BY recorded_at ASC, rowid ASC
                """,
                (student_id,),
            ).fetchall()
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
        with self._connect(write=True) as conn:
            self._require_student_exists(conn, student_id)
            resolved_grade = predicted_grade
            resolved_plan_data = study_plan_data
            if plan_record_id:
                existing = conn.execute(
                    """
                    SELECT student_id, predicted_grade, plan_json
                    FROM study_plan_progress
                    WHERE plan_record_id = ?
                    """,
                    (plan_record_id,),
                ).fetchone()
                if existing is not None:
                    if existing["student_id"] != student_id:
                        raise InvalidReferenceError(
                            f"Study plan record '{plan_record_id}' belongs to another student."
                        )
                    if resolved_grade is None and existing["predicted_grade"] is not None:
                        resolved_grade = float(existing["predicted_grade"])
                    if resolved_plan_data is None and existing["plan_json"]:
                        resolved_plan_data = json.loads(existing["plan_json"])

            conn.execute(
                """
                INSERT INTO study_plan_progress (
                    plan_record_id, student_id, subject, scenario, plan_duration_days,
                    total_tasks, completed_tasks, completion_percentage,
                    completed_task_ids_json, predicted_grade, plan_json, summary, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(plan_record_id) DO UPDATE SET
                    subject = excluded.subject,
                    scenario = excluded.scenario,
                    plan_duration_days = excluded.plan_duration_days,
                    total_tasks = excluded.total_tasks,
                    completed_tasks = excluded.completed_tasks,
                    completion_percentage = excluded.completion_percentage,
                    completed_task_ids_json = excluded.completed_task_ids_json,
                    predicted_grade = excluded.predicted_grade,
                    plan_json = excluded.plan_json,
                    summary = excluded.summary,
                    updated_at = excluded.updated_at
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
                    summary,
                    now,
                ),
            )
            conn.execute(
                "UPDATE students SET updated_at = ? WHERE student_id = ?",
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
            summary=summary,
            updated_at=now,
        )

    def list_study_plan_progress(self, student_id: str) -> list[StudyPlanProgressRecord]:
        with self._connect(write=False) as conn:
            self._require_student_exists(conn, student_id)
            rows = conn.execute(
                """
                SELECT * FROM study_plan_progress
                WHERE student_id = ?
                ORDER BY updated_at DESC, rowid DESC
                """,
                (student_id,),
            ).fetchall()
        return [self._row_to_study_plan(r) for r in rows]


def create_student_repository(db_path: Path | str | None = None) -> StudentRepository:
    """Factory resolving repository implementation from environment configuration."""
    config = DatabaseConfig.from_env(db_path_override=db_path)
    if config.backend == "sqlite":
        return SqliteStudentRepository(db_path=config.sqlite_path)
    from backend.services.postgres_repository import PostgresStudentRepository

    return PostgresStudentRepository(database_url=config.database_url)
