"""
Non-destructive CLI migration helper to copy EduPredict AI records
from a local SQLite database into PostgreSQL.

Never modifies or deletes source SQLite rows and never runs automatically.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path

from backend.services.postgres_repository import PostgresStudentRepository
from backend.services.student_repository import DEFAULT_DB_PATH

TABLES_IN_ORDER = (
    "users",
    "revoked_tokens",
    "students",
    "prediction_history",
    "actual_results",
    "study_plan_progress",
)


def migrate_sqlite_to_postgres(
    sqlite_path: Path,
    postgres_url: str,
    dry_run: bool = False,
) -> dict[str, int]:
    """Copy existing rows idempotently from SQLite into PostgreSQL."""
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: {sqlite_path}")

    src = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    counts: dict[str, int] = {}

    try:
        existing_tables = {
            row["name"]
            for row in src.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }

        if dry_run:
            for tbl in TABLES_IN_ORDER:
                if tbl in existing_tables:
                    counts[tbl] = src.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0]
                else:
                    counts[tbl] = 0
            return counts

        pg_repo = PostgresStudentRepository(database_url=postgres_url)
        pg_repo._ensure_schema()

        conn = pg_repo._open_connection()
        try:
            with conn.cursor() as cur:
                for tbl in TABLES_IN_ORDER:
                    if tbl not in existing_tables:
                        counts[tbl] = 0
                        continue
                    rows = src.execute(f"SELECT * FROM {tbl};").fetchall()
                    counts[tbl] = len(rows)
                    for row in rows:
                        row_dict = dict(row)
                        if tbl == "users":
                            cur.execute(
                                """
                                INSERT INTO users (user_id, email, display_name, password_hash, is_active, created_at, updated_at)
                                VALUES (%s, %s, %s, %s, %s, %s, %s)
                                ON CONFLICT(user_id) DO NOTHING
                                """,
                                (
                                    row_dict["user_id"],
                                    row_dict["email"],
                                    row_dict["display_name"],
                                    row_dict["password_hash"],
                                    bool(row_dict.get("is_active", 1)),
                                    row_dict["created_at"],
                                    row_dict["updated_at"],
                                ),
                            )
                        elif tbl == "revoked_tokens":
                            cur.execute(
                                """
                                INSERT INTO revoked_tokens (jti, user_id, expires_at, revoked_at)
                                VALUES (%s, %s, %s, %s)
                                ON CONFLICT(jti) DO NOTHING
                                """,
                                (
                                    row_dict["jti"],
                                    row_dict["user_id"],
                                    int(row_dict["expires_at"]),
                                    row_dict["revoked_at"],
                                ),
                            )
                        elif tbl == "students":
                            cur.execute(
                                """
                                INSERT INTO students (student_id, owner_user_id, display_name, subject, metadata_json, created_at, updated_at)
                                VALUES (%s, %s, %s, %s, %s, %s, %s)
                                ON CONFLICT(student_id) DO NOTHING
                                """,
                                (
                                    row_dict["student_id"],
                                    row_dict.get("owner_user_id", ""),
                                    row_dict["display_name"],
                                    row_dict["subject"],
                                    row_dict.get("metadata_json", "{}"),
                                    row_dict["created_at"],
                                    row_dict["updated_at"],
                                ),
                            )
                        elif tbl == "prediction_history":
                            cur.execute(
                                """
                                INSERT INTO prediction_history (
                                    prediction_id, student_id, model_name, model_family, subject,
                                    scenario, predicted_grade, raw_prediction, risk_category, notes, recorded_at
                                )
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                                ON CONFLICT(prediction_id) DO NOTHING
                                """,
                                (
                                    row_dict["prediction_id"],
                                    row_dict["student_id"],
                                    row_dict["model_name"],
                                    row_dict["model_family"],
                                    row_dict["subject"],
                                    row_dict["scenario"],
                                    float(row_dict["predicted_grade"]),
                                    float(row_dict["raw_prediction"]) if row_dict.get("raw_prediction") is not None else None,
                                    row_dict.get("risk_category"),
                                    row_dict.get("notes"),
                                    row_dict["recorded_at"],
                                ),
                            )
                        elif tbl == "actual_results":
                            cur.execute(
                                """
                                INSERT INTO actual_results (
                                    result_id, student_id, subject, assessment_name,
                                    actual_grade, linked_prediction_id, notes, recorded_at
                                )
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                                ON CONFLICT(result_id) DO NOTHING
                                """,
                                (
                                    row_dict["result_id"],
                                    row_dict["student_id"],
                                    row_dict["subject"],
                                    row_dict["assessment_name"],
                                    float(row_dict["actual_grade"]),
                                    row_dict.get("linked_prediction_id"),
                                    row_dict.get("notes"),
                                    row_dict["recorded_at"],
                                ),
                            )
                        elif tbl == "study_plan_progress":
                            cur.execute(
                                """
                                INSERT INTO study_plan_progress (
                                    plan_record_id, student_id, subject, scenario, plan_duration_days,
                                    total_tasks, completed_tasks, completion_percentage,
                                    completed_task_ids_json, predicted_grade, plan_json, summary, updated_at
                                )
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                                ON CONFLICT(plan_record_id) DO NOTHING
                                """,
                                (
                                    row_dict["plan_record_id"],
                                    row_dict["student_id"],
                                    row_dict["subject"],
                                    row_dict["scenario"],
                                    int(row_dict["plan_duration_days"]),
                                    int(row_dict["total_tasks"]),
                                    int(row_dict["completed_tasks"]),
                                    float(row_dict["completion_percentage"]),
                                    row_dict.get("completed_task_ids_json", "[]"),
                                    float(row_dict["predicted_grade"]) if row_dict.get("predicted_grade") is not None else None,
                                    row_dict.get("plan_json"),
                                    row_dict.get("summary"),
                                    row_dict["updated_at"],
                                ),
                            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return counts
    finally:
        src.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate EduPredict AI SQLite data to PostgreSQL safely.")
    parser.add_argument("--sqlite-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--postgres-url", type=str, default=os.getenv("DATABASE_URL", ""))
    parser.add_argument("--dry-run", action="store_true", help="Inspect SQLite row counts without writing.")
    args = parser.parse_args()

    if not args.dry_run and not args.postgres_url:
        raise SystemExit("Provide --postgres-url or set DATABASE_URL when not running --dry-run.")

    summary = migrate_sqlite_to_postgres(
        sqlite_path=args.sqlite_path,
        postgres_url=args.postgres_url or "postgresql://localhost/unused",
        dry_run=args.dry_run,
    )
    mode = "DRY-RUN" if args.dry_run else "MIGRATED"
    print(f"[{mode}] Row counts processed from {args.sqlite_path}: {summary}")


if __name__ == "__main__":
    main()
