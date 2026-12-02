"""HTTP client connecting the Streamlit frontend to the FastAPI backend."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Load BACKEND_URL if configured in local .env; never read or expose API keys in frontend
load_dotenv(PROJECT_ROOT / ".env", override=False)

LOCAL_FALLBACK_URL = "http://127.0.0.1:8000"


def get_default_backend_url() -> str:
    """
    Resolve backend URL from environment variable or Streamlit secrets,
    preserving http://127.0.0.1:8000 as the local development default.
    """
    env_url = os.getenv("BACKEND_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")

    try:
        secret_url = str(st.secrets.get("BACKEND_URL", "")).strip()
        if secret_url:
            return secret_url.rstrip("/")
    except Exception:
        # No .streamlit/secrets.toml present locally or outside Streamlit runtime
        pass

    return LOCAL_FALLBACK_URL


DEFAULT_BACKEND_URL = get_default_backend_url()


@dataclass
class ApiResult:
    """Standardized response wrapper for FastAPI HTTP calls."""

    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    status_code: int | None = None


def _format_http_error(resp: requests.Response) -> str:
    """Extract a beginner-friendly error message from FastAPI or gateway error responses."""
    try:
        payload = resp.json()
    except ValueError:
        if resp.status_code in (502, 503, 504):
            return (
                f"Backend temporarily unavailable (HTTP {resp.status_code}). "
                "If deployed on Render Free Tier, the server may be waking up from sleep — "
                "please wait 30–60 seconds and retry."
            )
        return f"Backend returned HTTP {resp.status_code}: {resp.text[:200]}"

    detail = payload.get("detail")
    if isinstance(detail, list):
        messages = []
        for item in detail:
            loc = " -> ".join(str(part) for part in item.get("loc", []))
            msg = item.get("msg", "Invalid input")
            messages.append(f"{loc}: {msg}" if loc else msg)
        return "Validation error: " + "; ".join(messages)
    if detail:
        return f"Backend error (HTTP {resp.status_code}): {detail}"
    return f"Backend returned HTTP {resp.status_code}."


def _resolve_bearer_token(explicit_token: str | None = None) -> str | None:
    """Resolve active Bearer token from explicit argument or Streamlit session_state."""
    if explicit_token:
        return explicit_token
    try:
        tok = st.session_state.get("auth_token")
        return str(tok).strip() if tok else None
    except Exception:
        return None


def _request(
    method: str,
    url: str,
    json_payload: dict[str, Any] | None = None,
    timeout: int = 30,
    token: str | None = None,
) -> ApiResult:
    """Execute an HTTP request and handle connection, cold-start timeout, auth, and HTTP errors."""
    active_token = _resolve_bearer_token(token)
    req_kwargs: dict[str, Any] = {
        "method": method,
        "url": url,
        "json": json_payload,
        "timeout": timeout,
    }
    if active_token:
        req_kwargs["headers"] = {"Authorization": f"Bearer {active_token}"}

    try:
        resp = requests.request(**req_kwargs)
    except requests.exceptions.ConnectionError:
        base = url.rsplit("/", 1)[0]
        return ApiResult(
            ok=False,
            error=(
                f"Cannot connect to FastAPI backend at `{base}`. "
                "Verify the backend URL is correct and the FastAPI server is running."
            ),
        )
    except requests.exceptions.Timeout:
        return ApiResult(
            ok=False,
            error=(
                "The backend request timed out. If deployed on Render Free Tier, the server "
                "may be waking up from sleep (30–60s) — please wait a moment and retry."
            ),
        )
    except requests.exceptions.RequestException as exc:
        return ApiResult(ok=False, error=f"Unexpected network error: {exc}")

    if resp.ok:
        try:
            return ApiResult(ok=True, data=resp.json(), status_code=resp.status_code)
        except ValueError:
            return ApiResult(
                ok=False,
                error="Backend returned an invalid JSON response.",
                status_code=resp.status_code,
            )

    return ApiResult(
        ok=False,
        error=_format_http_error(resp),
        status_code=resp.status_code,
    )


def check_health(base_url: str | None = None) -> ApiResult:
    """Call GET /health to check FastAPI availability and loaded model counts."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request("GET", f"{target}/health", timeout=20)


def fetch_models(base_url: str | None = None) -> ApiResult:
    """Call GET /models to retrieve registered ML and Keras model metadata."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request("GET", f"{target}/models", timeout=30)


def predict_grade(payload: dict[str, Any], base_url: str | None = None) -> ApiResult:
    """Call POST /predict to compute student G3 predictions."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request("POST", f"{target}/predict", json_payload=payload, timeout=60)


def get_recommendations(payload: dict[str, Any], base_url: str | None = None) -> ApiResult:
    """Call POST /recommendations to compute prediction and Gemini study plan."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request(
        "POST",
        f"{target}/recommendations",
        json_payload=payload,
        timeout=60,
    )


def explain_prediction(payload: dict[str, Any], base_url: str | None = None) -> ApiResult:
    """Call POST /explain to retrieve SHAP feature contributions for a prediction."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request(
        "POST",
        f"{target}/explain",
        json_payload=payload,
        timeout=60,
    )


def assess_risk(payload: dict[str, Any], base_url: str | None = None) -> ApiResult:
    """Call POST /risk-assessment to retrieve conformal interval, risk tier, and drivers."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request(
        "POST",
        f"{target}/risk-assessment",
        json_payload=payload,
        timeout=60,
    )


def simulate_what_if(payload: dict[str, Any], base_url: str | None = None) -> ApiResult:
    """Call POST /simulate to run a hypothetical What-If comparison."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request(
        "POST",
        f"{target}/simulate",
        json_payload=payload,
        timeout=60,
    )


def generate_study_plan(payload: dict[str, Any], base_url: str | None = None) -> ApiResult:
    """Call POST /study-plan to generate a 7-day or 30-day Gemini study plan."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request(
        "POST",
        f"{target}/study-plan",
        json_payload=payload,
        timeout=60,
    )


def list_students(subject: str | None = None, base_url: str | None = None) -> ApiResult:
    """Call GET /students to retrieve persisted student profiles."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    url = f"{target}/students" if not subject else f"{target}/students?subject={subject}"
    return _request("GET", url, timeout=20)


def create_student(payload: dict[str, Any], base_url: str | None = None) -> ApiResult:
    """Call POST /students to create a student profile."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request("POST", f"{target}/students", json_payload=payload, timeout=20)


def get_student(student_id: str, base_url: str | None = None) -> ApiResult:
    """Call GET /students/{student_id}."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request("GET", f"{target}/students/{student_id}", timeout=20)


def save_student_prediction(
    student_id: str,
    payload: dict[str, Any],
    base_url: str | None = None,
) -> ApiResult:
    """Call POST /students/{student_id}/predictions."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request(
        "POST",
        f"{target}/students/{student_id}/predictions",
        json_payload=payload,
        timeout=20,
    )


def record_student_actual_result(
    student_id: str,
    payload: dict[str, Any],
    base_url: str | None = None,
) -> ApiResult:
    """Call POST /students/{student_id}/actual-results."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request(
        "POST",
        f"{target}/students/{student_id}/actual-results",
        json_payload=payload,
        timeout=20,
    )


def get_student_progress(student_id: str, base_url: str | None = None) -> ApiResult:
    """Call GET /students/{student_id}/progress."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request("GET", f"{target}/students/{student_id}/progress", timeout=20)


def save_study_plan_progress(
    student_id: str,
    payload: dict[str, Any],
    base_url: str | None = None,
) -> ApiResult:
    """Call POST /students/{student_id}/study-plan-progress."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request(
        "POST",
        f"{target}/students/{student_id}/study-plan-progress",
        json_payload=payload,
        timeout=20,
    )


def register_user(payload: dict[str, Any], base_url: str | None = None) -> ApiResult:
    """Call POST /auth/register to create an account and obtain a Bearer token."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request("POST", f"{target}/auth/register", json_payload=payload, timeout=20, token="")


def login_user(payload: dict[str, Any], base_url: str | None = None) -> ApiResult:
    """Call POST /auth/login to authenticate and obtain a short-lived Bearer token."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request("POST", f"{target}/auth/login", json_payload=payload, timeout=20, token="")


def fetch_current_user(token: str | None = None, base_url: str | None = None) -> ApiResult:
    """Call GET /auth/me to verify the active session token."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request("GET", f"{target}/auth/me", timeout=15, token=token)


def logout_user(token: str | None = None, base_url: str | None = None) -> ApiResult:
    """Call POST /auth/logout to revoke the active Bearer token."""
    target = (base_url or get_default_backend_url()).rstrip("/")
    return _request("POST", f"{target}/auth/logout", timeout=15, token=token)
