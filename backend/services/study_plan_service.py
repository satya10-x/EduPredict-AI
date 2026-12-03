"""Dedicated Google Gemini service for structured 7-day and 30-day study plans."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Tuple

import httpx
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from backend.schemas import (
    FeatureContribution,
    GeneratedStudyPlan,
    StudyPlanModelFindings,
    StudyPlanRequest,
    StudyPlanResponse,
)
from backend.services.gemini_service import DEFAULT_GEMINI_MODEL, GeminiService, _sanitize_error

logger = logging.getLogger("edupredict.study_plan")

DEFAULT_TIMEOUT_SECONDS = 45.0
DEFAULT_MAX_RETRIES = 2
TRANSIENT_API_STATUS_CODES = {429, 500, 502, 503, 504}
PASS_THRESHOLD = 10.0
AI_GENERATED_NOTICE = (
    "Model predictions, SHAP attributions, and risk assessments are computed strictly by "
    "EduPredict statistical/ML pipelines and cannot be altered by Gemini. Daily study schedules, "
    "objectives, and weekly goals are AI-generated suggestions."
)


class GeminiWeeklyGoalSchema(BaseModel):
    """Gemini-compatible transport schema for weekly goals (no unsupported JSON Schema facets)."""

    week_number: int = Field(..., description="1-based week number (1 to 5).")
    goal_title: str = Field(..., description="Short measurable title for the weekly goal.")
    measurable_target: str = Field(..., description="Concrete measurable target for the week.")
    focus_areas: list[str] = Field(..., description="Non-empty list of focus topics for the week.")


class GeminiStudyPlanDaySchema(BaseModel):
    """Gemini-compatible transport schema for a daily study schedule entry."""

    day_number: int = Field(..., description="Sequential 1-based day number (1..7 or 1..30).")
    topic: str = Field(..., description="Primary focus topic for the day.")
    learning_objectives: list[str] = Field(..., description="Non-empty list of learning objectives.")
    tasks: list[str] = Field(..., description="Non-empty list of concrete daily study tasks.")
    estimated_study_duration_minutes: int = Field(
        ...,
        description="Total estimated study time in minutes for the day (between 5 and 480).",
    )
    practice_activity: str = Field(..., description="Targeted practice exercise for the day.")
    revision_activity: str = Field(..., description="Active recall or revision activity for the day.")


class GeminiGeneratedStudyPlanSchema(BaseModel):
    """Gemini-compatible transport schema (omits minLength/minItems/maxItems/minimum/maximum)."""

    summary: str = Field(..., description="Concise summary of the personalized study plan.")
    weekly_goals: list[GeminiWeeklyGoalSchema] = Field(
        ...,
        description="Non-empty list of measurable weekly milestones.",
    )
    days: list[GeminiStudyPlanDaySchema] = Field(
        ...,
        description="Exact sequential list of daily study plan entries covering all requested days.",
    )


class StudyPlanService:
    """Generates validated 7-day or 30-day personalized study plans via Google Gemini."""

    def __init__(
        self,
        gemini_service: GeminiService | None = None,
        timeout_seconds: float | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay_seconds: float = 0.25,
    ) -> None:
        self.gemini_service = gemini_service or GeminiService()
        env_timeout = os.getenv("GEMINI_STUDY_PLAN_TIMEOUT_SECONDS", "").strip()
        if timeout_seconds is not None:
            self.timeout_seconds = float(timeout_seconds)
        elif env_timeout:
            try:
                self.timeout_seconds = max(1.0, float(env_timeout))
            except ValueError:
                self.timeout_seconds = DEFAULT_TIMEOUT_SECONDS
        else:
            self.timeout_seconds = DEFAULT_TIMEOUT_SECONDS
        self.max_retries = max(0, int(max_retries))
        self.retry_delay_seconds = max(0.0, float(retry_delay_seconds))

    def _build_model_findings(self, payload: StudyPlanRequest) -> StudyPlanModelFindings:
        """Assemble unaltered predictive, SHAP, and risk findings separate from Gemini text."""
        top_factors: list[FeatureContribution] = []
        if payload.shap_context is not None:
            combined = list(payload.shap_context.top_negative_features) + list(
                payload.shap_context.top_positive_features
            )
            combined.sort(key=lambda item: item.abs_impact, reverse=True)
            top_factors = combined[:6]

        risk_ctx = payload.risk_context
        return StudyPlanModelFindings(
            subject=payload.subject,
            scenario=payload.scenario,
            predicted_grade=round(float(payload.predicted_grade), 2),
            raw_prediction=(
                round(float(payload.raw_prediction), 4)
                if payload.raw_prediction is not None
                else None
            ),
            model_name=payload.model_name or (
                payload.shap_context.model_name if payload.shap_context else None
            ),
            pass_threshold=risk_ctx.pass_threshold if risk_ctx else PASS_THRESHOLD,
            passed=float(payload.predicted_grade) >= (risk_ctx.pass_threshold if risk_ctx else PASS_THRESHOLD),
            risk_category=risk_ctx.risk_category if risk_ctx else None,
            prediction_interval=risk_ctx.prediction_interval if risk_ctx else None,
            top_shap_factors=top_factors,
            shap_available=payload.shap_context is not None,
            risk_available=risk_ctx is not None,
            recommendation_context_used=payload.recommendation_context is not None,
        )

    def _build_prompt(self, payload: StudyPlanRequest, findings: StudyPlanModelFindings) -> str:
        """Build a structured, grounded prompt containing student context and immutable findings."""
        context: dict[str, object] = {
            "subject": payload.subject,
            "prediction_scenario": payload.scenario,
            "plan_duration_days": payload.plan_duration_days,
            "available_daily_study_minutes": payload.daily_study_minutes,
            "immutable_model_findings": {
                "predicted_grade_out_of_20": findings.predicted_grade,
                "pass_threshold": findings.pass_threshold,
                "projected_pass": findings.passed,
                "model_name": findings.model_name,
            },
        }

        if payload.student is not None:
            s = payload.student
            context["student_profile"] = {
                "studytime_level_1_to_4": s.studytime,
                "past_failures": s.failures,
                "absences": s.absences,
                "school_support": s.schoolsup,
                "family_support": s.famsup,
                "extra_paid_classes": s.paid,
                "wants_higher_education": s.higher,
                "internet_at_home": s.internet,
                "free_time_1_to_5": s.freetime,
                "going_out_1_to_5": s.goout,
                "G1": s.G1,
                "G2": s.G2,
            }

        if payload.shap_context is not None:
            context["shap_explanations"] = {
                "explainer_type": payload.shap_context.explainer_type,
                "summary": payload.shap_context.explanation_summary,
                "top_negative_drivers": [
                    {
                        "feature": f.feature,
                        "value": f.feature_value,
                        "shap_value": f.shap_value,
                    }
                    for f in payload.shap_context.top_negative_features[:5]
                ],
                "top_positive_drivers": [
                    {
                        "feature": f.feature,
                        "value": f.feature_value,
                        "shap_value": f.shap_value,
                    }
                    for f in payload.shap_context.top_positive_features[:5]
                ],
            }

        if payload.risk_context is not None:
            context["risk_assessment"] = {
                "risk_category": payload.risk_context.risk_category,
                "explanation": payload.risk_context.explanation,
                "recommended_actions": payload.risk_context.recommended_actions,
                "prediction_interval": (
                    {
                        "lower_bound": payload.risk_context.prediction_interval.lower_bound,
                        "upper_bound": payload.risk_context.prediction_interval.upper_bound,
                    }
                    if payload.risk_context.prediction_interval
                    else None
                ),
            }

        if payload.recommendation_context is not None:
            rec = payload.recommendation_context
            context["existing_recommendation_context"] = {
                "summary": rec.summary,
                "strengths": rec.strengths,
                "risk_factors": rec.risk_factors,
                "action_items": rec.action_items,
            }

        expected_weeks = 1 if payload.plan_duration_days == 7 else 4
        return (
            "You are an academic study coach creating a realistic, structured study plan.\n"
            "STRICT RULES:\n"
            "1. Do NOT modify or reinterpret the numerical predicted grade or risk tier; "
            "treat immutable_model_findings as fixed context.\n"
            f"2. Generate EXACTLY {payload.plan_duration_days} daily entries in `days`, numbered sequentially "
            f"from day_number=1 to day_number={payload.plan_duration_days}.\n"
            f"3. Respect the student's daily study budget (~{payload.daily_study_minutes} minutes/day); "
            f"set each day's `estimated_study_duration_minutes` close to {payload.daily_study_minutes}.\n"
            f"4. Provide a concise `summary` and ~{expected_weeks} measurable `weekly_goals`.\n"
            "5. Every day MUST include: `day_number`, `topic`, non-empty `learning_objectives`, "
            "non-empty `tasks`, `estimated_study_duration_minutes`, `practice_activity`, and `revision_activity`.\n"
            "6. Keep each entry concise and practical so the full JSON fits cleanly.\n\n"
            f"Grounded Context:\n{json.dumps(context, indent=2)}\n"
        )

    def _validate_generated_plan(
        self,
        raw_text: str,
        expected_days: int,
    ) -> GeneratedStudyPlan:
        """Parse Gemini JSON and enforce exact sequential day count and fields."""
        if not raw_text or not raw_text.strip():
            raise ValueError("Gemini returned an empty response body.")
        plan = GeneratedStudyPlan.model_validate_json(raw_text)
        if len(plan.days) != expected_days:
            raise ValueError(
                f"Expected {expected_days} study plan days, but Gemini returned {len(plan.days)}."
            )
        day_numbers = sorted(day.day_number for day in plan.days)
        expected_seq = list(range(1, expected_days + 1))
        if day_numbers != expected_seq:
            raise ValueError(
                f"Study plan day_number values must cover 1..{expected_days} without duplicates."
            )
        ordered_days = sorted(plan.days, key=lambda d: d.day_number)
        ordered_goals = sorted(plan.weekly_goals, key=lambda g: g.week_number)
        if not plan.summary.strip():
            raise ValueError("Study plan summary cannot be blank.")
        for day in ordered_days:
            if not day.topic.strip() or not day.practice_activity.strip() or not day.revision_activity.strip():
                raise ValueError(f"Study plan day {day.day_number} contains blank text fields.")
        for goal in ordered_goals:
            if not goal.goal_title.strip() or not goal.measurable_target.strip():
                raise ValueError(f"Study plan week {goal.week_number} contains blank text fields.")
        return GeneratedStudyPlan(
            summary=plan.summary.strip(),
            weekly_goals=ordered_goals,
            days=ordered_days,
        )

    def _call_gemini_once(
        self,
        api_key: str,
        model_name: str,
        prompt: str,
        expected_days: int,
    ) -> Tuple[GeneratedStudyPlan, str]:
        """Perform a single Gemini structured generation call and validate output."""
        client, key_type = self.gemini_service._create_client(api_key)
        logger.info(
            "Calling Gemini Study Planner | key_type=%s | model=%s | days=%s",
            key_type,
            model_name,
            expected_days,
        )
        config = types.GenerateContentConfig(
            temperature=0.35,
            max_output_tokens=16384 if expected_days == 30 else 4096,
            response_mime_type="application/json",
            response_schema=GeminiGeneratedStudyPlanSchema,
            http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
        )
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
        raw_text = getattr(response, "text", None) or ""
        return self._validate_generated_plan(raw_text, expected_days=expected_days), key_type

    def generate_study_plan(self, payload: StudyPlanRequest) -> StudyPlanResponse:
        """
        Generate a validated 7-day or 30-day study plan while preserving immutable model findings.
        """
        findings = self._build_model_findings(payload)
        api_key = self.gemini_service._get_api_key()
        if not api_key:
            logger.info("Gemini API key not configured; returning unavailable study plan status.")
            return StudyPlanResponse(
                subject=payload.subject,
                scenario=payload.scenario,
                plan_duration_days=payload.plan_duration_days,
                daily_study_minutes=payload.daily_study_minutes,
                model_findings=findings,
                gemini_status="unavailable",
                gemini_model=None,
                study_plan=None,
                message=(
                    "Gemini API key is not configured. Configure GEMINI_API_KEY on the backend to "
                    "generate a personalized study plan. Model findings remain available."
                ),
                ai_generated_notice=AI_GENERATED_NOTICE,
            )

        model_name = (
            os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        )
        self.gemini_service.model_name = model_name
        prompt = self._build_prompt(payload, findings)
        key_type = "Vertex" if self.gemini_service._use_vertex_ai() else "AI Studio"

        last_error_message = (
            "Failed to generate structured study plan from Gemini API. Model findings remain available."
        )

        for attempt in range(self.max_retries + 1):
            try:
                plan, key_type = self._call_gemini_once(
                    api_key=api_key,
                    model_name=model_name,
                    prompt=prompt,
                    expected_days=payload.plan_duration_days,
                )
                return StudyPlanResponse(
                    subject=payload.subject,
                    scenario=payload.scenario,
                    plan_duration_days=payload.plan_duration_days,
                    daily_study_minutes=payload.daily_study_minutes,
                    model_findings=findings,
                    gemini_status="success",
                    gemini_model=model_name,
                    study_plan=plan,
                    message=None,
                    ai_generated_notice=AI_GENERATED_NOTICE,
                )
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                last_error_message = self.gemini_service._classify_api_error(
                    exc, api_key, key_type
                )
                retryable = code in TRANSIENT_API_STATUS_CODES
                if not retryable or attempt >= self.max_retries:
                    break
            except (httpx.TimeoutException, TimeoutError) as exc:
                logger.warning(
                    "Gemini Study Planner request timed out (attempt=%d/%d, exc=%s): %s",
                    attempt + 1,
                    self.max_retries + 1,
                    type(exc).__name__,
                    _sanitize_error(str(exc), api_key),
                )
                last_error_message = (
                    f"Gemini study plan request timed out after {int(self.timeout_seconds)}s. "
                    "Please try again or choose a 7-day plan. Model findings remain available."
                )
                if attempt >= self.max_retries:
                    break
            except (httpx.HTTPError, ConnectionError) as exc:
                logger.warning(
                    "Network error calling Gemini Study Planner (attempt=%d/%d, exc=%s): %s",
                    attempt + 1,
                    self.max_retries + 1,
                    type(exc).__name__,
                    _sanitize_error(str(exc), api_key),
                )
                last_error_message = (
                    "Network error while contacting Gemini API. Check connectivity and try again. "
                    "Model findings remain available."
                )
                if attempt >= self.max_retries:
                    break
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                logger.warning(
                    "Invalid Gemini study plan structure (attempt=%d/%d): %s",
                    attempt + 1,
                    self.max_retries + 1,
                    _sanitize_error(str(exc), api_key),
                )
                last_error_message = (
                    "Gemini returned an invalid or incomplete study plan structure. "
                    "No fabricated plan was created; please try again. Model findings remain available."
                )
                if attempt >= self.max_retries:
                    break
            except Exception as exc:
                logger.error(
                    "Unexpected error generating Gemini study plan (key_type=%s, exc=%s): %s",
                    key_type,
                    type(exc).__name__,
                    _sanitize_error(str(exc), api_key),
                )
                last_error_message = (
                    f"Failed to generate study plan from Gemini API ({type(exc).__name__}). "
                    "Model findings remain available."
                )
                break

            if self.retry_delay_seconds > 0:
                time.sleep(self.retry_delay_seconds)

        return StudyPlanResponse(
            subject=payload.subject,
            scenario=payload.scenario,
            plan_duration_days=payload.plan_duration_days,
            daily_study_minutes=payload.daily_study_minutes,
            model_findings=findings,
            gemini_status="error",
            gemini_model=None,
            study_plan=None,
            message=last_error_message,
            ai_generated_notice=AI_GENERATED_NOTICE,
        )
