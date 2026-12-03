"""Personalized Gemini 7-day and 30-day Study Planner API routes."""

from fastapi import APIRouter, HTTPException, Request, status

from backend.schemas import StudyPlanRequest, StudyPlanResponse

router = APIRouter(tags=["Study Planner"])


@router.post(
    "/study-plan",
    response_model=StudyPlanResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate a structured 7-day or 30-day personalized Gemini study plan",
)
def create_study_plan(payload: StudyPlanRequest, request: Request) -> StudyPlanResponse:
    """
    Generate a validated 7-day or 30-day personalized study plan grounded in
    predicted grade, available study time, and optional SHAP/risk/recommendation context.

    Numerical predictions and risk findings are passed through unaltered and
    separated cleanly from AI-generated study suggestions.
    """
    study_plan_service = request.app.state.study_plan_service

    try:
        return study_plan_service.generate_study_plan(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process personalized study plan request.",
        ) from exc
