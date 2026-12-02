"""Explainable AI (SHAP) routes for EduPredict AI."""

from fastapi import APIRouter, HTTPException, Request, status

from backend.schemas import ExplainRequest, ExplainResponse
from backend.services.model_service import KerasDisabledError, KerasUnavailableError
from backend.services.shap_service import (
    ShapBackgroundError,
    ShapExplanationError,
    ShapUnavailableError,
)

router = APIRouter(tags=["Explainability"])


@router.post(
    "/explain",
    response_model=ExplainResponse,
    status_code=status.HTTP_200_OK,
    summary="Explain a student grade prediction using SHAP",
)
def explain_prediction(payload: ExplainRequest, request: Request) -> ExplainResponse:
    """
    Compute fresh SHAP feature contributions for the exact selected model
    (`ml` or `keras`) and student input across Mathematics/Portuguese and Early/Late tasks.
    """
    model_service = request.app.state.model_service
    shap_service = request.app.state.shap_service

    try:
        return shap_service.explain(
            model_service=model_service,
            subject=payload.subject,
            scenario=payload.scenario,
            student=payload.student,
            model_type=payload.model_type,
            top_n=payload.top_n,
        )
    except KerasDisabledError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (KerasUnavailableError, ShapUnavailableError, ShapBackgroundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Requested model task not found: {exc}",
        ) from exc
    except ShapExplanationError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate SHAP explanation.",
        ) from exc
