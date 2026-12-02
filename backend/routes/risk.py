"""Student Risk Assessment API routes for EduPredict AI."""

from fastapi import APIRouter, HTTPException, Request, status

from backend.schemas import RiskAssessmentRequest, RiskAssessmentResponse
from backend.services.model_service import KerasDisabledError, KerasUnavailableError

router = APIRouter(tags=["Risk Assessment"])


@router.post(
    "/risk-assessment",
    response_model=RiskAssessmentResponse,
    status_code=status.HTTP_200_OK,
    summary="Assess student academic risk with conformal interval and SHAP drivers",
)
def assess_student_risk(payload: RiskAssessmentRequest, request: Request) -> RiskAssessmentResponse:
    """
    Estimate student failure risk against G3 >= 10 using the existing prediction
    model, held-out split conformal calibration intervals, and SHAP factors when available.
    """
    model_service = request.app.state.model_service
    shap_service = request.app.state.shap_service
    risk_service = request.app.state.risk_service

    try:
        return risk_service.assess_risk(
            model_service=model_service,
            shap_service=shap_service,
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
    except KerasUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Requested prediction task not found: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to run student risk assessment.",
        ) from exc
