"""What-If Simulator API routes for EduPredict AI."""

from fastapi import APIRouter, HTTPException, Request, status

from backend.schemas import SimulationRequest, SimulationResponse
from backend.services.model_service import KerasDisabledError, KerasUnavailableError

router = APIRouter(tags=["Simulation"])


@router.post(
    "/simulate",
    response_model=SimulationResponse,
    status_code=status.HTTP_200_OK,
    summary="Run a hypothetical What-If simulation using the exact selected model",
)
def simulate_what_if(payload: SimulationRequest, request: Request) -> SimulationResponse:
    """
    Compare baseline and modified student inputs using the identical selected
    ML or Keras model, preserving all unmodified features.
    """
    model_service = request.app.state.model_service
    simulation_service = request.app.state.simulation_service

    try:
        return simulation_service.simulate(
            model_service=model_service,
            subject=payload.subject,
            scenario=payload.scenario,
            student=payload.student,
            modified_features=payload.modified_features,
            model_type=payload.model_type,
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
            detail="What-If simulation failed unexpectedly.",
        ) from exc
