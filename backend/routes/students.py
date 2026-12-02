"""Protected Student Profiles & Progress Tracker API routes (user-scoped)."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from backend.schemas import (
    ActualResultCreateRequest,
    ActualResultResponse,
    PredictionHistoryListResponse,
    PredictionRecordCreateRequest,
    PredictionRecordResponse,
    StudentCreateRequest,
    StudentListResponse,
    StudentProfileResponse,
    StudentProgressResponse,
    StudyPlanProgressResponse,
    StudyPlanProgressUpsertRequest,
    SubjectType,
    UserProfileResponse,
)
from backend.services.auth_service import get_current_user
from backend.services.student_repository import (
    DuplicateStudentError,
    ForbiddenStudentAccessError,
    InvalidReferenceError,
    StudentNotFoundError,
)

router = APIRouter(tags=["Student Progress"])


@router.post(
    "/students",
    response_model=StudentProfileResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new student profile owned by the authenticated user",
)
def create_student(
    payload: StudentCreateRequest,
    request: Request,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> StudentProfileResponse:
    """Create and persist a unique student profile owned by current_user."""
    student_service = request.app.state.student_service
    try:
        return student_service.create_student(payload, owner_user_id=current_user.user_id)
    except DuplicateStudentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get(
    "/students",
    response_model=StudentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List student profiles owned by the authenticated user",
)
def list_students(
    request: Request,
    subject: Optional[SubjectType] = Query(default=None, description="Optional subject filter."),
    current_user: UserProfileResponse = Depends(get_current_user),
) -> StudentListResponse:
    """List only student profiles belonging to current_user."""
    student_service = request.app.state.student_service
    return student_service.list_students(owner_user_id=current_user.user_id, subject=subject)


@router.get(
    "/students/{student_id}",
    response_model=StudentProfileResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve an owned student profile by ID",
)
def get_student(
    student_id: str,
    request: Request,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> StudentProfileResponse:
    """Retrieve a single persisted student profile owned by current_user."""
    student_service = request.app.state.student_service
    try:
        return student_service.get_student(student_id, owner_user_id=current_user.user_id)
    except StudentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ForbiddenStudentAccessError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.post(
    "/students/{student_id}/predictions",
    response_model=PredictionRecordResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Save a prediction entry to an owned student's history",
)
def record_student_prediction(
    student_id: str,
    payload: PredictionRecordCreateRequest,
    request: Request,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> PredictionRecordResponse:
    """Persist a model prediction snapshot linked to an owned student profile."""
    student_service = request.app.state.student_service
    try:
        return student_service.record_prediction(
            student_id,
            payload,
            owner_user_id=current_user.user_id,
        )
    except StudentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ForbiddenStudentAccessError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.get(
    "/students/{student_id}/predictions",
    response_model=PredictionHistoryListResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve an owned student's prediction history",
)
def list_student_predictions(
    student_id: str,
    request: Request,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> PredictionHistoryListResponse:
    """Return chronological saved predictions for the owned student."""
    student_service = request.app.state.student_service
    try:
        return student_service.get_predictions(student_id, owner_user_id=current_user.user_id)
    except StudentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ForbiddenStudentAccessError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.post(
    "/students/{student_id}/actual-results",
    response_model=ActualResultResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Record an actual academic grade for an owned student",
)
def record_actual_result(
    student_id: str,
    payload: ActualResultCreateRequest,
    request: Request,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> ActualResultResponse:
    """Record an observed actual academic grade separately from predictions."""
    student_service = request.app.state.student_service
    try:
        return student_service.record_actual_result(
            student_id,
            payload,
            owner_user_id=current_user.user_id,
        )
    except StudentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ForbiddenStudentAccessError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except InvalidReferenceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get(
    "/students/{student_id}/progress",
    response_model=StudentProgressResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve full progress analytics for an owned student",
)
def get_student_progress(
    student_id: str,
    request: Request,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> StudentProgressResponse:
    """
    Return chronological actual grade trends, predicted vs actual comparisons,
    prediction error metrics, study-plan completion, and trend labels strictly
    derived from actual recorded grades.
    """
    student_service = request.app.state.student_service
    try:
        return student_service.get_progress(student_id, owner_user_id=current_user.user_id)
    except StudentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ForbiddenStudentAccessError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.post(
    "/students/{student_id}/study-plan-progress",
    response_model=StudyPlanProgressResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Record or update study-plan completion progress for an owned student",
)
def upsert_study_plan_progress(
    student_id: str,
    payload: StudyPlanProgressUpsertRequest,
    request: Request,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> StudyPlanProgressResponse:
    """Save or update a student's 7-day or 30-day study-plan task completion."""
    student_service = request.app.state.student_service
    try:
        return student_service.upsert_study_plan_progress(
            student_id,
            payload,
            owner_user_id=current_user.user_id,
        )
    except StudentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ForbiddenStudentAccessError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except InvalidReferenceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
