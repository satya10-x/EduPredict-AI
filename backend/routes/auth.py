"""Authentication routes for registration, login, current user, and token revocation."""

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.schemas import (
    AuthTokenResponse,
    LogoutResponse,
    UserLoginRequest,
    UserProfileResponse,
    UserRegisterRequest,
)
from backend.services.auth_service import (
    AuthConfigurationError,
    AuthenticatedPrincipal,
    AuthenticationError,
    RateLimitError,
    get_current_principal,
    get_current_user,
)
from backend.services.student_repository import DuplicateUserError

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new EduPredict AI user account",
)
def register_user(payload: UserRegisterRequest, request: Request) -> AuthTokenResponse:
    """Create a user account with Argon2id password hashing and issue an access token."""
    auth_service = request.app.state.auth_service
    try:
        return auth_service.register(payload)
    except DuplicateUserError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except AuthConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate and obtain a short-lived Bearer access token",
)
def login_user(payload: UserLoginRequest, request: Request) -> AuthTokenResponse:
    """Validate email/password credentials and return a short-lived Bearer token."""
    auth_service = request.app.state.auth_service
    try:
        return auth_service.login(payload)
    except RateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except AuthConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.get(
    "/me",
    response_model=UserProfileResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve the currently authenticated user profile",
)
def read_current_user(
    current_user: UserProfileResponse = Depends(get_current_user),
) -> UserProfileResponse:
    """Return authenticated user details for the active Bearer token."""
    return current_user


@router.post(
    "/logout",
    response_model=LogoutResponse,
    status_code=status.HTTP_200_OK,
    summary="Revoke the active Bearer access token",
)
def logout_user(
    request: Request,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> LogoutResponse:
    """Revoke the current token jti so subsequent API calls with it fail with 401."""
    auth_service = request.app.state.auth_service
    return auth_service.logout(principal)
