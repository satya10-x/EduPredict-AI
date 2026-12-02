"""Authentication, Argon2id password hashing, HS256 JWT management, and FastAPI dependency."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
import uuid
from dataclasses import dataclass

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.schemas import (
    AuthTokenResponse,
    LogoutResponse,
    UserLoginRequest,
    UserProfileResponse,
    UserRegisterRequest,
)
from backend.services.student_repository import (
    DuplicateUserError,
    StudentRepository,
    UserAccountRecord,
    create_student_repository,
)

logger = logging.getLogger("edupredict.auth")
DEFAULT_ACCESS_TOKEN_EXPIRE_MINUTES = 30
_bearer_scheme = HTTPBearer(auto_error=False)


class AuthenticationError(Exception):
    """Raised when credentials or access tokens are invalid, expired, or revoked."""


class RateLimitError(Exception):
    """Raised when repeated failed login attempts trigger temporary throttling."""

    def __init__(self, message: str, retry_after_seconds: int = 60) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class AuthConfigurationError(RuntimeError):
    """Raised when production deployment runs without an explicit AUTH_SECRET_KEY."""


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Verified current user and active token metadata injected into protected routes."""

    user: UserProfileResponse
    jti: str
    expires_at: int


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


class AuthService:
    """Manages user registration, login, short-lived Bearer tokens, and revocation."""

    def __init__(
        self,
        repository: StudentRepository | None = None,
        secret_key: str | None = None,
        token_ttl_seconds: int | None = None,
        max_failed_attempts: int = 5,
        lockout_window_seconds: int = 300,
    ) -> None:
        self.repository = repository or create_student_repository()
        self._ephemeral_secret = secrets.token_urlsafe(48)
        self._explicit_secret = secret_key
        self._explicit_ttl_seconds = token_ttl_seconds
        self._hasher = PasswordHasher()
        self._max_failed_attempts = max(1, int(max_failed_attempts))
        self._lockout_window_seconds = max(1, int(lockout_window_seconds))
        self._failed_logins: dict[str, list[float]] = {}
        self._throttle_lock = threading.Lock()
        self._warned_ephemeral = False

    def _is_strict_secret_required(self) -> bool:
        """Require explicit AUTH_SECRET_KEY when running in production or against PostgreSQL."""
        env_flag = os.getenv("REQUIRE_AUTH_SECRET", "").strip().lower() == "true"
        app_env = os.getenv("ENVIRONMENT", "").strip().lower() in {"prod", "production"}
        db_url = os.getenv("DATABASE_URL", "").strip().lower()
        pg_active = db_url.startswith("postgresql://") or db_url.startswith("postgres://")
        return env_flag or app_env or pg_active

    def _get_secret_key(self) -> str:
        if self._explicit_secret:
            return self._explicit_secret
        env_secret = os.getenv("AUTH_SECRET_KEY", "").strip()
        if env_secret:
            if self._is_strict_secret_required() and len(env_secret) < 32:
                raise AuthConfigurationError(
                    "AUTH_SECRET_KEY must be at least 32 characters long in production/PostgreSQL mode."
                )
            return env_secret
        if self._is_strict_secret_required():
            raise AuthConfigurationError(
                "AUTH_SECRET_KEY is required when running in production or PostgreSQL mode."
            )
        if not self._warned_ephemeral:
            logger.warning(
                "AUTH_SECRET_KEY is not set; using ephemeral per-process key (local development only)."
            )
            self._warned_ephemeral = True
        return self._ephemeral_secret

    def _get_ttl_seconds(self) -> int:
        if self._explicit_ttl_seconds is not None:
            return max(1, int(self._explicit_ttl_seconds))
        raw_mins = os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "").strip()
        if raw_mins:
            try:
                mins = max(1, min(1440, int(raw_mins)))
                return mins * 60
            except ValueError:
                pass
        return DEFAULT_ACCESS_TOKEN_EXPIRE_MINUTES * 60

    @staticmethod
    def _to_user_profile(rec: UserAccountRecord) -> UserProfileResponse:
        return UserProfileResponse(
            user_id=rec.user_id,
            email=rec.email,
            display_name=rec.display_name,
            is_active=rec.is_active,
            created_at=rec.created_at,
        )

    def hash_password(self, password: str) -> str:
        """Hash plaintext password using Argon2id with unique cryptographic salt."""
        return self._hasher.hash(password)

    def verify_password(self, password: str, password_hash: str) -> bool:
        """Verify plaintext password against stored Argon2id hash."""
        try:
            return self._hasher.verify(password_hash, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False

    def create_access_token(
        self,
        user: UserAccountRecord,
        ttl_seconds: int | None = None,
    ) -> tuple[str, int]:
        """Issue a short-lived HS256-signed JWT access token."""
        now = int(time.time())
        lifetime = self._get_ttl_seconds() if ttl_seconds is None else int(ttl_seconds)
        exp = now + lifetime
        header = {"alg": "HS256", "typ": "JWT"}
        payload = {
            "sub": user.user_id,
            "email": user.email,
            "jti": uuid.uuid4().hex,
            "iat": now,
            "exp": exp,
        }
        header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        signature = hmac.new(
            self._get_secret_key().encode("utf-8"),
            signing_input,
            hashlib.sha256,
        ).digest()
        token = f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"
        return token, lifetime

    def decode_and_verify_token(self, token: str) -> AuthenticatedPrincipal:
        """Validate HS256 signature, expiration, revocation table, and active user record."""
        parts = token.split(".")
        if len(parts) != 3:
            raise AuthenticationError("Invalid access token format.")
        header_b64, payload_b64, sig_b64 = parts

        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(
            self._get_secret_key().encode("utf-8"),
            signing_input,
            hashlib.sha256,
        ).digest()

        try:
            provided_sig = _b64url_decode(sig_b64)
            header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
            claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception as exc:
            raise AuthenticationError("Malformed access token.") from exc

        if header.get("alg") != "HS256" or header.get("typ") != "JWT":
            raise AuthenticationError("Unsupported access token header.")
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise AuthenticationError("Invalid access token signature.")

        sub = claims.get("sub")
        jti = claims.get("jti")
        exp = claims.get("exp")
        if (
            not isinstance(sub, str)
            or not sub
            or not isinstance(jti, str)
            or not jti
            or isinstance(exp, bool)
            or not isinstance(exp, int)
        ):
            raise AuthenticationError("Access token is missing required claims.")
        if int(time.time()) >= exp:
            raise AuthenticationError("Access token has expired.")
        if self.repository.is_token_revoked(jti):
            raise AuthenticationError("Access token has been revoked.")

        user = self.repository.get_user_by_id(sub)
        if user is None or not user.is_active:
            raise AuthenticationError("User account no longer exists or is inactive.")

        return AuthenticatedPrincipal(
            user=self._to_user_profile(user),
            jti=jti,
            expires_at=exp,
        )

    def register(self, payload: UserRegisterRequest) -> AuthTokenResponse:
        """Register a new user with hashed password and return an initial short-lived token."""
        pw_hash = self.hash_password(payload.password)
        user = self.repository.create_user(
            email=payload.email,
            display_name=payload.display_name,
            password_hash=pw_hash,
        )
        token, lifetime = self.create_access_token(user)
        return AuthTokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=lifetime,
            user=self._to_user_profile(user),
        )

    def _check_login_rate_limit(self, email_key: str) -> None:
        now = time.monotonic()
        cutoff = now - self._lockout_window_seconds
        with self._throttle_lock:
            recent = [t for t in self._failed_logins.get(email_key, []) if t > cutoff]
            self._failed_logins[email_key] = recent
            if len(recent) >= self._max_failed_attempts:
                retry_after = max(1, int(self._lockout_window_seconds - (now - recent[0])))
                raise RateLimitError(
                    "Too many failed login attempts. Please wait before trying again.",
                    retry_after_seconds=retry_after,
                )

    def _record_failed_login(self, email_key: str) -> None:
        now = time.monotonic()
        cutoff = now - self._lockout_window_seconds
        with self._throttle_lock:
            recent = [t for t in self._failed_logins.get(email_key, []) if t > cutoff]
            recent.append(now)
            self._failed_logins[email_key] = recent

    def _clear_failed_logins(self, email_key: str) -> None:
        with self._throttle_lock:
            self._failed_logins.pop(email_key, None)

    def login(self, payload: UserLoginRequest) -> AuthTokenResponse:
        """Verify email and password hash with brute-force throttling, returning a Bearer token."""
        email_key = payload.email.strip().lower()
        self._check_login_rate_limit(email_key)
        user = self.repository.get_user_by_email(email_key)
        if user is None or not user.is_active or not self.verify_password(payload.password, user.password_hash):
            self._record_failed_login(email_key)
            raise AuthenticationError("Invalid email or password.")
        self._clear_failed_logins(email_key)
        token, lifetime = self.create_access_token(user)
        return AuthTokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=lifetime,
            user=self._to_user_profile(user),
        )

    def logout(self, principal: AuthenticatedPrincipal) -> LogoutResponse:
        """Revoke the active Bearer token identifier so it cannot be reused."""
        self.repository.revoke_token(
            jti=principal.jti,
            user_id=principal.user.user_id,
            expires_at=principal.expires_at,
        )
        return LogoutResponse(status="logged_out", message="Access token revoked.")


def get_current_principal(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AuthenticatedPrincipal:
    """FastAPI dependency validating Authorization: Bearer <token>."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide a valid Bearer access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    auth_service: AuthService = request.app.state.auth_service
    try:
        return auth_service.decode_and_verify_token(credentials.credentials)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> UserProfileResponse:
    """FastAPI dependency returning the verified current user profile."""
    return principal.user
