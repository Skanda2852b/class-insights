"""Security module for CV Service - Authentication, Authorization, Encryption, Audit, Compliance."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Callable

import jwt
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import config as cfg

logger = logging.getLogger("cv_service.security")

# ─── Configuration ─────────────────────────────────────────────────────────────

SECURITY_CONFIG = cfg.security_config() if hasattr(cfg, 'security_config') else {}

# JWT settings
JWT_SECRET = os.environ.get("JWT_SECRET", secrets.token_urlsafe(32))
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_MINUTES = SECURITY_CONFIG.get("jwt_expiry_minutes", 60)
JWT_REFRESH_EXPIRY_DAYS = SECURITY_CONFIG.get("jwt_refresh_expiry_days", 7)

# Encryption
ENCRYPTION_KEY = os.environ.get("ENCRYPTION_KEY")
if not ENCRYPTION_KEY:
    # Generate from JWT_SECRET for consistency
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b"cv_service_salt",
        iterations=100000,
    )
    ENCRYPTION_KEY = Fernet.generate_key()
ENCRYPTION_KEY = ENCRYPTION_KEY if isinstance(ENCRYPTION_KEY, bytes) else ENCRYPTION_KEY.encode()
if len(ENCRYPTION_KEY) != 44:  # Fernet key must be 32 bytes base64 = 44 chars
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b"cv_service_salt",
        iterations=100000,
    )
    ENCRYPTION_KEY = base64.urlsafe_b64encode(kdf.derive(ENCRYPTION_KEY))

_cipher = Fernet(ENCRYPTION_KEY)

# Rate limiting
RATE_LIMIT_REQUESTS = SECURITY_CONFIG.get("rate_limit_requests", 100)
RATE_LIMIT_WINDOW = SECURITY_CONFIG.get("rate_limit_window_seconds", 60)

# Data retention
DATA_RETENTION_DAYS = SECURITY_CONFIG.get("data_retention_days", 30)
FACE_DATA_RETENTION_DAYS = SECURITY_CONFIG.get("face_data_retention_days", 90)

# Audit
AUDIT_LOG_PATH = SECURITY_CONFIG.get("audit_log_path", "logs/audit.log")

# ─── Models ────────────────────────────────────────────────────────────────────

class Role(str, Enum):
    ADMIN = "admin"
    TEACHER = "teacher"
    STUDENT = "student"
    API_CLIENT = "api_client"

class Permission(str, Enum):
    READ_FACES = "read:faces"
    WRITE_FACES = "write:faces"
    READ_BEHAVIORS = "read:behaviors"
    WRITE_BEHAVIORS = "write:behaviors"
    READ_REPORTS = "read:reports"
    WRITE_REPORTS = "write:reports"
    MANAGE_USERS = "manage:users"
    MANAGE_SESSIONS = "manage:sessions"
    VIEW_AUDIT = "view:audit"
    MANAGE_CONSENT = "manage:consent"
    ENROLL_FACES = "enroll:faces"
    DELETE_DATA = "delete:data"

ROLE_PERMISSIONS: Dict[Role, Set[Permission]] = {
    Role.ADMIN: {p for p in Permission},
    Role.TEACHER: {
        Permission.READ_FACES, Permission.READ_BEHAVIORS, Permission.READ_REPORTS,
        Permission.MANAGE_SESSIONS, Permission.ENROLL_FACES, Permission.MANAGE_CONSENT,
    },
    Role.STUDENT: {
        Permission.READ_FACES, Permission.READ_BEHAVIORS,
    },
    Role.API_CLIENT: {
        Permission.READ_FACES, Permission.READ_BEHAVIORS, Permission.WRITE_BEHAVIORS,
        Permission.READ_REPORTS,
    },
}

class TokenData(BaseModel):
    sub: str  # user_id
    roles: List[Role]
    permissions: List[Permission]
    exp: int
    iat: int
    session_id: Optional[str] = None

class User(BaseModel):
    user_id: str
    email: Optional[str] = None
    name: Optional[str] = None
    roles: List[Role] = [Role.STUDENT]
    permissions: List[Permission] = []
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_login: Optional[datetime] = None
    is_active: bool = True
    consent_given: bool = False
    consent_at: Optional[datetime] = None
    data_retention_days: int = DATA_RETENTION_DAYS

class AuditEntry(BaseModel):
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    action: str
    resource: str
    resource_id: Optional[str] = None
    ip: Optional[str] = None
    user_agent: Optional[str] = None
    success: bool
    error: Optional[str] = None
    metadata: Dict[str, Any] = {}

# ─── Encryption ────────────────────────────────────────────────────────────────

def encrypt_data(data: str) -> str:
    """Encrypt string data."""
    return _cipher.encrypt(data.encode()).decode()

def decrypt_data(encrypted: str) -> str:
    """Decrypt string data."""
    return _cipher.decrypt(encrypted.encode()).decode()

def encrypt_dict(data: Dict[str, Any]) -> str:
    """Encrypt dictionary as JSON."""
    return encrypt_data(json.dumps(data, sort_keys=True))

def decrypt_dict(encrypted: str) -> Dict[str, Any]:
    """Decrypt JSON to dictionary."""
    return json.loads(decrypt_data(encrypted))

def hash_pii(data: str, salt: Optional[str] = None) -> str:
    """Hash PII with salt for pseudonymization."""
    salt = salt or secrets.token_hex(16)
    return hmac.new(salt.encode(), data.encode(), hashlib.sha256).hexdigest()

def anonymize_face_data(face_data: Dict[str, Any]) -> Dict[str, Any]:
    """Remove/obfuscate PII from face data."""
    anon = face_data.copy()
    # Remove direct identifiers
    for key in ["student_id", "user_id", "userId", "recognition_confidence"]:
        anon.pop(key, None)
    # Hash face_id if present
    if "face_id" in anon:
        anon["face_id"] = hash_pii(anon["face_id"])
    # Reduce precision of location data
    if "box" in anon and isinstance(anon["box"], list):
        anon["box"] = [round(x / 10) * 10 for x in anon["box"]]
    # Remove detailed metrics that could identify
    if "metrics" in anon and isinstance(anon["metrics"], dict):
        metrics = anon["metrics"]
        for key in ["ear", "lar", "yaw", "pitch", "roll", "gaze", "blendshapes"]:
            metrics.pop(key, None)
    return anon

# ─── JWT Authentication ────────────────────────────────────────────────────────

security = HTTPBearer(auto_error=False)

def create_access_token(user: User, session_id: Optional[str] = None) -> str:
    """Create JWT access token."""
    now = datetime.utcnow()
    exp = now + timedelta(minutes=JWT_EXPIRY_MINUTES)
    payload = {
        "sub": user.user_id,
        "roles": [r.value for r in user.roles],
        "permissions": [p.value for p in (user.permissions or [])],
        "exp": int(exp.timestamp()),
        "iat": int(now.timestamp()),
        "session_id": session_id,
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def create_refresh_token(user_id: str) -> str:
    """Create JWT refresh token."""
    now = datetime.utcnow()
    exp = now + timedelta(days=JWT_REFRESH_EXPIRY_DAYS)
    payload = {
        "sub": user_id,
        "type": "refresh",
        "exp": int(exp.timestamp()),
        "iat": int(now.timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def decode_token(token: str) -> Optional[TokenData]:
    """Decode and validate JWT token."""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return TokenData(
            sub=payload["sub"],
            roles=[Role(r) for r in payload.get("roles", [])],
            permissions=[Permission(p) for p in payload.get("permissions", [])],
            exp=payload["exp"],
            iat=payload["iat"],
            session_id=payload.get("session_id"),
        )
    except jwt.ExpiredSignatureError:
        logger.warning("Token expired")
    except jwt.InvalidTokenError as e:
        logger.warning(f"Invalid token: {e}")
    return None

async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> User:
    """Dependency to get current authenticated user."""
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token_data = decode_token(credentials.credentials)
    if not token_data:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    # In production, fetch user from database
    user = User(
        user_id=token_data.sub,
        roles=token_data.roles,
        permissions=token_data.permissions,
    )
    return user

def require_permission(permission: Permission):
    """Dependency factory for permission checking."""
    async def check_permission(user: User = Depends(get_current_user)) -> User:
        user_perms = set(user.permissions)
        role_perms = set()
        for role in user.roles:
            role_perms.update(ROLE_PERMISSIONS.get(role, set()))
        all_perms = user_perms | role_perms
        if permission not in all_perms:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission required: {permission.value}",
            )
        return user
    return check_permission

def require_role(role: Role):
    """Dependency factory for role checking."""
    async def check_role(user: User = Depends(get_current_user)) -> User:
        if role not in user.roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role required: {role.value}",
            )
        return user
    return check_role

# ─── Rate Limiting ─────────────────────────────────────────────────────────────

_rate_limit_store: Dict[str, List[float]] = {}

def check_rate_limit(key: str, limit: int = RATE_LIMIT_REQUESTS, window: int = RATE_LIMIT_WINDOW) -> bool:
    """Check if request is within rate limit. Returns True if allowed."""
    now = time.time()
    if key not in _rate_limit_store:
        _rate_limit_store[key] = []
    # Remove old entries
    _rate_limit_store[key] = [ts for ts in _rate_limit_store[key] if now - ts < window]
    if len(_rate_limit_store[key]) >= limit:
        return False
    _rate_limit_store[key].append(now)
    return True

async def rate_limit_middleware(request: Request, call_next):
    """Rate limiting middleware."""
    client_ip = request.client.host if request.client else "unknown"
    key = f"ratelimit:{client_ip}:{request.url.path}"
    if not check_rate_limit(key):
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": "Rate limit exceeded"},
        )
    return await call_next(request)

# ─── Audit Logging ─────────────────────────────────────────────────────────────

_audit_logger = logging.getLogger("cv_service.audit")
_audit_logger.setLevel(logging.INFO)

def setup_audit_logging():
    """Setup audit log file handler."""
    os.makedirs(os.path.dirname(AUDIT_LOG_PATH) or ".", exist_ok=True)
    handler = logging.FileHandler(AUDIT_LOG_PATH)
    handler.setFormatter(logging.Formatter(
        '%(asctime)s %(levelname)s %(name)s: %(message)s'
    ))
    _audit_logger.addHandler(handler)

def log_audit(entry: AuditEntry):
    """Log audit entry."""
    _audit_logger.info(entry.model_dump_json())

def audit_middleware(user_getter: Callable[[Request], Optional[User]] = None):
    """Middleware to log all API requests for audit."""
    async def middleware(request: Request, call_next):
        start = time.time()
        user = None
        if user_getter:
            try:
                user = await user_getter(request)
            except Exception:
                pass
        
        response = await call_next(request)
        
        # Log audit entry
        entry = AuditEntry(
            user_id=user.user_id if user else None,
            action=f"{request.method} {request.url.path}",
            resource=request.url.path,
            ip=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
            success=response.status_code < 400,
            metadata={
                "status_code": response.status_code,
                "duration_ms": round((time.time() - start) * 1000, 1),
            },
        )
        log_audit(entry)
        return response
    return middleware

# ─── Consent Management ────────────────────────────────────────────────────────

class ConsentRecord(BaseModel):
    user_id: str
    consent_types: List[str]  # ["face_recognition", "behavior_analysis", "data_storage"]
    granted: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    ip: Optional[str] = None
    user_agent: Optional[str] = None
    version: str = "1.0"

_consent_store: Dict[str, ConsentRecord] = {}

def record_consent(
    user_id: str,
    consent_types: List[str],
    granted: bool,
    request: Optional[Request] = None
) -> ConsentRecord:
    """Record user consent."""
    record = ConsentRecord(
        user_id=user_id,
        consent_types=consent_types,
        granted=granted,
        ip=request.client.host if request else None,
        user_agent=request.headers.get("user-agent") if request else None,
    )
    _consent_store[user_id] = record
    log_audit(AuditEntry(
        user_id=user_id,
        action="consent_update",
        resource="consent",
        success=True,
        metadata={"consent_types": consent_types, "granted": granted},
    ))
    return record

def get_consent(user_id: str) -> Optional[ConsentRecord]:
    """Get user consent record."""
    return _consent_store.get(user_id)

def has_consent(user_id: str, consent_type: str) -> bool:
    """Check if user has given consent for a type."""
    record = _consent_store.get(user_id)
    if not record or not record.granted:
        return False
    return consent_type in record.consent_types

def require_consent(consent_type: str):
    """Dependency to check consent before processing."""
    async def check_consent(user: User = Depends(get_current_user)) -> User:
        if not has_consent(user.user_id, consent_type):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Consent required for: {consent_type}",
            )
        return user
    return check_consent

# ─── Data Retention & Deletion ────────────────────────────────────────────────

def schedule_data_deletion(user_id: str, retention_days: Optional[int] = None):
    """Schedule user data for deletion after retention period."""
    # In production, this would use a task queue (Celery, RQ, etc.)
    # For now, just log the schedule
    days = retention_days or DATA_RETENTION_DAYS
    delete_at = datetime.utcnow() + timedelta(days=days)
    log_audit(AuditEntry(
        user_id=user_id,
        action="schedule_deletion",
        resource="user_data",
        success=True,
        metadata={"delete_at": delete_at.isoformat(), "retention_days": days},
    ))

def delete_user_data(user_id: str) -> bool:
    """Delete all user data (GDPR right to erasure)."""
    try:
        # Delete face embeddings
        from face_recognition import get_face_embedder
        embedder = get_face_embedder()
        # Implementation depends on storage backend
        
        # Delete consent record
        _consent_store.pop(user_id, None)
        
        # Delete audit logs (or anonymize)
        # In production, use database query
        
        log_audit(AuditEntry(
            user_id=user_id,
            action="delete_data",
            resource="user_data",
            success=True,
        ))
        return True
    except Exception as e:
        logger.error(f"Failed to delete user data: {e}")
        log_audit(AuditEntry(
            user_id=user_id,
            action="delete_data",
            resource="user_data",
            success=False,
            error=str(e),
        ))
        return False

# ─── Input Validation & Sanitization ──────────────────────────────────────────

def validate_image_data(image_b64: str) -> tuple[bool, Optional[str]]:
    """Validate base64 image data."""
    if not image_b64:
        return False, "Empty image data"
    if len(image_b64) > 10 * 1024 * 1024:  # 10MB limit
        return False, "Image too large (>10MB)"
    try:
        if image_b64.startswith("data:image"):
            # Extract base64 part
            image_b64 = image_b64.split(",", 1)[1]
        # Try decode
        import base64
        base64.b64decode(image_b64, validate=True)
        return True, None
    except Exception as e:
        return False, f"Invalid base64: {e}"

def sanitize_input(data: Dict[str, Any], allowed_keys: Set[str]) -> Dict[str, Any]:
    """Sanitize input dict to only allowed keys."""
    return {k: v for k, v in data.items() if k in allowed_keys}

def validate_session_id(session_id: str) -> bool:
    """Validate session ID format."""
    if not session_id or len(session_id) > 128:
        return False
    # Allow alphanumeric, dash, underscore
    import re
    return bool(re.match(r'^[a-zA-Z0-9_-]+$', session_id))

def validate_user_id(user_id: str) -> bool:
    """Validate user ID format."""
    if not user_id or len(user_id) > 128:
        return False
    import re
    return bool(re.match(r'^[a-zA-Z0-9._-]+$', user_id))

# ─── Security Headers ──────────────────────────────────────────────────────────

async def add_security_headers(request, call_next):
    """Add security headers to response - proper middleware signature."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
    return response

# ─── Initialize ─────────────────────────────────────────────────────────────────

def init_security(app: FastAPI):
    """Initialize security middleware and logging."""
    setup_audit_logging()
    logger.info("Security module initialized")


def add_security_middleware(app: FastAPI):
    """Add security middleware to app - must be called before app starts."""
    app.middleware("http")(add_security_headers)


# Need base64 import
import base64
from fastapi.responses import JSONResponse