"""
Cloud Authentication Foundation (V2.3 Stage 2)
==============================================
Implements two strictly isolated authentication planes:
1. Device Ingest Auth (`scope="ingest"`): High-entropy CSPRNG bearer tokens,
   stored only as SHA-256 hashes, verified in constant time. Cannot access
   teacher endpoints or operations.
2. Teacher Auth Foundation (`scope="teacher"`): Argon2id password hashing
   (when `argon2-cffi` is installed) or built-in RFC 7914 `scrypt` memory-hard
   hashing, strict active-account verification, and credential-free DTOs.

Security Guarantees:
- Never stores plaintext device tokens or passwords in DB or returned records.
- Never logs tokens, hashes, or plaintext passwords.
"""

import base64
from dataclasses import dataclass
import hashlib
import hmac
import logging
import secrets
from typing import Any, List, Mapping, Optional, Tuple

try:
    from argon2 import PasswordHasher as _Argon2PasswordHasher
    from argon2 import Type as _Argon2Type
    from argon2.exceptions import InvalidHashError as _Argon2InvalidHash
    from argon2.exceptions import VerifyMismatchError as _Argon2Mismatch
except ImportError:  # pragma: no cover - optional when running in desktop ML env
    _Argon2PasswordHasher = None
    _Argon2Type = None
    _Argon2InvalidHash = Exception
    _Argon2Mismatch = Exception

from cloud.db import fetch_all, fetch_one

logger = logging.getLogger("cloud.auth")

_DEVICE_TOKEN_PREFIX = "attdev_"
_TEACHER_ROLES = frozenset({"teacher", "admin"})
_MIN_PASSWORD_LENGTH = 8
_MAX_PASSWORD_BYTES = 1024

# RFC 7914 scrypt parameters (~16 MiB memory per hash, well within OpenSSL 32 MiB limit)
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_MAXMEM = 64 * 1024 * 1024
_SCRYPT_MAX_R = 64
_SCRYPT_MAX_P = 16
_SCRYPT_MIN_DKLEN = 1
_SCRYPT_MAX_DKLEN = 128


@dataclass(frozen=True)
class DeviceRecord:
    """Public/operational device metadata (never carries token_hash or plaintext token)."""

    id: int
    device_name: str
    active: bool
    created_at: Any
    last_seen_at: Any = None
    scope: str = "ingest"


@dataclass(frozen=True)
class TeacherRecord:
    """Dashboard-safe teacher metadata (never carries password_hash)."""

    id: int
    username: str
    role: str
    active: bool
    created_at: Any
    scope: str = "teacher"


def active_password_hasher_name() -> str:
    """Return active password hashing algorithm identifier ('argon2id' or 'scrypt')."""
    return "argon2id" if _Argon2PasswordHasher is not None else "scrypt"


def generate_device_token(num_bytes: int = 32) -> str:
    """Generate a high-entropy URL-safe device bearer token."""
    entropy_bytes = max(24, int(num_bytes))
    return f"{_DEVICE_TOKEN_PREFIX}{secrets.token_urlsafe(entropy_bytes)}"


def hash_device_token(plaintext_token: str) -> str:
    """Compute SHA-256 hex digest of a non-empty device bearer token."""
    if not isinstance(plaintext_token, str) or not plaintext_token.strip():
        raise ValueError("Device token must be a non-empty string")
    return hashlib.sha256(plaintext_token.strip().encode("utf-8")).hexdigest()


def verify_device_token_hash(plaintext_token: str, expected_token_hash: str) -> bool:
    """Constant-time verification of a device bearer token against its stored SHA-256 hex hash."""
    if (
        not isinstance(plaintext_token, str)
        or not plaintext_token.strip()
        or not isinstance(expected_token_hash, str)
    ):
        return False
    clean_expected = expected_token_hash.strip().lower()
    if len(clean_expected) != 64:
        return False
    candidate_hash = hash_device_token(plaintext_token)
    return hmac.compare_digest(candidate_hash, clean_expected)


def hash_password(plaintext_password: str) -> str:
    """
    Hash a teacher password using Argon2id (when `argon2-cffi` is installed)
    or memory-hard RFC 7914 `scrypt`.
    """
    if not isinstance(plaintext_password, str) or not plaintext_password.strip():
        raise ValueError("Password must be non-empty")
    if len(plaintext_password) < _MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {_MIN_PASSWORD_LENGTH} characters long")
    password_bytes = plaintext_password.encode("utf-8")
    if len(password_bytes) > _MAX_PASSWORD_BYTES:
        raise ValueError("Password exceeds maximum allowed length")

    if _Argon2PasswordHasher is not None and _Argon2Type is not None:
        hasher = _Argon2PasswordHasher(type=_Argon2Type.ID)
        return hasher.hash(plaintext_password)

    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password_bytes,
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
        maxmem=_SCRYPT_MAXMEM,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    digest_b64 = base64.b64encode(digest).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${digest_b64}"


def verify_password(plaintext_password: str, stored_hash: str) -> bool:
    """
    Verify a teacher password against an Argon2id or scrypt hash in constant time.
    """
    if (
        not isinstance(plaintext_password, str)
        or not plaintext_password
        or not isinstance(stored_hash, str)
        or not stored_hash.strip()
    ):
        return False
    password_bytes = plaintext_password.encode("utf-8")
    if len(password_bytes) > _MAX_PASSWORD_BYTES:
        return False

    clean_hash = stored_hash.strip()
    if clean_hash.startswith("$argon2"):
        if _Argon2PasswordHasher is None:
            logger.error("Argon2id hash verification unavailable without argon2-cffi installed.")
            return False
        try:
            hasher = _Argon2PasswordHasher(type=_Argon2Type.ID)
            return bool(hasher.verify(clean_hash, plaintext_password))
        except (_Argon2Mismatch, _Argon2InvalidHash, ValueError):
            return False

    if clean_hash.startswith("scrypt$"):
        parts = clean_hash.split("$")
        if len(parts) != 6:
            return False
        try:
            n_val = int(parts[1])
            r_val = int(parts[2])
            p_val = int(parts[3])
            if (
                n_val <= 1
                or (n_val & (n_val - 1)) != 0
                or r_val <= 0
                or r_val > _SCRYPT_MAX_R
                or p_val <= 0
                or p_val > _SCRYPT_MAX_P
            ):
                return False
            if 128 * n_val * r_val > _SCRYPT_MAXMEM:
                return False
            salt = base64.b64decode(parts[4].encode("ascii"), validate=True)
            expected_digest = base64.b64decode(parts[5].encode("ascii"), validate=True)
            if not salt or not (_SCRYPT_MIN_DKLEN <= len(expected_digest) <= _SCRYPT_MAX_DKLEN):
                return False
            derived = hashlib.scrypt(
                password_bytes,
                salt=salt,
                n=n_val,
                r=r_val,
                p=p_val,
                dklen=len(expected_digest),
                maxmem=_SCRYPT_MAXMEM,
            )
            return hmac.compare_digest(derived, expected_digest)
        except Exception:
            return False

    return False


# Precomputed once at module import to equalize timing when authenticating nonexistent usernames.
_DUMMY_PASSWORD_HASH: str = hash_password(secrets.token_urlsafe(24))


def _row_to_device(row: Mapping[str, Any]) -> DeviceRecord:
    return DeviceRecord(
        id=int(row["id"]),
        device_name=str(row["device_name"]),
        active=bool(row["active"]),
        created_at=row["created_at"],
        last_seen_at=row.get("last_seen_at"),
        scope="ingest",
    )


def _row_to_teacher(row: Mapping[str, Any]) -> TeacherRecord:
    return TeacherRecord(
        id=int(row["id"]),
        username=str(row["username"]),
        role=str(row["role"]),
        active=bool(row["active"]),
        created_at=row["created_at"],
        scope="teacher",
    )


def register_device(conn: Any, device_name: str) -> Tuple[DeviceRecord, str]:
    """
    Create a classroom ingest device with a freshly generated token.
    Stores only `token_hash`; returns `(DeviceRecord, plaintext_token)` once.
    """
    clean_name = str(device_name or "").strip()
    if not clean_name or len(clean_name) > 120:
        raise ValueError("Device name must be 1..120 non-whitespace characters")

    plaintext_token = generate_device_token()
    token_hash = hash_device_token(plaintext_token)
    row = fetch_one(
        conn,
        """
        INSERT INTO devices (device_name, token_hash)
        VALUES (%s, %s)
        RETURNING id, device_name, active, created_at, last_seen_at
        """,
        (clean_name, token_hash),
    )
    if row is None:
        raise RuntimeError("Failed to persist registered device")

    device = _row_to_device(row)
    logger.info("Registered ingest device id=%d.", device.id)
    return device, plaintext_token


def authenticate_device(
    conn: Any,
    plaintext_token: str,
    touch_last_seen: bool = True,
) -> Optional[DeviceRecord]:
    """
    Verify an edge device bearer token using SHA-256 lookup + constant-time hash
    comparison and reject inactive devices cleanly.
    """
    if not isinstance(plaintext_token, str) or not plaintext_token.strip():
        return None

    candidate_hash = hash_device_token(plaintext_token)
    row = fetch_one(
        conn,
        """
        SELECT id, device_name, token_hash, active, created_at, last_seen_at
        FROM devices
        WHERE token_hash = %s
        """,
        (candidate_hash,),
    )
    if row is None:
        return None

    stored_hash = str(row["token_hash"] or "").strip().lower()
    if not hmac.compare_digest(candidate_hash, stored_hash):
        return None
    if not bool(row["active"]):
        return None

    device = _row_to_device(row)
    if touch_last_seen:
        updated = fetch_one(
            conn,
            "UPDATE devices SET last_seen_at = NOW() WHERE id = %s RETURNING last_seen_at",
            (device.id,),
        )
        if updated is not None:
            device = DeviceRecord(
                id=device.id,
                device_name=device.device_name,
                active=device.active,
                created_at=device.created_at,
                last_seen_at=updated.get("last_seen_at"),
                scope="ingest",
            )
    return device


def list_devices(conn: Any) -> List[DeviceRecord]:
    """Return all registered device metadata without querying or returning token_hash."""
    rows = fetch_all(
        conn,
        """
        SELECT id, device_name, active, created_at, last_seen_at
        FROM devices
        ORDER BY id ASC
        """,
    )
    return [_row_to_device(r) for r in rows]


def create_teacher(
    conn: Any,
    username: str,
    password: str,
    role: str = "teacher",
) -> TeacherRecord:
    """Create a teacher account storing only the cryptographic password hash."""
    clean_username = str(username or "").strip()
    if not clean_username or len(clean_username) > 80:
        raise ValueError("Username must be 1..80 non-whitespace characters")
    if any(ch.isspace() for ch in clean_username):
        raise ValueError("Username must not contain whitespace")

    clean_role = str(role or "teacher").strip().lower()
    if clean_role not in _TEACHER_ROLES:
        raise ValueError("Role must be 'teacher' or 'admin'")

    pw_hash = hash_password(password)
    row = fetch_one(
        conn,
        """
        INSERT INTO teachers (username, password_hash, role)
        VALUES (%s, %s, %s)
        RETURNING id, username, role, active, created_at
        """,
        (clean_username, pw_hash, clean_role),
    )
    if row is None:
        raise RuntimeError("Failed to persist teacher account")

    teacher = _row_to_teacher(row)
    logger.info("Created teacher account id=%d (role=%s).", teacher.id, teacher.role)
    return teacher


def authenticate_teacher(
    conn: Any,
    username: str,
    password: str,
) -> Optional[TeacherRecord]:
    """
    Authenticate teacher credentials. Rejects missing users, wrong passwords,
    and inactive accounts; never exposes `password_hash`.
    """
    clean_username = str(username or "").strip()
    if not clean_username or not isinstance(password, str) or not password:
        return None

    row = fetch_one(
        conn,
        """
        SELECT id, username, password_hash, role, active, created_at
        FROM teachers
        WHERE username = %s
        """,
        (clean_username,),
    )
    if row is None:
        verify_password(password, _DUMMY_PASSWORD_HASH)
        return None

    pw_ok = verify_password(password, str(row["password_hash"] or ""))
    if not pw_ok or not bool(row["active"]):
        return None

    return _row_to_teacher(row)


def get_teacher_by_id(conn: Any, teacher_id: int) -> Optional[TeacherRecord]:
    """Fetch dashboard-safe teacher metadata without selecting `password_hash`."""
    row = fetch_one(
        conn,
        """
        SELECT id, username, role, active, created_at
        FROM teachers
        WHERE id = %s
        """,
        (int(teacher_id),),
    )
    return _row_to_teacher(row) if row is not None else None


def require_device_ingest_scope(principal: Any) -> DeviceRecord:
    """Enforce that a principal is an active device authorized only for ingest."""
    if not isinstance(principal, DeviceRecord) or principal.scope != "ingest" or not principal.active:
        raise PermissionError("Active device ingest authorization required")
    return principal


def require_teacher_scope(principal: Any) -> TeacherRecord:
    """Enforce that a principal is an active teacher (rejects device credentials)."""
    if (
        not isinstance(principal, TeacherRecord)
        or principal.scope != "teacher"
        or principal.role not in _TEACHER_ROLES
        or not principal.active
    ):
        raise PermissionError("Active teacher authorization required")
    return principal
