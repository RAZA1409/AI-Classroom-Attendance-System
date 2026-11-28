"""
Cloud Attendance Ingestion API — Core Service & Route (V2.3 Stage 3B)
=====================================================================
Implements `POST /api/v1/sync/attendance` compatible with the V2.3 Stage 1
desktop sync transport (`RequestsSyncTransport` / `CloudSyncWorker`) and built on
the V2.3 Stage 2 PostgreSQL and authentication foundation (`cloud.db`, `cloud.auth`).

Privacy & Reliability Guarantees:
- Strictly allows only the sanitized Stage 1 event schema; rejects biometric,
  file-path, and credential fields.
- Never logs raw payloads, `Authorization` headers, plaintext tokens, hashes,
  database URLs, or student PII.
- Wraps each event in a database savepoint (`SAVEPOINT`) so one invalid/conflicting
  event cannot abort valid events in the same batch.
- Never emits an HTTP 200 acknowledgment unless the database commit succeeds.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time
import logging
import re
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from flask import Blueprint, Response, jsonify, request
from werkzeug.exceptions import HTTPException

from cloud.auth import DeviceRecord, authenticate_device, require_device_ingest_scope
from cloud.db import (
    DatabaseConfigurationError,
    DatabaseOperationError,
    fetch_one,
    managed_connection,
)

logger = logging.getLogger("cloud.ingest")

ingest_bp = Blueprint("cloud_ingest", __name__)

MAX_BATCH_SIZE = 100
MAX_DURATION_SECONDS = 86400
MAX_AUTH_HEADER_LENGTH = 512
MAX_TOKEN_LENGTH = 256
MAX_EVENT_ID_LENGTH = 128
MAX_SESSION_ID_LENGTH = 128
MAX_STUDENT_CODE_LENGTH = 64
MAX_STUDENT_NAME_LENGTH = 120

ALLOWED_EVENT_KEYS = frozenset(
    {
        "event_id",
        "session_id",
        "student_id",
        "normalized_name",
        "student_name",
        "date",
        "time",
        "duration_seconds",
        "status",
    }
)

REQUIRED_EVENT_STR_KEYS = (
    "event_id",
    "session_id",
    "normalized_name",
    "student_name",
    "date",
    "time",
    "status",
)

FORBIDDEN_SENSITIVE_KEYS = frozenset(
    {
        "image",
        "images",
        "frame",
        "crop",
        "face_crop",
        "photo",
        "embedding",
        "embeddings",
        "vector",
        "liveness_score",
        "file_path",
        "image_path",
        "csv_path",
        "database_path",
        "password",
        "token",
        "device_token",
        "secret",
        "access_token",
    }
)

FORBIDDEN_QUERY_CREDENTIAL_KEYS = frozenset(
    {"token", "device_token", "access_token", "auth", "authorization", "api_key"}
)

VALID_ATTENDANCE_STATUSES = frozenset({"Present", "Late", "Excused", "Absent"})

_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$", re.ASCII)
_TIME_RE = re.compile(r"^[0-9]{2}:[0-9]{2}:[0-9]{2}$", re.ASCII)
_EVENT_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class ValidatedAttendanceEvent:
    """Strict type-checked Stage 1 attendance event ready for PostgreSQL persistence."""

    event_id: str
    session_id: str
    student_id: Optional[str]
    normalized_name: str
    student_name: str
    attendance_date: date
    attendance_time: time
    duration_seconds: int
    status: str


class _EnvelopeValidationError(ValueError):
    """Raised when the batch envelope itself is invalid and cannot return event-level ACKs."""

    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class _EventRejectedError(ValueError):
    """Raised for per-event schema or domain-constraint violations inside a valid batch."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def normalize_student_name(name: str) -> str:
    """
    Canonical student-name normalization matching desktop `attendance_manager.normalize_student_name`
    without importing desktop ML/runtime modules.
    """
    if not name or not isinstance(name, str):
        return ""
    cleaned = name.strip().lower()
    cleaned = re.sub(r"[\s_]+", "_", cleaned)
    return cleaned.strip("_")


def _has_control_chars(value: str) -> bool:
    return bool(_CONTROL_CHAR_RE.search(value))


def extract_bearer_token(headers: Any) -> Optional[str]:
    """
    Strictly extract a Bearer token from HTTP `Authorization` headers.
    Returns `None` for missing, duplicated, malformed, non-Bearer, or oversized tokens.
    """
    if headers is None:
        return None

    if hasattr(headers, "getlist"):
        raw_values = [str(v) for v in headers.getlist("Authorization") if str(v).strip()]
    else:
        single = headers.get("Authorization") if hasattr(headers, "get") else None
        raw_values = [str(single)] if single is not None and str(single).strip() else []

    if len(raw_values) != 1:
        return None

    raw_header = raw_values[0].strip()
    if not raw_header or len(raw_header) > MAX_AUTH_HEADER_LENGTH or _has_control_chars(raw_header):
        return None
    if "," in raw_header:
        return None

    parts = raw_header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None

    token = parts[1].strip()
    if not token or len(token) > MAX_TOKEN_LENGTH or _has_control_chars(token):
        return None

    return token


def _validate_clean_str(
    value: Any,
    field_name: str,
    max_length: int,
) -> str:
    if not isinstance(value, str):
        raise _EventRejectedError(f"invalid_{field_name}", f"Field '{field_name}' must be a non-empty string")
    cleaned = value.strip()
    if not cleaned:
        raise _EventRejectedError(f"invalid_{field_name}", f"Field '{field_name}' must not be empty")
    if len(cleaned) > max_length:
        raise _EventRejectedError(
            f"invalid_{field_name}",
            f"Field '{field_name}' exceeds maximum length of {max_length}",
        )
    if _has_control_chars(cleaned):
        raise _EventRejectedError(
            f"invalid_{field_name}",
            f"Field '{field_name}' contains invalid control characters",
        )
    return cleaned


def validate_event_id_syntax(raw_event: Any) -> str:
    """
    Validate that an event object is a dict with a syntactically valid `event_id`.
    Raises `_EnvelopeValidationError` because missing/invalid event IDs cannot be
    acknowledged reliably in Stage 1's response contract.
    """
    if not isinstance(raw_event, dict):
        raise _EnvelopeValidationError("invalid_event", "Each item in 'events' must be a JSON object")

    raw_id = raw_event.get("event_id")
    if not isinstance(raw_id, str):
        raise _EnvelopeValidationError("invalid_event_id", "Each event must include a string 'event_id'")

    clean_id = raw_id.strip()
    if (
        not clean_id
        or len(clean_id) > MAX_EVENT_ID_LENGTH
        or _has_control_chars(clean_id)
        or not _EVENT_ID_RE.match(clean_id)
    ):
        raise _EnvelopeValidationError(
            "invalid_event_id",
            "Field 'event_id' must be a valid non-empty identifier (1..128 safe chars)",
        )
    return clean_id


def validate_ingest_event(raw_event: Mapping[str, Any], clean_event_id: str) -> ValidatedAttendanceEvent:
    """Strictly validate one attendance event payload against Stage 1 & schema constraints."""
    keys = set(raw_event.keys())

    forbidden = {str(k) for k in keys if str(k).lower() in FORBIDDEN_SENSITIVE_KEYS}
    if forbidden:
        raise _EventRejectedError(
            "forbidden_field",
            "Event contains disallowed biometric, path, or credential fields",
        )

    unexpected = keys - ALLOWED_EVENT_KEYS
    if unexpected:
        raise _EventRejectedError(
            "unexpected_field",
            "Event contains unsupported payload fields",
        )

    for req_key in REQUIRED_EVENT_STR_KEYS:
        val = raw_event.get(req_key)
        if not isinstance(val, str) or not val.strip():
            raise _EventRejectedError(
                f"missing_{req_key}",
                f"Field '{req_key}' must be a non-empty string",
            )

    clean_session_id = _validate_clean_str(raw_event["session_id"], "session_id", MAX_SESSION_ID_LENGTH)
    clean_student_name = _validate_clean_str(raw_event["student_name"], "student_name", MAX_STUDENT_NAME_LENGTH)
    raw_normalized = _validate_clean_str(raw_event["normalized_name"], "normalized_name", MAX_STUDENT_NAME_LENGTH)

    norm_name = normalize_student_name(raw_normalized)
    if not norm_name or norm_name in ("unknown", "detecting"):
        raise _EventRejectedError(
            "invalid_student_identity",
            "Field 'normalized_name' must represent a valid resolved student identity",
        )
    norm_display = normalize_student_name(clean_student_name)
    if not norm_display or norm_display in ("unknown", "detecting"):
        raise _EventRejectedError(
            "invalid_student_identity",
            "Field 'student_name' must represent a valid resolved student identity",
        )

    raw_student_id = raw_event.get("student_id")
    if raw_student_id is None:
        clean_student_id: Optional[str] = None
    else:
        clean_student_id = _validate_clean_str(raw_student_id, "student_id", MAX_STUDENT_CODE_LENGTH)

    raw_date = raw_event["date"].strip()
    if not _DATE_RE.match(raw_date):
        raise _EventRejectedError("invalid_date", "Field 'date' must follow YYYY-MM-DD format")
    try:
        parsed_date = datetime.strptime(raw_date, "%Y-%m-%d").date()
    except ValueError:
        raise _EventRejectedError("invalid_date", "Field 'date' is not a valid calendar date") from None

    raw_time = raw_event["time"].strip()
    if not _TIME_RE.match(raw_time):
        raise _EventRejectedError("invalid_time", "Field 'time' must follow HH:MM:SS format")
    try:
        parsed_time = datetime.strptime(raw_time, "%H:%M:%S").time()
    except ValueError:
        raise _EventRejectedError("invalid_time", "Field 'time' is not a valid wall-clock time") from None

    duration = raw_event.get("duration_seconds")
    if isinstance(duration, bool) or not isinstance(duration, int):
        raise _EventRejectedError("invalid_duration", "Field 'duration_seconds' must be a non-negative integer")
    if duration < 0 or duration > MAX_DURATION_SECONDS:
        raise _EventRejectedError(
            "invalid_duration",
            f"Field 'duration_seconds' must be between 0 and {MAX_DURATION_SECONDS}",
        )

    status = raw_event["status"].strip()
    if status not in VALID_ATTENDANCE_STATUSES:
        raise _EventRejectedError(
            "invalid_status",
            "Field 'status' must be one of: Present, Late, Excused, Absent",
        )

    return ValidatedAttendanceEvent(
        event_id=clean_event_id,
        session_id=clean_session_id,
        student_id=clean_student_id,
        normalized_name=norm_name,
        student_name=clean_student_name,
        attendance_date=parsed_date,
        attendance_time=parsed_time,
        duration_seconds=duration,
        status=status,
    )


def parse_and_prevalidate_envelope(body: Any) -> List[Tuple[str, Optional[ValidatedAttendanceEvent], Optional[Tuple[str, str]]]]:
    """
    Validate batch JSON envelope and pre-validate all events before DB mutation.
    Returns list of `(event_id, validated_event_or_None, error_tuple_or_None)`.
    Raises `_EnvelopeValidationError` if envelope is malformed or any item lacks a valid `event_id`.
    """
    if not isinstance(body, dict):
        raise _EnvelopeValidationError("invalid_request", "Request body must be a JSON object")

    top_keys = set(body.keys())
    if any(str(k).lower() in FORBIDDEN_SENSITIVE_KEYS for k in top_keys):
        raise _EnvelopeValidationError("forbidden_field", "Sensitive credential or biometric keys are disallowed")
    if top_keys != {"events"}:
        raise _EnvelopeValidationError("invalid_envelope", "Request JSON must contain only the 'events' key")

    events = body.get("events")
    if not isinstance(events, list):
        raise _EnvelopeValidationError("invalid_events", "Field 'events' must be a JSON array")
    if len(events) == 0:
        raise _EnvelopeValidationError("empty_batch", "Field 'events' must contain at least 1 event")
    if len(events) > MAX_BATCH_SIZE:
        raise _EnvelopeValidationError(
            "batch_too_large",
            f"Field 'events' exceeds maximum batch size of {MAX_BATCH_SIZE}",
        )

    parsed_items: List[Tuple[str, Optional[ValidatedAttendanceEvent], Optional[Tuple[str, str]]]] = []
    for raw_ev in events:
        clean_id = validate_event_id_syntax(raw_ev)
        try:
            validated = validate_ingest_event(raw_ev, clean_id)
            parsed_items.append((clean_id, validated, None))
        except _EventRejectedError as rej:
            parsed_items.append((clean_id, None, (rej.code, rej.message)))

    return parsed_items


def _is_savepoint_recoverable_db_error(exc: Exception) -> bool:
    """
    Determine whether a DB exception is a localized row/constraint/data error
    that should safely reject a single event inside its savepoint, as opposed to
    a connection/transaction-wide outage that must abort and roll back the batch.
    """
    exc_name = type(exc).__name__
    recoverable_names = {
        "IntegrityError",
        "UniqueViolation",
        "ForeignKeyViolation",
        "CheckViolation",
        "NotNullViolation",
        "DataError",
        "StringDataRightTruncation",
        "NumericValueOutOfRange",
        "InvalidDatetimeFormat",
    }
    return exc_name in recoverable_names


@contextmanager
def _event_savepoint(conn: Any, sp_index: int) -> Iterator[None]:
    """
    Provide per-event PostgreSQL `SAVEPOINT` isolation using `psycopg 3` `conn.transaction()`
    when available, falling back cleanly to parameterized-free validated SQL savepoints.
    """
    tx_method = getattr(conn, "transaction", None)
    if callable(tx_method):
        with tx_method():
            yield
        return

    sp_name = f"sp_evt_{int(sp_index)}"
    conn.execute(f"SAVEPOINT {sp_name}")
    try:
        yield
        conn.execute(f"RELEASE SAVEPOINT {sp_name}")
    except Exception:
        conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
        conn.execute(f"RELEASE SAVEPOINT {sp_name}")
        raise


def _resolve_or_create_session(conn: Any, session_id: str, device_id: int) -> int:
    """
    Resolve internal `attendance_sessions.id` for external `session_id`, auto-provisioning
    when absent (`class_name` defaults to `'General'`, `status` defaults to `'active'`),
    preserving existing `class_name` and enforcing `device_id` ownership.
    Delayed offline events into an already `'closed'` session remain permitted.
    """
    row = fetch_one(
        conn,
        """
        SELECT id, device_id, class_name, status
        FROM attendance_sessions
        WHERE session_id = %s
        """,
        (session_id,),
    )
    if row is None:
        row = fetch_one(
            conn,
            """
            INSERT INTO attendance_sessions (session_id, device_id)
            VALUES (%s, %s)
            ON CONFLICT (session_id) DO NOTHING
            RETURNING id, device_id, class_name, status
            """,
            (session_id, int(device_id)),
        )
    if row is None:
        row = fetch_one(
            conn,
            """
            SELECT id, device_id, class_name, status
            FROM attendance_sessions
            WHERE session_id = %s
            """,
            (session_id,),
        )
    if row is None:
        raise DatabaseOperationError("Failed to resolve attendance session")

    owner_device_id = row.get("device_id")
    if owner_device_id is not None and int(owner_device_id) != int(device_id):
        raise _EventRejectedError(
            "session_device_mismatch",
            "Session belongs to a different registered ingest device",
        )

    return int(row["id"])


def _resolve_or_create_student(
    conn: Any,
    normalized_name: str,
    display_name: str,
    student_code: Optional[str],
) -> int:
    """
    Resolve or safely insert student identity in `students`.
    Handles Stage 1 name-based identities (`student_id=None`) as well as future
    optional `student_code` without failing on concurrent inserts or conflicting codes.
    """
    if student_code is not None:
        by_code = fetch_one(
            conn,
            """
            SELECT id, normalized_name, student_code
            FROM students
            WHERE student_code = %s
            """,
            (student_code,),
        )
        if by_code is not None:
            return int(by_code["id"])

    by_name = fetch_one(
        conn,
        """
        SELECT id, normalized_name, student_code
        FROM students
        WHERE normalized_name = %s
        """,
        (normalized_name,),
    )
    if by_name is not None:
        existing_code = by_name.get("student_code")
        if student_code is not None and existing_code is not None and str(existing_code) != student_code:
            raise _EventRejectedError(
                "student_identity_conflict",
                "Normalized student name is already bound to a different student_id",
            )
        return int(by_name["id"])

    inserted = fetch_one(
        conn,
        """
        INSERT INTO students (display_name, normalized_name, student_code)
        VALUES (%s, %s, %s)
        ON CONFLICT DO NOTHING
        RETURNING id, normalized_name, student_code
        """,
        (display_name, normalized_name, student_code),
    )
    if inserted is not None:
        return int(inserted["id"])

    # Concurrent insert resolved first — re-fetch cleanly and verify compatibility.
    recheck = fetch_one(
        conn,
        """
        SELECT id, normalized_name, student_code
        FROM students
        WHERE normalized_name = %s
        """,
        (normalized_name,),
    )
    if recheck is not None:
        existing_code = recheck.get("student_code")
        if student_code is not None and existing_code is not None and str(existing_code) != student_code:
            raise _EventRejectedError(
                "student_identity_conflict",
                "Normalized student name is already bound to a different student_id",
            )
        return int(recheck["id"])

    if student_code is not None:
        recheck_code = fetch_one(
            conn,
            """
            SELECT id, normalized_name, student_code
            FROM students
            WHERE student_code = %s
            """,
            (student_code,),
        )
        if recheck_code is not None:
            return int(recheck_code["id"])

    raise DatabaseOperationError("Failed to resolve student record")


_INSERT_ATTENDANCE_SQL = """
    INSERT INTO attendance_records (
        event_id, session_id, student_id,
        attendance_date, attendance_time, duration, status
    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT DO NOTHING
    RETURNING id
"""


def _classify_existing_attendance_conflict(
    conn: Any,
    event_id: str,
    session_pk: int,
    student_pk: int,
) -> Optional[Tuple[str, Optional[Tuple[str, str]]]]:
    """
    Inspect PostgreSQL after an attendance insert conflict to distinguish exact
    `event_id` idempotent duplicates from same-`(session_id, student_id)` conflicts.
    """
    existing_by_event = fetch_one(
        conn,
        """
        SELECT id, event_id
        FROM attendance_records
        WHERE event_id = %s
        """,
        (event_id,),
    )
    if existing_by_event is not None:
        return "duplicates", None

    existing_by_pair = fetch_one(
        conn,
        """
        SELECT id, event_id
        FROM attendance_records
        WHERE session_id = %s AND student_id = %s
        """,
        (session_pk, student_pk),
    )
    if existing_by_pair is not None:
        return "rejected", (
            "session_student_conflict",
            "Attendance already recorded for student in this session under a different event ID",
        )

    return None


def _persist_single_event(
    conn: Any,
    device: DeviceRecord,
    event: ValidatedAttendanceEvent,
) -> Tuple[str, Optional[Tuple[str, str]]]:
    """
    Persist one validated event inside the active savepoint.
    Returns `('accepted' | 'duplicates' | 'rejected', error_info)`.
    Never mutates previously recorded attendance rows or assumes unconfirmed duplicates.
    """
    session_pk = _resolve_or_create_session(conn, event.session_id, device.id)
    student_pk = _resolve_or_create_student(
        conn,
        normalized_name=event.normalized_name,
        display_name=event.student_name,
        student_code=event.student_id,
    )

    params = (
        event.event_id,
        session_pk,
        student_pk,
        event.attendance_date,
        event.attendance_time,
        event.duration_seconds,
        event.status,
    )

    inserted = fetch_one(conn, _INSERT_ATTENDANCE_SQL, params)
    if inserted is not None:
        return "accepted", None

    conflict_outcome = _classify_existing_attendance_conflict(
        conn, event.event_id, session_pk, student_pk
    )
    if conflict_outcome is not None:
        return conflict_outcome

    # Overlapping transaction aborted before re-SELECT: retry insert once cleanly.
    retry_insert = fetch_one(conn, _INSERT_ATTENDANCE_SQL, params)
    if retry_insert is not None:
        return "accepted", None

    retry_outcome = _classify_existing_attendance_conflict(
        conn, event.event_id, session_pk, student_pk
    )
    if retry_outcome is not None:
        return retry_outcome

    raise DatabaseOperationError("Attendance record persistence conflict could not be resolved")


def ingest_attendance_batch(
    conn: Any,
    device: DeviceRecord,
    parsed_items: List[Tuple[str, Optional[ValidatedAttendanceEvent], Optional[Tuple[str, str]]]],
) -> Dict[str, Any]:
    """
    Process a pre-validated batch inside an active database transaction using one savepoint
    per event. Collects staged outcomes; caller commits before sending HTTP 200.
    """
    accepted: List[str] = []
    duplicates: List[str] = []
    rejected: List[str] = []
    errors: Dict[str, Dict[str, str]] = {}

    seen_ids = set()

    for idx, (event_id, validated_ev, pre_err) in enumerate(parsed_items):
        if event_id in seen_ids:
            continue

        if validated_ev is None:
            seen_ids.add(event_id)
            rejected.append(event_id)
            if pre_err is not None:
                errors[event_id] = {"code": pre_err[0], "message": pre_err[1]}
            continue

        try:
            with _event_savepoint(conn, idx):
                outcome, err_info = _persist_single_event(conn, device, validated_ev)
        except _EventRejectedError as rej:
            seen_ids.add(event_id)
            rejected.append(event_id)
            errors[event_id] = {"code": rej.code, "message": rej.message}
            continue
        except Exception as exc:
            if _is_savepoint_recoverable_db_error(exc):
                logger.warning(
                    "Attendance event rejected by database constraint (%s).",
                    type(exc).__name__,
                )
                seen_ids.add(event_id)
                rejected.append(event_id)
                errors[event_id] = {
                    "code": "database_constraint",
                    "message": "Event violated persistence constraints",
                }
                continue
            raise

        seen_ids.add(event_id)
        if outcome == "accepted":
            accepted.append(event_id)
        elif outcome == "duplicates":
            duplicates.append(event_id)
        else:
            rejected.append(event_id)
            if err_info is not None:
                errors[event_id] = {"code": err_info[0], "message": err_info[1]}

    return {
        "accepted": accepted,
        "duplicates": duplicates,
        "rejected": rejected,
        "errors": errors,
    }


@ingest_bp.route("/api/v1/sync/attendance", methods=["POST"])
def sync_attendance_endpoint() -> Tuple[Response, int] | Response:
    """
    Ingest privacy-minimized attendance event batches from registered classroom devices.
    """
    # Reject attempts to pass credentials via URL query parameters.
    if any(k.lower() in FORBIDDEN_QUERY_CREDENTIAL_KEYS for k in request.args.keys()):
        return (
            jsonify(
                {
                    "error": "invalid_request",
                    "message": "Credentials must be sent in the Authorization header only",
                }
            ),
            400,
        )

    # Extract and validate Bearer token structure before database access.
    bearer_token = extract_bearer_token(request.headers)
    if bearer_token is None:
        resp = jsonify(
            {
                "error": "unauthorized",
                "message": "Valid Bearer device token required",
            }
        )
        resp.headers["WWW-Authenticate"] = "Bearer"
        return resp, 401

    result_payload: Optional[Dict[str, Any]] = None
    authed_device_id: Optional[int] = None

    try:
        with managed_connection() as conn:
            device = authenticate_device(conn, bearer_token, touch_last_seen=True)
            if device is None:
                resp = jsonify(
                    {
                        "error": "unauthorized",
                        "message": "Invalid or inactive device credentials",
                    }
                )
                resp.headers["WWW-Authenticate"] = "Bearer"
                return resp, 401

            try:
                verified_device = require_device_ingest_scope(device)
            except PermissionError:
                return (
                    jsonify(
                        {
                            "error": "forbidden",
                            "message": "Credential lacks device ingest authorization",
                        }
                    ),
                    403,
                )

            if not request.is_json:
                return (
                    jsonify(
                        {
                            "error": "unsupported_media_type",
                            "message": "Content-Type must be application/json",
                        }
                    ),
                    415,
                )

            body = request.get_json(silent=True)
            if body is None:
                return (
                    jsonify(
                        {
                            "error": "bad_request",
                            "message": "Malformed JSON request body",
                        }
                    ),
                    400,
                )

            try:
                parsed_items = parse_and_prevalidate_envelope(body)
            except _EnvelopeValidationError as env_err:
                return (
                    jsonify({"error": env_err.code, "message": env_err.message}),
                    env_err.status_code,
                )

            authed_device_id = verified_device.id
            result_payload = ingest_attendance_batch(conn, verified_device, parsed_items)
    except HTTPException:
        raise
    except (DatabaseConfigurationError, DatabaseOperationError) as db_err:
        logger.error("Attendance ingest database unavailable (%s).", type(db_err).__name__)
        return (
            jsonify(
                {
                    "error": "service_unavailable",
                    "message": "Database temporarily unavailable",
                }
            ),
            503,
        )
    except Exception as exc:
        logger.error("Attendance ingest transaction failed (%s).", type(exc).__name__)
        return (
            jsonify(
                {
                    "error": "internal_error",
                    "message": "Attendance persistence failed; please retry",
                }
            ),
            500,
        )

    if result_payload is None:
        return (
            jsonify(
                {
                    "error": "internal_error",
                    "message": "Attendance persistence failed; please retry",
                }
            ),
            500,
        )

    logger.info(
        "Ingest batch committed (device_id=%s, accepted=%d, duplicates=%d, rejected=%d).",
        authed_device_id,
        len(result_payload["accepted"]),
        len(result_payload["duplicates"]),
        len(result_payload["rejected"]),
    )
    return jsonify(result_payload), 200
