"""
Durable Local Attendance Sync Outbox & Background Worker (V2.3 Stage 1)
========================================================================
Provides offline-tolerant local persistence (SQLite WAL outbox) and a bounded
background worker to deliver privacy-minimized attendance records to a future
cloud API over HTTPS.

Design Guarantees:
- Disabled by default (`CLOUD_SYNC_ENABLED=false`).
- Zero biometric images, crops, embeddings, file paths, or secrets stored/sent.
- Idempotent enqueueing keyed by deterministic SHA-256 `event_id`.
- Bounded pending capacity, bounded batch sizes, bounded exponential backoff
  with jitter, and bounded shutdown wait.
- Never drops queued events until explicitly acknowledged by the server.

Identity Limitation (Documented):
Current desktop enrollment maps students by normalized folder name rather than
globally unique student roll numbers. `build_attendance_event_id()` derives
`event_id` from `(session_id, normalized_name)` unless an external `student_id`
is explicitly supplied.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Protocol, Tuple
from urllib.parse import urlparse

import requests

from attendance_manager import normalize_student_name
from logger import get_logger

logger = get_logger("cloud_sync")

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
    }
)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True)
class SyncTransportResult:
    """Normalized outcome returned by an attendance sync HTTP transport."""

    ok: bool
    status_code: int = 0
    accepted_ids: Tuple[str, ...] = ()
    duplicate_ids: Tuple[str, ...] = ()
    rejected_ids: Tuple[str, ...] = ()
    retryable: bool = True
    error: Optional[str] = None


@dataclass(frozen=True)
class OutboxRecord:
    """Snapshot of a queued attendance event inside the SQLite outbox."""

    row_id: int
    event_id: str
    session_id: str
    payload: Dict[str, Any]
    status: str
    retry_count: int
    next_retry_at: float
    last_error: Optional[str]
    created_at: float
    updated_at: float
    synced_at: Optional[float]


class SyncTransport(Protocol):
    """Protocol for sending batches of privacy-safe attendance events."""

    def send_batch(self, events: List[Dict[str, Any]]) -> SyncTransportResult:
        ...


def build_attendance_event_id(
    session_id: str,
    student_identity: str,
    student_id: Optional[str] = None,
) -> str:
    """
    Build a deterministic SHA-256 event ID for `(session_id, student_identity)`.

    When an external `student_id` is supplied it takes precedence over name-based
    identity so future student roll-number support fits without breaking IDs.
    """
    clean_session = str(session_id or "").strip()
    if student_id is not None and str(student_id).strip():
        identity_part = f"id:{str(student_id).strip()}"
    else:
        identity_part = f"name:{normalize_student_name(student_identity)}"
    raw = f"{clean_session}|{identity_part}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_attendance_event(
    session_id: str,
    student_name: str,
    date_str: str,
    time_str: str,
    duration_seconds: float,
    status: str = "Present",
    normalized_name: Optional[str] = None,
    student_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct and validate a privacy-minimized attendance sync event payload."""
    clean_session = str(session_id or "").strip()
    display_name = str(student_name or "").strip()
    norm_name = normalize_student_name(normalized_name if normalized_name is not None else display_name)
    clean_student_id = str(student_id).strip() if student_id is not None and str(student_id).strip() else None

    event = {
        "event_id": build_attendance_event_id(clean_session, norm_name, student_id=clean_student_id),
        "session_id": clean_session,
        "student_id": clean_student_id,
        "normalized_name": norm_name,
        "student_name": display_name,
        "date": str(date_str or "").strip(),
        "time": str(time_str or "").strip(),
        "duration_seconds": int(max(0, duration_seconds)),
        "status": str(status or "Present").strip() or "Present",
    }
    validate_attendance_event(event)
    return event


def validate_attendance_event(event: Any) -> Dict[str, Any]:
    """
    Strictly allowlist-validate an attendance event payload.
    Rejects unexpected, biometric, file-path, or credential fields.
    """
    if not isinstance(event, dict):
        raise ValueError("Attendance event payload must be a dict")

    keys = set(event.keys())
    forbidden_present = {k for k in keys if str(k).lower() in FORBIDDEN_SENSITIVE_KEYS}
    if forbidden_present:
        raise ValueError(f"Disallowed sensitive keys in attendance event: {sorted(forbidden_present)}")

    unexpected = keys - ALLOWED_EVENT_KEYS
    if unexpected:
        raise ValueError(f"Unexpected keys in attendance event: {sorted(unexpected)}")

    for key in REQUIRED_EVENT_STR_KEYS:
        val = event.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Attendance event missing non-empty string field '{key}'")

    student_id = event.get("student_id")
    if student_id is not None and (not isinstance(student_id, str) or not student_id.strip()):
        raise ValueError("Attendance event field 'student_id' must be None or a non-empty string")

    duration = event.get("duration_seconds")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration < 0:
        raise ValueError("Attendance event field 'duration_seconds' must be a non-negative number")

    norm_name = normalize_student_name(event["normalized_name"])
    if not norm_name or norm_name in ("unknown", "detecting"):
        raise ValueError("Attendance event requires a valid resolved student identity")

    return {
        "event_id": event["event_id"].strip(),
        "session_id": event["session_id"].strip(),
        "student_id": student_id.strip() if isinstance(student_id, str) else None,
        "normalized_name": norm_name,
        "student_name": event["student_name"].strip(),
        "date": event["date"].strip(),
        "time": event["time"].strip(),
        "duration_seconds": int(duration),
        "status": event["status"].strip(),
    }


def validate_cloud_sync_config(
    enabled: bool,
    api_url: str,
    device_token: str,
    sync_interval_seconds: float = 5.0,
    batch_size: int = 25,
    http_timeout_seconds: float = 15.0,
    queue_path: str = "sync_queue.db",
) -> Tuple[bool, str]:
    """
    Validate cloud sync configuration without logging secret token values.
    """
    if not enabled:
        return False, "Cloud sync is disabled"

    clean_url = str(api_url or "").strip()
    if not clean_url:
        return False, "Missing CLOUD_API_URL"

    parsed = urlparse(clean_url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("https", "http") or not parsed.netloc:
        return False, "Invalid CLOUD_API_URL format"
    if parsed.username is not None or parsed.password is not None:
        return False, "CLOUD_API_URL must not contain embedded credentials"
    if scheme == "http" and host not in _LOCAL_HOSTS:
        return False, "Plain HTTP CLOUD_API_URL is only allowed for localhost development; use HTTPS"

    if not str(device_token or "").strip():
        return False, "Missing CLOUD_DEVICE_TOKEN"

    clean_queue_path = str(queue_path or "").strip()
    if not clean_queue_path:
        return False, "Missing CLOUD_SYNC_QUEUE_PATH"
    lower_queue_path = clean_queue_path.lower()
    if ":memory:" in lower_queue_path or "mode=memory" in lower_queue_path:
        return False, "CLOUD_SYNC_QUEUE_PATH must be a persistent file path, not in-memory"

    if float(sync_interval_seconds) <= 0.0:
        return False, "CLOUD_SYNC_INTERVAL_SECONDS must be positive"
    if int(batch_size) <= 0:
        return False, "CLOUD_SYNC_BATCH_SIZE must be positive"
    if float(http_timeout_seconds) <= 0.0:
        return False, "CLOUD_SYNC_TIMEOUT_SECONDS must be positive"

    return True, "OK"


class AttendanceSyncOutbox:
    """
    Thread-safe, durable SQLite WAL outbox storing pending attendance sync events.
    """

    _MAX_BACKOFF_EXPONENT = 30

    def __init__(
        self,
        db_path: str = "sync_queue.db",
        max_pending: int = 5000,
        max_batch_size: int = 100,
        max_retries: int = 20,
        base_backoff_seconds: float = 5.0,
        max_backoff_seconds: float = 300.0,
        jitter_ratio: float = 0.25,
        rng: Optional[random.Random] = None,
    ):
        clean_path = str(db_path or "sync_queue.db").strip() or "sync_queue.db"
        lower_path = clean_path.lower()
        if ":memory:" in lower_path or "mode=memory" in lower_path:
            raise ValueError("AttendanceSyncOutbox requires a persistent file path; ':memory:' is not supported")

        self.db_path = clean_path
        self.max_pending = max(1, int(max_pending))
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_retries = max(1, int(max_retries))
        self.base_backoff_seconds = max(0.1, float(base_backoff_seconds))
        self.max_backoff_seconds = max(self.base_backoff_seconds, float(max_backoff_seconds))
        self.jitter_ratio = max(0.0, min(1.0, float(jitter_ratio)))
        self._rng = rng or random.Random()
        self._lock = threading.RLock()

        parent_dir = os.path.dirname(os.path.abspath(self.db_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        self._initialize_schema()

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA synchronous = NORMAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize_schema(self) -> None:
        with self._lock, self._session() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    session_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    next_retry_at REAL NOT NULL DEFAULT 0.0,
                    last_error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    synced_at REAL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sync_outbox_status_retry
                ON sync_outbox (status, next_retry_at, id)
                """
            )

    def enqueue(self, event: Dict[str, Any], current_time: Optional[float] = None) -> Tuple[bool, str]:
        """
        Persist an attendance event idempotently in the local outbox.

        Returns `(True, 'queued' | 'duplicate')` or `(False, reason)` when rejected
        by payload validation or bounded queue capacity.
        """
        clean_event = validate_attendance_event(event)
        now = time.time() if current_time is None else float(current_time)
        payload_json = json.dumps(clean_event, sort_keys=True, separators=(",", ":"))

        with self._lock, self._session() as conn:
            existing = conn.execute(
                "SELECT id FROM sync_outbox WHERE event_id = ?",
                (clean_event["event_id"],),
            ).fetchone()
            if existing is not None:
                return True, "duplicate"

            pending_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM sync_outbox WHERE status = 'pending'"
            ).fetchone()
            pending_count = int(pending_row["cnt"]) if pending_row is not None else 0
            if pending_count >= self.max_pending:
                return False, "outbox_capacity_reached"

            conn.execute(
                """
                INSERT INTO sync_outbox (
                    event_id, session_id, payload_json, status,
                    retry_count, next_retry_at, last_error,
                    created_at, updated_at, synced_at
                ) VALUES (?, ?, ?, 'pending', 0, 0.0, NULL, ?, ?, NULL)
                """,
                (
                    clean_event["event_id"],
                    clean_event["session_id"],
                    payload_json,
                    now,
                    now,
                ),
            )
            return True, "queued"

    def get_pending_batch(
        self,
        batch_size: int = 25,
        current_time: Optional[float] = None,
    ) -> List[OutboxRecord]:
        """
        Return up to `batch_size` (capped at `max_batch_size`) due pending events.
        Malformed JSON or schema-invalid rows are quarantined atomically as `'failed'`
        so valid events behind them remain retrievable.
        """
        limit = max(1, min(int(batch_size), self.max_batch_size))
        now = time.time() if current_time is None else float(current_time)

        records: List[OutboxRecord] = []
        last_row_id = 0
        with self._lock, self._session() as conn:
            while len(records) < limit:
                remaining = limit - len(records)
                rows = conn.execute(
                    """
                    SELECT id, event_id, session_id, payload_json, status, retry_count,
                           next_retry_at, last_error, created_at, updated_at, synced_at
                    FROM sync_outbox
                    WHERE status = 'pending' AND next_retry_at <= ? AND id > ?
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (now, last_row_id, remaining),
                ).fetchall()
                if not rows:
                    break

                malformed_updates: List[Tuple[str, float, int]] = []
                for row in rows:
                    row_id = int(row["id"])
                    last_row_id = row_id
                    try:
                        raw_obj = json.loads(row["payload_json"])
                        payload = validate_attendance_event(raw_obj)
                    except (ValueError, TypeError) as exc:
                        safe_err = f"Malformed outbox record ({type(exc).__name__})"[:200]
                        malformed_updates.append((safe_err, now, row_id))
                        continue

                    records.append(
                        OutboxRecord(
                            row_id=row_id,
                            event_id=str(row["event_id"]),
                            session_id=str(row["session_id"]),
                            payload=payload,
                            status=str(row["status"]),
                            retry_count=int(row["retry_count"]),
                            next_retry_at=float(row["next_retry_at"]),
                            last_error=row["last_error"],
                            created_at=float(row["created_at"]),
                            updated_at=float(row["updated_at"]),
                            synced_at=float(row["synced_at"]) if row["synced_at"] is not None else None,
                        )
                    )

                if malformed_updates:
                    conn.executemany(
                        """
                        UPDATE sync_outbox
                        SET status = 'failed',
                            last_error = ?,
                            updated_at = ?
                        WHERE id = ? AND status = 'pending'
                        """,
                        malformed_updates,
                    )

        return records

    def mark_synced(
        self,
        event_ids: Iterable[str],
        current_time: Optional[float] = None,
    ) -> int:
        """Mark explicitly server-acknowledged events as `synced`."""
        ids = [str(eid).strip() for eid in event_ids if str(eid).strip()]
        if not ids:
            return 0
        now = time.time() if current_time is None else float(current_time)
        placeholders = ",".join("?" for _ in ids)

        with self._lock, self._session() as conn:
            cursor = conn.execute(
                f"""
                UPDATE sync_outbox
                SET status = 'synced',
                    synced_at = ?,
                    updated_at = ?,
                    last_error = NULL
                WHERE event_id IN ({placeholders})
                  AND status != 'synced'
                """,
                [now, now, *ids],
            )
            return int(cursor.rowcount)

    def compute_backoff_delay(self, retry_count: int) -> float:
        """Compute bounded exponential backoff with jitter without integer/float overflow."""
        exponent = min(self._MAX_BACKOFF_EXPONENT, max(0, int(retry_count) - 1))
        base_delay = min(self.max_backoff_seconds, self.base_backoff_seconds * (2 ** exponent))
        jitter = self._rng.uniform(0.0, base_delay * self.jitter_ratio) if self.jitter_ratio > 0 else 0.0
        return float(min(self.max_backoff_seconds, base_delay + jitter))

    def record_failure(
        self,
        event_ids: Iterable[str],
        error_message: str,
        retryable: bool = True,
        current_time: Optional[float] = None,
    ) -> int:
        """
        Update retry metadata for failed events.
        Transitions non-retryable or max-retried events cleanly to `'failed'`.
        """
        ids = [str(eid).strip() for eid in event_ids if str(eid).strip()]
        if not ids:
            return 0

        now = time.time() if current_time is None else float(current_time)
        safe_error = str(error_message or "Sync error").strip()[:200]
        placeholders = ",".join("?" for _ in ids)

        with self._lock, self._session() as conn:
            rows = conn.execute(
                f"SELECT event_id, retry_count FROM sync_outbox WHERE event_id IN ({placeholders})",
                ids,
            ).fetchall()

            updated = 0
            for row in rows:
                next_retry_count = int(row["retry_count"]) + 1
                if not retryable or next_retry_count >= self.max_retries:
                    new_status = "failed"
                    next_retry_at = now
                else:
                    new_status = "pending"
                    next_retry_at = now + self.compute_backoff_delay(next_retry_count)

                conn.execute(
                    """
                    UPDATE sync_outbox
                    SET status = ?,
                        retry_count = ?,
                        next_retry_at = ?,
                        last_error = ?,
                        updated_at = ?
                    WHERE event_id = ? AND status = 'pending'
                    """,
                    (new_status, next_retry_count, next_retry_at, safe_error, now, row["event_id"]),
                )
                updated += 1

            return updated

    def counts_by_status(self) -> Dict[str, int]:
        """Return counts of queued items keyed by status (`pending`, `synced`, `failed`)."""
        counts = {"pending": 0, "synced": 0, "failed": 0}
        with self._lock, self._session() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM sync_outbox GROUP BY status"
            ).fetchall()
            for row in rows:
                counts[str(row["status"])] = int(row["cnt"])
        return counts


def _parse_ack_id_list(body: Dict[str, Any], key: str) -> Tuple[bool, Tuple[str, ...]]:
    """Validate an optional JSON acknowledgment field strictly as a list of non-empty event IDs."""
    if key not in body:
        return True, ()
    raw_val = body[key]
    if not isinstance(raw_val, list):
        return False, ()
    cleaned: List[str] = []
    for item in raw_val:
        if not isinstance(item, str) or not item.strip():
            return False, ()
        cleaned.append(item.strip())
    return True, tuple(cleaned)


class RequestsSyncTransport:
    """HTTP JSON batch transport built on `requests` with explicit timeouts and strict confirmation."""

    def __init__(self, api_url: str, device_token: str, timeout_seconds: float = 15.0):
        self._endpoint = f"{str(api_url).strip().rstrip('/')}/api/v1/sync/attendance"
        self._device_token = str(device_token or "").strip()
        self._timeout_seconds = max(0.5, float(timeout_seconds))

    def send_batch(self, events: List[Dict[str, Any]]) -> SyncTransportResult:
        headers = {
            "Authorization": f"Bearer {self._device_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            response = requests.post(
                self._endpoint,
                json={"events": events},
                headers=headers,
                timeout=self._timeout_seconds,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            return SyncTransportResult(
                ok=False,
                retryable=True,
                error=f"HTTP transport error ({type(exc).__name__})",
            )

        status_code = int(response.status_code)
        if 300 <= status_code < 400:
            return SyncTransportResult(
                ok=False,
                status_code=status_code,
                retryable=True,
                error=f"Rejected HTTP redirect ({status_code})",
            )

        if 200 <= status_code < 300:
            try:
                body = response.json()
            except ValueError:
                return SyncTransportResult(
                    ok=False,
                    status_code=status_code,
                    retryable=True,
                    error=f"Invalid JSON in HTTP {status_code} response",
                )

            if not isinstance(body, dict) or (
                "accepted" not in body and "duplicates" not in body and "rejected" not in body
            ):
                return SyncTransportResult(
                    ok=False,
                    status_code=status_code,
                    retryable=True,
                    error=f"Unconfirmed HTTP {status_code} response payload",
                )

            ok_acc, accepted = _parse_ack_id_list(body, "accepted")
            ok_dup, duplicates = _parse_ack_id_list(body, "duplicates")
            ok_rej, rejected = _parse_ack_id_list(body, "rejected")
            if not (ok_acc and ok_dup and ok_rej):
                return SyncTransportResult(
                    ok=False,
                    status_code=status_code,
                    retryable=True,
                    error=f"Malformed acknowledgment lists in HTTP {status_code} response",
                )

            return SyncTransportResult(
                ok=True,
                status_code=status_code,
                accepted_ids=accepted,
                duplicate_ids=duplicates,
                rejected_ids=rejected,
            )

        # Client schema rejections (400/422) are non-retryable; auth/rate-limit/server errors retry with backoff.
        retryable = status_code not in (400, 422)
        return SyncTransportResult(
            ok=False,
            status_code=status_code,
            retryable=retryable,
            error=f"Server returned HTTP {status_code}",
        )


class CloudSyncWorker:
    """
    Single bounded daemon worker draining `AttendanceSyncOutbox` batches over HTTP.
    """

    def __init__(
        self,
        outbox: AttendanceSyncOutbox,
        transport: Optional[SyncTransport] = None,
        enabled: bool = False,
        api_url: str = "",
        device_token: str = "",
        sync_interval_seconds: float = 5.0,
        batch_size: int = 25,
        http_timeout_seconds: float = 15.0,
    ):
        self.outbox = outbox
        self.enabled = bool(enabled)
        self.api_url = str(api_url or "").strip()
        self.sync_interval_seconds = max(0.2, float(sync_interval_seconds))
        self.batch_size = max(1, min(int(batch_size), self.outbox.max_batch_size))
        self.http_timeout_seconds = max(0.5, float(http_timeout_seconds))

        self._config_ok, self._config_reason = validate_cloud_sync_config(
            enabled=self.enabled,
            api_url=self.api_url,
            device_token=device_token,
            sync_interval_seconds=self.sync_interval_seconds,
            batch_size=self.batch_size,
            http_timeout_seconds=self.http_timeout_seconds,
            queue_path=self.outbox.db_path,
        )
        self._transport: Optional[SyncTransport] = transport
        if self._transport is None and self._config_ok:
            self._transport = RequestsSyncTransport(
                api_url=self.api_url,
                device_token=device_token,
                timeout_seconds=self.http_timeout_seconds,
            )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_configured(self) -> bool:
        return self._config_ok

    @property
    def config_status(self) -> str:
        return self._config_reason

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        """
        Start the background cloud-sync worker only when enabled and configuration is valid.
        """
        if not self.enabled:
            logger.info("Cloud attendance sync is disabled.")
            return False
        if not self._config_ok or self._transport is None:
            logger.warning("Cloud sync worker not started: %s", self._config_reason)
            return False

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._wake_event.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="CloudSyncWorker",
                daemon=True,
            )
            self._thread.start()
            logger.info(
                "Cloud sync worker started (interval=%.1fs, batch_size=%d).",
                self.sync_interval_seconds,
                self.batch_size,
            )
            return True

    def enqueue_event(self, event: Dict[str, Any]) -> bool:
        """
        Non-blocking enqueue of an attendance event into local SQLite outbox.
        Derives deterministic `event_id` when omitted, after validating allowed keys.
        Never raises into local attendance recording.
        """
        try:
            payload = event
            if isinstance(event, dict) and "event_id" not in event:
                if not (set(event.keys()) - ALLOWED_EVENT_KEYS):
                    identity = event.get("normalized_name") or event.get("student_name") or ""
                    derived_id = build_attendance_event_id(
                        session_id=event.get("session_id", ""),
                        student_identity=identity,
                        student_id=event.get("student_id"),
                    )
                    payload = {**event, "event_id": derived_id}

            ok, status = self.outbox.enqueue(payload)
            if ok:
                self._wake_event.set()
            else:
                logger.warning("Attendance sync event rejected by local outbox (%s).", status)
            return ok
        except Exception as exc:
            logger.warning("Failed to enqueue attendance event locally (%s).", type(exc).__name__)
            return False

    def sync_once(self, current_time: Optional[float] = None) -> int:
        """
        Process a single pending batch synchronously through the configured transport.
        Returns number of events confirmed synced in this cycle.
        """
        if not self.enabled or not self._config_ok or self._transport is None:
            return 0

        now = time.time() if current_time is None else float(current_time)
        batch = self.outbox.get_pending_batch(batch_size=self.batch_size, current_time=now)
        if not batch:
            return 0

        payloads = [rec.payload for rec in batch]
        batch_ids = [rec.event_id for rec in batch]
        try:
            result = self._transport.send_batch(payloads)
        except Exception as exc:
            self.outbox.record_failure(
                batch_ids,
                f"Transport exception ({type(exc).__name__})",
                retryable=True,
                current_time=now,
            )
            logger.warning("Cloud sync batch failed (%s).", type(exc).__name__)
            return 0

        if not result.ok:
            self.outbox.record_failure(
                batch_ids,
                result.error or f"HTTP {result.status_code}",
                retryable=result.retryable,
                current_time=now,
            )
            logger.warning(
                "Cloud sync batch retry scheduled (count=%d, status=%d, retryable=%s).",
                len(batch_ids),
                result.status_code,
                result.retryable,
            )
            return 0

        batch_set = set(batch_ids)
        confirmed = [eid for eid in (*result.accepted_ids, *result.duplicate_ids) if eid in batch_set]
        confirmed_set = set(confirmed)
        rejected = [eid for eid in result.rejected_ids if eid in batch_set and eid not in confirmed_set]
        handled = confirmed_set | set(rejected)
        unconfirmed = [eid for eid in batch_ids if eid not in handled]

        synced_count = self.outbox.mark_synced(confirmed, current_time=now) if confirmed else 0
        if rejected:
            self.outbox.record_failure(
                rejected,
                result.error or "Server rejected event",
                retryable=False,
                current_time=now,
            )
        if unconfirmed:
            self.outbox.record_failure(
                unconfirmed,
                "Event missing server confirmation",
                retryable=True,
                current_time=now,
            )

        if synced_count:
            logger.info("Synced %d attendance event(s) to cloud.", synced_count)
        return synced_count

    def request_stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def stop(self, timeout: float = 1.5) -> bool:
        """Stop the background sync worker with a bounded wait."""
        self.request_stop()
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        if threading.current_thread() is thread:
            return False

        thread.join(timeout=max(0.0, float(timeout)))
        if thread.is_alive():
            logger.warning(
                "Cloud sync worker did not finish within %.2fs; pending events remain persisted locally.",
                float(timeout),
            )
            return False

        with self._lock:
            self._thread = None
        return True

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.clear()
            try:
                self.sync_once()
            except Exception as exc:
                logger.warning("Unexpected error in cloud sync worker (%s).", type(exc).__name__)

            if self._stop_event.is_set():
                break
            self._wake_event.wait(timeout=self.sync_interval_seconds)


def create_cloud_sync_worker_from_config(cfg: Any) -> Optional[CloudSyncWorker]:
    """
    Create and validate a `CloudSyncWorker` from `SystemConfig`.
    Returns `None` safely when cloud sync is disabled or misconfigured.
    """
    if not getattr(cfg, "CLOUD_SYNC_ENABLED", False):
        return None

    queue_path = getattr(cfg, "CLOUD_SYNC_QUEUE_PATH", "sync_queue.db")
    ok, reason = validate_cloud_sync_config(
        enabled=True,
        api_url=getattr(cfg, "CLOUD_API_URL", ""),
        device_token=getattr(cfg, "CLOUD_DEVICE_TOKEN", ""),
        sync_interval_seconds=getattr(cfg, "CLOUD_SYNC_INTERVAL_SECONDS", 5.0),
        batch_size=getattr(cfg, "CLOUD_SYNC_BATCH_SIZE", 25),
        http_timeout_seconds=getattr(cfg, "CLOUD_SYNC_TIMEOUT_SECONDS", 15.0),
        queue_path=queue_path,
    )
    if not ok:
        logger.warning("Cloud sync disabled due to invalid configuration: %s", reason)
        return None

    try:
        outbox = AttendanceSyncOutbox(
            db_path=queue_path,
            max_pending=getattr(cfg, "CLOUD_SYNC_MAX_PENDING", 5000),
            max_batch_size=getattr(cfg, "CLOUD_SYNC_BATCH_SIZE", 25),
            max_retries=getattr(cfg, "CLOUD_SYNC_MAX_RETRIES", 20),
        )
        return CloudSyncWorker(
            outbox=outbox,
            enabled=True,
            api_url=getattr(cfg, "CLOUD_API_URL", ""),
            device_token=getattr(cfg, "CLOUD_DEVICE_TOKEN", ""),
            sync_interval_seconds=getattr(cfg, "CLOUD_SYNC_INTERVAL_SECONDS", 5.0),
            batch_size=getattr(cfg, "CLOUD_SYNC_BATCH_SIZE", 25),
            http_timeout_seconds=getattr(cfg, "CLOUD_SYNC_TIMEOUT_SECONDS", 15.0),
        )
    except (sqlite3.Error, OSError) as exc:
        logger.error(
            "Cloud sync disabled due to outbox initialization failure (%s).",
            type(exc).__name__,
        )
        return None
