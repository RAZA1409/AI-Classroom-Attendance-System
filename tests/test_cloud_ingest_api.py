"""
Focused Unit & Mocked HTTP Integration Tests for V2.3 Stage 3B (Cloud Ingestion API)
====================================================================================
Covers:
- Flask app factory defaults (`DEBUG=False`, `MAX_CONTENT_LENGTH=131072`, DB-free `/healthz`,
  sanitized JSON error handlers).
- Strict Bearer header extraction and Stage 2 device auth / ingest-scope isolation.
- Strict Stage 1 schema allowlist validation, forbidden field detection, type checks,
  length/range limits, and malformed event ID rejection.
- Savepoint-isolated batch processing, idempotency, unique constraint conflict handling,
  delayed offline sync into closed sessions, session ownership, and class_name preservation.
- Transaction commit gate & rollback safety on DB errors and commit failures.
- End-to-end compatibility check linking Stage 1 `CloudSyncWorker` / `RequestsSyncTransport`
  with Flask's `test_client()`.
- Log and response hygiene (no tokens, hashes, DSNs, stack traces, or raw PII leaked).

Limitation Note:
Because PostgreSQL and `psycopg` are absent in this offline test environment, these tests
use an in-memory relational double with savepoint snapshots and mocked `managed_connection`.
They validate HTTP contract, SQL parameterization, savepoint isolation, and handler logic,
and do NOT claim live PostgreSQL MVCC/locking verification.
"""

from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cloud import auth as cloud_auth
from cloud import db as cloud_db
from cloud import ingest as cloud_ingest
from cloud.app import MAX_REQUEST_BYTES, create_app
from cloud_sync import AttendanceSyncOutbox, CloudSyncWorker, RequestsSyncTransport, build_attendance_event


class _FakeCursor:
    def __init__(self, row=None, rows=None):
        self._row = row
        self._rows = list(rows or [])

    def fetchone(self):
        return self._row

    def fetchall(self):
        return list(self._rows)


class _FakeIntegrityError(Exception):
    """Simulates psycopg IntegrityError inside an event savepoint."""


_FakeIntegrityError.__name__ = "IntegrityError"


class _RelationalIngestPostgresDouble:
    """
    In-memory double simulating PostgreSQL `%s` parameterized queries, unique constraints,
    and savepoint rollback snapshots for offline Stage 3B testing.
    """

    def __init__(self):
        self.devices = []
        self.students = []
        self.attendance_sessions = []
        self.attendance_records = []

        self._next_device_id = 1
        self._next_student_id = 1
        self._next_session_id = 1
        self._next_record_id = 1

        self.executed_queries = []
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self.savepoint_enters = 0
        self.savepoint_rollbacks = 0

        # Fault-injection / race-simulation hooks for focused tests
        self.commit_exception = None
        self.integrity_error_event_id = None
        self.fatal_error_event_id = None
        self.simulate_event_insert_race = False
        self.simulate_student_code_race = False
        self.retry_conflict_sequence = []
        self._sql_savepoint_stack = []

    def _snapshot(self):
        return (
            copy.deepcopy(self.devices),
            copy.deepcopy(self.students),
            copy.deepcopy(self.attendance_sessions),
            copy.deepcopy(self.attendance_records),
            self._next_device_id,
            self._next_student_id,
            self._next_session_id,
            self._next_record_id,
        )

    def _restore(self, snap):
        (
            self.devices,
            self.students,
            self.attendance_sessions,
            self.attendance_records,
            self._next_device_id,
            self._next_student_id,
            self._next_session_id,
            self._next_record_id,
        ) = snap

    @contextmanager
    def transaction(self):
        """Simulate `psycopg.Connection.transaction()` nested `SAVEPOINT` semantics."""
        self.savepoint_enters += 1
        snap = self._snapshot()
        try:
            yield self
        except Exception:
            self.savepoint_rollbacks += 1
            self._restore(snap)
            raise

    def seed_device(self, device_name: str, active: bool = True) -> str:
        token = cloud_auth.generate_device_token()
        token_hash = cloud_auth.hash_device_token(token)
        row = {
            "id": self._next_device_id,
            "device_name": device_name,
            "token_hash": token_hash,
            "active": bool(active),
            "created_at": datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc),
            "last_seen_at": None,
        }
        self._next_device_id += 1
        self.devices.append(row)
        return token

    def execute(self, sql: str, params=()):
        norm_sql = " ".join(str(sql).split())
        param_tuple = tuple(params) if params is not None else ()
        self.executed_queries.append((norm_sql, param_tuple))

        # 1. Devices auth queries (Stage 2 cloud.auth)
        if norm_sql.startswith("SELECT id, device_name, token_hash, active, created_at, last_seen_at FROM devices WHERE token_hash = %s"):
            match = next((dict(d) for d in self.devices if d["token_hash"] == param_tuple[0]), None)
            return _FakeCursor(row=match)

        if norm_sql.startswith("UPDATE devices SET last_seen_at = NOW() WHERE id = %s"):
            for d in self.devices:
                if d["id"] == param_tuple[0]:
                    d["last_seen_at"] = datetime(2026, 11, 28, 9, 1, tzinfo=timezone.utc)
                    return _FakeCursor(row={"last_seen_at": d["last_seen_at"]})
            return _FakeCursor(row=None)

        # 2. Sessions lookup/insert
        if norm_sql.startswith("SELECT id, device_id, class_name, status FROM attendance_sessions WHERE session_id = %s"):
            match = next((dict(s) for s in self.attendance_sessions if s["session_id"] == param_tuple[0]), None)
            return _FakeCursor(row=match)

        if norm_sql.startswith("INSERT INTO attendance_sessions (session_id, device_id)"):
            session_id, device_id = param_tuple
            if any(s["session_id"] == session_id for s in self.attendance_sessions):
                return _FakeCursor(row=None)
            row = {
                "id": self._next_session_id,
                "session_id": session_id,
                "device_id": device_id,
                "class_name": "General",
                "status": "active",
            }
            self._next_session_id += 1
            self.attendance_sessions.append(row)
            return _FakeCursor(row=dict(row))

        # SQL SAVEPOINT fallback commands
        if norm_sql.startswith("SAVEPOINT "):
            self._sql_savepoint_stack.append((norm_sql.split(" ", 1)[1], self._snapshot()))
            return _FakeCursor()

        if norm_sql.startswith("ROLLBACK TO SAVEPOINT "):
            sp_name = norm_sql.split("ROLLBACK TO SAVEPOINT ", 1)[1]
            for idx in range(len(self._sql_savepoint_stack) - 1, -1, -1):
                if self._sql_savepoint_stack[idx][0] == sp_name:
                    self._restore(self._sql_savepoint_stack[idx][1])
                    return _FakeCursor()
            raise AssertionError(f"Unknown savepoint rollback: {sp_name}")

        if norm_sql.startswith("RELEASE SAVEPOINT "):
            sp_name = norm_sql.split("RELEASE SAVEPOINT ", 1)[1]
            if self._sql_savepoint_stack and self._sql_savepoint_stack[-1][0] == sp_name:
                self._sql_savepoint_stack.pop()
            return _FakeCursor()

        # 3. Students lookup/insert
        if norm_sql.startswith("SELECT id, normalized_name, student_code FROM students WHERE student_code = %s"):
            match = next((dict(st) for st in self.students if st["student_code"] == param_tuple[0]), None)
            return _FakeCursor(row=match)

        if norm_sql.startswith("SELECT id, normalized_name, student_code FROM students WHERE normalized_name = %s"):
            match = next((dict(st) for st in self.students if st["normalized_name"] == param_tuple[0]), None)
            return _FakeCursor(row=match)

        if norm_sql.startswith("INSERT INTO students (display_name, normalized_name, student_code)"):
            display_name, norm_name, student_code = param_tuple
            if self.simulate_student_code_race and student_code is not None:
                self.simulate_student_code_race = False
                if not any(st["student_code"] == student_code for st in self.students):
                    self.students.append(
                        {
                            "id": self._next_student_id,
                            "display_name": "Concurrent Code Owner",
                            "normalized_name": "concurrent_code_owner",
                            "student_code": student_code,
                        }
                    )
                    self._next_student_id += 1

            name_conflict = any(st["normalized_name"] == norm_name for st in self.students)
            code_conflict = student_code is not None and any(
                st["student_code"] == student_code for st in self.students
            )
            on_conflict_any = "ON CONFLICT DO NOTHING" in norm_sql
            on_conflict_name_only = "ON CONFLICT (normalized_name) DO NOTHING" in norm_sql

            if on_conflict_name_only:
                if name_conflict:
                    return _FakeCursor(row=None)
                if code_conflict:
                    raise _FakeIntegrityError(
                        "duplicate key value violates unique constraint 'students_student_code_key'"
                    )
            elif on_conflict_any:
                if name_conflict or code_conflict:
                    return _FakeCursor(row=None)
            elif name_conflict or code_conflict:
                raise _FakeIntegrityError("duplicate student unique key")

            row = {
                "id": self._next_student_id,
                "display_name": display_name,
                "normalized_name": norm_name,
                "student_code": student_code,
            }
            self._next_student_id += 1
            self.students.append(row)
            return _FakeCursor(row=dict(row))

        # 4. Attendance records insert / conflict probes
        if norm_sql.startswith("INSERT INTO attendance_records"):
            event_id, session_pk, student_pk, att_date, att_time, duration, status = param_tuple
            if self.fatal_error_event_id and event_id == self.fatal_error_event_id:
                raise RuntimeError("simulated fatal database error")
            if self.integrity_error_event_id and event_id == self.integrity_error_event_id:
                raise _FakeIntegrityError("simulated savepoint integrity failure")

            if self.retry_conflict_sequence:
                action = self.retry_conflict_sequence.pop(0)
                if action == "return_none_only":
                    return _FakeCursor(row=None)
                if action == "commit_same_event_then_none":
                    self.attendance_records.append(
                        {
                            "id": self._next_record_id,
                            "event_id": event_id,
                            "session_id": session_pk,
                            "student_id": student_pk,
                            "attendance_date": att_date,
                            "attendance_time": att_time,
                            "duration": duration,
                            "status": status,
                        }
                    )
                    self._next_record_id += 1
                    return _FakeCursor(row=None)
                if action == "commit_other_event_then_none":
                    self.attendance_records.append(
                        {
                            "id": self._next_record_id,
                            "event_id": "concurrent_other_evt_id",
                            "session_id": session_pk,
                            "student_id": student_pk,
                            "attendance_date": att_date,
                            "attendance_time": att_time,
                            "duration": duration,
                            "status": status,
                        }
                    )
                    self._next_record_id += 1
                    return _FakeCursor(row=None)

            if self.simulate_event_insert_race:
                # Simulate a concurrent worker inserting the same event right before INSERT
                self.simulate_event_insert_race = False
                if not any(r["event_id"] == event_id for r in self.attendance_records):
                    self.attendance_records.append(
                        {
                            "id": self._next_record_id,
                            "event_id": event_id,
                            "session_id": session_pk,
                            "student_id": student_pk,
                            "attendance_date": att_date,
                            "attendance_time": att_time,
                            "duration": duration,
                            "status": status,
                        }
                    )
                    self._next_record_id += 1
                return _FakeCursor(row=None)

            if any(
                r["event_id"] == event_id or (r["session_id"] == session_pk and r["student_id"] == student_pk)
                for r in self.attendance_records
            ):
                return _FakeCursor(row=None)

            row = {
                "id": self._next_record_id,
                "event_id": event_id,
                "session_id": session_pk,
                "student_id": student_pk,
                "attendance_date": att_date,
                "attendance_time": att_time,
                "duration": duration,
                "status": status,
            }
            self._next_record_id += 1
            self.attendance_records.append(row)
            return _FakeCursor(row={"id": row["id"]})

        if norm_sql.startswith("SELECT id, event_id FROM attendance_records WHERE event_id = %s"):
            match = next((dict(r) for r in self.attendance_records if r["event_id"] == param_tuple[0]), None)
            return _FakeCursor(row=match)

        if norm_sql.startswith("SELECT id, event_id FROM attendance_records WHERE session_id = %s AND student_id = %s"):
            sess_pk, stud_pk = param_tuple
            match = next(
                (dict(r) for r in self.attendance_records if r["session_id"] == sess_pk and r["student_id"] == stud_pk),
                None,
            )
            return _FakeCursor(row=match)

        raise AssertionError(f"Unexpected SQL query in test double: {norm_sql}")

    def commit(self):
        if self.commit_exception is not None:
            raise self.commit_exception
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


class TestCloudIngestAPI(unittest.TestCase):
    """Verify Flask ingestion API contract, auth, validation, savepoint isolation, and Stage 1 sync."""

    def setUp(self):
        self.app = create_app()
        self.client = self.app.test_client()
        self.db = _RelationalIngestPostgresDouble()
        self.device_token = self.db.seed_device("room_101_cam1", active=True)

    @contextmanager
    def _mock_managed_connection(self):
        @contextmanager
        def _fake_managed_connection(*_args, **_kwargs):
            try:
                with cloud_db.transaction(self.db):
                    yield self.db
            finally:
                self.db.close()

        with patch.object(cloud_ingest, "managed_connection", side_effect=_fake_managed_connection):
            yield

    def _auth_headers(self, token=None):
        tok = self.device_token if token is None else token
        return {
            "Authorization": f"Bearer {tok}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _sample_event(
        self,
        session_id: str = "session_20261128_090000",
        student_name: str = "Alice Johnson",
        date_str: str = "2026-11-28",
        time_str: str = "09:05:12",
        duration_seconds=12,
        status: str = "Present",
        student_id=None,
        **post_overrides,
    ):
        safe_dur = (
            max(0, int(duration_seconds))
            if (isinstance(duration_seconds, (int, float)) and not isinstance(duration_seconds, bool))
            else 12
        )
        ev = build_attendance_event(
            session_id=session_id,
            student_name=student_name,
            date_str=date_str,
            time_str=time_str,
            duration_seconds=safe_dur,
            status=status,
            student_id=student_id,
        )
        if duration_seconds != safe_dur:
            ev["duration_seconds"] = duration_seconds
        ev.update(post_overrides)
        return ev

    # ------------------------------------------------------------------
    # App Factory & Health
    # ------------------------------------------------------------------

    def test_app_defaults_and_health_endpoint_without_database(self):
        self.assertFalse(self.app.config["DEBUG"])
        self.assertFalse(self.app.json.sort_keys)
        self.assertEqual(self.app.config["MAX_CONTENT_LENGTH"], MAX_REQUEST_BYTES)

        with patch.object(
            cloud_ingest,
            "managed_connection",
            side_effect=AssertionError("healthz must not access the database"),
        ):
            resp = self.client.get("/healthz")
            r_404 = self.client.get("/api/v1/does-not-exist")
            r_405 = self.client.get("/api/v1/sync/attendance")

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json(), {"status": "ok"})
        self.assertEqual(r_404.status_code, 404)
        self.assertEqual(r_404.get_json()["error"], "not_found")
        self.assertEqual(r_405.status_code, 405)
        self.assertEqual(r_405.get_json()["error"], "method_not_allowed")

    # ------------------------------------------------------------------
    # Device Authentication & Authorization Scope
    # ------------------------------------------------------------------

    def test_missing_malformed_duplicated_query_and_invalid_tokens_rejected(self):
        ev = self._sample_event()
        payload = {"events": [ev]}

        # 1. Missing Authorization header -> 401 without touching DB
        with patch.object(cloud_ingest, "managed_connection", side_effect=AssertionError("DB touched without token")):
            r_missing = self.client.post("/api/v1/sync/attendance", json=payload)
            self.assertEqual(r_missing.status_code, 401)
            self.assertEqual(r_missing.headers.get("WWW-Authenticate"), "Bearer")

            # 2. Wrong auth scheme / oversized / comma-separated / duplicated Authorization headers -> 401
            for bad_header in (
                "Basic dXNlcjpwYXNz",
                "Bearer ",
                "Bearer " + ("x" * 260),
                "Bearer tok1, tok2",
                self.device_token,
            ):
                r_bad = self.client.post(
                    "/api/v1/sync/attendance",
                    json=payload,
                    headers={"Authorization": bad_header},
                )
                self.assertEqual(r_bad.status_code, 401)

            r_dup = self.client.post(
                "/api/v1/sync/attendance",
                json=payload,
                headers=[("Authorization", f"Bearer {self.device_token}"), ("Authorization", f"Bearer {self.device_token}")],
            )
            self.assertEqual(r_dup.status_code, 401)

            # 3. Query-parameter credential attempt -> 400 (never accepted even with valid header)
            r_query = self.client.post(
                f"/api/v1/sync/attendance?token={self.device_token}",
                json=payload,
                headers=self._auth_headers(),
            )
            self.assertEqual(r_query.status_code, 400)

        # 4. Unknown Bearer token against DB -> 401
        with self._mock_managed_connection():
            r_unknown = self.client.post(
                "/api/v1/sync/attendance",
                json=payload,
                headers=self._auth_headers(token=self.device_token + "_wrong"),
            )
        self.assertEqual(r_unknown.status_code, 401)
        self.assertEqual(len(self.db.attendance_records), 0)

    def test_inactive_device_and_non_ingest_scope_rejected(self):
        inactive_token = self.db.seed_device("retired_cam", active=False)
        payload = {"events": [self._sample_event()]}

        with self._mock_managed_connection():
            r_inactive = self.client.post(
                "/api/v1/sync/attendance",
                json=payload,
                headers=self._auth_headers(token=inactive_token),
            )
            self.assertEqual(r_inactive.status_code, 401)
            self.assertEqual(len(self.db.attendance_records), 0)

            # Non-ingest scope rejected via require_device_ingest_scope -> 403
            wrong_scope_principal = cloud_auth.TeacherRecord(
                id=99,
                username="teacher1",
                role="teacher",
                active=True,
                created_at=datetime.now(timezone.utc),
            )
            with patch.object(cloud_ingest, "authenticate_device", return_value=wrong_scope_principal):
                r_scope = self.client.post(
                    "/api/v1/sync/attendance",
                    json=payload,
                    headers=self._auth_headers(),
                )
            self.assertEqual(r_scope.status_code, 403)
            self.assertEqual(len(self.db.attendance_records), 0)

    # ------------------------------------------------------------------
    # Valid Ingestion, Idempotency, Student Resolution & Session Rules
    # ------------------------------------------------------------------

    def test_valid_ingestion_and_duplicate_replay_idempotency(self):
        ev1 = self._sample_event(student_name="Alice Johnson", duration_seconds=15, status="Present")
        ev2 = self._sample_event(student_name="Bob Lee", duration_seconds=0, status="Late")
        ev3 = self._sample_event(student_name="Cara Diaz", duration_seconds=86400, status="Excused")

        with self._mock_managed_connection(), self.assertLogs("cloud.ingest", level="INFO") as log_ctx:
            resp1 = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev1, ev2, ev3]},
                headers=self._auth_headers(),
            )
            self.assertEqual(resp1.status_code, 200)
            body1 = resp1.get_json()
            self.assertEqual(body1["accepted"], [ev1["event_id"], ev2["event_id"], ev3["event_id"]])
            self.assertEqual(body1["duplicates"], [])
            self.assertEqual(body1["rejected"], [])
            self.assertEqual(body1["errors"], {})
            self.assertTrue(self.db.committed)
            self.assertTrue(self.db.closed)

            # Verify relational mapping defaults (`class_name='General'`, `device_id=1`)
            self.assertEqual(len(self.db.attendance_sessions), 1)
            self.assertEqual(self.db.attendance_sessions[0]["class_name"], "General")
            self.assertEqual(self.db.attendance_sessions[0]["device_id"], 1)
            self.assertEqual(len(self.db.students), 3)
            self.assertEqual(len(self.db.attendance_records), 3)

            # Replay same event with altered duration/status: must return duplicates and NOT overwrite!
            ev1_modified = dict(ev1, duration_seconds=999, status="Absent")
            self.db.committed = False
            resp2 = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev1_modified, ev2]},
                headers=self._auth_headers(),
            )
            self.assertEqual(resp2.status_code, 200)
            body2 = resp2.get_json()
            self.assertEqual(body2["accepted"], [])
            self.assertEqual(body2["duplicates"], [ev1["event_id"], ev2["event_id"]])
            self.assertEqual(body2["rejected"], [])
            self.assertEqual(len(self.db.attendance_records), 3)
            self.assertEqual(self.db.attendance_records[0]["duration"], 15)
            self.assertEqual(self.db.attendance_records[0]["status"], "Present")

        joined_logs = "\n".join(log_ctx.output)
        self.assertNotIn(self.device_token, joined_logs)
        self.assertNotIn("Alice Johnson", joined_logs)

    def test_normalized_name_student_resolution_preserves_canonical_student(self):
        ev1 = build_attendance_event(
            session_id="sess_norm_1",
            student_name="  Alice   Johnson ",
            date_str="2026-11-28",
            time_str="09:05:00",
            duration_seconds=10,
            status="Present",
        )
        ev2 = build_attendance_event(
            session_id="sess_norm_2",
            student_name="alice_johnson",
            date_str="2026-11-29",
            time_str="09:05:00",
            duration_seconds=14,
            status="Present",
        )

        with self._mock_managed_connection():
            resp = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev1, ev2]},
                headers=self._auth_headers(),
            )

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.get_json()["accepted"]), 2)
        self.assertEqual(len(self.db.students), 1)
        self.assertEqual(self.db.students[0]["normalized_name"], "alice_johnson")
        self.assertEqual(self.db.attendance_records[0]["student_id"], self.db.attendance_records[1]["student_id"])

    def test_closed_session_allows_delayed_sync_and_preserves_class_name_and_ownership(self):
        # Seed closed session owned by device 1 with custom teacher-set class_name
        self.db.attendance_sessions.append(
            {
                "id": 10,
                "session_id": "sess_closed_custom",
                "device_id": 1,
                "class_name": "CS101-Algorithms",
                "status": "closed",
            }
        )
        # Seed session owned by another device
        other_token = self.db.seed_device("room_202_cam1", active=True)
        self.db.attendance_sessions.append(
            {
                "id": 11,
                "session_id": "sess_other_device",
                "device_id": 2,
                "class_name": "PHYS201",
                "status": "active",
            }
        )

        ev_closed = self._sample_event(session_id="sess_closed_custom", student_name="Alice Delayed")
        ev_hijack = self._sample_event(session_id="sess_other_device", student_name="Bob Hijack")

        with self._mock_managed_connection():
            resp = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_closed, ev_hijack]},
                headers=self._auth_headers(),
            )

        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["accepted"], [ev_closed["event_id"]])
        self.assertEqual(data["rejected"], [ev_hijack["event_id"]])
        self.assertEqual(data["errors"][ev_hijack["event_id"]]["code"], "session_device_mismatch")
        # Class name & closed status preserved
        self.assertEqual(self.db.attendance_sessions[0]["class_name"], "CS101-Algorithms")
        self.assertEqual(self.db.attendance_sessions[0]["status"], "closed")
        # Owner device 2 CAN sync to its own session
        with self._mock_managed_connection():
            resp_owner = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_hijack]},
                headers=self._auth_headers(token=other_token),
            )
        self.assertEqual(resp_owner.status_code, 200)
        self.assertEqual(resp_owner.get_json()["accepted"], [ev_hijack["event_id"]])

    def test_unique_session_student_conflict_and_concurrent_event_race_idempotency(self):
        # Event A records Alice in session_X
        ev_a = self._sample_event(session_id="session_X", student_name="Alice Smith")
        # Event B has DIFFERENT event_id (e.g. from explicit student_id or synthetic change) for same (session_X, alice_smith)
        ev_b = build_attendance_event(
            session_id="session_X",
            student_name="Alice Smith",
            student_id="STU_001",
            date_str="2026-11-28",
            time_str="09:10:00",
            duration_seconds=20,
            status="Present",
        )
        self.assertNotEqual(ev_a["event_id"], ev_b["event_id"])

        with self._mock_managed_connection():
            r1 = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_a, ev_b]},
                headers=self._auth_headers(),
            )
        self.assertEqual(r1.status_code, 200)
        d1 = r1.get_json()
        self.assertEqual(d1["accepted"], [ev_a["event_id"]])
        self.assertEqual(d1["rejected"], [ev_b["event_id"]])
        self.assertEqual(d1["errors"][ev_b["event_id"]]["code"], "session_student_conflict")
        self.assertEqual(len(self.db.attendance_records), 1)

        # Simulate concurrent insert race on INSERT ... ON CONFLICT DO NOTHING returning None
        ev_race = self._sample_event(session_id="session_race", student_name="Concurrent Charlie")
        self.db.simulate_event_insert_race = True
        with self._mock_managed_connection():
            r_race = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_race]},
                headers=self._auth_headers(),
            )
        self.assertEqual(r_race.status_code, 200)
        self.assertEqual(r_race.get_json()["duplicates"], [ev_race["event_id"]])
        self.assertEqual(len(self.db.attendance_records), 2)

    # ------------------------------------------------------------------
    # Validation Rules & Rejection Cases
    # ------------------------------------------------------------------

    def test_per_event_validation_rejections_preserve_valid_events_in_mixed_batch(self):
        ev_good = self._sample_event(student_name="Valid Student")
        ev_bad_status = self._sample_event(student_name="Bad Status", status="present")
        ev_neg_dur = self._sample_event(student_name="Neg Duration", duration_seconds=-1)
        ev_huge_dur = self._sample_event(student_name="Huge Duration", duration_seconds=86401)
        ev_bool_dur = self._sample_event(student_name="Bool Duration")
        ev_bool_dur["duration_seconds"] = True
        ev_bad_date = self._sample_event(student_name="Bad Date", date="2026-02-30")
        ev_bad_time = self._sample_event(student_name="Bad Time", time="25:00:00")
        ev_forbidden = self._sample_event(student_name="Biometric Leak")
        ev_forbidden["face_crop"] = "base64..."
        ev_unknown = self._sample_event(student_name="Unknown Key")
        ev_unknown["unexpected_extra"] = 123
        ev_identity_unknown = self._sample_event(student_name="Real Name")
        ev_identity_unknown["normalized_name"] = "unknown"
        ev_identity_detecting = self._sample_event(student_name="Detecting Student")
        ev_identity_detecting["student_name"] = "detecting"

        batch = [
            ev_good,
            ev_bad_status,
            ev_neg_dur,
            ev_huge_dur,
            ev_bool_dur,
            ev_bad_date,
            ev_bad_time,
            ev_forbidden,
            ev_unknown,
            ev_identity_unknown,
            ev_identity_detecting,
        ]

        with self._mock_managed_connection():
            resp = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": batch},
                headers=self._auth_headers(),
            )

        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["accepted"], [ev_good["event_id"]])
        self.assertEqual(data["duplicates"], [])
        self.assertEqual(len(data["rejected"]), len(batch) - 1)
        self.assertEqual(len(self.db.attendance_records), 1)

    def test_envelope_and_missing_event_id_rejections(self):
        ev_valid = self._sample_event()
        with self._mock_managed_connection():
            # 1. Missing event_id
            ev_no_id = dict(ev_valid)
            ev_no_id.pop("event_id")
            r_no_id = self.client.post("/api/v1/sync/attendance", json={"events": [ev_no_id]}, headers=self._auth_headers())
            self.assertEqual(r_no_id.status_code, 400)

            # 2. Empty event_id
            ev_empty_id = dict(ev_valid, event_id="   ")
            r_empty_id = self.client.post("/api/v1/sync/attendance", json={"events": [ev_empty_id]}, headers=self._auth_headers())
            self.assertEqual(r_empty_id.status_code, 400)

            # 3. Empty batch
            r_empty = self.client.post("/api/v1/sync/attendance", json={"events": []}, headers=self._auth_headers())
            self.assertEqual(r_empty.status_code, 400)

            # 4. Batch > 100 events
            oversized_batch = [
                self._sample_event(session_id="sess_101", student_name=f"Student_{i}")
                for i in range(101)
            ]
            r_101 = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": oversized_batch},
                headers=self._auth_headers(),
            )
            self.assertEqual(r_101.status_code, 400)

            # 5. Extra top-level keys rejected
            r_extra_top = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_valid], "device_token": "leak"},
                headers=self._auth_headers(),
            )
            self.assertEqual(r_extra_top.status_code, 400)

            # 6. Malformed JSON & wrong Content-Type & >128KB payload
            r_bad_json = self.client.post(
                "/api/v1/sync/attendance",
                data="{not-json",
                headers=self._auth_headers(),
            )
            self.assertEqual(r_bad_json.status_code, 400)

            r_bad_ct = self.client.post(
                "/api/v1/sync/attendance",
                data=json.dumps({"events": [ev_valid]}),
                headers={"Authorization": f"Bearer {self.device_token}", "Content-Type": "text/plain"},
            )
            self.assertEqual(r_bad_ct.status_code, 415)

            r_413 = self.client.post(
                "/api/v1/sync/attendance",
                data="{" + ('"x":"' + "a" * (MAX_REQUEST_BYTES + 1024) + '"') + "}",
                headers=self._auth_headers(),
            )
            self.assertEqual(r_413.status_code, 413)
            self.assertEqual(r_413.get_json()["error"], "payload_too_large")

        self.assertEqual(len(self.db.attendance_records), 0)

    # ------------------------------------------------------------------
    # Savepoint Rollback, DB Failures & Commit Failure Reliability
    # ------------------------------------------------------------------

    def test_savepoint_rollback_isolates_single_event_failure(self):
        ev1 = self._sample_event(student_name="First Valid")
        ev2 = self._sample_event(student_name="Second Fails Constraint")
        ev3 = self._sample_event(student_name="Third Valid")
        self.db.integrity_error_event_id = ev2["event_id"]

        with self._mock_managed_connection(), self.assertLogs("cloud.ingest", level="WARNING"):
            resp = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev1, ev2, ev3]},
                headers=self._auth_headers(),
            )

        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["accepted"], [ev1["event_id"], ev3["event_id"]])
        self.assertEqual(data["rejected"], [ev2["event_id"]])
        self.assertEqual(self.db.savepoint_enters, 3)
        self.assertEqual(self.db.savepoint_rollbacks, 1)
        # Note student created only for ev1 and ev3 because ev2 savepoint rolled back ev2's student insert!
        self.assertEqual(len(self.db.students), 2)
        self.assertEqual(len(self.db.attendance_records), 2)
        self.assertTrue(self.db.committed)

    def test_database_failure_and_commit_failure_rollback_and_emit_zero_acks(self):
        ev1 = self._sample_event(student_name="Fatal DB Target")

        # 1. Unexpected DB runtime failure during batch persistence -> 500 + rollback + zero ACKs
        self.db.fatal_error_event_id = ev1["event_id"]
        with self._mock_managed_connection(), self.assertLogs("cloud.ingest", level="ERROR"):
            r_fatal = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev1]},
                headers=self._auth_headers(),
            )
        self.assertEqual(r_fatal.status_code, 500)
        self.assertNotIn("accepted", r_fatal.get_json())
        self.assertFalse(self.db.committed)
        self.assertTrue(self.db.rolled_back)
        self.assertTrue(self.db.closed)
        self.assertEqual(len(self.db.attendance_records), 0)

        # 2. Commit failure on exit of managed_connection -> 503 + rollback + zero ACKs
        db2 = _RelationalIngestPostgresDouble()
        tok2 = db2.seed_device("cam_commit_fail", active=True)
        db2.commit_exception = cloud_db.DatabaseOperationError("commit dropped")

        @contextmanager
        def _commit_fail_conn(*_args, **_kwargs):
            try:
                with cloud_db.transaction(db2):
                    yield db2
            finally:
                db2.close()

        ev2 = self._sample_event(student_name="Commit Fail Student")
        with patch.object(cloud_ingest, "managed_connection", side_effect=_commit_fail_conn):
            with self.assertLogs("cloud.ingest", level="ERROR"):
                r_commit_fail = self.client.post(
                    "/api/v1/sync/attendance",
                    json={"events": [ev2]},
                    headers={"Authorization": f"Bearer {tok2}", "Content-Type": "application/json"},
                )

        self.assertEqual(r_commit_fail.status_code, 503)
        self.assertEqual(r_commit_fail.get_json()["error"], "service_unavailable")
        self.assertNotIn("accepted", r_commit_fail.get_json())
        self.assertFalse(db2.committed)
        self.assertTrue(db2.rolled_back)
        self.assertTrue(db2.closed)

        # 3. Missing DSN / DatabaseConfigurationError -> 503 sanitized without secret leakage
        secret_dsn_pw = "UltraSecretPgPass!987"
        with patch.object(
            cloud_ingest,
            "managed_connection",
            side_effect=cloud_db.DatabaseOperationError("Failed to connect cleanly"),
        ):
            with self.assertLogs("cloud.ingest", level="ERROR") as err_logs:
                r_unavail = self.client.post(
                    "/api/v1/sync/attendance",
                    json={"events": [ev2]},
                    headers=self._auth_headers(),
                )
        self.assertEqual(r_unavail.status_code, 503)
        self.assertNotIn(secret_dsn_pw, r_unavail.get_data(as_text=True))
        self.assertFalse(any(self.device_token in m for m in err_logs.output))

    # ------------------------------------------------------------------
    # Security: SQL Parameterization & Stage 1 Worker End-to-End Parity
    # ------------------------------------------------------------------

    def test_sql_queries_remain_strictly_parameterized(self):
        sqli_name = "Robert'); DROP TABLE attendance_records; --"
        ev = self._sample_event(session_id="sess'; DELETE FROM students; --", student_name=sqli_name)
        with self._mock_managed_connection():
            resp = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev]},
                headers=self._auth_headers(),
            )
        self.assertEqual(resp.status_code, 200)
        for sql_text, _params in self.db.executed_queries:
            self.assertNotIn("DROP TABLE", sql_text)
            self.assertNotIn("DELETE FROM", sql_text)

    def test_stage1_worker_and_transport_reconcile_flask_responses_end_to_end(self):
        """
        Verify real Stage 1 `RequestsSyncTransport`, `CloudSyncWorker`, and `AttendanceSyncOutbox`
        reconcile Flask responses identically (`accepted` + `duplicates` -> synced, `rejected` -> failed).
        """
        temp_dir = tempfile.mkdtemp(prefix="stage3b_sync_")
        queue_path = os.path.join(temp_dir, "outbox.db")
        try:
            outbox = AttendanceSyncOutbox(db_path=queue_path)
            ev_ok = self._sample_event(student_name="Stage1 Valid")
            ev_bad_status = self._sample_event(student_name="Stage1 Bad Status", status="InvalidStatus")
            self.assertEqual(outbox.enqueue(ev_ok, current_time=100.0), (True, "queued"))
            self.assertEqual(outbox.enqueue(ev_bad_status, current_time=101.0), (True, "queued"))

            transport = RequestsSyncTransport(
                api_url="https://attendance-api.example.com",
                device_token=self.device_token,
            )
            worker = CloudSyncWorker(
                outbox=outbox,
                transport=transport,
                enabled=True,
                api_url="https://attendance-api.example.com",
                device_token=self.device_token,
            )

            def _flask_adapter(url, json=None, headers=None, timeout=None, allow_redirects=None):
                self.assertTrue(url.endswith("/api/v1/sync/attendance"))
                self.assertFalse(allow_redirects)
                flask_resp = self.client.post("/api/v1/sync/attendance", json=json, headers=headers)
                mock_http = MagicMock()
                mock_http.status_code = flask_resp.status_code
                mock_http.json.return_value = flask_resp.get_json()
                return mock_http

            with self._mock_managed_connection(), patch("cloud_sync.requests.post", side_effect=_flask_adapter):
                synced = worker.sync_once(current_time=110.0)
                self.assertEqual(synced, 1)
                self.assertEqual(outbox.counts_by_status(), {"pending": 0, "synced": 1, "failed": 1})

                # Re-enqueuing same event ID against new outbox or second sync sees 'duplicates' -> synced!
                outbox2 = AttendanceSyncOutbox(db_path=os.path.join(temp_dir, "outbox2.db"))
                outbox2.enqueue(ev_ok, current_time=200.0)
                worker2 = CloudSyncWorker(
                    outbox=outbox2,
                    transport=transport,
                    enabled=True,
                    api_url="https://attendance-api.example.com",
                    device_token=self.device_token,
                )
                synced2 = worker2.sync_once(current_time=210.0)
                self.assertEqual(synced2, 1)
                self.assertEqual(outbox2.counts_by_status()["synced"], 1)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_student_code_lookup_conflict_and_concurrent_race_recovery(self):
        # 1. Lookup by pre-existing student_code without inserting duplicate student
        self.db.students.append(
            {
                "id": 50,
                "display_name": "Preseeded Student",
                "normalized_name": "preseeded_student",
                "student_code": "STU_500",
            }
        )
        ev_by_code = self._sample_event(
            session_id="sess_code_lookup",
            student_name="Preseeded Student Alias",
            student_id="STU_500",
        )
        # 2. Conflicting student_code against already-bound normalized_name -> student_identity_conflict
        self.db.students.append(
            {
                "id": 51,
                "display_name": "Bound User",
                "normalized_name": "bound_user",
                "student_code": "STU_ORIG",
            }
        )
        ev_conflict = self._sample_event(
            session_id="sess_code_conflict",
            student_name="Bound User",
            student_id="STU_DIFF",
        )

        with self._mock_managed_connection():
            resp = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_by_code, ev_conflict]},
                headers=self._auth_headers(),
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["accepted"], [ev_by_code["event_id"]])
        self.assertEqual(body["rejected"], [ev_conflict["event_id"]])
        self.assertEqual(body["errors"][ev_conflict["event_id"]]["code"], "student_identity_conflict")
        self.assertEqual(self.db.attendance_records[0]["student_id"], 50)
        self.assertEqual(len(self.db.students), 2)

        # 3. Concurrent student_code insert race hits ON CONFLICT DO NOTHING and recovers via recheck_code
        self.db.simulate_student_code_race = True
        ev_race_code = self._sample_event(
            session_id="sess_code_race",
            student_name="Race Student",
            student_id="STU_RACE",
        )
        with self._mock_managed_connection():
            resp_race = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_race_code]},
                headers=self._auth_headers(),
            )
        self.assertEqual(resp_race.status_code, 200)
        self.assertEqual(resp_race.get_json()["accepted"], [ev_race_code["event_id"]])
        race_student = next(s for s in self.db.students if s["student_code"] == "STU_RACE")
        self.assertEqual(self.db.attendance_records[-1]["student_id"], race_student["id"])

    def test_retry_insert_conflict_disambiguation_and_unresolved_error(self):
        # 1. Retry sees exact event_id committed concurrently -> duplicates
        ev_dup = self._sample_event(session_id="sess_retry_dup", student_name="Retry Dup")
        self.db.retry_conflict_sequence = ["return_none_only", "commit_same_event_then_none"]
        with self._mock_managed_connection():
            r_dup = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_dup]},
                headers=self._auth_headers(),
            )
        self.assertEqual(r_dup.status_code, 200)
        d_dup = r_dup.get_json()
        self.assertEqual(d_dup["duplicates"], [ev_dup["event_id"]])
        self.assertEqual(d_dup["accepted"], [])
        self.assertEqual(d_dup["rejected"], [])

        # 2. Retry sees different event_id for same (session, student) -> rejected (session_student_conflict)
        ev_pair = self._sample_event(session_id="sess_retry_pair", student_name="Retry Pair")
        self.db.retry_conflict_sequence = ["return_none_only", "commit_other_event_then_none"]
        with self._mock_managed_connection():
            r_pair = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_pair]},
                headers=self._auth_headers(),
            )
        self.assertEqual(r_pair.status_code, 200)
        d_pair = r_pair.get_json()
        self.assertEqual(d_pair["rejected"], [ev_pair["event_id"]])
        self.assertEqual(d_pair["duplicates"], [])
        self.assertEqual(d_pair["errors"][ev_pair["event_id"]]["code"], "session_student_conflict")

        # 3. Unresolved retry conflict must NOT guess duplicates -> raises DatabaseOperationError -> HTTP 503
        ev_unres = self._sample_event(session_id="sess_retry_unres", student_name="Retry Unresolved")
        self.db.retry_conflict_sequence = ["return_none_only", "return_none_only"]
        with self._mock_managed_connection(), self.assertLogs("cloud.ingest", level="ERROR"):
            r_unres = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_unres]},
                headers=self._auth_headers(),
            )
        self.assertEqual(r_unres.status_code, 503)
        self.assertEqual(r_unres.get_json()["error"], "service_unavailable")
        self.assertNotIn("duplicates", r_unres.get_json())

    def test_exact_max_batch_100_and_intrabatch_duplicate_event_id(self):
        batch_100 = [
            self._sample_event(session_id="sess_exact_100", student_name=f"BatchStudent_{i}")
            for i in range(100)
        ]
        with self._mock_managed_connection():
            r_100 = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": batch_100},
                headers=self._auth_headers(),
            )
        self.assertEqual(r_100.status_code, 200)
        body_100 = r_100.get_json()
        self.assertEqual(len(body_100["accepted"]), 100)
        self.assertEqual(len(self.db.attendance_records), 100)

        # Intra-batch identical event_id processed cleanly once
        ev_single = self._sample_event(session_id="sess_intrabatch", student_name="Intra Student")
        with self._mock_managed_connection():
            r_intra = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev_single, dict(ev_single)]},
                headers=self._auth_headers(),
            )
        self.assertEqual(r_intra.status_code, 200)
        d_intra = r_intra.get_json()
        self.assertEqual(d_intra["accepted"], [ev_single["event_id"]])
        self.assertEqual(d_intra["duplicates"], [])
        self.assertEqual(d_intra["rejected"], [])
        self.assertEqual(len(self.db.attendance_records), 101)

    def test_sql_savepoint_fallback_isolates_failure_without_transaction_method(self):
        class _SqlSavepointOnlyWrapper:
            """Connection proxy omitting `.transaction()` to exercise SQL SAVEPOINT fallback."""

            def __init__(self, inner):
                self._inner = inner

            def execute(self, sql, params=()):
                return self._inner.execute(sql, params)

            def commit(self):
                self._inner.commit()

            def rollback(self):
                self._inner.rollback()

            def close(self):
                self._inner.close()

        wrapper = _SqlSavepointOnlyWrapper(self.db)

        @contextmanager
        def _wrapper_conn(*_args, **_kwargs):
            try:
                with cloud_db.transaction(wrapper):
                    yield wrapper
            finally:
                wrapper.close()

        ev1 = self._sample_event(session_id="sess_sp_sql", student_name="SQL SP Valid 1")
        ev2 = self._sample_event(session_id="sess_sp_sql", student_name="SQL SP Fail 2")
        ev3 = self._sample_event(session_id="sess_sp_sql", student_name="SQL SP Valid 3")
        self.db.integrity_error_event_id = ev2["event_id"]

        with patch.object(cloud_ingest, "managed_connection", side_effect=_wrapper_conn), self.assertLogs(
            "cloud.ingest", level="WARNING"
        ):
            resp = self.client.post(
                "/api/v1/sync/attendance",
                json={"events": [ev1, ev2, ev3]},
                headers=self._auth_headers(),
            )

        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["accepted"], [ev1["event_id"], ev3["event_id"]])
        self.assertEqual(data["rejected"], [ev2["event_id"]])
        sql_list = [q for q, _ in self.db.executed_queries]
        self.assertIn("SAVEPOINT sp_evt_0", sql_list)
        self.assertIn("ROLLBACK TO SAVEPOINT sp_evt_1", sql_list)
        self.assertIn("RELEASE SAVEPOINT sp_evt_2", sql_list)
        self.assertEqual(len(self.db.students), 2)
        self.assertEqual(len(self.db.attendance_records), 2)
        self.assertTrue(self.db.committed)


if __name__ == "__main__":
    unittest.main()
