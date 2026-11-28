"""
Unit & Integration Tests for V2.3 Stage 1 — Durable Local Attendance Sync Outbox
================================================================================
Covers:
- Disabled-by-default SystemConfig and runtime safety.
- Outbox schema initialization (SQLite WAL), durability across restarts, and bounded capacity.
- Stable deterministic event_id generation, deduplication, and strict biometric/secret allowlist.
- Batch retrieval ordering, retry scheduling, bounded exponential backoff with jitter, and max-retry dead-lettering.
- Careful HTTP response handling via mocked requests.post (accepted/duplicates, partial ack, captive-portal 200 HTML, 503/timeout, 400 non-retryable).
- Invalid configuration fail-safe (no worker thread started, no secrets logged).
- Bounded background worker start, wake, and non-deadlocking shutdown.
- Local CSV attendance continuing uninterrupted even if sync enqueue fails or raises.
"""

import csv
import os
import random
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import requests

# Ensure project root is in Python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import attendance_yolo
from attendance_manager import AttendanceManager
from cloud_sync import (
    AttendanceSyncOutbox,
    CloudSyncWorker,
    RequestsSyncTransport,
    build_attendance_event,
    build_attendance_event_id,
    create_cloud_sync_worker_from_config,
    validate_attendance_event,
    validate_cloud_sync_config,
)
from config import SystemConfig
from tests.test_runtime_stability import _RuntimeTestBase


class TestCloudSyncOutboxUnit(unittest.TestCase):
    """Focused unit tests for SQLite outbox durability, validation, backoff, and HTTP transport."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_cloud_sync_")
        self.db_path = os.path.join(self.test_dir, "sync_queue.db")
        self.csv_path = os.path.join(self.test_dir, "attendance.csv")
        self.marker_path = os.path.join(self.test_dir, ".active_session.json")

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def _sample_event(
        self,
        session_id: str = "session_20261128_090000",
        student_name: str = "Alice Smith",
        duration_seconds: int = 7,
        student_id: str = None,
    ) -> dict:
        return build_attendance_event(
            session_id=session_id,
            student_name=student_name,
            date_str="2026-11-28",
            time_str="09:05:10",
            duration_seconds=duration_seconds,
            status="Present",
            student_id=student_id,
        )

    def test_disabled_by_default_and_config_env_overrides(self):
        """Cloud sync must be disabled by default and honor SystemConfig env overrides."""
        with patch.dict(os.environ, {}, clear=False):
            for key in (
                "CLOUD_SYNC_ENABLED",
                "CLOUD_API_URL",
                "CLOUD_DEVICE_TOKEN",
                "CLOUD_SYNC_INTERVAL_SECONDS",
                "CLOUD_SYNC_BATCH_SIZE",
                "CLOUD_SYNC_TIMEOUT_SECONDS",
                "CLOUD_SYNC_QUEUE_PATH",
                "CLOUD_SYNC_MAX_PENDING",
                "CLOUD_SYNC_MAX_RETRIES",
                "CLOUD_SYNC_SHUTDOWN_TIMEOUT",
            ):
                os.environ.pop(key, None)

            cfg_default = SystemConfig()
            self.assertFalse(cfg_default.CLOUD_SYNC_ENABLED)
            self.assertEqual(cfg_default.CLOUD_API_URL, "")
            self.assertEqual(cfg_default.CLOUD_DEVICE_TOKEN, "")
            self.assertEqual(cfg_default.CLOUD_SYNC_INTERVAL_SECONDS, 5.0)
            self.assertEqual(cfg_default.CLOUD_SYNC_BATCH_SIZE, 25)
            self.assertEqual(cfg_default.CLOUD_SYNC_TIMEOUT_SECONDS, 15.0)
            self.assertEqual(cfg_default.CLOUD_SYNC_QUEUE_PATH, "sync_queue.db")
            self.assertIsNone(create_cloud_sync_worker_from_config(cfg_default))

        with patch.dict(
            os.environ,
            {
                "CLOUD_SYNC_ENABLED": "true",
                "CLOUD_API_URL": "https://attendance.example.com",
                "CLOUD_DEVICE_TOKEN": "tok_dev_123",
                "CLOUD_SYNC_INTERVAL_SECONDS": "10.0",
                "CLOUD_SYNC_BATCH_SIZE": "40",
                "CLOUD_SYNC_TIMEOUT_SECONDS": "20.0",
                "CLOUD_SYNC_QUEUE_PATH": self.db_path,
            },
        ):
            cfg_enabled = SystemConfig()
            self.assertTrue(cfg_enabled.CLOUD_SYNC_ENABLED)
            self.assertEqual(cfg_enabled.CLOUD_API_URL, "https://attendance.example.com")
            self.assertEqual(cfg_enabled.CLOUD_SYNC_BATCH_SIZE, 40)
            worker = create_cloud_sync_worker_from_config(cfg_enabled)
            self.assertIsNotNone(worker)
            self.assertTrue(worker.is_configured)
            self.assertFalse(worker.is_running)

    def test_outbox_init_enqueue_dedup_persistence_and_capacity(self):
        """
        Verify WAL schema initialization, deterministic event_id generation,
        duplicate suppression, cross-restart persistence, and bounded queue capacity.
        """
        outbox = AttendanceSyncOutbox(db_path=self.db_path, max_pending=2, max_batch_size=10)
        self.assertTrue(os.path.exists(self.db_path))
        self.assertEqual(outbox.counts_by_status(), {"pending": 0, "synced": 0, "failed": 0})

        ev1 = self._sample_event(student_name="Alice Smith")
        ev1_case_variant = self._sample_event(student_name="  alice   smith ")
        self.assertEqual(ev1["event_id"], ev1_case_variant["event_id"])
        self.assertNotEqual(
            ev1["event_id"],
            build_attendance_event_id("session_other", "alice_smith"),
        )
        # Future explicit student_id uses distinct domain namespace cleanly
        self.assertNotEqual(
            ev1["event_id"],
            build_attendance_event_id(ev1["session_id"], "alice_smith", student_id="STU-001"),
        )

        self.assertEqual(outbox.enqueue(ev1, current_time=100.0), (True, "queued"))
        self.assertEqual(outbox.enqueue(ev1_case_variant, current_time=101.0), (True, "duplicate"))

        ev2 = self._sample_event(student_name="Bob Jones")
        self.assertEqual(outbox.enqueue(ev2, current_time=102.0), (True, "queued"))

        # Bounded max_pending=2 blocks a 3rd new pending event while duplicates still succeed cleanly
        ev3 = self._sample_event(student_name="Charlie Ray")
        self.assertEqual(outbox.enqueue(ev3, current_time=103.0), (False, "outbox_capacity_reached"))
        self.assertEqual(outbox.enqueue(ev1, current_time=104.0), (True, "duplicate"))

        # Simulate restart with fresh AttendanceSyncOutbox instance pointing to same SQLite file
        reopened = AttendanceSyncOutbox(db_path=self.db_path, max_pending=2, max_batch_size=10)
        self.assertEqual(reopened.counts_by_status()["pending"], 2)
        batch = reopened.get_pending_batch(batch_size=5, current_time=200.0)
        self.assertEqual([r.payload["normalized_name"] for r in batch], ["alice_smith", "bob_jones"])

    def test_privacy_rejects_biometric_secret_and_unexpected_fields(self):
        """Outbox and validator must reject biometric embeddings, images, file paths, or tokens."""
        base = self._sample_event()
        outbox = AttendanceSyncOutbox(db_path=self.db_path)

        bad_variants = [
            {**base, "embedding": [0.1] * 512},
            {**base, "face_crop": b"jpegbytes"},
            {**base, "file_path": "students/Alice/Alice_0.jpg"},
            {**base, "device_token": "secret_leak"},
            {**base, "extra_field": "unexpected"},
        ]
        for bad in bad_variants:
            with self.assertRaises(ValueError):
                validate_attendance_event(bad)
            with self.assertRaises(ValueError):
                outbox.enqueue(bad)

        self.assertEqual(outbox.counts_by_status()["pending"], 0)

    def test_batch_retrieval_acknowledgment_retry_backoff_and_max_retries(self):
        """
        Verify ordered batch retrieval, explicit ack marking, exponential backoff + jitter,
        and bounded retry termination into failed state.
        """
        outbox = AttendanceSyncOutbox(
            db_path=self.db_path,
            max_batch_size=2,
            max_retries=3,
            base_backoff_seconds=5.0,
            max_backoff_seconds=12.0,
            jitter_ratio=0.2,
            rng=random.Random(42),
        )
        events = [self._sample_event(student_name=f"Student {i}") for i in range(3)]
        for idx, ev in enumerate(events):
            outbox.enqueue(ev, current_time=100.0 + idx)

        # Batch size respects configured max_batch_size=2
        batch1 = outbox.get_pending_batch(batch_size=10, current_time=200.0)
        self.assertEqual([r.event_id for r in batch1], [events[0]["event_id"], events[1]["event_id"]])

        # Mark first batch failure #1 -> stays pending, next_retry_at > 200.0
        updated = outbox.record_failure([events[0]["event_id"]], "HTTP 503", retryable=True, current_time=200.0)
        self.assertEqual(updated, 1)
        due_immediately = outbox.get_pending_batch(batch_size=10, current_time=201.0)
        self.assertEqual([r.event_id for r in due_immediately], [events[1]["event_id"], events[2]["event_id"]])

        # Advance past first backoff window (5..6s) -> event 0 becomes due again with retry_count=1
        due_after_backoff = outbox.get_pending_batch(batch_size=10, current_time=207.0)
        ev0_record = next(r for r in due_after_backoff if r.event_id == events[0]["event_id"])
        self.assertEqual(ev0_record.retry_count, 1)

        # Fail twice more -> reaches max_retries=3 and moves to 'failed' (stopped retrying)
        outbox.record_failure([events[0]["event_id"]], "HTTP 503", retryable=True, current_time=210.0)
        outbox.record_failure([events[0]["event_id"]], "HTTP 503", retryable=True, current_time=230.0)
        self.assertEqual(outbox.counts_by_status(), {"pending": 2, "synced": 0, "failed": 1})

        # Confirm event 1 and event 2 synced
        synced = outbox.mark_synced([events[1]["event_id"], events[2]["event_id"]], current_time=240.0)
        self.assertEqual(synced, 2)
        self.assertEqual(outbox.counts_by_status(), {"pending": 0, "synced": 2, "failed": 1})

    def test_backoff_extreme_retry_count_no_overflow_and_config_clamp(self):
        """Extreme retry counts never raise OverflowError and remain strictly bounded."""
        outbox = AttendanceSyncOutbox(
            db_path=self.db_path,
            base_backoff_seconds=5.0,
            max_backoff_seconds=300.0,
            jitter_ratio=0.25,
            rng=random.Random(7),
        )
        for extreme_retry in (1024, 1025, 10_000, 1_000_000):
            delay = outbox.compute_backoff_delay(extreme_retry)
            self.assertGreaterEqual(delay, 300.0)
            self.assertLessEqual(delay, 300.0)

        with patch.dict(os.environ, {"CLOUD_SYNC_MAX_RETRIES": "999999"}):
            cfg = SystemConfig()
            self.assertEqual(cfg.CLOUD_SYNC_MAX_RETRIES, 1000)

    def test_malformed_json_and_invalid_schema_rows_quarantined_without_blocking_valid(self):
        """
        Malformed JSON or schema-invalid rows in sync_outbox are quarantined as failed,
        allowing valid rows behind them in the same batch/queue to remain retrievable.
        """
        outbox = AttendanceSyncOutbox(db_path=self.db_path, max_batch_size=10)

        # Insert malformed rows BEFORE valid rows so they sit at the head of the pending queue (id=1, id=2)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO sync_outbox (
                    event_id, session_id, payload_json, status,
                    retry_count, next_retry_at, last_error, created_at, updated_at, synced_at
                ) VALUES (?, ?, ?, 'pending', 0, 0.0, NULL, 10.0, 10.0, NULL)
                """,
                ("bad_json_id", "session_1", "{not_valid_json!!!"),
            )
            conn.execute(
                """
                INSERT INTO sync_outbox (
                    event_id, session_id, payload_json, status,
                    retry_count, next_retry_at, last_error, created_at, updated_at, synced_at
                ) VALUES (?, ?, ?, 'pending', 0, 0.0, NULL, 12.0, 12.0, NULL)
                """,
                ("bad_schema_id", "session_1", '{"event_id":"bad_schema_id","embedding":[1,2,3]}'),
            )
            conn.commit()

        valid_1 = self._sample_event(student_name="Valid First")
        valid_2 = self._sample_event(student_name="Valid Second")
        outbox.enqueue(valid_1, current_time=15.0)
        outbox.enqueue(valid_2, current_time=20.0)

        # Request batch_size=2 -> both head malformed rows quarantined, both valid rows behind them still returned!
        batch = outbox.get_pending_batch(batch_size=2, current_time=100.0)
        self.assertEqual([r.event_id for r in batch], [valid_1["event_id"], valid_2["event_id"]])
        self.assertEqual(outbox.counts_by_status(), {"pending": 2, "synced": 0, "failed": 2})

        with sqlite3.connect(self.db_path) as conn:
            quarantined = conn.execute(
                "SELECT event_id, status, last_error FROM sync_outbox WHERE status = 'failed' ORDER BY id ASC"
            ).fetchall()
        self.assertEqual(len(quarantined), 2)
        self.assertTrue(all(row[1] == "failed" and "Malformed outbox record" in row[2] for row in quarantined))

    def test_in_memory_database_explicitly_rejected(self):
        """':memory:' SQLite paths are unsupported for durability and fail explicitly."""
        for mem_path in (":memory:", "file::memory:?cache=shared"):
            with self.assertRaises(ValueError):
                AttendanceSyncOutbox(db_path=mem_path)

            ok, reason = validate_cloud_sync_config(
                enabled=True,
                api_url="https://api.example.com",
                device_token="tok_valid",
                queue_path=mem_path,
            )
            self.assertFalse(ok)
            self.assertIn("persistent file path", reason)

    def test_init_failure_on_corrupt_or_unwritable_queue_returns_none(self):
        """Corrupt or unusable queue paths return None from factory cleanly without raising."""
        secret_tok = "tok_init_secret_777"

        # 1. Corrupt non-SQLite file at queue path
        corrupt_db = os.path.join(self.test_dir, "corrupt_queue.db")
        with open(corrupt_db, "wb") as f:
            f.write(b"NOT A VALID SQLITE DATABASE FILE!!!")

        cfg_corrupt = SystemConfig()
        cfg_corrupt.CLOUD_SYNC_ENABLED = True
        cfg_corrupt.CLOUD_API_URL = "https://api.example.com"
        cfg_corrupt.CLOUD_DEVICE_TOKEN = secret_tok
        cfg_corrupt.CLOUD_SYNC_QUEUE_PATH = corrupt_db

        with self.assertLogs("cloud_sync", level="ERROR") as log_corrupt:
            self.assertIsNone(create_cloud_sync_worker_from_config(cfg_corrupt))
        self.assertFalse(any(secret_tok in m for m in log_corrupt.output))

        # 2. Unwritable / invalid parent path (parent is an existing regular file -> OSError)
        blocking_file = os.path.join(self.test_dir, "regular_file_not_dir")
        with open(blocking_file, "w", encoding="utf-8") as f:
            f.write("blocker")
        bad_nested_path = os.path.join(blocking_file, "sync_queue.db")

        cfg_unwritable = SystemConfig()
        cfg_unwritable.CLOUD_SYNC_ENABLED = True
        cfg_unwritable.CLOUD_API_URL = "https://api.example.com"
        cfg_unwritable.CLOUD_DEVICE_TOKEN = secret_tok
        cfg_unwritable.CLOUD_SYNC_QUEUE_PATH = bad_nested_path

        with self.assertLogs("cloud_sync", level="ERROR") as log_unwritable:
            self.assertIsNone(create_cloud_sync_worker_from_config(cfg_unwritable))
        self.assertFalse(any(secret_tok in m for m in log_unwritable.output))

        # 3. Direct PermissionError during outbox init returns None
        cfg_perm = SystemConfig()
        cfg_perm.CLOUD_SYNC_ENABLED = True
        cfg_perm.CLOUD_API_URL = "https://api.example.com"
        cfg_perm.CLOUD_DEVICE_TOKEN = secret_tok
        cfg_perm.CLOUD_SYNC_QUEUE_PATH = os.path.join(self.test_dir, "perm_queue.db")

        with patch("cloud_sync.AttendanceSyncOutbox", side_effect=PermissionError("denied")):
            with self.assertLogs("cloud_sync", level="ERROR"):
                self.assertIsNone(create_cloud_sync_worker_from_config(cfg_perm))

    def test_mocked_http_transport_response_edge_cases(self):
        """
        Verify mocked requests.post behavior for accepted+duplicate acks, partial acks,
        unconfirmed 200 HTML/JSON (captive portal), timeouts, 503s, and non-retryable 400s.
        """
        outbox = AttendanceSyncOutbox(db_path=self.db_path, max_retries=5)
        ev_a = self._sample_event(student_name="Alice")
        ev_b = self._sample_event(student_name="Bob")
        outbox.enqueue(ev_a, current_time=10.0)
        outbox.enqueue(ev_b, current_time=11.0)

        transport = RequestsSyncTransport(
            api_url="https://api.example.com/",
            device_token="secret_tok_abc",
            timeout_seconds=12.0,
        )
        worker = CloudSyncWorker(
            outbox=outbox,
            transport=transport,
            enabled=True,
            api_url="https://api.example.com/",
            device_token="secret_tok_abc",
            sync_interval_seconds=1.0,
            batch_size=10,
            http_timeout_seconds=12.0,
        )

        # 1. Captive-portal HTTP 200 non-JSON HTML must NOT drop events!
        html_resp = MagicMock()
        html_resp.status_code = 200
        html_resp.json.side_effect = ValueError("No JSON")
        with patch("cloud_sync.requests.post", return_value=html_resp) as mock_post:
            self.assertEqual(worker.sync_once(current_time=100.0), 0)
            mock_post.assert_called_once()
            _, kwargs = mock_post.call_args
            self.assertEqual(kwargs["timeout"], 12.0)
            self.assertEqual(kwargs["headers"]["Authorization"], "Bearer secret_tok_abc")
        self.assertEqual(outbox.counts_by_status()["pending"], 2)

        # 2. HTTP Timeout keeps events queued and retries later
        with patch("cloud_sync.requests.post", side_effect=requests.Timeout("timed out")):
            self.assertEqual(worker.sync_once(current_time=200.0), 0)
        self.assertEqual(outbox.counts_by_status()["pending"], 2)

        # 3. Partial confirmation: only ev_a confirmed -> ev_b remains pending
        partial_resp = MagicMock()
        partial_resp.status_code = 200
        partial_resp.json.return_value = {"accepted": [ev_a["event_id"]], "duplicates": []}
        with patch("cloud_sync.requests.post", return_value=partial_resp):
            self.assertEqual(worker.sync_once(current_time=300.0), 1)
        self.assertEqual(outbox.counts_by_status(), {"pending": 1, "synced": 1, "failed": 0})

        # 4. Duplicate ack confirms remaining ev_b
        dup_resp = MagicMock()
        dup_resp.status_code = 200
        dup_resp.json.return_value = {"accepted": [], "duplicates": [ev_b["event_id"]]}
        with patch("cloud_sync.requests.post", return_value=dup_resp):
            self.assertEqual(worker.sync_once(current_time=400.0), 1)
        self.assertEqual(outbox.counts_by_status(), {"pending": 0, "synced": 2, "failed": 0})

        # 5. HTTP 200 valid JSON missing acknowledgment keys stays unconfirmed/pending
        no_ack_keys = MagicMock()
        no_ack_keys.status_code = 200
        no_ack_keys.json.return_value = {"status": "ok"}
        ev_c = self._sample_event(student_name="Charlie")
        outbox.enqueue(ev_c, current_time=450.0)
        with patch("cloud_sync.requests.post", return_value=no_ack_keys) as mock_post:
            self.assertEqual(worker.sync_once(current_time=460.0), 0)
            self.assertFalse(mock_post.call_args.kwargs["allow_redirects"])
        self.assertEqual(outbox.counts_by_status()["pending"], 1)

        # 6. Non-list accepted/duplicates (e.g. {"accepted": 123} / {"duplicates": "abc"}) fail safely without TypeError
        for bad_ack in ({"accepted": 123}, {"duplicates": "abc"}, {"accepted": [123]}):
            bad_ack_resp = MagicMock()
            bad_ack_resp.status_code = 200
            bad_ack_resp.json.return_value = bad_ack
            with patch("cloud_sync.requests.post", return_value=bad_ack_resp):
                res = transport.send_batch([ev_c])
                self.assertFalse(res.ok)
                self.assertTrue(res.retryable)
                self.assertEqual(worker.sync_once(current_time=470.0), 0)
        self.assertEqual(outbox.counts_by_status()["pending"], 1)

        # 7. Redirect responses (302) rejected cleanly instead of followed
        redir_resp = MagicMock()
        redir_resp.status_code = 302
        with patch("cloud_sync.requests.post", return_value=redir_resp) as mock_post:
            res_redir = transport.send_batch([ev_c])
            self.assertFalse(res_redir.ok)
            self.assertEqual(res_redir.status_code, 302)
            self.assertTrue(mock_post.call_args.kwargs["allow_redirects"] is False)
            self.assertEqual(worker.sync_once(current_time=480.0), 0)
        self.assertEqual(outbox.counts_by_status()["pending"], 1)

        # 8. HTTP 429 & 503 stay pending & retryable; explicit rejected in 200 moves rejected ID to failed
        for offset, retry_code in enumerate((429, 503)):
            retry_resp = MagicMock()
            retry_resp.status_code = retry_code
            with patch("cloud_sync.requests.post", return_value=retry_resp):
                res_retry = transport.send_batch([ev_c])
                self.assertFalse(res_retry.ok)
                self.assertTrue(res_retry.retryable)
                # Advance clock past exponential backoff window so ev_c is due for retry check
                self.assertEqual(worker.sync_once(current_time=1000.0 + offset * 400.0), 0)
        self.assertEqual(outbox.counts_by_status()["pending"], 1)

        ev_d = self._sample_event(student_name="Dina")
        outbox.enqueue(ev_d, current_time=1800.0)
        mixed_resp = MagicMock()
        mixed_resp.status_code = 200
        mixed_resp.json.return_value = {"accepted": [ev_c["event_id"]], "rejected": [ev_d["event_id"]]}
        with patch("cloud_sync.requests.post", return_value=mixed_resp):
            # Advance clock well past all previous backoffs so both ev_c and ev_d are due in this batch
            self.assertEqual(worker.sync_once(current_time=2500.0), 1)
        self.assertEqual(outbox.counts_by_status(), {"pending": 0, "synced": 3, "failed": 1})

        # 9. Non-retryable HTTP 400 moves offending event cleanly to failed
        ev_e = self._sample_event(student_name="Eve")
        outbox.enqueue(ev_e, current_time=2600.0)
        bad_req_resp = MagicMock()
        bad_req_resp.status_code = 400
        with patch("cloud_sync.requests.post", return_value=bad_req_resp):
            self.assertEqual(worker.sync_once(current_time=2610.0), 0)
        self.assertEqual(outbox.counts_by_status()["failed"], 2)

    def test_invalid_configuration_prevents_worker_start_without_logging_secrets(self):
        """Missing/insecure/embedded-credential URL or missing token refuses start and never logs secrets."""
        secret_token = "super_secret_token_xyz_999"
        invalid_cases = [
            (False, "https://api.example.com", secret_token),
            (True, "", secret_token),
            (True, "http://remote.example.com", secret_token),  # non-localhost plain HTTP disallowed
            (True, "https://user:pass@api.example.com", secret_token),  # embedded credentials disallowed
            (True, "https://user@api.example.com", secret_token),
            (True, "ftp://api.example.com", secret_token),
            (True, "https://api.example.com", ""),
        ]

        outbox = AttendanceSyncOutbox(db_path=self.db_path)
        for enabled, url, tok in invalid_cases:
            ok, _ = validate_cloud_sync_config(enabled=enabled, api_url=url, device_token=tok)
            self.assertFalse(ok)
            worker = CloudSyncWorker(
                outbox=outbox,
                enabled=enabled,
                api_url=url,
                device_token=tok,
            )
            self.assertFalse(worker.start())
            self.assertFalse(worker.is_running)

        # Localhost plain HTTP remains allowed for local development
        ok_local, _ = validate_cloud_sync_config(
            enabled=True,
            api_url="http://localhost:5000",
            device_token=secret_token,
            queue_path=self.db_path,
        )
        self.assertTrue(ok_local)

        # Ensure secret token is never leaked in cloud_sync logger on config/HTTP failures
        cfg = SystemConfig()
        cfg.CLOUD_SYNC_ENABLED = True
        cfg.CLOUD_API_URL = "http://not-localhost.example.com"
        cfg.CLOUD_DEVICE_TOKEN = secret_token
        with self.assertLogs("cloud_sync", level="INFO") as log_ctx:
            created = create_cloud_sync_worker_from_config(cfg)
        self.assertIsNone(created)
        self.assertFalse(any(secret_token in msg for msg in log_ctx.output))

    def test_background_worker_syncs_and_shuts_down_bounded_even_when_blocked(self):
        """Background worker drains queued events asynchronously and stops within bounded timeout."""
        outbox = AttendanceSyncOutbox(db_path=self.db_path)
        ev_live = self._sample_event(student_name="Diana")
        outbox.enqueue(ev_live)

        synced_done = threading.Event()

        class AckTransport:
            def send_batch(self, events):
                from cloud_sync import SyncTransportResult

                ids = tuple(e["event_id"] for e in events)
                synced_done.set()
                return SyncTransportResult(ok=True, status_code=200, accepted_ids=ids)

        worker = CloudSyncWorker(
            outbox=outbox,
            transport=AckTransport(),
            enabled=True,
            api_url="https://api.example.com",
            device_token="tok_valid",
            sync_interval_seconds=0.5,
            batch_size=10,
        )
        self.assertTrue(worker.start())
        self.assertTrue(synced_done.wait(timeout=2.0))
        self.assertTrue(worker.stop(timeout=2.0))
        self.assertFalse(worker.is_running)
        self.assertEqual(outbox.counts_by_status()["synced"], 1)

        # Blocked HTTP call must never hang worker.stop(timeout=...)
        started_block = threading.Event()
        release_block = threading.Event()

        class HungTransport:
            def send_batch(self, _events):
                started_block.set()
                release_block.wait(timeout=3.0)
                from cloud_sync import SyncTransportResult

                return SyncTransportResult(ok=False, error="timed out")

        ev_hung = self._sample_event(student_name="Evan")
        outbox.enqueue(ev_hung)
        hung_worker = CloudSyncWorker(
            outbox=outbox,
            transport=HungTransport(),
            enabled=True,
            api_url="https://api.example.com",
            device_token="tok_valid",
            sync_interval_seconds=0.5,
            batch_size=10,
        )
        self.assertTrue(hung_worker.start())
        try:
            self.assertTrue(started_block.wait(timeout=2.0))
            self.assertFalse(hung_worker.stop(timeout=0.1))
        finally:
            release_block.set()
            hung_worker.stop(timeout=2.0)

    def test_local_attendance_csv_succeeds_when_cloud_enqueue_fails(self):
        """Callback exceptions or SQLite outbox failures must never block CSV attendance recording."""
        def failing_enqueue(_event):
            raise RuntimeError("disk full in sync_queue.db")

        mgr = AttendanceManager(
            csv_path=self.csv_path,
            session_id="session_resilient",
            session_marker_path=self.marker_path,
            min_time_seconds=0.1,
            min_frames=2,
            max_frame_gap_seconds=0.25,
            on_attendance_recorded=failing_enqueue,
        )
        with self.assertLogs("attendance_manager", level="WARNING") as log_ctx:
            mgr.update_presence("Alice", current_time=1000.0)
            is_marked, status = mgr.update_presence("Alice", current_time=1000.1)

        self.assertTrue(is_marked)
        self.assertEqual(status, "Attendance Marked")
        self.assertTrue(any("Attendance sync enqueue callback failed" in m for m in log_ctx.output))
        self.assertFalse(any("Alice" in m for m in log_ctx.output))

        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["Date", "Name", "Time", "Duration", "Status", "Session_ID"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][1], "Alice")
        self.assertEqual(rows[1][5], "session_resilient")

        # Real sqlite3.OperationalError in outbox.enqueue via CloudSyncWorker.enqueue_event
        outbox = AttendanceSyncOutbox(db_path=self.db_path)
        worker = CloudSyncWorker(
            outbox=outbox,
            enabled=True,
            api_url="https://api.example.com",
            device_token="tok_sqlite_err",
        )
        csv_2 = os.path.join(self.test_dir, "attendance_2.csv")
        marker_2 = os.path.join(self.test_dir, ".sess_2.json")
        mgr2 = AttendanceManager(
            csv_path=csv_2,
            session_id="session_sqlite_err",
            session_marker_path=marker_2,
            min_time_seconds=0.1,
            min_frames=2,
            max_frame_gap_seconds=0.25,
            on_attendance_recorded=worker.enqueue_event,
        )
        with patch.object(outbox, "enqueue", side_effect=sqlite3.OperationalError("database is locked")):
            with self.assertLogs("cloud_sync", level="WARNING") as cs_logs:
                mgr2.update_presence("Bob", current_time=2000.0)
                ok2, status2 = mgr2.update_presence("Bob", current_time=2000.1)

        self.assertTrue(ok2)
        self.assertEqual(status2, "Attendance Marked")
        self.assertTrue(any("OperationalError" in m for m in cs_logs.output))
        self.assertFalse(any("Bob" in m for m in cs_logs.output))
        with open(csv_2, "r", newline="", encoding="utf-8") as f:
            self.assertEqual(len(list(csv.reader(f))), 2)

    def test_attendance_manager_records_and_enqueues_privacy_minimized_event(self):
        """Successful local attendance recording enqueues valid outbox record once (no duplicate on replay)."""
        outbox = AttendanceSyncOutbox(db_path=self.db_path)
        worker = CloudSyncWorker(
            outbox=outbox,
            enabled=True,
            api_url="https://api.example.com",
            device_token="tok_valid",
        )
        mgr = AttendanceManager(
            csv_path=self.csv_path,
            session_id="session_outbox_hook",
            session_marker_path=self.marker_path,
            min_time_seconds=0.1,
            min_frames=2,
            max_frame_gap_seconds=0.25,
            on_attendance_recorded=worker.enqueue_event,
        )
        mgr.update_presence("Raza Khan", current_time=1700000000.0)
        mgr.update_presence("Raza Khan", current_time=1700000000.1)
        # Subsequent detections in same session must not duplicate outbox enqueue
        mgr.update_presence("Raza Khan", current_time=1700000000.2)

        batch = outbox.get_pending_batch(batch_size=10, current_time=1800000000.0)
        self.assertEqual(len(batch), 1)
        payload = batch[0].payload
        self.assertEqual(payload["session_id"], "session_outbox_hook")
        self.assertEqual(payload["normalized_name"], "raza_khan")
        self.assertEqual(payload["student_name"], "Raza Khan")
        self.assertEqual(payload["status"], "Present")
        self.assertEqual(set(payload.keys()), {
            "event_id",
            "session_id",
            "student_id",
            "normalized_name",
            "student_name",
            "date",
            "time",
            "duration_seconds",
            "status",
        })


class TestCloudSyncRuntimeIntegration(_RuntimeTestBase):
    """Verify runtime wiring in attendance_yolo.main() preserves V1/V2 behavior and non-blocking sync."""

    def test_main_disabled_by_default_does_not_create_sync_queue_or_worker(self):
        """With default CLOUD_SYNC_ENABLED=False, main() never creates sync_queue.db or CloudSyncWorker."""
        queue_path = os.path.join(self.test_dir, "unused_sync_queue.db")
        with ExitStack() as stack:
            self._enter_runtime_patches(stack, session_id="sync_disabled_default", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_SYNC_ENABLED", False))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_SYNC_QUEUE_PATH", queue_path))
            mock_post = stack.enter_context(patch("cloud_sync.requests.post"))

            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertFalse(os.path.exists(queue_path))
        mock_post.assert_not_called()

    def test_main_enabled_enqueues_and_syncs_via_mocked_http_preserving_6col_csv(self):
        """When CLOUD_SYNC_ENABLED=True, main() marks CSV, enqueues to SQLite, and syncs asynchronously."""
        queue_path = os.path.join(self.test_dir, "runtime_sync_queue.db")
        synced_event = threading.Event()
        captured_payloads = []

        def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
            captured_payloads.append((url, json, headers, timeout, kwargs.get("allow_redirects")))
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "accepted": [ev["event_id"] for ev in (json or {}).get("events", [])],
                "duplicates": [],
            }
            synced_event.set()
            return resp

        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="sync_runtime_on", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 2))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_SYNC_ENABLED", True))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_API_URL", "https://cloud.example.com"))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_DEVICE_TOKEN", "dev_tok_runtime"))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_SYNC_QUEUE_PATH", queue_path))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_SYNC_INTERVAL_SECONDS", 0.2))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_SYNC_BATCH_SIZE", 10))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_SYNC_TIMEOUT_SECONDS", 5.0))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_SYNC_SHUTDOWN_TIMEOUT", 2.0))
            stack.enter_context(patch("cloud_sync.requests.post", side_effect=fake_post))

            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            det = self._make_mock_detection(yolo_id=1)

            def read_gen():
                for idx in range(4):
                    if idx > 0 and mocks["workers"]:
                        mocks["workers"][-1].wait_until_idle(timeout=2.0)
                    sim_clock[0] += 0.1
                    mocks["yolo"].track.return_value = det
                    if idx == 3:
                        synced_event.wait(timeout=2.0)
                        mocks["waitKey"].return_value = ord("q")
                    else:
                        mocks["waitKey"].return_value = 0
                    yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()
            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertTrue(os.path.exists(queue_path))
        self.assertGreaterEqual(len(captured_payloads), 1)
        url, body, headers, timeout, allow_redirects = captured_payloads[0]
        self.assertEqual(url, "https://cloud.example.com/api/v1/sync/attendance")
        self.assertEqual(headers["Authorization"], "Bearer dev_tok_runtime")
        self.assertEqual(timeout, 5.0)
        self.assertFalse(allow_redirects)
        self.assertEqual(body["events"][0]["normalized_name"], "alice")
        self.assertEqual(body["events"][0]["session_id"], "sync_runtime_on")

        # Verify 6-column CSV preserved identically
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["Date", "Name", "Time", "Duration", "Status", "Session_ID"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][1], "Alice")

        # Verify outbox persisted record as synced
        check_outbox = AttendanceSyncOutbox(db_path=queue_path)
        self.assertEqual(check_outbox.counts_by_status(), {"pending": 0, "synced": 1, "failed": 0})

    def test_main_continues_local_attendance_when_cloud_outbox_init_fails(self):
        """If sync_queue.db is corrupt or initialization fails, main() still starts camera and saves CSV."""
        corrupt_queue = os.path.join(self.test_dir, "corrupt_runtime.db")
        with open(corrupt_queue, "wb") as f:
            f.write(b"corrupt_non_sqlite_payload")

        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="sync_init_resilient", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 2))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_SYNC_ENABLED", True))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_API_URL", "https://cloud.example.com"))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_DEVICE_TOKEN", "dev_tok_secret"))
            stack.enter_context(patch.object(attendance_yolo.config, "CLOUD_SYNC_QUEUE_PATH", corrupt_queue))
            mock_post = stack.enter_context(patch("cloud_sync.requests.post"))

            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            det = self._make_mock_detection(yolo_id=1)

            def read_gen():
                for idx in range(4):
                    if idx > 0 and mocks["workers"]:
                        mocks["workers"][-1].wait_until_idle(timeout=2.0)
                    sim_clock[0] += 0.1
                    mocks["yolo"].track.return_value = det
                    mocks["waitKey"].return_value = ord("q") if idx == 3 else 0
                    yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()
            result = attendance_yolo.main()

        self.assertTrue(result)
        mock_post.assert_not_called()
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["Date", "Name", "Time", "Duration", "Status", "Session_ID"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][1], "Alice")


if __name__ == "__main__":
    unittest.main()
