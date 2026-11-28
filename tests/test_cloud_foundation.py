"""
Focused Unit & Integration-Contract Tests for V2.3 Stage 2 (Cloud Foundation)
=============================================================================
Covers:
- PostgreSQL DDL schema parsing, relational constraints (FK, UNIQUE, CHECK),
  idempotency, and Stage 1 payload schema compatibility (simulated cleanly via
  SQLite relational translation since no live PostgreSQL server is installed locally).
- Database URL / SSL enforcement, transaction commit/rollback/close lifecycle,
  and sanitized error/repr handling with mocked psycopg 3 connections.
- Device ingest token generation, SHA-256 hashing, constant-time auth, inactive
  device rejection, metadata-only listing, and scope isolation from teachers.
- Teacher password hashing (`scrypt` / `argon2id`), verification, inactive rejection,
  and credential-free `TeacherRecord` returns.
- Administrative CLI (`init-db`, `create-device`, `create-teacher`, `list-devices`)
  confirmation, zero-secret-leak output, and non-destructive command surface.
- Strict dependency isolation in `cloud/requirements.txt` (zero ML libs).
"""

import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import io
import os
import re
import sqlite3
import sys
import unittest
from unittest.mock import MagicMock, patch

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cloud import auth as cloud_auth
from cloud import cli as cloud_cli
from cloud import db as cloud_db
from cloud_sync import build_attendance_event


class _FakeCursor:
    def __init__(self, row=None, rows=None):
        self._row = row
        self._rows = list(rows or [])

    def fetchone(self):
        return self._row

    def fetchall(self):
        return list(self._rows)


class _InMemoryCloudPostgresDouble:
    """
    Lightweight query-routing double supporting `%s` parameterized SQL emitted by
    `cloud.db`, `cloud.auth`, and `cloud.cli` with explicit transaction tracking.
    """

    def __init__(self):
        self.devices = []
        self.teachers = []
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self.executed_queries = []
        self._next_dev_id = 1
        self._next_teacher_id = 1

    def execute(self, sql: str, params=()):
        norm_sql = " ".join(str(sql).split())
        self.executed_queries.append((norm_sql, tuple(params) if params is not None else ()))

        # Reject unparameterized raw string interpolation checks cleanly in tests
        if norm_sql.startswith("CREATE TABLE") or norm_sql.startswith("CREATE INDEX"):
            return _FakeCursor()

        if norm_sql.startswith("INSERT INTO devices"):
            name, token_hash = params
            if any(d["device_name"] == name or d["token_hash"] == token_hash for d in self.devices):
                raise RuntimeError("unique constraint violation")
            row = {
                "id": self._next_dev_id,
                "device_name": name,
                "token_hash": token_hash,
                "active": True,
                "created_at": datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc),
                "last_seen_at": None,
            }
            self._next_dev_id += 1
            self.devices.append(row)
            return _FakeCursor(row={k: v for k, v in row.items() if k != "token_hash"})

        if norm_sql.startswith("SELECT id, device_name, token_hash, active, created_at, last_seen_at FROM devices"):
            token_hash = params[0]
            match = next((dict(d) for d in self.devices if d["token_hash"] == token_hash), None)
            return _FakeCursor(row=match)

        if norm_sql.startswith("UPDATE devices SET last_seen_at = NOW() WHERE id = %s"):
            dev_id = params[0]
            for d in self.devices:
                if d["id"] == dev_id:
                    d["last_seen_at"] = datetime(2026, 11, 28, 12, 5, tzinfo=timezone.utc)
                    return _FakeCursor(row={"last_seen_at": d["last_seen_at"]})
            return _FakeCursor(row=None)

        if norm_sql.startswith("SELECT id, device_name, active, created_at, last_seen_at FROM devices"):
            rows = [
                {k: v for k, v in d.items() if k != "token_hash"}
                for d in sorted(self.devices, key=lambda x: x["id"])
            ]
            return _FakeCursor(rows=rows)

        if norm_sql.startswith("INSERT INTO teachers"):
            username, password_hash, role = params
            if any(t["username"] == username for t in self.teachers):
                raise RuntimeError("unique constraint violation")
            row = {
                "id": self._next_teacher_id,
                "username": username,
                "password_hash": password_hash,
                "role": role,
                "active": True,
                "created_at": datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc),
            }
            self._next_teacher_id += 1
            self.teachers.append(row)
            return _FakeCursor(row={k: v for k, v in row.items() if k != "password_hash"})

        if norm_sql.startswith("SELECT id, username, password_hash, role, active, created_at FROM teachers"):
            username = params[0]
            match = next((dict(t) for t in self.teachers if t["username"] == username), None)
            return _FakeCursor(row=match)

        if norm_sql.startswith("SELECT id, username, role, active, created_at FROM teachers WHERE id = %s"):
            tid = params[0]
            match = next(
                ({k: v for k, v in t.items() if k != "password_hash"} for t in self.teachers if t["id"] == tid),
                None,
            )
            return _FakeCursor(row=match)

        raise AssertionError(f"Unexpected SQL in test double: {norm_sql}")

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def _translate_pg_schema_to_sqlite(pg_sql: str) -> str:
    """Translate `cloud/schema.sql` PostgreSQL DDL types to SQLite strictly for local constraint verification."""
    sql = pg_sql
    sql = sql.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
    sql = sql.replace("BIGINT", "INTEGER")
    sql = sql.replace("TIMESTAMPTZ", "TEXT")
    sql = sql.replace("BOOLEAN", "INTEGER")
    sql = sql.replace("DEFAULT TRUE", "DEFAULT 1")
    sql = sql.replace("DEFAULT NOW()", "DEFAULT CURRENT_TIMESTAMP")
    sql = re.sub(r"btrim\(([^)]+)\)", r"trim(\1)", sql)
    return sql


class TestCloudSchemaAndCompatibility(unittest.TestCase):
    """Verify PostgreSQL DDL schema structure, relational constraints, and Stage 1 payload compatibility."""

    def test_schema_sql_contains_expected_tables_constraints_and_indexes(self):
        sql_text = cloud_db.load_schema_sql()
        statements = cloud_db.split_sql_statements(sql_text)
        # 5 CREATE TABLE + 6 CREATE INDEX (redundant idx_students_normalized_name removed)
        self.assertEqual(len(statements), 11)
        for table in ("devices", "teachers", "students", "attendance_sessions", "attendance_records"):
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {table}", sql_text)
        self.assertIn("normalized_name TEXT NOT NULL UNIQUE", sql_text)
        self.assertNotIn("idx_students_normalized_name", sql_text)
        self.assertIn("CONSTRAINT uq_attendance_records_session_student UNIQUE (session_id, student_id)", sql_text)
        self.assertIn("ON DELETE RESTRICT", sql_text)
        # Privacy check: executable SQL DDL statements must not define biometric columns
        lowered_ddl = "\n".join(statements).lower()
        for forbidden in ("embedding", "face_crop", "image_path", "photo"):
            self.assertNotIn(forbidden, lowered_ddl)

    def test_relational_constraints_idempotency_and_stage1_payload_mapping(self):
        """
        Execute translated DDL on SQLite with FK enforcement to verify schema constraints,
        nullable roll-number readiness, and clean ingestion mapping of Stage 1 events.
        """
        sqlite_ddl = _translate_pg_schema_to_sqlite(cloud_db.load_schema_sql())
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            for stmt in cloud_db.split_sql_statements(sqlite_ddl):
                conn.execute(stmt)

            # Register device & student (student_code NULL -> no invented roll numbers)
            tok_hash = cloud_auth.hash_device_token(cloud_auth.generate_device_token())
            conn.execute("INSERT INTO devices (device_name, token_hash) VALUES (?, ?)", ("room_101", tok_hash))
            conn.execute("INSERT INTO attendance_sessions (session_id, device_id, class_name) VALUES (?, ?, ?)", ("session_20261128_090000", 1, "CS101"))

            # Two unrelated students with NULL student_code must BOTH succeed (SQL standard allows multiple NULLs in UNIQUE)
            conn.execute(
                "INSERT INTO students (display_name, normalized_name, student_code) VALUES (?, ?, ?)",
                ("Raza Khan", "raza_khan", None),
            )
            conn.execute(
                "INSERT INTO students (display_name, normalized_name, student_code) VALUES (?, ?, ?)",
                ("Alice Smith", "alice_smith", None),
            )

            # Map Stage 1 outgoing payload directly to attendance_records
            stage1_event = build_attendance_event(
                session_id="session_20261128_090000",
                student_name="Raza Khan",
                date_str="2026-11-28",
                time_str="09:05:10",
                duration_seconds=8,
                status="Present",
            )
            self.assertEqual(stage1_event["normalized_name"], "raza_khan")
            self.assertIsNone(stage1_event["student_id"])

            conn.execute(
                """
                INSERT INTO attendance_records (
                    event_id, session_id, student_id, attendance_date, attendance_time, duration, status
                ) VALUES (?, 1, 1, ?, ?, ?, ?)
                ON CONFLICT (event_id) DO NOTHING
                """,
                (
                    stage1_event["event_id"],
                    stage1_event["date"],
                    stage1_event["time"],
                    stage1_event["duration_seconds"],
                    stage1_event["status"],
                ),
            )
            # Idempotent duplicate event_id replay inserts 0 extra rows
            conn.execute(
                """
                INSERT INTO attendance_records (
                    event_id, session_id, student_id, attendance_date, attendance_time, duration, status
                ) VALUES (?, 1, 1, ?, ?, ?, ?)
                ON CONFLICT (event_id) DO NOTHING
                """,
                (
                    stage1_event["event_id"],
                    stage1_event["date"],
                    stage1_event["time"],
                    stage1_event["duration_seconds"],
                    stage1_event["status"],
                ),
            )
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM attendance_records").fetchone()[0], 1)

            # Composite unique constraint blocks duplicate student in same session even with different event_id
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO attendance_records (
                        event_id, session_id, student_id, attendance_date, attendance_time, duration, status
                    ) VALUES (?, 1, 1, ?, ?, ?, ?)
                    """,
                    ("different_event_id", "2026-11-28", "09:06:00", 9, "Present"),
                )

            # Foreign key check rejects unknown student_id
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO attendance_records (
                        event_id, session_id, student_id, attendance_date, attendance_time, duration, status
                    ) VALUES ('evt_bad_fk', 1, 999, '2026-11-28', '09:06:00', 6, 'Present')
                    """
                )

            # CHECK constraints enforce non-negative duration and valid status
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO attendance_records (
                        event_id, session_id, student_id, attendance_date, attendance_time, duration, status
                    ) VALUES ('evt_neg_dur', 1, 2, '2026-11-28', '09:06:00', -1, 'Present')
                    """
                )
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO attendance_records (
                        event_id, session_id, student_id, attendance_date, attendance_time, duration, status
                    ) VALUES ('evt_bad_stat', 1, 2, '2026-11-28', '09:06:00', 5, 'Spoof')
                    """
                )
        finally:
            conn.close()


class TestCloudDatabaseLayer(unittest.TestCase):
    """Verify database URL/SSL validation, transaction lifecycle, and secret redaction."""

    def test_database_url_validation_and_ssl_enforcement(self):
        secret_pw = "SuperSecretPgPass999"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CLOUD_DATABASE_URL", None)
            os.environ.pop("DATABASE_URL", None)
            with self.assertRaises(cloud_db.DatabaseConfigurationError):
                cloud_db.load_database_config()

        for bad_url in (
            "sqlite:///local.db",
            "mysql://user:pass@remote.db/att",
            f"postgresql://user:{secret_pw}@db.neon.tech/att?sslmode=disable",
            f"postgresql://user:{secret_pw}@db.neon.tech/att?sslmode=allow",
            f"postgresql://user:{secret_pw}@db.neon.tech/att?sslmode=prefer",
        ):
            with self.assertRaises(cloud_db.DatabaseConfigurationError) as ctx:
                cloud_db.load_database_config(explicit_url=bad_url)
            self.assertNotIn(secret_pw, str(ctx.exception))

        # Remote host without explicit sslmode enforces sslmode='require' & repr hides secret
        cfg_remote = cloud_db.load_database_config(
            explicit_url=f"postgresql://admin:{secret_pw}@ep-demo.neon.tech/attendance"
        )
        self.assertEqual(cfg_remote.sslmode, "require")
        self.assertEqual(cfg_remote.host, "ep-demo.neon.tech")
        self.assertNotIn(secret_pw, repr(cfg_remote))

        cfg_verify = cloud_db.load_database_config(
            explicit_url=f"postgres://admin:{secret_pw}@db.example.com/attendance?sslmode=verify-full"
        )
        self.assertEqual(cfg_verify.sslmode, "verify-full")

        # Localhost allowed for dev + connect_timeout clamped >= 1 for both env and explicit args
        cfg_local = cloud_db.load_database_config(
            explicit_url=f"postgresql://postgres:{secret_pw}@localhost:5432/attendance",
            connect_timeout=0,
        )
        self.assertEqual(cfg_local.sslmode, "prefer")
        self.assertEqual(cfg_local.connect_timeout, 1)

        cfg_neg = cloud_db.load_database_config(
            explicit_url=f"postgresql://postgres:{secret_pw}@localhost:5432/attendance",
            connect_timeout=-5,
        )
        self.assertEqual(cfg_neg.connect_timeout, 1)

        with patch.dict(os.environ, {"CLOUD_DB_CONNECT_TIMEOUT": "0"}, clear=False):
            cfg_env = cloud_db.load_database_config(
                explicit_url=f"postgresql://postgres:{secret_pw}@localhost:5432/attendance"
            )
            self.assertEqual(cfg_env.connect_timeout, 1)

    def test_managed_connection_commit_rollback_close_and_sanitized_failure(self):
        fake_conn = _InMemoryCloudPostgresDouble()
        mock_psycopg = MagicMock()
        mock_psycopg.connect.return_value = fake_conn
        secret_pw = "HiddenDbSecret_42"
        dsn = f"postgresql://att:{secret_pw}@ep-test.neon.tech/att"

        with patch.object(cloud_db, "psycopg", mock_psycopg), patch.object(cloud_db, "dict_row", object()):
            # Normal exit commits and closes
            with cloud_db.managed_connection(explicit_url=dsn) as conn:
                self.assertIs(conn, fake_conn)
                cloud_db.init_schema(conn)
            self.assertTrue(fake_conn.committed)
            self.assertFalse(fake_conn.rolled_back)
            self.assertTrue(fake_conn.closed)
            self.assertEqual(len(fake_conn.executed_queries), 11)
            self.assertEqual(mock_psycopg.connect.call_args.kwargs["sslmode"], "require")

            # Error inside managed_connection rolls back, does NOT commit, and closes
            fake_conn_err = _InMemoryCloudPostgresDouble()
            mock_psycopg.connect.return_value = fake_conn_err
            with self.assertRaises(RuntimeError):
                with cloud_db.managed_connection(explicit_url=dsn):
                    raise RuntimeError("simulated mid-transaction failure")
            self.assertFalse(fake_conn_err.committed)
            self.assertTrue(fake_conn_err.rolled_back)
            self.assertTrue(fake_conn_err.closed)

            # Connection error never leaks password/DSN in logs or raised exception
            mock_psycopg.connect.side_effect = ConnectionError(f"failed connecting to {dsn}")
            with self.assertLogs("cloud.db", level="ERROR") as log_ctx:
                with self.assertRaises(cloud_db.DatabaseOperationError) as op_err:
                    cloud_db.get_connection(explicit_url=dsn)
            self.assertNotIn(secret_pw, str(op_err.exception))
            self.assertFalse(any(secret_pw in msg for msg in log_ctx.output))

    def test_init_schema_mid_execution_failure_triggers_rollback_and_closes(self):
        """Failure partway through init_schema rolls back and closes the connection cleanly."""

        class _FailingMidSchemaConn(_InMemoryCloudPostgresDouble):
            def execute(self, sql: str, params=()):
                if len(self.executed_queries) >= 2:
                    raise RuntimeError("simulated DDL error on statement 3")
                return super().execute(sql, params)

        failing_conn = _FailingMidSchemaConn()
        mock_psycopg = MagicMock()
        mock_psycopg.connect.return_value = failing_conn
        dsn = "postgresql://att:SecretPass@ep-test.neon.tech/att"

        with patch.object(cloud_db, "psycopg", mock_psycopg), patch.object(cloud_db, "dict_row", object()):
            with self.assertRaises(RuntimeError):
                with cloud_db.managed_connection(explicit_url=dsn) as conn:
                    cloud_db.init_schema(conn)

        self.assertEqual(len(failing_conn.executed_queries), 2)
        self.assertFalse(failing_conn.committed)
        self.assertTrue(failing_conn.rolled_back)
        self.assertTrue(failing_conn.closed)


class TestCloudAuthentication(unittest.TestCase):
    """Verify isolated device ingest auth and teacher password auth."""

    def setUp(self):
        self.db = _InMemoryCloudPostgresDouble()

    def test_device_token_registration_verification_inactive_and_metadata_only_list(self):
        with self.assertLogs("cloud.auth", level="INFO") as log_ctx:
            dev, token = cloud_auth.register_device(self.db, "room_101_cam1")

        self.assertTrue(token.startswith("attdev_"))
        self.assertGreaterEqual(len(token), 40)
        self.assertEqual(dev.scope, "ingest")
        self.assertFalse(hasattr(dev, "token_hash"))
        self.assertFalse(hasattr(dev, "plaintext_token"))

        # Plaintext token must NOT be stored or logged
        stored = self.db.devices[0]
        self.assertNotEqual(stored["token_hash"], token)
        self.assertEqual(len(stored["token_hash"]), 64)
        self.assertFalse(any(token in m or stored["token_hash"] in m for m in log_ctx.output))

        # Parameterized query check
        insert_sql, insert_params = self.db.executed_queries[0]
        self.assertIn("%s", insert_sql)
        self.assertNotIn(token, insert_sql)
        self.assertEqual(insert_params, ("room_101_cam1", stored["token_hash"]))

        # Valid authentication updates last_seen_at
        authed = cloud_auth.authenticate_device(self.db, token)
        self.assertIsNotNone(authed)
        self.assertEqual(authed.device_name, "room_101_cam1")
        self.assertIsNotNone(authed.last_seen_at)
        self.assertIs(cloud_auth.require_device_ingest_scope(authed), authed)

        # Invalid/empty tokens rejected cleanly
        self.assertIsNone(cloud_auth.authenticate_device(self.db, token + "_tampered"))
        self.assertIsNone(cloud_auth.authenticate_device(self.db, "   "))

        # Inactive device rejected even with valid token
        self.db.devices[0]["active"] = False
        self.assertIsNone(cloud_auth.authenticate_device(self.db, token))

        # list_devices SQL never queries token_hash and returned records omit secrets
        self.db.devices[0]["active"] = True
        listed = cloud_auth.list_devices(self.db)
        self.assertEqual(len(listed), 1)
        list_sql, _ = self.db.executed_queries[-1]
        self.assertNotIn("token_hash", list_sql)
        self.assertFalse(hasattr(listed[0], "token_hash"))

        # Device credential CANNOT pass teacher scope guard
        with self.assertRaises(PermissionError):
            cloud_auth.require_teacher_scope(authed)

    def test_teacher_password_hashing_auth_inactive_and_scope_isolation(self):
        pw = "Classroom_Pass_2026!"
        h1 = cloud_auth.hash_password(pw)
        h2 = cloud_auth.hash_password(pw)
        self.assertNotEqual(h1, pw)
        self.assertNotEqual(h1, h2)  # random per-password salt
        self.assertTrue(h1.startswith(("scrypt$", "$argon2")))
        self.assertTrue(cloud_auth.verify_password(pw, h1))
        self.assertFalse(cloud_auth.verify_password("WrongPass_2026!", h1))
        self.assertFalse(cloud_auth.verify_password("", h1))
        self.assertFalse(cloud_auth.verify_password(pw, "malformed$hash"))

        # Weak/empty passwords rejected
        for bad_pw in ("", "   ", "short"):
            with self.assertRaises(ValueError):
                cloud_auth.hash_password(bad_pw)

        teacher = cloud_auth.create_teacher(self.db, "prof_sharma", pw, role="teacher")
        self.assertEqual(teacher.username, "prof_sharma")
        self.assertEqual(teacher.scope, "teacher")
        self.assertFalse(hasattr(teacher, "password_hash"))
        self.assertNotEqual(self.db.teachers[0]["password_hash"], pw)

        # Auth succeeds for valid user/password, returns credential-free TeacherRecord
        authed = cloud_auth.authenticate_teacher(self.db, "prof_sharma", pw)
        self.assertIsNotNone(authed)
        self.assertFalse(hasattr(authed, "password_hash"))
        self.assertIs(cloud_auth.require_teacher_scope(authed), authed)

        # Teacher credentials cannot pass device ingest guard
        with self.assertRaises(PermissionError):
            cloud_auth.require_device_ingest_scope(authed)

        # Wrong password & unknown user rejected
        self.assertIsNone(cloud_auth.authenticate_teacher(self.db, "prof_sharma", "BadPassword!"))
        self.assertIsNone(cloud_auth.authenticate_teacher(self.db, "nobody", pw))

        # Inactive teacher rejected even with correct password
        self.db.teachers[0]["active"] = False
        self.assertIsNone(cloud_auth.authenticate_teacher(self.db, "prof_sharma", pw))

    def test_authenticate_teacher_runs_dummy_verification_on_missing_user(self):
        """Nonexistent-user auth runs verify_password once against precomputed _DUMMY_PASSWORD_HASH."""
        with patch.object(
            cloud_auth, "verify_password", wraps=cloud_auth.verify_password
        ) as mock_verify, patch.object(cloud_auth, "hash_password") as mock_hash:
            res = cloud_auth.authenticate_teacher(self.db, "nonexistent_prof", "SomeAttemptedPass1!")

        self.assertIsNone(res)
        mock_hash.assert_not_called()
        mock_verify.assert_called_once_with("SomeAttemptedPass1!", cloud_auth._DUMMY_PASSWORD_HASH)

    def test_verify_password_scrypt_bounds_and_malformed_hashes(self):
        """Excessive r/p/memory/digest lengths and malformed scrypt strings fail closed before KDF."""
        valid_salt = base64.b64encode(b"0123456789abcdef").decode("ascii")
        valid_digest = base64.b64encode(b"x" * 32).decode("ascii")
        oversized_digest = base64.b64encode(b"x" * 129).decode("ascii")
        empty_b64 = ""

        crafted_invalid_hashes = [
            f"scrypt$16384$65$1${valid_salt}${valid_digest}",      # r > 64
            f"scrypt$16384$8$17${valid_salt}${valid_digest}",       # p > 16
            f"scrypt$131072$8$1${valid_salt}${valid_digest}",       # 128 * N * r > 64 MiB
            f"scrypt$16384$8$1${valid_salt}${oversized_digest}",    # digest > 128 bytes
            f"scrypt$16384$8$1${valid_salt}${empty_b64}",           # empty digest
            f"scrypt$16384$8$1${empty_b64}${valid_digest}",         # empty salt
            f"scrypt$12345$8$1${valid_salt}${valid_digest}",        # non-power-of-two N
            f"scrypt$notanint$8$1${valid_salt}${valid_digest}",     # malformed integer
            "scrypt$16384$8$1$!!!notbase64!!!$abc=",                # invalid base64
            "scrypt$only$two$parts",
        ]

        with patch("cloud.auth.hashlib.scrypt") as mock_scrypt:
            for bad_hash in crafted_invalid_hashes:
                self.assertFalse(cloud_auth.verify_password("AnyPassword123!", bad_hash))
            mock_scrypt.assert_not_called()

    def test_argon2id_hashing_verification_and_error_handling(self):
        """Mocked argon2-cffi exercises Argon2id hashing, match, mismatch, and malformed errors."""
        class _FakeMismatchError(Exception):
            pass

        class _FakeInvalidHashError(Exception):
            pass

        class _FakeArgon2Type:
            ID = "ARGON2ID"

        seen_types = []

        class _FakeArgon2Hasher:
            def __init__(self, type=None):
                seen_types.append(type)

            def hash(self, pw: str) -> str:
                return f"$argon2id$v=19$m=65536,t=3,p=4$fixedsalt${pw[::-1]}"

            def verify(self, stored: str, pw: str) -> bool:
                if stored == "$argon2id$malformed":
                    raise _FakeInvalidHashError("invalid hash")
                if stored != self.hash(pw):
                    raise _FakeMismatchError("wrong password")
                return True

        with patch.object(cloud_auth, "_Argon2PasswordHasher", _FakeArgon2Hasher), patch.object(
            cloud_auth, "_Argon2Type", _FakeArgon2Type
        ), patch.object(cloud_auth, "_Argon2Mismatch", _FakeMismatchError), patch.object(
            cloud_auth, "_Argon2InvalidHash", _FakeInvalidHashError
        ):
            self.assertEqual(cloud_auth.active_password_hasher_name(), "argon2id")
            argon_hash = cloud_auth.hash_password("ValidArgonPass1!")
            self.assertTrue(argon_hash.startswith("$argon2id$"))
            self.assertIn("ARGON2ID", seen_types)
            self.assertTrue(cloud_auth.verify_password("ValidArgonPass1!", argon_hash))
            self.assertFalse(cloud_auth.verify_password("WrongArgonPass!", argon_hash))
            self.assertFalse(cloud_auth.verify_password("ValidArgonPass1!", "$argon2id$malformed"))

        # Without argon2-cffi available, verifying an $argon2id$ hash fails closed cleanly
        with patch.object(cloud_auth, "_Argon2PasswordHasher", None):
            with self.assertLogs("cloud.auth", level="ERROR"):
                self.assertFalse(cloud_auth.verify_password("ValidArgonPass1!", "$argon2id$v=19$fake"))

    def test_sql_parameterization_prevents_sql_injection(self):
        """SQLi payloads stay inside bound parameters and never alter SQL query templates."""
        sqli_with_spaces = "a' OR '1'='1"
        sqli_compact = "a'OR'1'='1--"
        sqli_device = "cam'; DROP TABLE devices; --"
        pw = "SafeStrongPass!2026"

        # Register normal user first so failed SQLi login proves no auth bypass occurs
        cloud_auth.create_teacher(self.db, "real_teacher", pw)
        self.assertIsNone(cloud_auth.authenticate_teacher(self.db, sqli_with_spaces, pw))

        # create_teacher strictly rejects whitespace-containing payloads before SQL
        with self.assertRaises(ValueError):
            cloud_auth.create_teacher(self.db, sqli_with_spaces, pw)

        # Space-free SQLi username in create_teacher/authenticate_teacher and SQLi device name in register_device
        created = cloud_auth.create_teacher(self.db, sqli_compact, pw)
        self.assertEqual(created.username, sqli_compact)
        authed_sqli_user = cloud_auth.authenticate_teacher(self.db, sqli_compact, pw)
        self.assertIsNotNone(authed_sqli_user)
        dev, _ = cloud_auth.register_device(self.db, sqli_device)
        self.assertEqual(dev.device_name, sqli_device)

        for norm_sql, _params in self.db.executed_queries:
            self.assertNotIn(sqli_with_spaces, norm_sql)
            self.assertNotIn(sqli_compact, norm_sql)
            self.assertNotIn("DROP TABLE", norm_sql)
            if "teachers" in norm_sql and ("INSERT" in norm_sql or "WHERE username" in norm_sql):
                self.assertIn("%s", norm_sql)
            if "devices" in norm_sql and "INSERT" in norm_sql:
                self.assertIn("%s", norm_sql)

        bound_values = [p for _, params in self.db.executed_queries for p in params]
        self.assertIn(sqli_with_spaces, bound_values)
        self.assertIn(sqli_compact, bound_values)
        self.assertIn(sqli_device, bound_values)


class TestCloudCLI(unittest.TestCase):
    """Verify administrative CLI confirmation, non-destructive surface, and secret safety."""

    def setUp(self):
        self.db = _InMemoryCloudPostgresDouble()

    @contextmanager
    def _mock_managed_connection(self):
        yield self.db

    def test_cli_commands_and_sensitive_output_protection(self):
        # Destructive reset command must not exist
        stderr_buf = io.StringIO()
        with patch("sys.stderr", stderr_buf):
            with self.assertRaises(SystemExit) as sys_err:
                cloud_cli.run_cli(["reset-db"])
            self.assertNotEqual(sys_err.exception.code, 0)

        with patch.object(cloud_cli, "managed_connection", side_effect=lambda: self._mock_managed_connection()):
            # 1. init-db declines without confirmation
            out_abort = io.StringIO()
            with patch("sys.stdout", out_abort):
                rc_abort = cloud_cli.run_cli(["init-db"], input_fn=lambda _p: "n")
            self.assertEqual(rc_abort, 1)
            self.assertIn("Aborted", out_abort.getvalue())

            # 2. init-db succeeds with --yes
            out_init = io.StringIO()
            with patch("sys.stdout", out_init):
                rc_init = cloud_cli.run_cli(["init-db", "--yes"])
            self.assertEqual(rc_init, 0)
            self.assertIn("11 statements executed", out_init.getvalue())

            # 3. create-device prints token once, never token_hash
            out_dev = io.StringIO()
            with patch("sys.stdout", out_dev):
                rc_dev = cloud_cli.run_cli(["create-device", "--name", "lab_cam_2", "--yes"])
            self.assertEqual(rc_dev, 0)
            dev_text = out_dev.getvalue()
            stored_hash = self.db.devices[0]["token_hash"]
            self.assertIn("attdev_", dev_text)
            self.assertNotIn(stored_hash, dev_text)

            # 4. list-devices prints metadata only (no plaintext token or token_hash)
            out_list = io.StringIO()
            with patch("sys.stdout", out_list):
                rc_list = cloud_cli.run_cli(["list-devices"])
            self.assertEqual(rc_list, 0)
            list_text = out_list.getvalue()
            self.assertIn("lab_cam_2", list_text)
            self.assertNotIn("attdev_", list_text)
            self.assertNotIn(stored_hash, list_text)

            # 5. create-teacher via --password-env never prints password or hash
            teacher_pw = "TeacherCliPass!2026"
            out_teach = io.StringIO()
            with patch.dict(os.environ, {"TEST_TEACHER_PW": teacher_pw}), patch("sys.stdout", out_teach):
                rc_teach = cloud_cli.run_cli(
                    ["create-teacher", "--username", "teacher_one", "--password-env", "TEST_TEACHER_PW", "--yes"]
                )
            self.assertEqual(rc_teach, 0)
            teach_text = out_teach.getvalue()
            self.assertIn("teacher_one", teach_text)
            self.assertNotIn(teacher_pw, teach_text)
            self.assertNotIn(self.db.teachers[0]["password_hash"], teach_text)

            # Mismatched interactive getpass exits non-zero safely
            err_mismatch = io.StringIO()
            pw_inputs = iter(["StrongPass1!", "DifferentPass2!"])
            with patch("sys.stderr", err_mismatch):
                rc_bad_pw = cloud_cli.run_cli(
                    ["create-teacher", "--username", "teacher_two", "--yes"],
                    getpass_fn=lambda _p: next(pw_inputs),
                )
            self.assertEqual(rc_bad_pw, 1)
            self.assertIn("do not match", err_mismatch.getvalue())

        # Missing DATABASE_URL / CLOUD_DATABASE_URL returns clean error without tracebacks
        err_no_dsn = io.StringIO()
        with patch.dict(os.environ, {}, clear=False), patch("sys.stderr", err_no_dsn):
            os.environ.pop("CLOUD_DATABASE_URL", None)
            os.environ.pop("DATABASE_URL", None)
            rc_no_dsn = cloud_cli.run_cli(["list-devices"])
        self.assertEqual(rc_no_dsn, 1)
        self.assertIn("Missing PostgreSQL connection URL", err_no_dsn.getvalue())

        # With valid DSN when psycopg is absent, CLI prints clean dependency guidance without DSN leak
        err_no_pg = io.StringIO()
        secret_pg = "SecretPgUrlPass_321"
        with patch.dict(
            os.environ,
            {"CLOUD_DATABASE_URL": f"postgresql://user:{secret_pg}@ep-test.neon.tech/att"},
            clear=False,
        ), patch.object(cloud_db, "psycopg", None), patch("sys.stderr", err_no_pg):
            rc_no_pg = cloud_cli.run_cli(["list-devices"])
        self.assertEqual(rc_no_pg, 1)
        self.assertIn("psycopg 3 is not installed", err_no_pg.getvalue())
        self.assertNotIn(secret_pg, err_no_pg.getvalue())


class TestCloudIsolation(unittest.TestCase):
    """Ensure cloud backend dependencies remain decoupled from desktop ML libraries."""

    def test_cloud_requirements_exclude_ml_dependencies(self):
        req_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "cloud", "requirements.txt")
        )
        with open(req_path, "r", encoding="utf-8") as f:
            lines = [
                line.strip().lower()
                for line in f
                if line.strip() and not line.strip().startswith("#")
            ]
        joined = "\n".join(lines)
        for required in ("psycopg", "flask", "gunicorn", "argon2-cffi"):
            self.assertIn(required, joined)
        for disallowed_ml in ("torch", "tensorflow", "ultralytics", "deepface", "opencv"):
            self.assertNotIn(disallowed_ml, joined)


if __name__ == "__main__":
    unittest.main()
