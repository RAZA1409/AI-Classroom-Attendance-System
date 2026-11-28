-- AI Classroom Attendance System — Cloud PostgreSQL Schema (V2.3 Stage 2)
-- Privacy contract: Zero biometric images, crops, embeddings, or liveness
-- vectors are stored in PostgreSQL.
--
-- Identity prototype limitation:
-- Stage 1 edge sync identifies students by normalized folder name (`normalized_name`).
-- `student_code` is included (nullable) so globally unique roll numbers or
-- institutional student IDs can be introduced without breaking historical rows.

CREATE TABLE IF NOT EXISTS devices (
    id BIGSERIAL PRIMARY KEY,
    device_name TEXT NOT NULL UNIQUE CHECK (btrim(device_name) <> ''),
    token_hash TEXT NOT NULL UNIQUE CHECK (length(token_hash) = 64),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS teachers (
    id BIGSERIAL PRIMARY KEY,
    username TEXT NOT NULL UNIQUE CHECK (btrim(username) <> ''),
    password_hash TEXT NOT NULL CHECK (btrim(password_hash) <> ''),
    role TEXT NOT NULL DEFAULT 'teacher' CHECK (role IN ('teacher', 'admin')),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS students (
    id BIGSERIAL PRIMARY KEY,
    display_name TEXT NOT NULL CHECK (btrim(display_name) <> ''),
    normalized_name TEXT NOT NULL UNIQUE CHECK (btrim(normalized_name) <> ''),
    student_code TEXT UNIQUE CHECK (student_code IS NULL OR btrim(student_code) <> ''),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS attendance_sessions (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL UNIQUE CHECK (btrim(session_id) <> ''),
    device_id BIGINT REFERENCES devices(id) ON DELETE RESTRICT,
    class_name TEXT NOT NULL DEFAULT 'General' CHECK (btrim(class_name) <> ''),
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ended_at TIMESTAMPTZ CHECK (ended_at IS NULL OR ended_at >= started_at),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'closed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS attendance_records (
    id BIGSERIAL PRIMARY KEY,
    event_id TEXT NOT NULL UNIQUE CHECK (btrim(event_id) <> ''),
    session_id BIGINT NOT NULL REFERENCES attendance_sessions(id) ON DELETE RESTRICT,
    student_id BIGINT NOT NULL REFERENCES students(id) ON DELETE RESTRICT,
    attendance_date DATE NOT NULL,
    attendance_time TIME NOT NULL,
    duration INTEGER NOT NULL CHECK (duration >= 0),
    status TEXT NOT NULL DEFAULT 'Present' CHECK (status IN ('Present', 'Late', 'Excused', 'Absent')),
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    synced_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_by BIGINT REFERENCES teachers(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_attendance_records_session_student UNIQUE (session_id, student_id)
);

CREATE INDEX IF NOT EXISTS idx_devices_active
    ON devices (active);

CREATE INDEX IF NOT EXISTS idx_attendance_sessions_started_at
    ON attendance_sessions (started_at DESC);

CREATE INDEX IF NOT EXISTS idx_attendance_sessions_device_status
    ON attendance_sessions (device_id, status);

CREATE INDEX IF NOT EXISTS idx_attendance_records_date
    ON attendance_records (attendance_date DESC);

CREATE INDEX IF NOT EXISTS idx_attendance_records_session_id
    ON attendance_records (session_id);

CREATE INDEX IF NOT EXISTS idx_attendance_records_student_date
    ON attendance_records (student_id, attendance_date DESC);
