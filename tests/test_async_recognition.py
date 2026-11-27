"""
Unit & Integration Tests for Version 2 Asynchronous Face Recognition
==================================================================
Covers:
- Non-blocking camera and YOLO tracking loop during slow recognition inference.
- Single worker guarantee, active in-flight deduplication, and per-track
  latest-job coalescing.
- Bounded pending queue capacity and expired-track job discarding.
- Stale result filtering and recycled YOLO tracker ID protection.
- Worker error isolation without crashing the camera loop.
- Non-deadlocking shutdown where camera release and window cleanup never wait
  for blocked inference.
- Preservation of eligibility, gap policy, deduplication, unknown-person, and
  6-column CSV schema behavior.
"""

import csv
import os
import sys
import threading
import time
import unittest
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np

# Ensure project root is in Python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import attendance_yolo
from attendance_yolo import RecognitionWorker, apply_recognition_result
from attendance_manager import AttendanceManager
from config import SystemConfig
from tests.test_runtime_stability import _RuntimeTestBase


class TestRecognitionWorkerUnit(unittest.TestCase):
    """Focused unit tests for RecognitionWorker concurrency, coalescing, and bounds."""

    def _make_crop(self, value: int) -> np.ndarray:
        return np.full((60, 60, 3), value, dtype=np.uint8)

    def test_prevents_redundant_in_flight_and_coalesces_latest_pending_job(self):
        """
        While person_id=1 is actively being processed, redundant submissions for person_id=1
        are rejected; meanwhile, repeated submissions for queued person_id=2 coalesce into
        one pending slot carrying the latest crop, processed fairly in FIFO track order.
        """
        started_pid1 = threading.Event()
        release_pid1 = threading.Event()
        processed = []

        def fake_recognize(face_or_crop, database, detector_backend, threshold):
            pixel_val = int(face_or_crop[0, 0, 0])
            processed.append(pixel_val)
            if pixel_val == 10:
                started_pid1.set()
                release_pid1.wait(timeout=2.0)
            return f"Student_{pixel_val}"

        worker = RecognitionWorker(
            database={},
            recognize_fn=fake_recognize,
            detector_backend="opencv",
            threshold=0.6,
            max_pending=4,
        )
        worker.start()
        try:
            # 1. Start person_id=1 (marker pixel=10)
            self.assertTrue(worker.submit(1, self._make_crop(10)))
            self.assertTrue(started_pid1.wait(timeout=2.0))
            self.assertEqual(worker.in_flight_person_id, 1)

            # 2. Redundant submissions for actively running person_id=1 must be rejected
            self.assertFalse(worker.submit(1, self._make_crop(11)))
            self.assertFalse(worker.submit(1, self._make_crop(12)))
            self.assertEqual(worker.pending_count, 0)

            # 3. Multiple submissions for queued person_id=2 coalesce to latest crop (pixel=22)
            #    while person_id=3 queues cleanly behind person_id=2
            self.assertTrue(worker.submit(2, self._make_crop(20)))
            self.assertTrue(worker.submit(2, self._make_crop(21)))
            self.assertTrue(worker.submit(3, self._make_crop(30)))
            self.assertTrue(worker.submit(2, self._make_crop(22)))
            self.assertEqual(worker.pending_count, 2)

            # Unblock person_id=1 and wait for all queued jobs to complete
            release_pid1.set()
            self.assertTrue(worker.wait_until_idle(timeout=2.0))

            results = worker.drain_results()
            self.assertEqual(
                [(r.person_id, r.predicted_name) for r in results],
                [(1, "Student_10"), (2, "Student_22"), (3, "Student_30")],
            )
            self.assertEqual(processed, [10, 22, 30])
        finally:
            release_pid1.set()
            self.assertTrue(worker.stop(timeout=2.0))

    def test_bounded_capacity_enforced_and_discard_tracks_frees_slots(self):
        """
        Pending queue enforces max_pending across distinct tracks while allowing in-place
        updates for already-pending tracks and freeing slots via discard_tracks.
        """
        worker = RecognitionWorker(
            database={},
            recognize_fn=lambda **_kwargs: "Alice",
            detector_backend="opencv",
            threshold=0.6,
            max_pending=2,
        )

        # Before start(), inspect deterministic queue bounding and coalescing
        self.assertTrue(worker.submit(1, self._make_crop(1)))
        self.assertTrue(worker.submit(2, self._make_crop(2)))
        self.assertEqual(worker.pending_count, 2)

        # New track rejected when at capacity
        self.assertFalse(worker.submit(3, self._make_crop(3)))
        self.assertEqual(worker.pending_count, 2)

        # Updating an already-pending track succeeds in-place without exceeding capacity
        self.assertTrue(worker.submit(1, self._make_crop(9)))
        self.assertEqual(worker.pending_count, 2)

        # Discarding an expired track removes its queued work and frees capacity
        self.assertEqual(worker.discard_tracks([2, 999]), 1)
        self.assertEqual(worker.pending_count, 1)
        self.assertTrue(worker.submit(3, self._make_crop(3)))
        self.assertEqual(worker.pending_count, 2)

    def test_crop_is_copied_to_isolate_from_main_frame_mutations(self):
        """Mutating the caller's crop buffer after submit() must not affect worker input."""
        seen_values = []

        def fake_recognize(face_or_crop, **_kwargs):
            seen_values.append(int(face_or_crop[0, 0, 0]))
            return "Alice"

        worker = RecognitionWorker(
            database={},
            recognize_fn=fake_recognize,
            detector_backend="opencv",
            threshold=0.6,
            max_pending=2,
        )
        crop = self._make_crop(42)
        self.assertTrue(worker.submit(1, crop))
        crop.fill(0)  # Mutate caller array after submit

        worker.start()
        try:
            self.assertTrue(worker.wait_until_idle(timeout=2.0))
            self.assertEqual(seen_values, [42])
        finally:
            self.assertTrue(worker.stop(timeout=2.0))

    def test_apply_recognition_result_rejects_expired_tracks_and_errors(self):
        """Expired track_meta IDs and None error predictions must never modify state."""
        track_meta = {2: {"first_seen": 1.0, "last_seen": 1.5, "frame_count": 10}}
        person_names = {}
        name_history = {}

        # Expired person_id=1 must not resurrect keys
        self.assertIsNone(
            apply_recognition_result(1, "Alice", track_meta, person_names, name_history, voting_window_size=5)
        )
        self.assertNotIn(1, person_names)
        self.assertNotIn(1, name_history)

        # Worker error (predicted_name=None) must not inject a vote
        self.assertIsNone(
            apply_recognition_result(2, None, track_meta, person_names, name_history, voting_window_size=5)
        )
        self.assertNotIn(2, person_names)
        self.assertNotIn(2, name_history)


class TestAsyncRecognitionIntegration(_RuntimeTestBase):
    """End-to-end integration tests with attendance_yolo.main() under mocked IO/YOLO."""

    def test_camera_and_tracking_loop_never_blocked_by_slow_recognition(self):
        """
        While recognize_face is blocked on frame 1, the camera loop continues capturing
        and tracking all frames without stalling or duplicating in-flight submissions.
        """
        recog_started = threading.Event()
        recog_release = threading.Event()
        recog_calls = 0

        def slow_recognize(**_kwargs):
            nonlocal recog_calls
            recog_calls += 1
            recog_started.set()
            recog_release.wait(timeout=2.0)
            return "Alice"

        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="async_nonblocking", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 2))
            mocks["recognize"].side_effect = slow_recognize

            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            det = self._make_mock_detection(yolo_id=1)

            def read_gen():
                # Frame 1 triggers worker; wait briefly only to prove worker entered recognize_face,
                # then pump Frames 2..10 while recognize_face remains completely blocked!
                for idx in range(12):
                    sim_clock[0] += 0.05
                    mocks["yolo"].track.return_value = det
                    if idx == 1:
                        self.assertTrue(recog_started.wait(timeout=2.0))
                    if idx == 8:
                        # Release frame 1's blocked recognition and allow worker to drain for final frames
                        recog_release.set()
                        if mocks["workers"]:
                            mocks["workers"][-1].wait_until_idle(timeout=2.0)
                    if idx == 11:
                        def wait_and_quit(*_a, **_kw):
                            if mocks["workers"]:
                                mocks["workers"][-1].wait_until_idle(timeout=2.0)
                            return ord("q")
                        mocks["waitKey"].side_effect = wait_and_quit
                    else:
                        mocks["waitKey"].side_effect = None
                        mocks["waitKey"].return_value = 0
                    yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()
            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertEqual(mocks["yolo"].track.call_count, 12)
        # Frames 2..8 skipped duplicate submissions while frame 1 was in flight;
        # Frames 9..10 ran until Alice hit MIN_FRAMES=2 on frame 11
        self.assertLessEqual(recog_calls, 3)

        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Alice")

    def test_stale_result_after_expiry_and_id_reuse_is_discarded(self):
        """
        If track pid=1 expires during in-flight recognition and YOLO recycles its tracker ID
        to a new student (pid=2), pid=1's delayed 'Alice' result is discarded and cannot
        resurrect pid=1, mark Alice, or contaminate pid=2 ('Bob').
        """
        pid1_started = threading.Event()
        pid1_release = threading.Event()
        call_num = 0

        def sequenced_recognize(**_kwargs):
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                pid1_started.set()
                pid1_release.wait(timeout=2.0)
                return "Alice"
            return "Bob"

        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="async_stale_recycle", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "TRACK_TIMEOUT", 2.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 1))
            mocks["recognize"].side_effect = sequenced_recognize
            mock_put_text = stack.enter_context(patch("attendance_yolo.cv2.putText"))

            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            det_id_5 = self._make_mock_detection(yolo_id=5)

            def read_gen():
                # Frame 1: yolo_id=5 -> pid=1 starts async recognition (blocks on pid1_release)
                sim_clock[0] += 0.1
                mocks["yolo"].track.return_value = det_id_5
                mocks["waitKey"].side_effect = None
                mocks["waitKey"].return_value = 0
                yield (True, self.dummy_frame.copy())
                self.assertTrue(pid1_started.wait(timeout=2.0))

                # Frame 2: 3.0s elapsed (> TRACK_TIMEOUT=2.0), empty frame -> purges pid=1 & yolo_id=5
                sim_clock[0] += 3.0
                mocks["yolo"].track.return_value = []
                yield (True, self.dummy_frame.copy())

                # Frame 3: recycled yolo_id=5 -> new pid=2; release delayed pid=1 ('Alice') now!
                pid1_release.set()
                if mocks["workers"]:
                    mocks["workers"][-1].wait_until_idle(timeout=2.0)
                sim_clock[0] += 0.1
                mocks["yolo"].track.return_value = det_id_5
                yield (True, self.dummy_frame.copy())

                # Frame 4: drain pid=2 ('Bob') -> marks Bob!
                if mocks["workers"]:
                    mocks["workers"][-1].wait_until_idle(timeout=2.0)
                sim_clock[0] += 0.1
                mocks["yolo"].track.return_value = det_id_5
                def wait_and_quit(*_a, **_kw):
                    if mocks["workers"]:
                        mocks["workers"][-1].wait_until_idle(timeout=2.0)
                    return ord("q")
                mocks["waitKey"].side_effect = wait_and_quit
                yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()
            result = attendance_yolo.main()

        self.assertTrue(result)
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]
        # Only Bob was present after recycle; delayed Alice result was discarded safely
        self.assertEqual([r[1] for r in rows], ["Bob"])

        rendered_labels = [
            call.args[1] for call in mock_put_text.call_args_list if not str(call.args[1]).startswith("FPS:")
        ]
        self.assertFalse(any("Alice" in lbl for lbl in rendered_labels))
        self.assertIn("Bob | Attendance Marked", rendered_labels)

    def test_worker_errors_recover_on_subsequent_frames_and_mark_attendance(self):
        """
        Transient or repeated worker exceptions must log errors without crashing the loop,
        keep the worker alive, and allow later successful frames to mark attendance.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="async_error_recover", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 2))
            mocks["recognize"].side_effect = [
                RuntimeError("DeepFace runtime failure"),
                ValueError("Bad crop shape"),
                "Alice",
                "Alice",
                "Alice",
            ]

            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            det = self._make_mock_detection(yolo_id=1)

            def read_gen():
                for idx in range(5):
                    if idx > 0 and mocks["workers"]:
                        mocks["workers"][-1].wait_until_idle(timeout=2.0)
                    sim_clock[0] += 0.1
                    mocks["yolo"].track.return_value = det
                    if idx == 4:
                        def wait_and_quit(*_a, **_kw):
                            if mocks["workers"]:
                                mocks["workers"][-1].wait_until_idle(timeout=2.0)
                            return ord("q")
                        mocks["waitKey"].side_effect = wait_and_quit
                    else:
                        mocks["waitKey"].side_effect = None
                        mocks["waitKey"].return_value = 0
                    yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()
            with self.assertLogs(attendance_yolo.logger, level="ERROR") as log_ctx:
                result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertEqual(mocks["workers"][-1].error_count, 2)
        self.assertEqual(len([m for m in log_ctx.output if "Recognition worker error" in m]), 2)
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Alice")
        mocks["cap"].release.assert_called_once()
        mocks["destroy"].assert_called_once()

    def test_shutdown_never_deadlocks_and_releases_camera_before_waiting_for_hung_worker(self):
        """
        Even if recognize_face hangs indefinitely, exiting the loop immediately runs
        cap.release() and cv2.destroyAllWindows() before bounded worker join timeout.
        """
        worker_started = threading.Event()
        release_hung_worker = threading.Event()
        cleanup_order = []

        def hung_recognize(**_kwargs):
            worker_started.set()
            release_hung_worker.wait(timeout=5.0)
            return "Alice"

        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="async_hung_shutdown", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "WORKER_SHUTDOWN_TIMEOUT", 0.15))
            mocks["recognize"].side_effect = hung_recognize
            mocks["cap"].release.side_effect = lambda: cleanup_order.append(("cap.release", time.monotonic()))
            mocks["destroy"].side_effect = lambda: cleanup_order.append(("destroyAllWindows", time.monotonic()))

            def wait_after_worker_starts(*_args, **_kwargs):
                self.assertTrue(worker_started.wait(timeout=2.0))
                cleanup_order.append(("exit_loop", time.monotonic()))
                return ord("q")

            mocks["waitKey"].side_effect = wait_after_worker_starts

            start_t = time.monotonic()
            with self.assertLogs(attendance_yolo.logger, level="WARNING") as log_ctx:
                result = attendance_yolo.main()
            elapsed = time.monotonic() - start_t

        release_hung_worker.set()
        self.assertTrue(result)
        self.assertLess(elapsed, 1.5, "Shutdown must remain bounded by WORKER_SHUTDOWN_TIMEOUT")

        # Verify camera release and window cleanup occurred immediately without waiting 0.15s timeout
        names = [entry[0] for entry in cleanup_order]
        self.assertEqual(names, ["exit_loop", "cap.release", "destroyAllWindows"])
        release_delay = cleanup_order[1][1] - cleanup_order[0][1]
        self.assertLess(release_delay, 0.1, "cap.release() must not wait for hung worker inference")
        self.assertTrue(any("did not terminate within" in m for m in log_ctx.output))

    def test_async_attendance_preserves_eligibility_gap_policy_and_6col_csv(self):
        """
        Verifies MIN_TIME_SECONDS, MIN_FRAMES, MAX_FRAME_GAP_SECONDS (1.0s gap not credited),
        and 6-column CSV deduplication under asynchronous recognition.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="async_att_contract", recognition_interval=2)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.4))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 4))
            stack.enter_context(patch.object(attendance_yolo.config, "MAX_FRAME_GAP_SECONDS", 0.25))
            stack.enter_context(patch.object(attendance_yolo.config, "TRACK_TIMEOUT", 5.0))
            mocks["recognize"].return_value = "Alice"

            det = self._make_mock_detection(yolo_id=1)
            # Frame 1..2: Detecting...; Frame 2 submits -> Frame 3 drains Alice (presence frame #1, t=0.0s)
            # Frame 4: +0.15s (frame #2, total=0.15s)
            # Frame 5: +1.00s gap (> 0.25s max_frame_gap -> frame #3, total STILL 0.15s!)
            # Frame 6: +0.15s (frame #4, total=0.30s < 0.40s -> NOT marked yet!)
            # Frame 7: +0.15s (frame #5 >= 4, total=0.45s >= 0.40s -> MARKED!)
            # Frame 8..9: already marked -> throttled
            deltas = [0.10, 0.10, 0.10, 0.15, 1.00, 0.15, 0.15, 0.15, 0.15]
            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))

            def read_gen():
                for idx, dt in enumerate(deltas):
                    if idx > 0 and mocks["workers"]:
                        mocks["workers"][-1].wait_until_idle(timeout=2.0)
                    sim_clock[0] += dt
                    mocks["yolo"].track.return_value = det
                    if idx == len(deltas) - 1:
                        def wait_and_quit(*_a, **_kw):
                            if mocks["workers"]:
                                mocks["workers"][-1].wait_until_idle(timeout=2.0)
                            return ord("q")
                        mocks["waitKey"].side_effect = wait_and_quit
                    else:
                        mocks["waitKey"].side_effect = None
                        mocks["waitKey"].return_value = 0
                    yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()
            result = attendance_yolo.main()

        self.assertTrue(result)
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)

        self.assertEqual(header, ["Date", "Name", "Time", "Duration", "Status", "Session_ID"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Alice")
        self.assertEqual(rows[0][4], "Present")
        self.assertEqual(rows[0][5], "async_att_contract")

    def test_config_async_defaults_and_env_overrides(self):
        """SystemConfig loads async worker defaults and respects environment overrides."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RECOGNITION_MAX_PENDING", None)
            os.environ.pop("WORKER_SHUTDOWN_TIMEOUT", None)
            cfg_default = SystemConfig()
            self.assertEqual(cfg_default.RECOGNITION_MAX_PENDING, 16)
            self.assertEqual(cfg_default.WORKER_SHUTDOWN_TIMEOUT, 2.0)

        with patch.dict(
            os.environ,
            {"RECOGNITION_MAX_PENDING": "24", "WORKER_SHUTDOWN_TIMEOUT": "3.5"},
        ):
            cfg_override = SystemConfig()
            self.assertEqual(cfg_override.RECOGNITION_MAX_PENDING, 24)
            self.assertEqual(cfg_override.WORKER_SHUTDOWN_TIMEOUT, 3.5)


if __name__ == "__main__":
    unittest.main()
