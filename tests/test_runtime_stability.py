"""
Unit Tests for Phase 4: Runtime Stability, Throttling & Camera Resilience
=========================================================================
Covers:
- Step 4.1: Guaranteed camera resource cleanup (try...finally, KeyboardInterrupt,
  loop exception propagation, Q normal exit, camera init failure).
- Step 4.2: Recognition throttling for already-marked students without breaking
  tracking, duration calculations, unknown/failed recognition, or recycled IDs.
- Step 4.3: Transient camera frame failure tolerance, counter reset on recovery,
  malformed frame rejection, and safe termination with cleanup on persistent failure.

All tests run headlessly with mocked VideoCapture, OpenCV UI, YOLO, and DeepFace,
using isolated temporary directories so real attendance/biometric files are untouched.
"""

import csv
import fnmatch
import io
import logging
import os
import sys
import shutil
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from unittest.mock import MagicMock, patch
import numpy as np

# Ensure project root is in Python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import attendance_yolo
from attendance_manager import AttendanceManager
from config import SystemConfig


class _RuntimeTestBase(unittest.TestCase):
    """Shared isolated runtime fixture for headless attendance_yolo.main() tests."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_runtime_p4_")
        self.csv_path = os.path.join(self.test_dir, "attendance.csv")
        self.marker_path = os.path.join(self.test_dir, ".active_session.json")
        self.dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def _make_mock_detection(self, yolo_id: int = 1):
        """Create a mock YOLO tracking result with one valid person bounding box."""
        mock_box = MagicMock()
        mock_box.id = [yolo_id]
        mock_box.xyxy = [(100.0, 100.0, 220.0, 340.0)]

        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        return [mock_result]

    def _enter_runtime_patches(
        self,
        stack: ExitStack,
        is_opened: bool = True,
        session_id: str = "test_runtime_session",
        recognition_interval: int = 1,
    ):
        """
        Patch external dependencies and isolate config paths inside self.test_dir
        so production attendance_yolo.main() executes safely without hardware or real files.
        """
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = is_opened
        mock_cap.read.return_value = (True, self.dummy_frame.copy())

        mock_yolo_instance = MagicMock()
        mock_yolo_instance.track.return_value = self._make_mock_detection()

        stack.enter_context(patch.object(attendance_yolo.config, "CSV_PATH", self.csv_path))
        stack.enter_context(patch.object(attendance_yolo.config, "SESSION_MARKER_PATH", self.marker_path))
        stack.enter_context(patch.object(attendance_yolo.config, "SESSION_ID", session_id))
        stack.enter_context(patch.object(attendance_yolo.config, "RECOGNITION_INTERVAL", recognition_interval))
        stack.enter_context(patch.object(attendance_yolo.config, "MAX_CAMERA_READ_FAILURES", 5))

        stack.enter_context(patch("attendance_yolo.verify_model_weights", return_value=True))
        stack.enter_context(patch("attendance_yolo.verify_liveness_weights", return_value=(True, "OK")))
        stack.enter_context(patch("attendance_yolo.YOLO", return_value=mock_yolo_instance))
        stack.enter_context(
            patch("attendance_yolo.load_database", return_value={"Alice": [np.ones(512, dtype=np.float32)]})
        )
        mock_recognize = stack.enter_context(patch("attendance_yolo.recognize_face", return_value="Alice"))

        def _recognize_with_live_adapter(**kwargs):
            name = mock_recognize(
                face_or_crop=kwargs.get("face_or_crop"),
                database=kwargs.get("database"),
                detector_backend=kwargs.get("detector_backend"),
                threshold=kwargs.get("threshold"),
            )
            return name, 0.9, {"x": 10, "y": 10, "w": 50, "h": 50}, True, 0.95, "Live"

        stack.enter_context(
            patch("attendance_yolo.recognize_face_with_liveness", side_effect=_recognize_with_live_adapter)
        )

        mock_vc_cls = stack.enter_context(patch("attendance_yolo.cv2.VideoCapture", return_value=mock_cap))
        mock_imshow = stack.enter_context(patch("attendance_yolo.cv2.imshow"))
        mock_waitkey = stack.enter_context(patch("attendance_yolo.cv2.waitKey", return_value=ord("q")))
        mock_destroy = stack.enter_context(patch("attendance_yolo.cv2.destroyAllWindows"))

        real_worker_cls = attendance_yolo.RecognitionWorker
        created_workers = []

        def make_worker(*args, **kwargs):
            worker = real_worker_cls(*args, **kwargs)
            created_workers.append(worker)
            return worker

        stack.enter_context(patch("attendance_yolo.RecognitionWorker", side_effect=make_worker))

        return {
            "cap": mock_cap,
            "vc_cls": mock_vc_cls,
            "yolo": mock_yolo_instance,
            "recognize": mock_recognize,
            "imshow": mock_imshow,
            "waitKey": mock_waitkey,
            "destroy": mock_destroy,
            "workers": created_workers,
        }


class TestCameraResourceCleanup(_RuntimeTestBase):
    """Phase 4 Step 4.1: Guaranteed camera and OpenCV window cleanup tests."""

    def test_camera_released_on_loop_exception(self):
        """
        Unhandled exceptions raised inside main-loop detection, drawing, or attendance
        processing must execute cap.release() and cv2.destroyAllWindows() before propagating.
        """
        def inject_attendance_failure(mocks, stack):
            stack.enter_context(
                patch.object(AttendanceManager, "update_presence", side_effect=OSError("Attendance update error"))
            )

            def read_gen():
                mocks["waitKey"].return_value = 0
                yield (True, self.dummy_frame.copy())
                if mocks["workers"]:
                    mocks["workers"][-1].wait_until_idle(timeout=2.0)
                mocks["waitKey"].return_value = ord("q")
                yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()

        stages = [
            ("detection", RuntimeError, lambda mocks, stack: setattr(mocks["yolo"].track, "side_effect", RuntimeError("YOLO track error"))),
            ("drawing_rectangle", RuntimeError, lambda mocks, stack: stack.enter_context(
                patch("attendance_yolo.cv2.rectangle", side_effect=RuntimeError("OpenCV draw error"))
            )),
            ("drawing_imshow", RuntimeError, lambda mocks, stack: setattr(mocks["imshow"], "side_effect", RuntimeError("OpenCV window error"))),
            ("attendance", OSError, inject_attendance_failure),
        ]

        for stage_name, exc_type, inject_failure in stages:
            with self.subTest(stage=stage_name):
                with ExitStack() as stack:
                    mocks = self._enter_runtime_patches(stack, is_opened=True, session_id="test_step_4_1")
                    inject_failure(mocks, stack)

                    with self.assertLogs(attendance_yolo.logger, level="ERROR") as log_ctx:
                        with self.assertRaises(exc_type):
                            attendance_yolo.main()

                    self.assertTrue(any("Unhandled error" in msg for msg in log_ctx.output))
                    mocks["cap"].release.assert_called_once()
                    mocks["destroy"].assert_called_once()

    def test_worker_recognition_error_does_not_crash_loop_and_cleans_up(self):
        """
        Exceptions raised inside asynchronous recognize_face worker execution are logged
        without crashing the main camera loop, and camera/window cleanup still executes on exit.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, is_opened=True, session_id="test_step_4_1_worker_err")
            mocks["recognize"].side_effect = ValueError("FaceNet error")

            def read_gen():
                mocks["waitKey"].return_value = 0
                yield (True, self.dummy_frame.copy())
                if mocks["workers"]:
                    mocks["workers"][-1].wait_until_idle(timeout=2.0)
                mocks["waitKey"].return_value = ord("q")
                yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()

            with self.assertLogs(attendance_yolo.logger, level="ERROR") as log_ctx:
                result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertTrue(any("Recognition worker error" in msg for msg in log_ctx.output))
        mocks["cap"].release.assert_called_once()
        mocks["destroy"].assert_called_once()

    def test_camera_released_on_keyboard_interrupt(self):
        """
        KeyboardInterrupt must log a safe shutdown message, suppress traceback output,
        release camera resources, destroy OpenCV windows, and return cleanly.
        """
        interrupt_points = [
            ("cap.read", lambda mocks: setattr(mocks["cap"].read, "side_effect", KeyboardInterrupt)),
            ("cv2.waitKey", lambda mocks: setattr(mocks["waitKey"], "side_effect", KeyboardInterrupt)),
        ]

        for point_name, trigger_interrupt in interrupt_points:
            with self.subTest(interrupt_at=point_name):
                with ExitStack() as stack:
                    mocks = self._enter_runtime_patches(stack, is_opened=True, session_id="test_step_4_1")
                    trigger_interrupt(mocks)

                    out_buf = io.StringIO()
                    err_buf = io.StringIO()
                    with self.assertLogs(attendance_yolo.logger, level="INFO") as log_ctx:
                        with redirect_stdout(out_buf), redirect_stderr(err_buf):
                            result = attendance_yolo.main()

                    self.assertTrue(result)
                    self.assertNotIn("Traceback", out_buf.getvalue())
                    self.assertNotIn("Traceback", err_buf.getvalue())
                    self.assertTrue(
                        any("KeyboardInterrupt" in msg and "stopped safely" in msg for msg in log_ctx.output),
                        f"Expected safe shutdown log message, got: {log_ctx.output}",
                    )
                    mocks["cap"].release.assert_called_once()
                    mocks["destroy"].assert_called_once()

    def test_camera_released_on_normal_exit(self):
        """
        Normal Q-key exit releases camera resources and destroys OpenCV windows cleanly.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, is_opened=True, session_id="test_step_4_1")
            mocks["waitKey"].return_value = ord("q")

            with self.assertLogs(attendance_yolo.logger, level="INFO") as log_ctx:
                result = attendance_yolo.main()

            self.assertTrue(result)
            self.assertTrue(any("stopped safely" in msg for msg in log_ctx.output))
            mocks["cap"].release.assert_called_once()
            mocks["destroy"].assert_called_once()

    def test_camera_initialization_failure_handled(self):
        """
        When camera fails to open: logs error, does not attempt cap.read(),
        releases the created VideoCapture object, destroys windows, and returns False.
        When VideoCapture construction itself fails, release() is not called on None.
        """
        # Subcase 1: VideoCapture created, but cap.isOpened() returns False
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, is_opened=False, session_id="test_step_4_1")

            with self.assertLogs(attendance_yolo.logger, level="ERROR") as log_ctx:
                result = attendance_yolo.main()

            self.assertFalse(result)
            self.assertTrue(any("not accessible" in msg for msg in log_ctx.output))
            mocks["cap"].read.assert_not_called()
            mocks["yolo"].track.assert_not_called()
            mocks["cap"].release.assert_called_once()
            mocks["destroy"].assert_called_once()

        # Subcase 2: VideoCapture constructor itself raises an exception
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, is_opened=True, session_id="test_step_4_1")
            mocks["vc_cls"].side_effect = RuntimeError("Camera driver initialization failed")

            with self.assertLogs(attendance_yolo.logger, level="ERROR"):
                with self.assertRaises(RuntimeError):
                    attendance_yolo.main()

            mocks["cap"].release.assert_not_called()
            mocks["destroy"].assert_called_once()


class TestRecognitionThrottling(_RuntimeTestBase):
    """Phase 4 Step 4.2: Recognition throttling for already-marked students."""

    def _configure_frame_script(self, stack: ExitStack, mocks: dict, frame_script: list, start_time: float = 1700000000.0):
        """
        Drive attendance_yolo.main() through a scripted sequence of (dt, results) frames
        with deterministic timestamps, terminating normally via Q key after the final frame.
        """
        sim_clock = [start_time]
        stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
        mocks["waitKey"].return_value = 0

        def frame_generator():
            total = len(frame_script)
            for idx, (dt, results) in enumerate(frame_script):
                if idx > 0 and mocks["workers"]:
                    mocks["workers"][-1].wait_until_idle(timeout=2.0)
                sim_clock[0] += dt
                mocks["yolo"].track.return_value = results
                if idx == total - 1:
                    def wait_and_quit(*_args, **_kwargs):
                        if mocks["workers"]:
                            mocks["workers"][-1].wait_until_idle(timeout=2.0)
                        return ord("q")
                    mocks["waitKey"].side_effect = wait_and_quit
                else:
                    mocks["waitKey"].side_effect = None
                    mocks["waitKey"].return_value = 0
                yield (True, self.dummy_frame.copy())

        mocks["cap"].read.side_effect = frame_generator()
        return sim_clock

    def _write_premarked_csv(self, student_name: str, session_id: str = "test_step_4_2"):
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Date", "Name", "Time", "Duration", "Status", "Session_ID"])
            writer.writerow(["2026-11-26", student_name, "10:00:00", "6s", "Present", session_id])

    def _read_csv_rows(self):
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)
        return header, rows

    def test_recognition_skipped_for_already_marked_identity(self):
        """
        Already-marked students skip redundant FaceNet512 recognition on subsequent intervals,
        both when pre-marked in the session and once newly marked mid-session.
        """
        # Case A: Already marked at session start (e.g. recovered session / earlier mark)
        self._write_premarked_csv("Alice", session_id="test_step_4_2")
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_2", recognition_interval=1)
            mocks["recognize"].return_value = "Alice"
            det = self._make_mock_detection(yolo_id=1)
            self._configure_frame_script(stack, mocks, [(0.1, det) for _ in range(6)])

            result = attendance_yolo.main()

        self.assertTrue(result)
        # Frame 1 submits track -> worker identifies "Alice" (already marked); Frames 2..6 skip recognize_face
        self.assertEqual(mocks["recognize"].call_count, 1)

        # Case B: Newly marked mid-session (fresh CSV, marked on frame 3 after async drain on frame 2)
        os.remove(self.csv_path)
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_2_mid", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 2))
            mocks["recognize"].return_value = "Bob"
            det = self._make_mock_detection(yolo_id=2)
            self._configure_frame_script(stack, mocks, [(0.1, det) for _ in range(6)])

            result = attendance_yolo.main()

        self.assertTrue(result)
        # Frames 1..3 submit before Frame 3's update_presence marks Bob; Frames 4..6 skip
        self.assertEqual(mocks["recognize"].call_count, 3)
        _, rows = self._read_csv_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Bob")

    def test_unknown_identities_continue_recognition(self):
        """Unknown / unrecognized identities must never have recognition suppressed."""
        self._write_premarked_csv("Alice", session_id="test_step_4_2")
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_2", recognition_interval=1)
            mocks["recognize"].return_value = "Unknown"
            det = self._make_mock_detection(yolo_id=3)
            self._configure_frame_script(stack, mocks, [(0.1, det) for _ in range(5)])

            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertEqual(mocks["recognize"].call_count, 5)
        _, rows = self._read_csv_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Alice")

    def test_recognition_failures_do_not_suppress_future_recognition(self):
        """
        Failed or incomplete/tied recognitions must not prematurely lock out recognition.
        Once subsequent frames establish a strict majority for a marked student, skipping activates.
        """
        # Subtest 1: Initial recognition failures ("Unknown") recover to unmarked "Bob"
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_2_fail", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 5.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 100))
            mocks["recognize"].side_effect = ["Unknown", "Unknown", "Unknown", "Bob", "Bob"]
            det = self._make_mock_detection(yolo_id=4)
            self._configure_frame_script(stack, mocks, [(0.1, det) for _ in range(5)])

            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertEqual(mocks["recognize"].call_count, 5)

        # Subtest 2: Pre-marked "Alice" gets ["Unknown", "Alice"] (50/50 tie) -> Frame 3 MUST still run
        # to establish strict majority (2/3), after which Frames 4 & 5 are skipped.
        self._write_premarked_csv("Alice", session_id="test_step_4_2_tie")
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_2_tie", recognition_interval=1)
            mocks["recognize"].side_effect = ["Unknown", "Alice", "Alice", "Alice", "Alice"]
            det = self._make_mock_detection(yolo_id=5)
            self._configure_frame_script(stack, mocks, [(0.1, det) for _ in range(5)])

            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertEqual(mocks["recognize"].call_count, 3)

    def test_tracking_and_duration_continue_for_marked_student(self):
        """
        Even after recognition is skipped for an already-marked student, YOLO tracking,
        box rendering, and AttendanceManager.update_presence heartbeat continue on every frame.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_2_track", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 2))
            mocks["recognize"].return_value = "Alice"
            mock_update = stack.enter_context(
                patch.object(AttendanceManager, "update_presence", wraps=AttendanceManager.update_presence, autospec=True)
            )
            mock_put_text = stack.enter_context(patch("attendance_yolo.cv2.putText"))

            det = self._make_mock_detection(yolo_id=7)
            self._configure_frame_script(stack, mocks, [(0.1, det) for _ in range(6)])

            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertEqual(mocks["recognize"].call_count, 3)
        self.assertEqual(mocks["yolo"].track.call_count, 6)
        self.assertEqual(mock_update.call_count, 5)
        self.assertTrue(os.path.exists(self.marker_path))

        # Verify green Attendance Marked label rendered even on frames where recognition was skipped
        labels = [call.args[1] for call in mock_put_text.call_args_list if "Alice" in str(call.args[1])]
        self.assertEqual(labels.count("Alice | Attendance Marked"), 4)

        _, rows = self._read_csv_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Alice")

    def test_tracker_id_recycling_does_not_skip_new_student(self):
        """
        If marked student Alice leaves past TRACK_TIMEOUT and YOLO recycles her tracker ID
        for a new student Bob, Bob must start fresh and NOT have recognition skipped.
        """
        self._write_premarked_csv("Alice", session_id="test_step_4_2_recycle")
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_2_recycle", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "TRACK_TIMEOUT", 2.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 5.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 100))
            mock_put_text = stack.enter_context(patch("attendance_yolo.cv2.putText"))

            # Track yolo_id=5 for Alice (frame 1 submits -> frame 2 drains Alice & skips),
            # then absent for 3.0s (> TRACK_TIMEOUT) forcing stale cleanup,
            # then recycled yolo_id=5 reappears for unmarked student Bob (frames 4 & 5 submit).
            det_id_5 = self._make_mock_detection(yolo_id=5)
            frame_script = [
                (0.1, det_id_5),  # Frame 1: Detecting... -> submits Alice (call #1)
                (0.1, det_id_5),  # Frame 2: Drains Alice (marked) -> SKIPPED
                (3.0, []),        # Frame 3: Empty frame after 3.0s (> 2.0s) -> purges yolo_id=5
                (0.1, det_id_5),  # Frame 4: Recycled yolo_id=5 starts fresh -> submits Bob (call #2)
                (0.1, det_id_5),  # Frame 5: Drains Bob (unmarked) -> submits Bob (call #3)
            ]
            mocks["recognize"].side_effect = ["Alice", "Bob", "Bob"]
            self._configure_frame_script(stack, mocks, frame_script)

            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertEqual(mocks["recognize"].call_count, 3)
        rendered_labels = [
            call.args[1] for call in mock_put_text.call_args_list if not str(call.args[1]).startswith("FPS:")
        ]
        self.assertEqual(
            rendered_labels,
            [
                "Detecting... | Verifying Liveness",
                "Alice | Attendance Marked",
                "Detecting... | Verifying Liveness",
                "Bob | Detecting 0s",
            ],
        )

    def test_existing_attendance_behavior_remains_intact_with_throttling(self):
        """
        Validates 6-column CSV schema, deduplication, duration/frame gating, and frame-gap
        behavior remain intact when recognition throttling skips post-marking inference.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_2_intact", recognition_interval=2)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.5))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 5))
            stack.enter_context(patch.object(attendance_yolo.config, "MAX_FRAME_GAP_SECONDS", 0.25))
            mocks["recognize"].return_value = "Alice"

            det = self._make_mock_detection(yolo_id=1)
            # 10 frames @ 0.15s apart; recognition runs at frames 2, 4, and 6 (interval=2).
            # Frame 2 starts Alice's presence -> marked at frame 6 (4 intervals * 0.15s = 0.60s >= 0.5s, frames=5 >= 5).
            # Frames 8 and 10 (intervals after marking) MUST be skipped.
            self._configure_frame_script(stack, mocks, [(0.15, det) for _ in range(10)])

            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertEqual(mocks["recognize"].call_count, 3)

        header, rows = self._read_csv_rows()
        self.assertEqual(header, ["Date", "Name", "Time", "Duration", "Status", "Session_ID"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Alice")
        self.assertEqual(rows[0][4], "Present")
        self.assertEqual(rows[0][5], "test_step_4_2_intact")

    def test_should_run_recognition_edge_cases(self):
        """Direct unit validation of should_run_recognition helper boundary conditions."""
        mgr = AttendanceManager(
            csv_path=self.csv_path,
            session_id="helper_test",
            session_marker_path=self.marker_path,
        )
        mgr.record_attendance("Alice", 6.0)

        # Non-interval or non-positive interval/frame guards
        self.assertFalse(attendance_yolo.should_run_recognition("Alice", 0, 1, mgr, ["Alice"]))
        self.assertFalse(attendance_yolo.should_run_recognition("Alice", 40, 0, mgr, ["Alice"]))
        self.assertFalse(attendance_yolo.should_run_recognition("Alice", 39, 40, mgr, ["Alice"]))

        # Unrecognized / incomplete states always run on interval
        self.assertTrue(attendance_yolo.should_run_recognition(None, 40, 40, mgr, None))
        self.assertTrue(attendance_yolo.should_run_recognition("Detecting...", 40, 40, mgr, []))
        self.assertTrue(attendance_yolo.should_run_recognition("Unknown", 40, 40, mgr, ["Unknown"]))
        self.assertTrue(attendance_yolo.should_run_recognition("Alice", 40, 40, mgr, []))
        self.assertTrue(attendance_yolo.should_run_recognition("Alice", 40, 40, mgr, ["Unknown", "Alice"]))

        # Unmarked student runs on interval even with confirmed history
        self.assertTrue(attendance_yolo.should_run_recognition("Bob", 40, 40, mgr, ["Bob", "Bob"]))

        # Marked student with strict majority history skips (including case-insensitive normalization)
        self.assertFalse(attendance_yolo.should_run_recognition("Alice", 40, 40, mgr, ["Alice"]))
        self.assertFalse(attendance_yolo.should_run_recognition(" alice ", 40, 40, mgr, ["Unknown", " alice ", " alice "]))


class TestCameraFailureTolerance(_RuntimeTestBase):
    """Phase 4 Step 4.3: Transient camera frame failure tolerance tests."""

    def test_transient_failed_reads_recover_and_continue_session(self):
        """
        Temporary failed camera reads within tolerance are skipped safely and
        the session recovers automatically when valid frames resume.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_3_recover", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MAX_CAMERA_READ_FAILURES", 3))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 2))
            mocks["recognize"].return_value = "Alice"

            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))

            def read_gen():
                # 2 transient failures (within limit 3), then 3 valid frames so async result
                # from valid frame 1 updates presence on valid frames 2 & 3 (MIN_FRAMES=2), ending via 'q'
                yield (False, None)
                yield (True, None)
                sim_clock[0] += 0.1
                mocks["waitKey"].side_effect = None
                mocks["waitKey"].return_value = 0
                yield (True, self.dummy_frame.copy())
                if mocks["workers"]:
                    mocks["workers"][-1].wait_until_idle(timeout=2.0)
                sim_clock[0] += 0.1
                yield (True, self.dummy_frame.copy())
                if mocks["workers"]:
                    mocks["workers"][-1].wait_until_idle(timeout=2.0)
                sim_clock[0] += 0.1
                def wait_and_quit(*_args, **_kwargs):
                    if mocks["workers"]:
                        mocks["workers"][-1].wait_until_idle(timeout=2.0)
                    return ord("q")
                mocks["waitKey"].side_effect = wait_and_quit
                yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()

            with self.assertLogs(attendance_yolo.logger, level="INFO") as log_ctx:
                result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertEqual(mocks["cap"].read.call_count, 5)
        self.assertEqual(mocks["yolo"].track.call_count, 3)
        self.assertEqual(mocks["recognize"].call_count, 3)
        self.assertTrue(any("recovered after 2 consecutive failed read" in msg for msg in log_ctx.output))

        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Alice")
        mocks["cap"].release.assert_called_once()
        mocks["destroy"].assert_called_once()

    def test_consecutive_failure_counter_resets_after_valid_frame(self):
        """
        Total failures over a long run may exceed the limit as long as valid frames
        reset the consecutive failure counter before exceeding tolerance.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_3_reset", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MAX_CAMERA_READ_FAILURES", 2))
            empty_frame = np.empty((0, 0, 3), dtype=np.uint8)

            def read_gen():
                # 2 consecutive failures -> reset on valid frame -> 2 more failures -> valid frame & 'q'
                yield (False, None)
                yield (False, None)
                mocks["waitKey"].return_value = 0
                yield (True, self.dummy_frame.copy())
                yield (True, empty_frame)
                yield (True, None)
                mocks["waitKey"].return_value = ord("q")
                yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()
            result = attendance_yolo.main()

        self.assertTrue(result)
        # 4 failed reads total (> limit 2), never > 2 consecutive; only 2 valid frames processed
        self.assertEqual(mocks["cap"].read.call_count, 6)
        self.assertEqual(mocks["yolo"].track.call_count, 2)
        mocks["cap"].release.assert_called_once()
        mocks["destroy"].assert_called_once()

    def test_persistent_failed_reads_exceed_limit_and_terminate_safely(self):
        """
        When consecutive camera failures exceed MAX_CAMERA_READ_FAILURES, logs a clear error
        without excessive warning spam, cleans up camera and OpenCV windows, and returns False.
        """
        # Subcase A: Default small tolerance (3 allowed failures -> 4th exceeds limit)
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_3_persist")
            stack.enter_context(patch.object(attendance_yolo.config, "MAX_CAMERA_READ_FAILURES", 3))
            mocks["cap"].read.return_value = (False, None)

            with self.assertLogs(attendance_yolo.logger, level="WARNING") as log_ctx:
                result = attendance_yolo.main()

        self.assertFalse(result)
        self.assertEqual(mocks["cap"].read.call_count, 4)
        mocks["yolo"].track.assert_not_called()
        mocks["recognize"].assert_not_called()
        mocks["imshow"].assert_not_called()
        mocks["cap"].release.assert_called_once()
        mocks["destroy"].assert_called_once()

        # Verify 1 transient warning + 1 terminal error (no per-frame warning spam)
        warnings = [r for r in log_ctx.records if r.levelno == logging.WARNING]
        errors = [r for r in log_ctx.records if r.levelno == logging.ERROR]
        self.assertEqual(len(warnings), 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("exceeded limit", errors[0].getMessage())

        # Subcase B: Zero tolerance (MAX_CAMERA_READ_FAILURES = 0 -> 1st failure terminates)
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_3_zero")
            stack.enter_context(patch.object(attendance_yolo.config, "MAX_CAMERA_READ_FAILURES", 0))
            mocks["cap"].read.return_value = (False, None)

            with self.assertLogs(attendance_yolo.logger, level="ERROR") as log_ctx:
                result = attendance_yolo.main()

        self.assertFalse(result)
        self.assertEqual(mocks["cap"].read.call_count, 1)
        self.assertTrue(any("exceeded limit (0)" in m for m in log_ctx.output))
        mocks["cap"].release.assert_called_once()
        mocks["destroy"].assert_called_once()

    def test_invalid_and_malformed_frames_not_passed_to_pipeline(self):
        """
        Invalid ret=False, None, empty, 1D, and unsupported-channel frames must never
        reach YOLO tracking, recognition, OpenCV drawing, or attendance processing.
        """
        invalid_frames = [
            (False, self.dummy_frame.copy()),
            (True, None),
            (True, np.empty((0, 0, 3), dtype=np.uint8)),
            (True, np.zeros((100,), dtype=np.uint8)),
            (True, np.zeros((10, 10, 2), dtype=np.uint8)),
        ]

        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_3_invalid", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MAX_CAMERA_READ_FAILURES", 6))
            mock_update = stack.enter_context(
                patch.object(AttendanceManager, "update_presence", wraps=AttendanceManager.update_presence, autospec=True)
            )
            mock_rect = stack.enter_context(patch("attendance_yolo.cv2.rectangle"))

            def read_gen():
                for bad in invalid_frames:
                    yield bad
                mocks["waitKey"].side_effect = None
                mocks["waitKey"].return_value = 0
                yield (True, self.dummy_frame.copy())
                if mocks["workers"]:
                    mocks["workers"][-1].wait_until_idle(timeout=2.0)
                mocks["waitKey"].return_value = ord("q")
                yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()
            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertEqual(mocks["cap"].read.call_count, len(invalid_frames) + 2)
        self.assertEqual(mocks["yolo"].track.call_count, 2)
        self.assertEqual(mocks["recognize"].call_count, 2)
        self.assertEqual(mock_update.call_count, 1)
        self.assertEqual(mock_rect.call_count, 2)
        self.assertEqual(mocks["imshow"].call_count, 2)

    def test_q_key_shutdown_intact_after_transient_failures(self):
        """
        Normal Q-key exit continues to work cleanly even after transient camera read failures.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="test_step_4_3_q")
            stack.enter_context(patch.object(attendance_yolo.config, "MAX_CAMERA_READ_FAILURES", 3))

            def read_gen():
                yield (False, None)
                mocks["waitKey"].return_value = ord("q")
                yield (True, self.dummy_frame.copy())

            mocks["cap"].read.side_effect = read_gen()
            with self.assertLogs(attendance_yolo.logger, level="INFO") as log_ctx:
                result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertTrue(any("stopped safely" in msg for msg in log_ctx.output))
        mocks["cap"].release.assert_called_once()
        mocks["destroy"].assert_called_once()

    def test_config_max_camera_read_failures_default_and_override(self):
        """
        Verify MAX_CAMERA_READ_FAILURES default and environment override in SystemConfig.
        """
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAX_CAMERA_READ_FAILURES", None)
            cfg_default = SystemConfig()
            self.assertEqual(cfg_default.MAX_CAMERA_READ_FAILURES, 5)

        with patch.dict(os.environ, {"MAX_CAMERA_READ_FAILURES": "8"}):
            cfg_override = SystemConfig()
            self.assertEqual(cfg_override.MAX_CAMERA_READ_FAILURES, 8)


class TestStartupSessionAndGitSafeguards(_RuntimeTestBase):
    """Targeted validation for startup session recovery visibility and .gitignore backup rules."""

    def test_startup_reports_new_resumed_and_explicit_session_status(self):
        """
        Verify main() logs and prints clear NEW vs RESUMING recovered session status
        for fresh runs, recovered sessions within window, and explicit SESSION_ID overrides.
        """
        sim_clock = [1700000000.0]

        # 1. Fresh start (no marker, empty SESSION_ID) -> NEW session
        with ExitStack() as stack:
            self._enter_runtime_patches(stack, session_id="")
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            out_buf = io.StringIO()
            with self.assertLogs(attendance_yolo.logger, level="INFO") as log_ctx:
                with redirect_stdout(out_buf):
                    result = attendance_yolo.main()

        self.assertTrue(result)
        stdout_new = out_buf.getvalue()
        self.assertIn("Session Status: Starting NEW session", stdout_new)
        self.assertTrue(any("Starting NEW session" in m for m in log_ctx.output))

        # Extract generated session ID line from stdout
        sid_lines = [line for line in stdout_new.splitlines() if line.startswith("Session ID: ")]
        self.assertEqual(len(sid_lines), 1)
        generated_sid = sid_lines[0].split("Session ID: ", 1)[1].strip()
        self.assertTrue(generated_sid.startswith("session_"))

        # 2. Restart within recovery window (10 minutes later, empty SESSION_ID) -> RESUMING recovered session
        sim_clock[0] += 600.0
        with ExitStack() as stack:
            self._enter_runtime_patches(stack, session_id="")
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            out_buf = io.StringIO()
            with self.assertLogs(attendance_yolo.logger, level="INFO") as log_ctx:
                with redirect_stdout(out_buf):
                    result = attendance_yolo.main()

        self.assertTrue(result)
        stdout_resumed = out_buf.getvalue()
        self.assertIn("Session Status: RESUMING recovered session", stdout_resumed)
        self.assertIn(f"Session ID: {generated_sid}", stdout_resumed)
        self.assertTrue(any("RESUMING recovered session" in m and generated_sid in m for m in log_ctx.output))

        # 3. Explicit ATTENDANCE_SESSION_ID while marker exists -> NEW explicit session
        sim_clock[0] += 60.0
        with ExitStack() as stack:
            self._enter_runtime_patches(stack, session_id="explicit_class_101")
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            out_buf = io.StringIO()
            with self.assertLogs(attendance_yolo.logger, level="INFO") as log_ctx:
                with redirect_stdout(out_buf):
                    result = attendance_yolo.main()

        self.assertTrue(result)
        stdout_explicit = out_buf.getvalue()
        self.assertIn("Session Status: Starting NEW session", stdout_explicit)
        self.assertIn("Session ID: explicit_class_101", stdout_explicit)
        self.assertTrue(any("Starting NEW session" in m and "explicit_class_101" in m for m in log_ctx.output))

    def test_gitignore_protects_timestamped_biometric_backups(self):
        """
        Verify .gitignore includes the narrow *.pkl.bak.* pattern covering timestamped biometric
        database backups without broadly matching unrelated project files.
        """
        gitignore_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".gitignore"))
        with open(gitignore_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]

        backup_pattern = "*.pkl.bak.*"
        self.assertIn(backup_pattern, lines)
        self.assertTrue(fnmatch.fnmatch("face_embeddings.pkl.bak.20261126_223346", backup_pattern))
        self.assertTrue(fnmatch.fnmatch("face_embeddings.pkl.bak.20261126_223346_1", backup_pattern))
        self.assertTrue(fnmatch.fnmatch("custom_db.pkl.bak.20261126_223346", backup_pattern))

        for non_backup in ("attendance_yolo.py", "config.py", "requirements.txt", "README.md", "sample_data.csv", "attendance.csv"):
            self.assertFalse(
                fnmatch.fnmatch(non_backup, backup_pattern),
                f"Backup pattern '{backup_pattern}' unexpectedly matches '{non_backup}'",
            )


if __name__ == "__main__":
    unittest.main()
