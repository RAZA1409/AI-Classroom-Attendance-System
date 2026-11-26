"""
Unit Tests for Phase 4: Runtime Stability & Recognition Throttling
==================================================================
Covers:
- Step 4.1: Guaranteed camera resource cleanup (try...finally, KeyboardInterrupt,
  loop exception propagation, Q/EOF normal exit, camera init failure).
- Step 4.2: Recognition throttling for already-marked students without breaking
  tracking, duration calculations, unknown/failed recognition, or recycled IDs.

All tests run headlessly with mocked VideoCapture, OpenCV UI, YOLO, and DeepFace,
using isolated temporary directories so real attendance/biometric files are untouched.
"""

import csv
import io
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

        stack.enter_context(patch("attendance_yolo.verify_model_weights", return_value=True))
        stack.enter_context(patch("attendance_yolo.YOLO", return_value=mock_yolo_instance))
        stack.enter_context(
            patch("attendance_yolo.load_database", return_value={"Alice": [np.ones(512, dtype=np.float32)]})
        )
        mock_recognize = stack.enter_context(patch("attendance_yolo.recognize_face", return_value="Alice"))

        mock_vc_cls = stack.enter_context(patch("attendance_yolo.cv2.VideoCapture", return_value=mock_cap))
        mock_imshow = stack.enter_context(patch("attendance_yolo.cv2.imshow"))
        mock_waitkey = stack.enter_context(patch("attendance_yolo.cv2.waitKey", return_value=ord("q")))
        mock_destroy = stack.enter_context(patch("attendance_yolo.cv2.destroyAllWindows"))

        return {
            "cap": mock_cap,
            "vc_cls": mock_vc_cls,
            "yolo": mock_yolo_instance,
            "recognize": mock_recognize,
            "imshow": mock_imshow,
            "waitKey": mock_waitkey,
            "destroy": mock_destroy,
        }


class TestCameraResourceCleanup(_RuntimeTestBase):
    """Phase 4 Step 4.1: Guaranteed camera and OpenCV window cleanup tests."""

    def test_camera_released_on_loop_exception(self):
        """
        Exceptions raised inside detection, recognition, drawing, or attendance processing
        must execute cap.release() and cv2.destroyAllWindows() before propagating.
        """
        stages = [
            ("detection", RuntimeError, lambda mocks, stack: setattr(mocks["yolo"].track, "side_effect", RuntimeError("YOLO track error"))),
            ("recognition", ValueError, lambda mocks, stack: setattr(mocks["recognize"], "side_effect", ValueError("FaceNet error"))),
            ("drawing_rectangle", RuntimeError, lambda mocks, stack: stack.enter_context(
                patch("attendance_yolo.cv2.rectangle", side_effect=RuntimeError("OpenCV draw error"))
            )),
            ("drawing_imshow", RuntimeError, lambda mocks, stack: setattr(mocks["imshow"], "side_effect", RuntimeError("OpenCV window error"))),
            ("attendance", OSError, lambda mocks, stack: stack.enter_context(
                patch.object(AttendanceManager, "update_presence", side_effect=OSError("Attendance update error"))
            )),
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
        Normal exit (pressing 'q' or end of camera stream) releases camera resources
        and destroys OpenCV windows cleanly.
        """
        exit_modes = [
            ("quit_key_q", lambda mocks: setattr(mocks["waitKey"], "return_value", ord("q"))),
            ("stream_eof", lambda mocks: setattr(mocks["cap"].read, "return_value", (False, None))),
        ]

        for mode_name, configure_exit in exit_modes:
            with self.subTest(exit_mode=mode_name):
                with ExitStack() as stack:
                    mocks = self._enter_runtime_patches(stack, is_opened=True, session_id="test_step_4_1")
                    configure_exit(mocks)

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
        followed by clean EOF, with deterministic timestamps.
        """
        sim_clock = [start_time]
        stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
        mocks["waitKey"].return_value = 0  # Do not quit on 'q'; terminate via stream EOF

        def frame_generator():
            for dt, results in frame_script:
                sim_clock[0] += dt
                mocks["yolo"].track.return_value = results
                yield (True, self.dummy_frame.copy())
            yield (False, None)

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
        # Frame 1 identifies track -> "Alice" (already marked); Frames 2..6 skip recognize_face
        self.assertEqual(mocks["recognize"].call_count, 1)

        # Case B: Newly marked mid-session (fresh CSV, marked on frame 2)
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
        # Frames 1 & 2 run recognition while unmarked; Frame 2 marks Bob; Frames 3..6 skip
        self.assertEqual(mocks["recognize"].call_count, 2)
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
        self.assertEqual(mocks["recognize"].call_count, 2)
        self.assertEqual(mocks["yolo"].track.call_count, 6)
        self.assertEqual(mock_update.call_count, 6)
        self.assertTrue(os.path.exists(self.marker_path))

        # Verify green Attendance Marked label rendered even on frames where recognition was skipped
        labels = [call.args[1] for call in mock_put_text.call_args_list if "Alice" in str(call.args[1])]
        self.assertEqual(labels.count("Alice | Attendance Marked"), 5)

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

            # Track yolo_id=5 for Alice (2 frames -> 1 recognition call + 1 skip),
            # then absent for 3.0s (> TRACK_TIMEOUT) forcing stale cleanup,
            # then recycled yolo_id=5 reappears for unmarked student Bob (2 frames -> 2 calls).
            det_id_5 = self._make_mock_detection(yolo_id=5)
            frame_script = [
                (0.1, det_id_5),  # Frame 1: Alice identified (recognize call #1)
                (0.1, det_id_5),  # Frame 2: Alice already marked -> SKIPPED
                (3.0, []),        # Frame 3: Empty frame after 3.0s (> 2.0s) -> purges yolo_id=5
                (0.1, det_id_5),  # Frame 4: Recycled yolo_id=5 is Bob -> MUST recognize (call #2)
                (0.1, det_id_5),  # Frame 5: Bob unmarked -> MUST recognize (call #3)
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
                "Alice | Attendance Marked",
                "Alice | Attendance Marked",
                "Bob | Detecting 0s",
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


if __name__ == "__main__":
    unittest.main()
