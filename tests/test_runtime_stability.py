"""
Unit Tests for Phase 4 (Step 4.1): Guaranteed Camera Resource Cleanup
======================================================================
Verifies production main() camera lifecycle management, try...finally cleanup,
graceful KeyboardInterrupt shutdown, unhandled exception propagation after cleanup,
normal Q/EOF exit, and camera initialization failure handling.

All tests run headlessly with mocked VideoCapture, OpenCV UI, YOLO, and DeepFace,
with temporary file paths so real attendance/biometric files are never touched.
"""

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


class TestCameraResourceCleanup(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_runtime_4_1_")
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

    def _enter_runtime_patches(self, stack: ExitStack, is_opened: bool = True):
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
        stack.enter_context(patch.object(attendance_yolo.config, "SESSION_ID", "test_step_4_1"))
        stack.enter_context(patch.object(attendance_yolo.config, "RECOGNITION_INTERVAL", 1))

        stack.enter_context(patch("attendance_yolo.verify_model_weights", return_value=True))
        stack.enter_context(patch("attendance_yolo.YOLO", return_value=mock_yolo_instance))
        stack.enter_context(patch("attendance_yolo.load_database", return_value={"Alice": [np.ones(512, dtype=np.float32)]}))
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
                    mocks = self._enter_runtime_patches(stack, is_opened=True)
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
                    mocks = self._enter_runtime_patches(stack, is_opened=True)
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
                    mocks = self._enter_runtime_patches(stack, is_opened=True)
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
            mocks = self._enter_runtime_patches(stack, is_opened=False)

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
            mocks = self._enter_runtime_patches(stack, is_opened=True)
            mocks["vc_cls"].side_effect = RuntimeError("Camera driver initialization failed")

            with self.assertLogs(attendance_yolo.logger, level="ERROR"):
                with self.assertRaises(RuntimeError):
                    attendance_yolo.main()

            mocks["cap"].release.assert_not_called()
            mocks["destroy"].assert_called_once()


if __name__ == "__main__":
    unittest.main()

