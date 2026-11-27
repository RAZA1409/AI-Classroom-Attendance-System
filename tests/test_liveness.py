"""
Unit & Integration Tests for V2.2 FasNet Liveness Detection / Anti-Spoofing
===========================================================================
Covers:
- Local FasNet weight verification (missing, empty, SHA-256 mismatch, corrupt payload)
  with strict prevention of automatic/silent remote downloads.
- Real PyTorch MiniFASNet loading (weights_only=True, DataParallel prefix handling)
  and Fasnet.analyze() API compatibility.
- Spoof rejection skipping FaceNet512 embedding extraction, plus FasNet score semantics.
- Inconclusive/error liveness states failing closed without falling back to FaceNet512.
- Main-thread liveness state: TTL expiry, immediate spoof invalidation, track cleanup,
  recycled tracker IDs, worker errors, and attendance gating.
- Unchanged offline enrollment pipeline (build_face_database) even without liveness weights.
"""

import csv
import hashlib
import os
import pickle
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch
import numpy as np

# Ensure project root is in Python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import attendance_yolo
import face_database
from attendance_yolo import apply_recognition_result, is_liveness_valid
from build_face_database import build_face_database
from config import SystemConfig
from face_database import (
    FASNET_WEIGHT_SPECS,
    clear_liveness_model_cache,
    evaluate_liveness,
    recognize_face_with_liveness,
    verify_liveness_weights,
)
from tests.test_runtime_stability import _RuntimeTestBase


class TestLivenessUnit(unittest.TestCase):
    """Unit tests for local FasNet weight validation, inference, and enrollment isolation."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_liveness_")
        clear_liveness_model_cache()

    def tearDown(self):
        clear_liveness_model_cache()
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def _make_sharp_crop(self, w: int = 120, h: int = 160) -> np.ndarray:
        rng = np.random.default_rng(42)
        return rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)

    def test_missing_and_empty_liveness_weights_fail_without_downloading(self):
        """Missing or 0-byte weights return actionable error and never invoke gdown/Fasnet."""
        missing_dir = os.path.join(self.test_dir, "missing_weights")
        os.makedirs(missing_dir, exist_ok=True)

        with patch("deepface.commons.weight_utils.download_weights_if_necessary") as mock_dl:
            ok, msg = verify_liveness_weights(missing_dir)
            self.assertFalse(ok)
            self.assertIn(FASNET_WEIGHT_SPECS[0]["filename"], msg)
            self.assertIn(FASNET_WEIGHT_SPECS[1]["filename"], msg)
            self.assertIn("Automatic downloads are disabled", msg)
            mock_dl.assert_not_called()

        # Create 0-byte files -> still fail closed
        for spec in FASNET_WEIGHT_SPECS:
            with open(os.path.join(missing_dir, spec["filename"]), "wb"):
                pass

        with patch("deepface.commons.weight_utils.download_weights_if_necessary") as mock_dl:
            ok_zero, msg_zero = verify_liveness_weights(missing_dir)
            self.assertFalse(ok_zero)
            self.assertIn("empty 0-byte", msg_zero)
            mock_dl.assert_not_called()

    def test_sha256_integrity_verification_and_corrupt_weights_fail_closed(self):
        """SHA-256 mismatch and corrupt/non-weights files fail closed without bypass."""
        weights_dir = os.path.join(self.test_dir, "bad_weights")
        os.makedirs(weights_dir, exist_ok=True)

        p1 = os.path.join(weights_dir, FASNET_WEIGHT_SPECS[0]["filename"])
        p2 = os.path.join(weights_dir, FASNET_WEIGHT_SPECS[1]["filename"])
        with open(p1, "wb") as f:
            f.write(b"not_a_valid_torch_checkpoint_1")
        with open(p2, "wb") as f:
            f.write(b"not_a_valid_torch_checkpoint_2")

        actual_h1 = hashlib.sha256(b"not_a_valid_torch_checkpoint_1").hexdigest()
        ok_bad_hash, msg_bad_hash = verify_liveness_weights(
            weights_dir,
            expected_sha256={FASNET_WEIGHT_SPECS[0]["filename"]: "0" * 64},
        )
        self.assertFalse(ok_bad_hash)
        self.assertIn("SHA-256 mismatch", msg_bad_hash)

        ok_good_hash, _ = verify_liveness_weights(
            weights_dir,
            expected_sha256={FASNET_WEIGHT_SPECS[0]["filename"]: actual_h1},
        )
        self.assertTrue(ok_good_hash)

        # Corrupt checkpoint fails safely at load time without bypassing or downloading
        with patch("deepface.commons.weight_utils.download_weights_if_necessary") as mock_dl:
            is_live, score, reason = evaluate_liveness(
                self._make_sharp_crop(),
                {"x": 20, "y": 20, "w": 60, "h": 60},
                weights_dir=weights_dir,
            )
            self.assertIsNone(is_live)
            self.assertEqual(score, 0.0)
            self.assertIn("unavailable", reason.lower())
            mock_dl.assert_not_called()

    def test_real_minifasnet_checkpoint_loading_and_analyze_api_compatibility(self):
        """
        Save real MiniFASNetV2 and DataParallel-prefixed MiniFASNetV1SE state dicts locally,
        load them via weights_only=True without downloads, and run Fasnet.analyze().
        """
        import torch
        from deepface.models.spoofing import FasNetBackbone

        weights_dir = os.path.join(self.test_dir, "real_arch_weights")
        os.makedirs(weights_dir, exist_ok=True)

        m1 = FasNetBackbone.MiniFASNetV2(conv6_kernel=(5, 5))
        m2 = FasNetBackbone.MiniFASNetV1SE(conv6_kernel=(5, 5))
        # Exercise DataParallel "module." prefix stripping on second model
        prefixed_m2 = {f"module.{k}": v for k, v in m2.state_dict().items()}

        torch.save(m1.state_dict(), os.path.join(weights_dir, FASNET_WEIGHT_SPECS[0]["filename"]))
        torch.save(prefixed_m2, os.path.join(weights_dir, FASNET_WEIGHT_SPECS[1]["filename"]))

        with patch("deepface.commons.weight_utils.download_weights_if_necessary") as mock_dl:
            is_live, score, reason = evaluate_liveness(
                self._make_sharp_crop(160, 200),
                {"x": 30, "y": 20, "w": 70, "h": 80},
                liveness_threshold=0.0,
                weights_dir=weights_dir,
            )
            mock_dl.assert_not_called()

        self.assertIn(is_live, (True, False))
        self.assertTrue(0.0 <= score <= 1.0)
        self.assertTrue(bool(reason))

    def test_spoof_detection_skips_embedding_extraction_and_handles_score_semantics(self):
        """
        When FasNet reports is_real=False (even with high spoof confidence 0.96 >= threshold 0.5),
        recognize_face_with_liveness flags Spoof and never calls extract_embedding().
        """
        mock_fasnet = MagicMock()
        # FasNet score=0.96 here is spoof-class confidence while is_real=False!
        mock_fasnet.analyze.return_value = (False, 0.96)

        with patch("face_database.detect_single_face") as mock_det, patch(
            "face_database._load_fasnet_model", return_value=mock_fasnet
        ), patch("face_database.extract_embedding") as mock_emb:
            mock_det.return_value = (
                np.ones((80, 80, 3), dtype=np.float32),
                {"x": 15, "y": 15, "w": 60, "h": 60},
                "OK",
            )
            name, sim, area, is_live, live_score, reason = recognize_face_with_liveness(
                face_or_crop=self._make_sharp_crop(),
                database={"Alice": [np.ones(512, dtype=np.float32)]},
                liveness_enabled=True,
                liveness_threshold=0.5,
            )

        self.assertEqual(name, "Spoof")
        self.assertEqual(sim, 0.0)
        self.assertIs(is_live, False)
        self.assertAlmostEqual(live_score, 0.96, places=4)
        self.assertIn("Spoof", reason)
        mock_emb.assert_not_called()

    def test_missing_weights_during_recognition_fails_closed_without_fallback(self):
        """
        If weights are missing when recognize_face_with_liveness runs, it must NOT
        fall back to FaceNet512 embedding extraction and must NOT trigger downloads.
        """
        missing_dir = os.path.join(self.test_dir, "absent_weights")
        os.makedirs(missing_dir, exist_ok=True)

        with patch("face_database.detect_single_face") as mock_det, patch(
            "face_database.extract_embedding"
        ) as mock_emb, patch("deepface.commons.weight_utils.download_weights_if_necessary") as mock_dl:
            mock_det.return_value = (
                np.ones((80, 80, 3), dtype=np.float32),
                {"x": 15, "y": 15, "w": 60, "h": 60},
                "OK",
            )
            name, sim, _, is_live, live_score, reason = recognize_face_with_liveness(
                face_or_crop=self._make_sharp_crop(),
                database={"Alice": [np.ones(512, dtype=np.float32)]},
                liveness_enabled=True,
                weights_dir=missing_dir,
            )

        self.assertEqual(name, "Unknown")
        self.assertEqual(sim, 0.0)
        self.assertIsNone(is_live)
        self.assertEqual(live_score, 0.0)
        self.assertIn("unavailable", reason.lower())
        mock_emb.assert_not_called()
        mock_dl.assert_not_called()

    def test_low_confidence_live_prediction_fails_closed_without_embedding(self):
        """When is_real=True but score < LIVENESS_THRESHOLD, fail closed without embedding."""
        mock_fasnet = MagicMock()
        mock_fasnet.analyze.return_value = (True, 0.42)

        with patch("face_database.detect_single_face") as mock_det, patch(
            "face_database._load_fasnet_model", return_value=mock_fasnet
        ), patch("face_database.extract_embedding") as mock_emb:
            mock_det.return_value = (
                np.ones((80, 80, 3), dtype=np.float32),
                {"x": 15, "y": 15, "w": 60, "h": 60},
                "OK",
            )
            name, _, _, is_live, live_score, reason = recognize_face_with_liveness(
                face_or_crop=self._make_sharp_crop(),
                database={"Alice": [np.ones(512, dtype=np.float32)]},
                liveness_enabled=True,
                liveness_threshold=0.60,
            )

        self.assertEqual(name, "Unknown")
        self.assertIsNone(is_live)
        self.assertAlmostEqual(live_score, 0.42, places=4)
        self.assertIn("below threshold", reason.lower())
        mock_emb.assert_not_called()

    def test_live_face_permits_embedding_and_identity_matching(self):
        """When FasNet passes above threshold, FaceNet512 matches the enrolled identity."""
        mock_fasnet = MagicMock()
        mock_fasnet.analyze.return_value = (True, 0.91)
        unit_emb = np.ones(512, dtype=np.float32)

        with patch("face_database.detect_single_face") as mock_det, patch(
            "face_database._load_fasnet_model", return_value=mock_fasnet
        ), patch("face_database.extract_embedding", return_value=unit_emb) as mock_emb:
            mock_det.return_value = (
                np.ones((80, 80, 3), dtype=np.float32),
                {"x": 15, "y": 15, "w": 60, "h": 60},
                "OK",
            )
            name, sim, _, is_live, live_score, reason = recognize_face_with_liveness(
                face_or_crop=self._make_sharp_crop(),
                database={"Alice": [unit_emb]},
                liveness_enabled=True,
                liveness_threshold=0.5,
            )

        self.assertEqual(name, "Alice")
        self.assertAlmostEqual(sim, 1.0, places=5)
        self.assertIs(is_live, True)
        self.assertAlmostEqual(live_score, 0.91, places=4)
        self.assertEqual(reason, "Match confirmed")
        mock_emb.assert_called_once()

    def test_enrollment_pipeline_unaffected_without_liveness_weights(self):
        """Offline build_face_database() continues to enroll static photos even if FasNet weights are absent."""
        mock_students = os.path.join(self.test_dir, "students")
        student_a = os.path.join(mock_students, "Alice")
        os.makedirs(student_a, exist_ok=True)
        with open(os.path.join(student_a, "alice_0.jpg"), "wb") as f:
            f.write(b"IMG_BYTES")

        db_path = os.path.join(self.test_dir, "face_embeddings.pkl")
        missing_weights = os.path.join(self.test_dir, "no_liveness_weights")
        os.makedirs(missing_weights, exist_ok=True)

        with patch.object(face_database.config, "LIVENESS_WEIGHTS_DIR", missing_weights), patch(
            "build_face_database.detect_single_face",
            return_value=(np.ones((60, 60, 3)), {"x": 10, "y": 10, "w": 60, "h": 60}, "OK"),
        ), patch("build_face_database.extract_embedding", return_value=np.ones(512, dtype=np.float32)), patch(
            "cv2.imread", return_value=np.ones((100, 100, 3), dtype=np.uint8)
        ):
            self.assertTrue(build_face_database(students_dir=mock_students, output_path=db_path))

        with open(db_path, "rb") as f:
            loaded = pickle.load(f)
        self.assertIn("Alice", loaded)

    def test_unsafe_pickle_checkpoint_rejected_without_execution_by_weights_only(self):
        """
        A syntactically valid PyTorch .pth checkpoint carrying an arbitrary-execution
        pickle __reduce__ payload must be rejected by weights_only=True without running it,
        and fail closed without invoking extract_embedding().
        """
        import torch

        class _UnsafePicklePayload:
            def __init__(self, target_dir: str):
                self.target_dir = target_dir

            def __reduce__(self):
                return (os.makedirs, (self.target_dir, 0o777, True))

        weights_dir = os.path.join(self.test_dir, "unsafe_pickle_weights")
        os.makedirs(weights_dir, exist_ok=True)
        canary_dir = os.path.join(self.test_dir, "should_never_be_created")

        payload = _UnsafePicklePayload(canary_dir)
        for spec in FASNET_WEIGHT_SPECS:
            torch.save(payload, os.path.join(weights_dir, spec["filename"]))

        with patch("face_database.detect_single_face") as mock_det, patch(
            "face_database.extract_embedding"
        ) as mock_emb:
            mock_det.return_value = (
                np.ones((80, 80, 3), dtype=np.float32),
                {"x": 15, "y": 15, "w": 60, "h": 60},
                "OK",
            )
            name, sim, _, is_live, live_score, reason = recognize_face_with_liveness(
                face_or_crop=self._make_sharp_crop(),
                database={"Alice": [np.ones(512, dtype=np.float32)]},
                liveness_enabled=True,
                weights_dir=weights_dir,
            )

        self.assertFalse(
            os.path.exists(canary_dir),
            "Unsafe pickle payload executed! torch.load(weights_only=True) failed to block it.",
        )
        self.assertEqual(name, "Unknown")
        self.assertEqual(sim, 0.0)
        self.assertIsNone(is_live)
        self.assertEqual(live_score, 0.0)
        self.assertIn("unavailable", reason.lower())
        mock_emb.assert_not_called()


class TestLivenessIntegration(_RuntimeTestBase):
    """Integration tests verifying attendance_yolo.main() liveness gating, expiry, and cleanup."""

    def test_preflight_missing_liveness_weights_aborts_before_camera_or_download(self):
        """When LIVENESS_ENABLED=True and weights are missing, main() aborts safely before VideoCapture."""
        missing_dir = os.path.join(self.test_dir, "missing_liveness")
        os.makedirs(missing_dir, exist_ok=True)

        with ExitStack() as stack:
            mock_yolo = stack.enter_context(patch("attendance_yolo.YOLO"))
            mock_vc = stack.enter_context(patch("attendance_yolo.cv2.VideoCapture"))
            mock_dl = stack.enter_context(patch("deepface.commons.weight_utils.download_weights_if_necessary"))
            stack.enter_context(patch("attendance_yolo.verify_model_weights", return_value=True))
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_ENABLED", True))
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_WEIGHTS_DIR", missing_dir))
            stack.enter_context(patch.object(attendance_yolo.config, "CSV_PATH", self.csv_path))
            stack.enter_context(patch.object(attendance_yolo.config, "SESSION_MARKER_PATH", self.marker_path))
            stack.enter_context(patch.object(attendance_yolo.config, "SESSION_ID", "liveness_preflight"))

            with self.assertLogs(attendance_yolo.logger, level="ERROR") as log_ctx:
                result = attendance_yolo.main()

        self.assertFalse(result)
        self.assertTrue(any("Liveness preflight failed" in m for m in log_ctx.output))
        mock_yolo.assert_not_called()
        mock_vc.assert_not_called()
        mock_dl.assert_not_called()

    def test_spoof_blocks_attendance_even_beyond_min_frames_and_min_time(self):
        """
        A spoofed track running > MIN_FRAMES and > MIN_TIME_SECONDS never triggers
        AttendanceManager.update_presence() and writes 0 CSV rows.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="liveness_spoof_block", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.3))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 3))
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_ENABLED", True))
            mock_put_text = stack.enter_context(patch("attendance_yolo.cv2.putText"))

            stack.enter_context(
                patch(
                    "attendance_yolo.recognize_face_with_liveness",
                    return_value=("Spoof", 0.0, {"x": 10, "y": 10, "w": 50, "h": 50}, False, 0.95, "Spoof detected"),
                )
            )
            mock_update = stack.enter_context(
                patch.object(attendance_yolo.AttendanceManager, "update_presence", autospec=True)
            )

            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            det = self._make_mock_detection(yolo_id=1)

            def read_gen():
                for idx in range(8):
                    if idx > 0 and mocks["workers"]:
                        mocks["workers"][-1].wait_until_idle(timeout=2.0)
                    sim_clock[0] += 0.1
                    mocks["yolo"].track.return_value = det
                    if idx == 7:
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
        mock_update.assert_not_called()
        self.assertFalse(os.path.exists(self.csv_path))
        labels = [c.args[1] for c in mock_put_text.call_args_list if not str(c.args[1]).startswith("FPS:")]
        self.assertIn("Spoof Detected | Blocked", labels)

    def test_spoof_invalidates_prior_live_state_and_blocks_attendance(self):
        """
        If check 1 passes liveness ('Alice') and check 2 detects a spoof before MIN_FRAMES
        completes, liveness is immediately invalidated and Alice is NOT marked.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="liveness_invalidate", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 4))
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_ENABLED", True))

            responses = [
                ("Alice", 0.92, {"x": 10, "y": 10, "w": 50, "h": 50}, True, 0.94, "Live"),
                ("Spoof", 0.0, {"x": 10, "y": 10, "w": 50, "h": 50}, False, 0.97, "Spoof detected"),
                ("Spoof", 0.0, {"x": 10, "y": 10, "w": 50, "h": 50}, False, 0.96, "Spoof detected"),
                ("Spoof", 0.0, {"x": 10, "y": 10, "w": 50, "h": 50}, False, 0.95, "Spoof detected"),
                ("Spoof", 0.0, {"x": 10, "y": 10, "w": 50, "h": 50}, False, 0.95, "Spoof detected"),
            ]
            stack.enter_context(patch("attendance_yolo.recognize_face_with_liveness", side_effect=responses))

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
            result = attendance_yolo.main()

        self.assertTrue(result)
        self.assertFalse(os.path.exists(self.csv_path))

    def test_liveness_ttl_expires_and_requires_fresh_verification(self):
        """
        Once LIVENESS_VALIDITY_SECONDS elapses without a fresh live confirmation,
        liveness expires, attendance stops advancing, and recognition re-triggers on interval.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="liveness_ttl_expire", recognition_interval=2)
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_ENABLED", True))
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_VALIDITY_SECONDS", 1.0))
            stack.enter_context(patch.object(attendance_yolo.config, "TRACK_TIMEOUT", 5.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 5))
            mock_put_text = stack.enter_context(patch("attendance_yolo.cv2.putText"))

            mock_recog = stack.enter_context(
                patch(
                    "attendance_yolo.recognize_face_with_liveness",
                    side_effect=[
                        ("Alice", 0.92, {}, True, 0.93, "Live"),   # frame 2 -> drained at frame 3
                        ("Unknown", 0.0, {}, None, 0.0, "No face"),  # frame 4 (blurry; keeps t_verified)
                        ("Alice", 0.93, {}, True, 0.94, "Live"),   # frame 6 (re-verifies after 1.5s expiry!)
                    ],
                )
            )
            mock_update = stack.enter_context(
                patch.object(
                    attendance_yolo.AttendanceManager,
                    "update_presence",
                    wraps=attendance_yolo.AttendanceManager.update_presence,
                    autospec=True,
                )
            )

            # Frame 1..2: verifying; Frame 3: live (t=0.0s); Frame 4: +0.2s (live);
            # Frame 5: +1.2s (total since verified = 1.4s > 1.0s TTL -> EXPIRED!);
            # Frame 6: +0.1s (expired, interval=6%2==0 -> re-runs!); Frame 7: +0.1s (fresh live!)
            deltas = [0.1, 0.1, 0.1, 0.2, 1.2, 0.1, 0.1]
            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            det = self._make_mock_detection(yolo_id=1)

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
        self.assertEqual(mock_recog.call_count, 3)
        # Frames 3, 4 (live) and 7 (re-verified live) called update_presence; expired frames 5 & 6 did NOT
        self.assertEqual(mock_update.call_count, 3)
        labels = [c.args[1] for c in mock_put_text.call_args_list if not str(c.args[1]).startswith("FPS:")]
        self.assertIn("Alice | Verifying Liveness", labels)

    def test_recycled_tracker_id_cannot_inherit_prior_liveness(self):
        """
        When live track Alice expires after TRACK_TIMEOUT, liveness_state is purged and a
        recycled yolo_id starts unverified — if the new occupant is a spoof, it is blocked.
        """
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="liveness_recycle", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_ENABLED", True))
            stack.enter_context(patch.object(attendance_yolo.config, "TRACK_TIMEOUT", 2.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 1))

            stack.enter_context(
                patch(
                    "attendance_yolo.recognize_face_with_liveness",
                    side_effect=[
                        ("Alice", 0.93, {}, True, 0.95, "Live"),
                        ("Alice", 0.93, {}, True, 0.95, "Live"),
                        ("Spoof", 0.0, {}, False, 0.96, "Spoof detected"),
                        ("Spoof", 0.0, {}, False, 0.96, "Spoof detected"),
                    ],
                )
            )
            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            det_id_5 = self._make_mock_detection(yolo_id=5)

            frame_script = [
                (0.1, det_id_5),  # Frame 1: Alice live submitted
                (0.1, det_id_5),  # Frame 2: Alice marked
                (3.0, []),        # Frame 3: > TRACK_TIMEOUT -> purges pid=1 & liveness_state[1]
                (0.1, det_id_5),  # Frame 4: recycled yolo_id=5 -> must verify liveness fresh (spoof submitted)
                (0.1, det_id_5),  # Frame 5: spoof blocked!
            ]

            def read_gen():
                for idx, (dt, res) in enumerate(frame_script):
                    if idx > 0 and mocks["workers"]:
                        mocks["workers"][-1].wait_until_idle(timeout=2.0)
                    sim_clock[0] += dt
                    mocks["yolo"].track.return_value = res
                    if idx == len(frame_script) - 1:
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
            rows = list(csv.reader(f))[1:]
        self.assertEqual([r[1] for r in rows], ["Alice"])

    def test_liveness_worker_exception_does_not_crash_and_recovers(self):
        """Exceptions in recognize_face_with_liveness are logged safely without crashing main()."""
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="liveness_worker_err", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_ENABLED", True))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 2))

            stack.enter_context(
                patch(
                    "attendance_yolo.recognize_face_with_liveness",
                    side_effect=[
                        RuntimeError("FasNet runtime error"),
                        ("Alice", 0.91, {}, True, 0.92, "Live"),
                        ("Alice", 0.91, {}, True, 0.92, "Live"),
                        ("Alice", 0.91, {}, True, 0.92, "Live"),
                    ],
                )
            )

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
        self.assertTrue(any("Recognition worker error" in m for m in log_ctx.output))
        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual([r[1] for r in rows], ["Alice"])

    def test_config_liveness_defaults_and_env_overrides(self):
        """Verify V2.2 liveness config defaults and environment variable overrides."""
        with patch.dict(os.environ, {}, clear=False):
            for key in (
                "LIVENESS_ENABLED",
                "LIVENESS_THRESHOLD",
                "LIVENESS_VALIDITY_SECONDS",
                "LIVENESS_VOTING_WINDOW",
                "LIVENESS_WEIGHTS_DIR",
            ):
                os.environ.pop(key, None)
            cfg_default = SystemConfig()
            self.assertTrue(cfg_default.LIVENESS_ENABLED)
            self.assertEqual(cfg_default.LIVENESS_THRESHOLD, 0.5)
            self.assertEqual(cfg_default.LIVENESS_VALIDITY_SECONDS, 6.0)
            self.assertEqual(cfg_default.LIVENESS_VOTING_WINDOW, 3)
            self.assertEqual(cfg_default.LIVENESS_WEIGHTS_DIR, "")

        with patch.dict(
            os.environ,
            {
                "LIVENESS_ENABLED": "false",
                "LIVENESS_THRESHOLD": "0.75",
                "LIVENESS_VALIDITY_SECONDS": "12.0",
                "LIVENESS_VOTING_WINDOW": "5",
                "LIVENESS_WEIGHTS_DIR": "models/anti_spoof",
            },
        ):
            cfg_override = SystemConfig()
            self.assertFalse(cfg_override.LIVENESS_ENABLED)
            self.assertEqual(cfg_override.LIVENESS_THRESHOLD, 0.75)
            self.assertEqual(cfg_override.LIVENESS_VALIDITY_SECONDS, 12.0)
            self.assertEqual(cfg_override.LIVENESS_VOTING_WINDOW, 5)
            self.assertEqual(cfg_override.LIVENESS_WEIGHTS_DIR, "models/anti_spoof")

    def test_spoof_followed_by_insufficient_live_confirmations_remains_blocked(self):
        """
        With LIVENESS_VOTING_WINDOW=3, a spoof followed by only one live check ([False, True])
        is a 1/2 tie and must remain blocked without granting attendance or identity;
        a second live check ([False, True, True] = 2/3) is required to unlock presence.
        """
        # 1. Direct state-machine verification of [False, True] -> blocked, [False, True, True] -> live
        track_meta = {1: {"first_seen": 100.0, "last_seen": 100.1, "frame_count": 1}}
        person_names = {}
        name_history = {}
        liveness_state = {}

        # Step 1: Spoof
        apply_recognition_result(
            1, "Spoof", track_meta, person_names, name_history,
            liveness_state=liveness_state, is_live=False, liveness_score=0.95,
            current_time=100.1, liveness_voting_window=3,
        )
        self.assertIs(liveness_state[1]["is_live"], False)
        self.assertFalse(is_liveness_valid(liveness_state[1], 100.1, 6.0))
        self.assertNotIn(1, person_names)

        # Step 2: Single live check -> [False, True] (insufficient: 1 <= 2/2)
        apply_recognition_result(
            1, "Alice", track_meta, person_names, name_history,
            liveness_state=liveness_state, is_live=True, liveness_score=0.92,
            current_time=100.2, liveness_voting_window=3,
        )
        self.assertEqual(liveness_state[1]["history"], [False, True])
        self.assertIsNone(liveness_state[1]["is_live"])
        self.assertIsNone(liveness_state[1]["verified_at"])
        self.assertFalse(is_liveness_valid(liveness_state[1], 100.2, 6.0))
        self.assertNotIn(1, person_names)
        self.assertNotIn(1, name_history)

        # Step 3: Second live check -> [False, True, True] (2/3 majority -> authorized)
        res = apply_recognition_result(
            1, "Alice", track_meta, person_names, name_history,
            liveness_state=liveness_state, is_live=True, liveness_score=0.93,
            current_time=100.3, liveness_voting_window=3,
        )
        self.assertEqual(res, "Alice")
        self.assertEqual(liveness_state[1]["history"], [False, True, True])
        self.assertIs(liveness_state[1]["is_live"], True)
        self.assertTrue(is_liveness_valid(liveness_state[1], 100.3, 6.0))

        # 2. End-to-end main() verification: [False, True] yields 0 update_presence calls & 0 CSV rows
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="liveness_tie_block", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_ENABLED", True))
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_VOTING_WINDOW", 3))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.0))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 1))

            stack.enter_context(
                patch(
                    "attendance_yolo.recognize_face_with_liveness",
                    side_effect=[
                        ("Spoof", 0.0, {}, False, 0.96, "Spoof"),
                        ("Alice", 0.92, {}, True, 0.94, "Live"),
                        ("Alice", 0.92, {}, True, 0.94, "Live"),
                    ],
                )
            )
            mock_update = stack.enter_context(
                patch.object(
                    attendance_yolo.AttendanceManager,
                    "update_presence",
                    wraps=attendance_yolo.AttendanceManager.update_presence,
                    autospec=True,
                )
            )
            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            det = self._make_mock_detection(yolo_id=1)

            def read_gen():
                # Frame 1 -> submits Spoof; Frame 2 -> drains Spoof, submits Live #1;
                # Frame 3 -> drains [False, True] (still blocked -> 0 update_presence calls!)
                for idx in range(3):
                    if idx > 0 and mocks["workers"]:
                        mocks["workers"][-1].wait_until_idle(timeout=2.0)
                    sim_clock[0] += 0.1
                    mocks["yolo"].track.return_value = det
                    if idx == 2:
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
        mock_update.assert_not_called()
        self.assertFalse(os.path.exists(self.csv_path))

    def test_true_false_true_recovery_clears_prior_identity_and_preserves_attendance_gating(self):
        """
        Verifies the [True, False, True] sequence under LIVENESS_VOTING_WINDOW=3:
        - Check 1 (True, 'Alice') authorizes Alice.
        - Check 2 (False, 'Spoof') immediately revokes liveness AND clears prior 'Alice'
          voting history so an attacker cannot carry forward pre-spoof identity votes.
        - Check 3 (True, 'Bob') reaches 2/3 majority ([True, False, True]), restores live
          status, and initializes clean history ['Bob'] without any leftover 'Alice' vote.
        - In main(), a spoof pause between live frames prevents gap-duration inflation.
        """
        track_meta = {1: {"first_seen": 100.0, "last_seen": 100.1, "frame_count": 1}}
        person_names = {}
        name_history = {}
        liveness_state = {}

        # Check 1: Live 'Alice'
        apply_recognition_result(
            1, "Alice", track_meta, person_names, name_history,
            liveness_state=liveness_state, is_live=True, liveness_score=0.92,
            current_time=100.1, liveness_voting_window=3,
        )
        self.assertEqual(person_names[1], "Alice")
        self.assertEqual(name_history[1], ["Alice"])
        self.assertTrue(is_liveness_valid(liveness_state[1], 100.1, 6.0))

        # Check 2: Spoof invalidates liveness AND wipes Alice's voting history
        apply_recognition_result(
            1, "Spoof", track_meta, person_names, name_history,
            liveness_state=liveness_state, is_live=False, liveness_score=0.97,
            current_time=100.2, liveness_voting_window=3,
        )
        self.assertEqual(liveness_state[1]["history"], [True, False])
        self.assertIs(liveness_state[1]["is_live"], False)
        self.assertFalse(is_liveness_valid(liveness_state[1], 100.2, 6.0))
        self.assertNotIn(1, person_names)
        self.assertNotIn(1, name_history)

        # Check 3: Live 'Bob' -> [True, False, True] (2/3 majority) -> clean ['Bob'] history
        res = apply_recognition_result(
            1, "Bob", track_meta, person_names, name_history,
            liveness_state=liveness_state, is_live=True, liveness_score=0.91,
            current_time=100.3, liveness_voting_window=3,
        )
        self.assertEqual(res, "Bob")
        self.assertEqual(liveness_state[1]["history"], [True, False, True])
        self.assertTrue(is_liveness_valid(liveness_state[1], 100.3, 6.0))
        self.assertEqual(person_names[1], "Bob")
        self.assertEqual(name_history[1], ["Bob"])

        # End-to-end main() check: [True ('Alice'), False ('Spoof'), True ('Alice')] over dt > MAX_FRAME_GAP
        # does not mark attendance prematurely until sufficient live duration & frames accumulate.
        with ExitStack() as stack:
            mocks = self._enter_runtime_patches(stack, session_id="liveness_tft_recover", recognition_interval=1)
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_ENABLED", True))
            stack.enter_context(patch.object(attendance_yolo.config, "LIVENESS_VOTING_WINDOW", 3))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_TIME_SECONDS", 0.3))
            stack.enter_context(patch.object(attendance_yolo.config, "MIN_FRAMES", 3))
            stack.enter_context(patch.object(attendance_yolo.config, "MAX_FRAME_GAP_SECONDS", 0.25))

            stack.enter_context(
                patch(
                    "attendance_yolo.recognize_face_with_liveness",
                    side_effect=[
                        ("Alice", 0.92, {}, True, 0.94, "Live"),   # frame 1 -> drained frame 2 (live #1)
                        ("Spoof", 0.0, {}, False, 0.97, "Spoof"),  # frame 2 -> drained frame 3 (spoof gap!)
                        ("Alice", 0.92, {}, True, 0.94, "Live"),   # frame 3 -> drained frame 4 ([T, F, T] live #2)
                        ("Alice", 0.92, {}, True, 0.94, "Live"),   # frame 4 -> drained frame 5 (dt=0.2, tot=0.2s)
                        ("Alice", 0.92, {}, True, 0.94, "Live"),   # frame 5 -> drained frame 6 (dt=0.2, tot=0.4s >= 0.3s, frames=4 >= 3 -> MARKED!)
                        ("Alice", 0.92, {}, True, 0.94, "Live"),   # frame 6 -> pre-mark interval submit
                    ],
                )
            )
            deltas = [0.1, 0.1, 0.4, 0.4, 0.2, 0.2]
            sim_clock = [1700000000.0]
            stack.enter_context(patch("time.time", side_effect=lambda: sim_clock[0]))
            det = self._make_mock_detection(yolo_id=1)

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
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Alice")
        # Spoof gap (+0.4s, +0.4s) was NOT credited; recorded duration is 0s (0.4s int=0s)
        self.assertEqual(rows[0][3], "0s")


if __name__ == "__main__":
    unittest.main()
