"""
AI Classroom Attendance System - Main Live Camera & Tracking Pipeline
=====================================================================
Integrates YOLOv8 body tracking with FaceNet512 facial recognition,
EMA display smoothing, and AttendanceManager session management.
"""

import os
import sys
import sqlite3
import time
import queue
import threading
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Tuple, Optional, List, Dict, Any, Callable, Iterable
import cv2
import numpy as np
from ultralytics import YOLO

from config import config
from logger import get_logger
from face_database import (
    load_database,
    recognize_face,
    recognize_face_with_liveness,
    verify_liveness_weights,
)
from attendance_manager import AttendanceManager
from cloud_sync import create_cloud_sync_worker_from_config

logger = get_logger("attendance_yolo")


def verify_model_weights(model_path: str = config.YOLO_MODEL_PATH) -> bool:
    """
    Verify that YOLO model weights file exists locally before instantiation,
    preventing unintended automatic network downloads.
    """
    if not model_path or not os.path.exists(model_path):
        logger.error(
            "YOLO model weights '%s' not found. Please provide the model weights file "
            "in the project root to prevent unexpected network downloads.",
            model_path,
        )
        return False
    return True


def process_box_coordinates(
    raw_xyxy: Tuple[float, float, float, float],
    frame_shape: Tuple[int, int],
    prev_smoothed: Optional[Tuple[int, int, int, int]] = None,
    alpha: float = config.EMA_ALPHA,
) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]]]:
    """
    Process detector bounding box into clamped raw coordinates (for recognition)
    and EMA-smoothed coordinates (for display).

    :param raw_xyxy: (x1, y1, x2, y2) from object detector.
    :param frame_shape: (height, width) of the video frame.
    :param prev_smoothed: Previous frame's smoothed display coordinates, if any.
    :param alpha: EMA weight factor for previous box (default: 0.8).
    :return: (raw_clamped_box, smoothed_display_box) or (None, None) if box is invalid.
    """
    frame_h, frame_w = frame_shape[:2]
    x1, y1, x2, y2 = map(int, raw_xyxy)

    rx1 = max(0, min(frame_w - 1, x1))
    ry1 = max(0, min(frame_h - 1, y1))
    rx2 = max(0, min(frame_w, x2))
    ry2 = max(0, min(frame_h, y2))

    if rx2 <= rx1 or ry2 <= ry1:
        return None, None

    raw_box = (rx1, ry1, rx2, ry2)

    if prev_smoothed is None:
        smoothed_box = raw_box
    else:
        px1, py1, px2, py2 = prev_smoothed
        sx1 = int(alpha * px1 + (1.0 - alpha) * rx1)
        sy1 = int(alpha * py1 + (1.0 - alpha) * ry1)
        sx2 = int(alpha * px2 + (1.0 - alpha) * rx2)
        sy2 = int(alpha * py2 + (1.0 - alpha) * ry2)
        smoothed_box = (sx1, sy1, sx2, sy2)

    return raw_box, smoothed_box


def cleanup_stale_tracks(
    track_meta: Dict[int, dict],
    id_map: Dict[int, int],
    person_names: Dict[int, str],
    name_history: Dict[int, list],
    smoothed_boxes: Dict[int, tuple],
    current_time: float,
    timeout: float = config.TRACK_TIMEOUT,
    liveness_state: Optional[Dict[int, dict]] = None,
) -> List[int]:
    """
    Purge tracks inactive for more than timeout seconds.
    Removes person_id from all state dicts and eliminates reverse mappings
    in id_map to prevent memory leaks and recycled ID collisions.

    Returns:
        List of expired person_ids that were removed.
    """
    remove_ids = []
    for pid, meta in track_meta.items():
        if current_time - meta.get("last_seen", current_time) > timeout:
            remove_ids.append(pid)

    for pid in remove_ids:
        # Purge reverse mapping from id_map
        yolo_ids_to_remove = [yid for yid, mapped_pid in id_map.items() if mapped_pid == pid]
        for yid in yolo_ids_to_remove:
            id_map.pop(yid, None)

        track_meta.pop(pid, None)
        person_names.pop(pid, None)
        name_history.pop(pid, None)
        smoothed_boxes.pop(pid, None)
        if liveness_state is not None:
            liveness_state.pop(pid, None)

    return remove_ids


def assign_or_update_track(
    yolo_id: int,
    id_map: Dict[int, int],
    track_meta: Dict[int, dict],
    current_time: float,
    next_person_id: int,
) -> Tuple[int, int, bool]:
    """
    Assign a stable person_id to a YOLO tracker ID or update an active track.

    :param yolo_id: Tracker ID emitted by YOLO/ByteTrack.
    :param id_map: Dict mapping yolo_tracker_id -> person_id.
    :param track_meta: Dict mapping person_id -> metadata (first_seen, last_seen, frame_count).
    :param current_time: Current frame timestamp.
    :param next_person_id: Next sequential person_id counter.
    :return: (person_id, updated_next_person_id, is_new_track)
    """
    if yolo_id not in id_map:
        person_id = next_person_id
        id_map[yolo_id] = person_id
        track_meta[person_id] = {
            "first_seen": current_time,
            "last_seen": current_time,
            "frame_count": 1,
        }
        return person_id, next_person_id + 1, True
    else:
        person_id = id_map[yolo_id]
        track_meta[person_id]["last_seen"] = current_time
        track_meta[person_id]["frame_count"] += 1
        return person_id, next_person_id, False


def should_run_recognition(
    person_name: Optional[str],
    frame_count: int,
    recognition_interval: int,
    attendance_mgr: AttendanceManager,
    name_history: Optional[List[str]] = None,
    liveness_valid: Optional[bool] = None,
) -> bool:
    """
    Determine whether facial recognition should run for a track on the current frame.

    Skips redundant FaceNet512 inference once a track has a reliably established
    identity that has already been marked present in the current attendance session
    and (when liveness is enforced) holds valid non-expired liveness.
    Always preserves recognition for unknown, unrecognized, ambiguous, unmarked,
    or liveness-unverified people.
    """
    if recognition_interval <= 0 or frame_count <= 0 or frame_count % recognition_interval != 0:
        return False

    if liveness_valid is False:
        return True

    if not person_name or person_name in ("Unknown", "Detecting..."):
        return True

    if name_history is not None:
        if not name_history or name_history.count(person_name) <= len(name_history) / 2:
            return True

    return not attendance_mgr.is_marked(person_name)


def is_valid_frame(ret: bool, frame: Any) -> bool:
    """Return True if cap.read() returned a usable non-empty 2D/3D image frame."""
    if not ret or frame is None or not isinstance(frame, np.ndarray):
        return False
    if frame.size == 0 or frame.ndim not in (2, 3):
        return False
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        return False
    if frame.ndim == 3 and frame.shape[2] not in (1, 3, 4):
        return False
    return True


@dataclass(frozen=True)
class RecognitionJob:
    """Immutable face recognition request queued for a tracked person_id."""

    person_id: int
    crop: np.ndarray


@dataclass(frozen=True)
class RecognitionResult:
    """Result emitted by the background recognition worker for main-thread drain."""

    person_id: int
    predicted_name: Optional[str]
    is_live: Optional[bool] = None
    liveness_score: float = 0.0
    error: Optional[str] = None


def is_liveness_valid(
    liveness_entry: Optional[dict],
    current_time: float,
    validity_seconds: float,
) -> bool:
    """Return True only when liveness is verified live and within its TTL window."""
    if not liveness_entry or liveness_entry.get("is_live") is not True:
        return False
    verified_at = liveness_entry.get("verified_at")
    if verified_at is None:
        return False
    elapsed = current_time - verified_at
    return 0.0 <= elapsed <= validity_seconds


def apply_recognition_result(
    person_id: int,
    predicted_name: Optional[str],
    track_meta: Dict[int, dict],
    person_names: Dict[int, str],
    name_history: Dict[int, List[str]],
    voting_window_size: int = config.VOTING_WINDOW_SIZE,
    liveness_state: Optional[Dict[int, dict]] = None,
    is_live: Optional[bool] = None,
    liveness_score: float = 0.0,
    current_time: Optional[float] = None,
    liveness_voting_window: int = config.LIVENESS_VOTING_WINDOW,
) -> Optional[str]:
    """
    Apply a completed recognition and liveness prediction to an active track on the main thread.

    Ignores results for expired/removed tracks so stale results never resurrect purged tracks.
    Confirmed spoof results immediately invalidate liveness and clear unconfirmed identity state.
    """
    if person_id not in track_meta:
        return None

    if liveness_state is not None:
        entry = liveness_state.setdefault(
            person_id,
            {"history": [], "is_live": None, "verified_at": None, "last_score": 0.0},
        )
        live_win = max(1, int(liveness_voting_window))
        if is_live is False:
            entry["history"].append(False)
            while len(entry["history"]) > live_win:
                entry["history"].pop(0)
            entry["is_live"] = False
            entry["verified_at"] = None
            entry["last_score"] = float(liveness_score)
            person_names.pop(person_id, None)
            name_history.pop(person_id, None)
            return None
        elif is_live is True:
            entry["history"].append(True)
            while len(entry["history"]) > live_win:
                entry["history"].pop(0)
            entry["last_score"] = float(liveness_score)
            if entry["history"].count(True) > len(entry["history"]) / 2:
                entry["is_live"] = True
                entry["verified_at"] = time.time() if current_time is None else float(current_time)
            else:
                entry["is_live"] = None
                entry["verified_at"] = None

        if is_live is not True or entry.get("is_live") is not True:
            return None

    if not predicted_name or predicted_name == "Spoof":
        return None

    history = name_history.setdefault(person_id, [])
    history.append(predicted_name)
    window_size = max(1, int(voting_window_size))
    while len(history) > window_size:
        history.pop(0)

    final_name = max(set(history), key=history.count)
    person_names[person_id] = final_name
    return final_name


class RecognitionWorker:
    """
    Single-thread asynchronous face recognition worker using a bounded
    per-track latest-job coalescing queue and non-blocking result drain.
    """

    def __init__(
        self,
        database: Dict[str, List[Any]],
        recognize_fn: Callable[..., Any],
        detector_backend: str,
        threshold: float,
        max_pending: int = 16,
        liveness_enabled: bool = False,
        liveness_threshold: float = 0.5,
        weights_dir: str = "",
    ):
        self._database = database
        self._recognize_fn = recognize_fn
        self._detector_backend = detector_backend
        self._threshold = threshold
        self._max_pending = max(1, int(max_pending))
        self._liveness_enabled = bool(liveness_enabled)
        self._liveness_threshold = float(liveness_threshold)
        self._weights_dir = str(weights_dir or "").strip()

        self._cond = threading.Condition()
        self._pending: "OrderedDict[int, RecognitionJob]" = OrderedDict()
        self._in_flight_pid: Optional[int] = None
        self._stop_requested = False
        self._results: "queue.SimpleQueue[RecognitionResult]" = queue.SimpleQueue()
        self._thread: Optional[threading.Thread] = None
        self._error_count = 0

    @property
    def pending_count(self) -> int:
        with self._cond:
            return len(self._pending)

    @property
    def in_flight_person_id(self) -> Optional[int]:
        with self._cond:
            return self._in_flight_pid

    @property
    def error_count(self) -> int:
        with self._cond:
            return self._error_count

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the single background recognition worker thread if not already running."""
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_requested = False
            self._thread = threading.Thread(
                target=self._run,
                name="FaceRecognitionWorker",
                daemon=True,
            )
            self._thread.start()

    def submit(self, person_id: int, crop: np.ndarray) -> bool:
        """
        Queue a recognition job for person_id without blocking the camera loop.

        Prevents redundant submissions while person_id is already actively being
        processed, and coalesces repeated pending submissions for the same
        person_id into at most one fresh job within the bounded capacity.
        """
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            return False

        with self._cond:
            if self._stop_requested or self._in_flight_pid == person_id:
                return False
            if person_id not in self._pending and len(self._pending) >= self._max_pending:
                return False
            self._pending[person_id] = RecognitionJob(person_id=person_id, crop=crop.copy())
            self._cond.notify()
            return True

    def discard_tracks(self, person_ids: Iterable[int]) -> int:
        """Remove queued jobs for expired tracks so inference is not wasted."""
        removed = 0
        with self._cond:
            for pid in person_ids:
                if self._pending.pop(pid, None) is not None:
                    removed += 1
            if removed:
                self._cond.notify_all()
        return removed

    def drain_results(self) -> List[RecognitionResult]:
        """Drain all completed recognition results without blocking."""
        results: List[RecognitionResult] = []
        while True:
            try:
                results.append(self._results.get_nowait())
            except queue.Empty:
                break
        return results

    def wait_until_idle(self, timeout: float = 2.0) -> bool:
        """Wait until pending queue is empty and no job is in flight, or timeout expires."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while not self._stop_requested and (self._pending or self._in_flight_pid is not None):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def request_stop(self) -> None:
        """Signal the worker to stop immediately and discard unstarted queued jobs."""
        with self._cond:
            self._stop_requested = True
            self._pending.clear()
            self._cond.notify_all()

    def wait_stopped(self, timeout: float = 2.0) -> bool:
        """Join the worker thread up to timeout without raising or self-joining."""
        thread = self._thread
        if thread is None:
            return True
        if threading.current_thread() is thread:
            return False

        thread.join(timeout=max(0.0, float(timeout)))
        if thread.is_alive():
            logger.warning(
                "Recognition worker did not terminate within %.2fs; continuing shutdown.",
                float(timeout),
            )
            return False

        self._thread = None
        return True

    def stop(self, timeout: float = 2.0) -> bool:
        """Request worker shutdown and wait up to timeout seconds."""
        self.request_stop()
        return self.wait_stopped(timeout=timeout)

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._stop_requested and not self._pending:
                    self._cond.wait()

                if self._stop_requested:
                    self._in_flight_pid = None
                    self._cond.notify_all()
                    return

                _, job = self._pending.popitem(last=False)
                self._in_flight_pid = job.person_id

            predicted: Optional[str] = None
            is_live: Optional[bool] = None
            liveness_score: float = 0.0
            error_msg: Optional[str] = None
            try:
                if self._liveness_enabled:
                    outcome = self._recognize_fn(
                        face_or_crop=job.crop,
                        database=self._database,
                        detector_backend=self._detector_backend,
                        threshold=self._threshold,
                        liveness_enabled=True,
                        liveness_threshold=self._liveness_threshold,
                        weights_dir=self._weights_dir or None,
                    )
                    predicted, _, _, is_live, liveness_score, _ = outcome
                else:
                    predicted = self._recognize_fn(
                        face_or_crop=job.crop,
                        database=self._database,
                        detector_backend=self._detector_backend,
                        threshold=self._threshold,
                    )
                    is_live = True
                    liveness_score = 1.0
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "Recognition worker error for track %d: %s",
                    job.person_id,
                    exc,
                )
            finally:
                with self._cond:
                    if not self._stop_requested:
                        self._results.put(
                            RecognitionResult(
                                person_id=job.person_id,
                                predicted_name=predicted,
                                is_live=is_live,
                                liveness_score=float(liveness_score),
                                error=error_msg,
                            )
                        )
                    self._in_flight_pid = None
                    if error_msg is not None:
                        self._error_count += 1
                    self._cond.notify_all()


def main() -> bool:
    """Run the live camera attendance tracking loop with guaranteed resource cleanup."""
    # ==============================
    # 1. Preflight Validation (Task B6 & V2.2 Liveness)
    # ==============================
    if not verify_model_weights(config.YOLO_MODEL_PATH):
        print(f"❌ Error: YOLO model weights '{config.YOLO_MODEL_PATH}' not found locally.")
        exit(1)

    if config.LIVENESS_ENABLED:
        liveness_ok, liveness_msg = verify_liveness_weights(config.LIVENESS_WEIGHTS_DIR)
        if not liveness_ok:
            logger.error("Liveness preflight failed: %s", liveness_msg)
            print(f"❌ Error: {liveness_msg}")
            return False

    logger.info("Loading YOLO model: %s", config.YOLO_MODEL_PATH)
    model = YOLO(config.YOLO_MODEL_PATH)

    logger.info("Loading face database: %s", config.DATABASE_PATH)
    face_db = load_database(config.DATABASE_PATH)
    if not face_db:
        logger.warning("Face database is empty or not found. All faces will be classified as 'Unknown'.")

    # ==============================
    # 2. Tracking State & Structures (Task B7 & V2.2 Liveness)
    # ==============================
    id_map = {}            # yolo_tracker_id -> person_id
    next_person_id = 1

    track_meta = {}        # person_id -> {first_seen, last_seen, frame_count}
    person_names = {}      # person_id -> current_majority_name
    name_history = defaultdict(list)  # person_id -> list of last N predictions
    smoothed_boxes = {}    # person_id -> (sx1, sy1, sx2, sy2)
    liveness_state = {}    # person_id -> {history, is_live, verified_at, last_score}

    # ==============================
    # 3. Attendance Manager & Optional Cloud Sync Outbox
    # ==============================
    sync_worker = None
    try:
        sync_worker = create_cloud_sync_worker_from_config(config)
    except (sqlite3.Error, OSError) as sync_err:
        logger.error(
            "Cloud sync disabled during startup (%s); continuing local attendance.",
            type(sync_err).__name__,
        )
        sync_worker = None
    attendance_mgr = AttendanceManager(
        csv_path=config.CSV_PATH,
        session_id=config.SESSION_ID if config.SESSION_ID else None,
        min_time_seconds=config.MIN_TIME_SECONDS,
        min_frames=config.MIN_FRAMES,
        max_frame_gap_seconds=config.MAX_FRAME_GAP_SECONDS,
        recovery_window_seconds=config.RECOVERY_WINDOW_SECONDS,
        session_marker_path=config.SESSION_MARKER_PATH,
        on_attendance_recorded=sync_worker.enqueue_event if sync_worker is not None else None,
    )

    # ==============================
    # 4. Open Webcam & Protected Loop
    # ==============================
    cap = None
    worker = None
    try:
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not cap.isOpened():
            logger.error("Camera index %d not accessible. Please check camera connection.", config.CAMERA_INDEX)
            print(f"❌ Camera (index {config.CAMERA_INDEX}) not accessible.")
            return False

        worker = RecognitionWorker(
            database=face_db,
            recognize_fn=recognize_face_with_liveness if config.LIVENESS_ENABLED else recognize_face,
            detector_backend=config.FACE_DETECTOR_BACKEND,
            threshold=config.RECOGNITION_THRESHOLD,
            max_pending=config.RECOGNITION_MAX_PENDING,
            liveness_enabled=config.LIVENESS_ENABLED,
            liveness_threshold=config.LIVENESS_THRESHOLD,
            weights_dir=config.LIVENESS_WEIGHTS_DIR,
        )
        worker.start()
        if sync_worker is not None:
            sync_worker.start()

        session_status = "RESUMING recovered session" if attendance_mgr.was_resumed else "Starting NEW session"
        logger.info(
            "AI Classroom Attendance System Started (%s | Session ID: %s)",
            session_status,
            attendance_mgr.session_id,
        )
        print("🚀 AI Classroom Attendance System Started")
        print(f"Session Status: {session_status}")
        print(f"Session ID: {attendance_mgr.session_id}")
        print("Press 'q' to quit")

        prev_time = 0
        consecutive_read_failures = 0
        max_read_failures = max(0, int(config.MAX_CAMERA_READ_FAILURES))

        # ==============================
        # 5. Main Camera Loop
        # ==============================
        while True:
            ret, frame = cap.read()
            if not is_valid_frame(ret, frame):
                consecutive_read_failures += 1
                if consecutive_read_failures > max_read_failures:
                    logger.error(
                        "Camera stream lost: %d consecutive invalid or failed frame reads exceeded limit (%d). Stopping safely.",
                        consecutive_read_failures,
                        max_read_failures,
                    )
                    print(f"❌ Camera stream lost after {consecutive_read_failures} consecutive failed reads.")
                    return False

                if consecutive_read_failures == 1:
                    logger.warning(
                        "Transient camera frame read failure detected (1/%d allowed); continuing...",
                        max_read_failures,
                    )
                else:
                    logger.debug(
                        "Transient camera frame read failure (%d/%d).",
                        consecutive_read_failures,
                        max_read_failures,
                    )
                continue

            if consecutive_read_failures > 0:
                logger.info(
                    "Camera stream recovered after %d consecutive failed read(s).",
                    consecutive_read_failures,
                )
                consecutive_read_failures = 0

            # Resize frame for optimal FPS
            frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            frame_h, frame_w = frame.shape[:2]

            curr_time = time.time()
            fps = int(1.0 / (curr_time - prev_time)) if prev_time != 0 else 0
            prev_time = curr_time

            # Track people using YOLOv8
            results = model.track(
                frame,
                classes=[0],
                conf=config.YOLO_CONF,
                persist=True,
                tracker=config.YOLO_TRACKER,
                verbose=False,
            )

            annotated = frame.copy()
            current_time = time.time()

            # ==============================
            # Stale Track Cleanup & Tracker-ID Memory Purge (Task B7)
            # MUST run BEFORE processing current frame detections so recycled IDs start fresh!
            # ==============================
            removed_ids = cleanup_stale_tracks(
                track_meta=track_meta,
                id_map=id_map,
                person_names=person_names,
                name_history=name_history,
                smoothed_boxes=smoothed_boxes,
                current_time=current_time,
                timeout=config.TRACK_TIMEOUT,
                liveness_state=liveness_state,
            )
            if removed_ids:
                worker.discard_tracks(removed_ids)

            # Drain completed async recognition results on the main thread before evaluating detections
            for recog_result in worker.drain_results():
                if recog_result.error is None:
                    apply_recognition_result(
                        person_id=recog_result.person_id,
                        predicted_name=recog_result.predicted_name,
                        track_meta=track_meta,
                        person_names=person_names,
                        name_history=name_history,
                        voting_window_size=config.VOTING_WINDOW_SIZE,
                        liveness_state=liveness_state if config.LIVENESS_ENABLED else None,
                        is_live=recog_result.is_live,
                        liveness_score=recog_result.liveness_score,
                        current_time=current_time,
                        liveness_voting_window=config.LIVENESS_VOTING_WINDOW,
                    )

            for r in results:
                if r.boxes is None:
                    continue

                for box in r.boxes:
                    if box.id is None:
                        continue

                    yolo_id = int(box.id[0])

                    # Assign or update stable person_id using production helper
                    person_id, next_person_id, is_new_track = assign_or_update_track(
                        yolo_id=yolo_id,
                        id_map=id_map,
                        track_meta=track_meta,
                        current_time=current_time,
                        next_person_id=next_person_id,
                    )

                    # ==============================
                    # Raw vs Smoothed Coordinates (Tasks B3)
                    # ==============================
                    raw_box, smoothed_box = process_box_coordinates(
                        raw_xyxy=box.xyxy[0],
                        frame_shape=(frame_h, frame_w),
                        prev_smoothed=smoothed_boxes.get(person_id),
                        alpha=config.EMA_ALPHA,
                    )
                    if raw_box is None:
                        continue

                    smoothed_boxes[person_id] = smoothed_box
                    rx1, ry1, rx2, ry2 = raw_box
                    sx1, sy1, sx2, sy2 = smoothed_box

                    # Recognition on raw person crop (Tasks B1 & B3)
                    person_crop = frame[ry1:ry2, rx1:rx2]
                    if person_crop.size == 0:
                        continue

                    frames = track_meta[person_id]["frame_count"]
                    liveness_entry = liveness_state.get(person_id)
                    live_valid = (
                        is_liveness_valid(liveness_entry, current_time, config.LIVENESS_VALIDITY_SECONDS)
                        if config.LIVENESS_ENABLED
                        else True
                    )

                    # Submit asynchronous recognition periodically unless marked with valid liveness
                    if should_run_recognition(
                        person_name=person_names.get(person_id),
                        frame_count=frames,
                        recognition_interval=config.RECOGNITION_INTERVAL,
                        attendance_mgr=attendance_mgr,
                        name_history=name_history.get(person_id),
                        liveness_valid=live_valid if config.LIVENESS_ENABLED else None,
                    ):
                        worker.submit(person_id, person_crop)

                    name = person_names.get(person_id, "Detecting...")

                    # ==============================
                    # Attendance & Presence Evaluation (Gated on Liveness)
                    # ==============================
                    if config.LIVENESS_ENABLED and liveness_entry and liveness_entry.get("is_live") is False:
                        label = "Spoof Detected | Blocked"
                        color = (0, 0, 255)
                    elif config.LIVENESS_ENABLED and not live_valid:
                        if name not in ("Unknown", "Detecting..."):
                            label = f"{name} | Verifying Liveness"
                        else:
                            label = "Detecting... | Verifying Liveness"
                        color = (0, 255, 255)
                    elif name not in ("Unknown", "Detecting..."):
                        is_marked, status = attendance_mgr.update_presence(name, current_time)
                        color = (0, 255, 0) if is_marked else (0, 255, 255)
                        label = f"{name} | {status}"
                    elif name == "Unknown":
                        status = "Unknown"
                        color = (0, 0, 255)
                        label = f"{name} | {status}"
                    else:
                        status = "Detecting..."
                        color = (0, 255, 255)
                        label = f"{name} | {status}"

                    # Draw bounding box using smoothed display coordinates
                    cv2.rectangle(annotated, (sx1, sy1), (sx2, sy2), color, 2)
                    cv2.putText(
                        annotated,
                        label,
                        (sx1, max(20, sy1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

            # Show FPS
            cv2.putText(
                annotated,
                f"FPS: {fps}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.imshow("AI Attendance System", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        logger.info("AI Attendance System stopped safely.")
        print("🛑 System stopped")
        return True

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received. AI Attendance System stopped safely.")
        print("\n🛑 System stopped (KeyboardInterrupt)")
        return True

    except Exception as exc:
        logger.exception("Unhandled error in main camera loop: %s", exc)
        raise

    finally:
        if worker is not None:
            try:
                worker.request_stop()
            except Exception as cleanup_err:
                logger.warning("Error signaling recognition worker stop during cleanup: %s", cleanup_err)
        if cap is not None:
            try:
                cap.release()
            except Exception as cleanup_err:
                logger.warning("Error releasing camera during cleanup: %s", cleanup_err)
        try:
            cv2.destroyAllWindows()
        except Exception as cleanup_err:
            logger.warning("Error closing OpenCV windows during cleanup: %s", cleanup_err)
        if worker is not None:
            try:
                worker.wait_stopped(timeout=config.WORKER_SHUTDOWN_TIMEOUT)
            except Exception as cleanup_err:
                logger.warning("Error waiting for recognition worker shutdown: %s", cleanup_err)
        if sync_worker is not None:
            try:
                sync_worker.stop(timeout=config.CLOUD_SYNC_SHUTDOWN_TIMEOUT)
            except Exception as cleanup_err:
                logger.warning("Error stopping cloud sync worker during cleanup: %s", cleanup_err)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
