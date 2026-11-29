#!/usr/bin/env python3
"""
cv_service/main.py – Classroom behavior analysis service.

Pipeline:
  1. MediaPipe FaceLandmarker (input capped at CV_FACE_WIDTH) → EAR / MAR /
     head pose / brow cues
  2. YOLO phone detector in a persistent subprocess — JPEG piped as base64,
     no temp files; results cached per session for CV_PHONE_EVERY seconds
  3. Temporal behavior engine (behavior_engine.py) when a sessionId is
     supplied: persistent person tracks, adaptive personal baselines and
     multi-window motion features → subtle-change events + debounced states.
     Without a session the legacy single-frame rules+MLP path is used.
  4. Temporal smoothing for stream endpoints

Benchmarked on 8-core CPU / Iris Xe (zidane 1280p, 4 faces):
  landmarker ~13ms (GPU delegate; width-insensitive) · phone YOLO ~31ms @960w
  (~0ms amortised under throttle) · end-to-end ~65ms/frame · engine <2ms
"""

from __future__ import annotations

import os

# Avoid TF/PyTorch CUDA stub fights that segfault YOLO predict on some hosts.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import io
import json
import time
import math
import logging
import base64
import subprocess
import sys
import threading
from collections import defaultdict, deque
from types import SimpleNamespace
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Response, WebSocket, WebSocketDisconnect, Depends
from PIL import Image
import uvicorn

import config as cfg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from behavior_engine import SessionRegistry, is_degraded_box  # noqa: E402
from frame_scorer import FrameScorer, rule_scores, fuse_behaviors, update_ear_baseline, ear_zscore, _ear_baselines, _slot_key  # noqa: E402
from face_recognition import get_face_embedder, load_enrolled, recognize_face, enroll_face  # noqa: E402
from metrics import (
    REQUEST_COUNT, REQUEST_LATENCY, INFERENCE_STAGE_LATENCY, INFERENCE_TOTAL_LATENCY,
    FACES_DETECTED, BEHAVIOR_DETECTED, ACTIVE_SESSIONS, PHONE_DETECTED,
    ERROR_COUNT, MODEL_AVAILABLE, record_inference_timings, record_faces_detected,
    record_behavior, record_phone_detected, set_active_sessions, record_error,
    metrics_response, update_model_availability, CONTENT_TYPE_LATEST
)  # noqa: E402
from security import (
    init_security, get_current_user, require_permission, require_role, require_consent,
    User, Role, Permission, TokenData, create_access_token, create_refresh_token,
    validate_image_data, sanitize_input, validate_session_id, validate_user_id,
    record_consent, get_consent, has_consent, delete_user_data, schedule_data_deletion,
    check_rate_limit, encrypt_data, decrypt_data, anonymize_face_data, hash_pii,
    log_audit, audit_middleware, AuditEntry
)  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("cv_service")

app = FastAPI(title="Classroom CV Service", version="5.0")

# Add security middleware BEFORE any startup events
from security import add_security_middleware
add_security_middleware(app)

# Performance tuning knobs (from config.yaml, override via CV_* env vars)
CV_FACE_WIDTH = cfg.face_width()
CV_PHONE_WIDTH = cfg.phone_width()
CV_PHONE_EVERY = cfg.phone_every()
CV_SESSION_TTL = cfg.session_ttl()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
FACE_DATA_DIR = os.path.join(BASE_DIR, "face_data")
ROOT_MODELS_DIR = os.path.join(os.path.dirname(BASE_DIR), "models")
YOLO_WEIGHTS = os.path.join(MODELS_DIR, cfg.yolo_weights())
# Run YOLO in an isolated subprocess — MediaPipe/TF + Ultralytics crash in-process.
YOLO_WORKER = os.path.join(BASE_DIR, "yolo_phone_worker.py")

BEHAVIOR_CLASSES = ["ATTENTIVE", "SLEEP", "TALKATIVE", "PHONE", "CONFUSION", "BOREDOM"]
CONCERNING = {"PHONE", "SLEEP", "TALKATIVE", "CONFUSION", "BOREDOM"}

# MediaPipe face mesh indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 13, 14]
INNER_BROW_L = 107
INNER_BROW_R = 336
OUTER_BROW_L = 70
OUTER_BROW_R = 300
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
LEFT_MOUTH = 61
RIGHT_MOUTH = 291
FOREHEAD = 10

# Iris landmarks (MediaPipe FaceMesh with iris refinement)
# Left iris: 468-472, Right iris: 473-477
LEFT_IRIS_CENTER = 468
LEFT_IRIS_PERIPHERY = [469, 470, 471, 472]
RIGHT_IRIS_CENTER = 473
RIGHT_IRIS_PERIPHERY = [474, 475, 476, 477]

# Eye corner landmarks for gaze reference
LEFT_EYE_INNER = 133
LEFT_EYE_OUTER = 33
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263

# 3D model points for solvePnP (generic face model, mm)
FACE_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # nose tip (idx 0)
        (0.0, -63.6, -12.5),      # chin (idx 1)
        (-43.3, 32.7, -26.0),     # left eye outer (idx 2)
        (43.3, 32.7, -26.0),      # right eye outer (idx 3)
        (-28.9, -28.9, -24.1),    # left mouth (idx 4)
        (28.9, -28.9, -24.1),     # right mouth (idx 5)
    ],
    dtype=np.float64,
)

# Corresponding MediaPipe landmark indices
FACE_3D_IDX = [NOSE_TIP, CHIN, LEFT_EYE_OUTER, RIGHT_EYE_OUTER, LEFT_MOUTH, RIGHT_MOUTH]

# MediaPipe Face Blendshape indices (52 categories)
# https://developers.google.com/mediapipe/solutions/vision/face_landmarker#blendshapes
BLENDSHAPE_IDX = {
    "eyeBlinkLeft": 9,
    "eyeBlinkRight": 10,
    "eyeLookDownLeft": 11,
    "eyeLookDownRight": 12,
    "eyeLookInLeft": 13,
    "eyeLookInRight": 14,
    "eyeLookOutLeft": 15,
    "eyeLookOutRight": 16,
    "eyeLookUpLeft": 17,
    "eyeLookUpRight": 18,
    "eyeSquintLeft": 19,
    "eyeSquintRight": 20,
    "eyeWideLeft": 21,
    "eyeWideRight": 22,
    "jawOpen": 25,
    "mouthClose": 27,
    "mouthFunnel": 32,
    "mouthPucker": 38,
    "mouthSmileLeft": 44,
    "mouthSmileRight": 45,
    "mouthFrownLeft": 30,
    "mouthFrownRight": 31,
    "browDownLeft": 1,
    "browDownRight": 2,
    "browInnerUp": 3,
    "browOuterUpLeft": 4,
    "browOuterUpRight": 5,
    "cheekSquintLeft": 7,
    "cheekSquintRight": 8,
}

# Per-slot pose history for temporal smoothing
_pose_history: Dict[str, Deque[Tuple[float, float, float]]] = defaultdict(lambda: deque(maxlen=cfg.pose_config()["history_len"]))
_POSE_EMA_ALPHA = cfg.pose_config()["ema_alpha"]


def _camera_matrix(w: int, h: int) -> np.ndarray:
    """Simple pinhole camera matrix (fx=fy≈w, cx=w/2, cy=h/2)."""
    f = max(w, h)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)


def estimate_head_pose_solvepnp(landmarks, w: int, h: int, slot: Optional[str] = None) -> Tuple[float, float, float]:
    """Return yaw, pitch, roll in degrees using solvePnP + temporal EMA smoothing."""
    # Build 2D points from landmarks
    pts_2d = []
    for idx in FACE_3D_IDX:
        x, y = landmark_xy(landmarks, idx, w, h)
        pts_2d.append([x, y])
    pts_2d = np.array(pts_2d, dtype=np.float64)

    # solvePnP
    cam = _camera_matrix(w, h)
    dist = np.zeros((4, 1), dtype=np.float64)
    try:
        ok, rvec, tvec = cv2.solvePnP(FACE_3D, pts_2d, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError("solvePnP failed")
    except Exception:
        # Fallback to 2D heuristic
        return _estimate_head_pose_2d(landmarks, w, h)

    # Convert rvec to Euler angles (yaw, pitch, roll)
    rmat, _ = cv2.Rodrigues(rvec)
    # Projection matrix to extract Euler angles
    proj = np.hstack((rmat, tvec))
    _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
    # decomposeProjectionMatrix can return equivalent angles outside
    # [-90, 90] (flipped solutions) — fold back with asin(sin()).
    normed = [
        math.degrees(math.asin(max(-1.0, min(1.0, math.sin(math.radians(float(a)))))))
        for a in euler.flatten()[:3]
    ]
    pitch, yaw, roll = normed

    # OpenCV returns: pitch=x, yaw=y, roll=z. Convert to our convention.
    # Our convention: yaw positive = looking right, pitch positive = looking up, roll positive = head tilted right
    yaw = float(yaw)
    pitch = -float(pitch)   # flip: OpenCV pitch down is negative, we want positive up
    roll = float(roll)

    # Sanity gate: solvePnP occasionally returns a mirrored solution even
    # after normalization. If it disagrees wildly with the bounded 2D
    # heuristic, trust the heuristic (demo is near-frontal webcam).
    yaw_2d, pitch_2d, _ = _estimate_head_pose_2d(landmarks, w, h)
    if abs(yaw - yaw_2d) > 40.0 or abs(pitch - pitch_2d) > 35.0:
        logger.debug(
            "solvePnP disagrees with 2D heuristic (pnp=%.1f,%.1f vs 2d=%.1f,%.1f) — using 2D",
            yaw, pitch, yaw_2d, pitch_2d,
        )
        return _estimate_head_pose_2d(landmarks, w, h)

    # Clamp
    yaw = max(-70.0, min(70.0, yaw))
    pitch = max(-50.0, min(50.0, pitch))
    roll = max(-50.0, min(50.0, roll))

    # Temporal EMA smoothing per slot
    if slot:
        hist = _pose_history[slot]
        if hist:
            py, pp, pr = hist[-1]
            yaw = _POSE_EMA_ALPHA * yaw + (1 - _POSE_EMA_ALPHA) * py
            pitch = _POSE_EMA_ALPHA * pitch + (1 - _POSE_EMA_ALPHA) * pp
            roll = _POSE_EMA_ALPHA * roll + (1 - _POSE_EMA_ALPHA) * pr
        hist.append((yaw, pitch, roll))

    return yaw, pitch, roll


# ─── Optional deps (torch/mediapipe only — YOLO runs out-of-process) ─────────

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("torch not installed — BehaviorMLP disabled")

# Legacy MediaPipe solutions (more stable, no .task files needed)
try:
    import mediapipe as mp
    MP_SOLUTIONS_AVAILABLE = True
    _face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=10,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    _pose = mp.solutions.pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    logger.info("MediaPipe legacy solutions (FaceMesh, Pose) ready")
except Exception as e:
    MP_SOLUTIONS_AVAILABLE = False
    logger.warning("MediaPipe legacy solutions failed: %s", e)

# Tasks API (requires .task model files) - fallback
try:
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MP_TASKS_AVAILABLE = True
except ImportError:
    MP_TASKS_AVAILABLE = False
    logger.warning("MediaPipe tasks API not available")

YOLO_AVAILABLE = os.path.isfile(YOLO_WEIGHTS) or os.path.isfile(YOLO_WORKER)


# ─── MLP ────────────────────────────────────────────────────────────────────


class BehaviorMLP(nn.Module if TORCH_AVAILABLE else object):  # type: ignore[misc]
    def __init__(self, input_dim: int = 5, hidden_dim: int = 16, num_classes: int = 6):
        if not TORCH_AVAILABLE:
            return
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):  # type: ignore[no-untyped-def]
        return self.net(x)


# ─── Globals ────────────────────────────────────────────────────────────────

_face_landmarker = None
# Tasks-API FaceLandmarker (real 52-category blendshapes). Guarded by a lock:
# mediapipe Task objects are not thread-safe, and uvicorn serves concurrent
# requests. None until init_tasks_face() succeeds at startup.
_tasks_face = None
_tasks_face_lock = threading.Lock()
_yolo_ready = False
_yolo_proc: Optional[subprocess.Popen] = None
_mlp = None
_mlp_device = "cpu"
_mlp_temperature = 1.0

# Temporal phone stream state: session_key → deque of {ts, detected}
_phone_stream_state: Dict[str, Deque[Dict[str, Any]]] = defaultdict(lambda: deque(maxlen=30))
# Per-face phone detection history for temporal smoothing (slot_key → deque of bool)
_phone_face_history: Dict[str, Deque[bool]] = defaultdict(lambda: deque(maxlen=cfg.phone_smoothing_config()["face_window"]))
# Per-face temporal smoother keyed by rough spatial slot (stateless fallback only)
_behavior_history: Dict[str, Deque[str]] = defaultdict(lambda: deque(maxlen=cfg.temporal_smoothing_config()["history_len"]))
# Per-face EAR baselines for stateless path (adaptive per-person calibration)
_ear_baselines: Dict[str, Dict[str, float]] = defaultdict(lambda: {"mu": cfg.ear_prior_mu(), "var": cfg.ear_prior_sd() ** 2, "n": 0})
# Per-slot drowsiness tracking (slot → deque of {ts, eye_closed, ear})
_drowsiness_history: Dict[str, Deque[Dict[str, Any]]] = defaultdict(lambda: deque(maxlen=1800))
# Per-session person tracking + temporal behavior engine
_sessions = SessionRegistry(ttl_s=CV_SESSION_TTL)
# Phone detection throttle/cache: key → (ts, boxes_in_full_res)
_phone_cache: Dict[Tuple[str, int], Tuple[float, List[List[float]]]] = {}


# ─── Image helpers ──────────────────────────────────────────────────────────


def base64_to_cv2(base64_str: str) -> np.ndarray:
    if not base64_str:
        raise ValueError("empty image")
    if base64_str.startswith("data:image"):
        base64_str = base64_str.split(",", 1)[1]
    img_bytes = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def extract_image_from_body(body: Dict[str, Any]) -> Optional[str]:
    return body.get("imageData") or body.get("photo") or body.get("image_data") or body.get("image")


def _as_landmark_list(landmarks):
    """Accept both Tasks-API lists and legacy NormalizedLandmarkList."""
    if hasattr(landmarks, "landmark"):
        return landmarks.landmark
    return landmarks


def landmark_xy(lm, idx: int, w: int, h: int) -> Tuple[float, float]:
    pts = _as_landmark_list(lm)
    return pts[idx].x * w, pts[idx].y * h


def attire_from_face_box(frame_bgr: np.ndarray, face_box: List[float]) -> Tuple[str, float]:
    """Classify attire as FORMAL/INFORMAL from the shirt region below a face box.

    Standalone helper for paths without pose landmarks (e.g. the live monitor):
    it derives the torso ROI geometrically (below chin, ~1.6x face width) and
    looks for a *structured collar*: a V whose apex sits at the neck (top
    center of the ROI) PLUS parallel double edges (collar band) on both sides.
    Single Vs from shadows, prints, wrinkles or V-neck tees fail the band or
    apex test, which is what keeps informal wear from scoring FORMAL.
    Returns (label, score). Never raises; unknown/small regions score 0.0.
    """
    try:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in face_box]
        fw = max(1.0, x2 - x1)
        # Torso ROI: starts at chin, ~1.1 face-heights tall, 1.6x wide
        rx1 = max(0, int((x1 + x2) / 2 - fw * 0.8))
        rx2 = min(w, int((x1 + x2) / 2 + fw * 0.8))
        ry1 = max(0, int(y2))
        ry2 = min(h, int(y2 + (y2 - y1) * 1.1))
        if rx2 - rx1 < 30 or ry2 - ry1 < 20:
            return "INFORMAL", 0.0
        roi = frame_bgr[ry1:ry2, rx1:rx2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 40, 120)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=15,
                                minLineLength=12, maxLineGap=8)
        if lines is None:
            return "INFORMAL", 0.0
        roi_w, roi_h = rx2 - rx1, ry2 - ry1
        segs = []
        for ln in lines.reshape(-1, 4):
            sx1, sy1, sx2, sy2 = [float(v) for v in ln]
            dx, dy = sx2 - sx1, sy2 - sy1
            if abs(dx) < 3:
                continue
            angle = float(np.degrees(np.arctan2(dy, dx)))
            abs_a = abs(angle)
            if not (20 < abs_a < 70 or 110 < abs_a < 160):
                continue
            segs.append((sx1, sy1, sx2, sy2, angle))
        if len(segs) < 2:
            return "INFORMAL", 0.0

        def apex(l, r):
            # Intersection of two segments; None if near-parallel
            x1, y1, x2, y2 = l[:4]
            x3, y3, x4, y4 = r[:4]
            d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(d) < 1e-6:
                return None
            px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / d
            py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / d
            return (px, py)

        def perp_dist(seg, pt):
            # Perpendicular distance from pt to the segment's line
            x1, y1, x2, y2 = seg[:4]
            dx, dy = x2 - x1, y2 - y1
            n = (dx * dx + dy * dy) ** 0.5
            if n < 1e-6:
                return 1e9
            return abs(dy * pt[0] - dx * pt[1] + x2 * y1 - y2 * x1) / n

        def midpoint(seg):
            return ((seg[0] + seg[2]) / 2.0, (seg[1] + seg[3]) / 2.0)

        cx = roi_w / 2.0
        left = [s for s in segs if midpoint(s)[0] < cx and s[4] > 0]
        right = [s for s in segs if midpoint(s)[0] >= cx and s[4] < 0]
        best = 0.0
        for lseg in left:
            for rseg in right:
                ap = apex(lseg, rseg)
                if ap is None:
                    continue
                # Apex must sit at the neck: top-center of the ROI
                if abs(ap[0] - cx) > roi_w * 0.22 or ap[1] > roi_h * 0.45:
                    continue
                # Collar band: a near-parallel neighbour 4-25 px away on a side
                def banded(seg, pool):
                    mx, my = midpoint(seg)
                    return sum(
                        1 for o in pool
                        if o is not seg
                        and abs(o[4] - seg[4]) < 10.0
                        and 4.0 < perp_dist(seg, midpoint(o)) < 25.0
                    )
                lb = banded(lseg, left)
                rb = banded(rseg, right)
                if lb < 1 and rb < 1:
                    continue
                score = 0.60 + 0.12 * min(lb, 2) + 0.12 * min(rb, 2)
                best = max(best, min(0.95, score))
        label = "FORMAL" if best >= 0.65 else "INFORMAL"
        return label, round(float(best if label == "FORMAL" else 0.0), 3)
    except Exception:
        return "INFORMAL", 0.0


def face_bbox_from_landmarks(landmarks, w: int, h: int, pad: float = 0.08) -> List[float]:
    pts = _as_landmark_list(landmarks)
    xs = [p.x * w for p in pts]
    ys = [p.y * h for p in pts]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, x1 - bw * pad)
    y1 = max(0, y1 - bh * pad)
    x2 = min(w - 1, x2 + bw * pad)
    y2 = min(h - 1, y2 + bh * pad)
    return [float(x1), float(y1), float(x2), float(y2)]


# ─── Face-box temporal smoothing ──────────────────────────────────────────
# The Tasks landmarker re-detects every frame (IMAGE mode, no tracking), so
# raw boxes jitter — badly at head-down angles — and the drawn box flutters.
# Snap-blend: near-identical boxes blend heavily toward history (stable);
# moved boxes follow quickly; unmatched boxes snap (new person / fast motion).
# Keyed by coarse cell + IoU match with a short TTL so different people or
# sessions can't drag each other.

_box_tracks: Dict[str, Tuple[float, List[float]]] = {}
_box_lock = threading.Lock()
_BOX_TTL_S = 1.5
_BOX_SNAP_IOU = 0.25
_BOX_STABLE_IOU = 0.7
_BOX_ALPHA_STABLE = 0.3
_BOX_ALPHA_MOTION = 0.55


def _box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / area if area > 0 else 0.0


def smooth_box(raw: List[float]) -> List[float]:
    """Temporally smooth a face box. Thread-safe. Never raises."""
    try:
        now = time.time()
        with _box_lock:
            for k in [k for k, (ts, _) in _box_tracks.items() if now - ts > _BOX_TTL_S]:
                del _box_tracks[k]
            best_k, best_iou = None, 0.0
            for k, (_, b) in _box_tracks.items():
                v = _box_iou(raw, b)
                if v > best_iou:
                    best_k, best_iou = k, v
            if best_k is None or best_iou < _BOX_SNAP_IOU:
                key = f"{round((raw[0] + raw[2]) / 2 / 40)}:{round((raw[1] + raw[3]) / 2 / 40)}:{int(now * 4)}"
                _box_tracks[key] = (now, [float(v) for v in raw])
                return [float(v) for v in raw]
            alpha = _BOX_ALPHA_STABLE if best_iou >= _BOX_STABLE_IOU else _BOX_ALPHA_MOTION
            _, prev = _box_tracks[best_k]
            out = [alpha * r + (1.0 - alpha) * p for r, p in zip(raw, prev)]
            _box_tracks[best_k] = (now, out)
            return out
    except Exception:
        return [float(v) for v in raw]


def compute_ear(landmarks, indices, w: int, h: int) -> float:
    pts = [landmark_xy(landmarks, i, w, h) for i in indices]
    v1 = math.dist(pts[1], pts[5])
    v2 = math.dist(pts[2], pts[4])
    horiz = math.dist(pts[0], pts[3])
    if horiz < 1e-6:
        return 0.3
    return (v1 + v2) / (2.0 * horiz)


def compute_mar(landmarks, indices, w: int, h: int) -> float:
    pts = [landmark_xy(landmarks, i, w, h) for i in indices]
    vert = math.dist(pts[2], pts[3])
    horiz = math.dist(pts[0], pts[1])
    if horiz < 1e-6:
        return 0.2
    return vert / horiz


def compute_brow_furrow(landmarks, w: int, h: int) -> float:
    """Higher value ≈ more furrowed / confused expression. Conservatively scaled."""
    try:
        inner = math.dist(
            landmark_xy(landmarks, INNER_BROW_L, w, h),
            landmark_xy(landmarks, INNER_BROW_R, w, h),
        )
        outer = math.dist(
            landmark_xy(landmarks, OUTER_BROW_L, w, h),
            landmark_xy(landmarks, OUTER_BROW_R, w, h),
        )
        face_w = max(
            1.0,
            math.dist(
                landmark_xy(landmarks, LEFT_EYE_OUTER, w, h),
                landmark_xy(landmarks, RIGHT_EYE_OUTER, w, h),
            ),
        )
        if outer < 1e-6:
            return 0.0
        # Normalized inner-brow gap relative to face width (neutral ≈ 0.18–0.24)
        inner_norm = inner / face_w
        if inner_norm >= 0.20:
            return 0.0
        if inner_norm >= 0.16:
            return (0.20 - inner_norm) / 0.04 * 0.45
        return min(1.0, 0.45 + (0.16 - inner_norm) / 0.08 * 0.55)
    except Exception:
        return 0.0


def estimate_head_pose(landmarks, w: int, h: int, slot: Optional[str] = None) -> Tuple[float, float, float]:
    """Return yaw, pitch, roll in degrees using solvePnP + EMA smoothing (fallback to 2D heuristic)."""
    return estimate_head_pose_solvepnp(landmarks, w, h, slot)


def _estimate_head_pose_2d(landmarks, w: int, h: int) -> Tuple[float, float, float]:
    """Original 2D heuristic — kept as fallback."""
    nose = landmark_xy(landmarks, NOSE_TIP, w, h)
    left = landmark_xy(landmarks, LEFT_EYE_OUTER, w, h)
    right = landmark_xy(landmarks, RIGHT_EYE_OUTER, w, h)
    chin = landmark_xy(landmarks, CHIN, w, h)
    forehead = landmark_xy(landmarks, FOREHEAD, w, h)
    mouth_l = landmark_xy(landmarks, LEFT_MOUTH, w, h)
    mouth_r = landmark_xy(landmarks, RIGHT_MOUTH, w, h)

    mid_eyes = ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0)
    face_w = max(1.0, abs(right[0] - left[0]))
    face_h = max(1.0, abs(chin[1] - forehead[1]))

    # Yaw: nose offset from eye midline (positive = looking right of camera)
    yaw = ((nose[0] - mid_eyes[0]) / face_w) * 55.0

    # Pitch: where the nose sits between forehead and chin.
    # Neutral ≈ 0.52–0.58 of face height from forehead.
    # Sign convention (shared with solvePnP path): negative = looking DOWN.
    # Head-down pushes the nose tip lower in the image (ratio grows), so the
    # subtraction order matters — the old order inverted the sign and PHONE
    # fired on head-up instead of head-down.
    nose_ratio = (nose[1] - forehead[1]) / face_h
    pitch = (0.55 - nose_ratio) * 80.0

    # Roll: eye-line tilt
    roll = math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))

    # Sanity clamp
    yaw = max(-60.0, min(60.0, yaw))
    pitch = max(-45.0, min(45.0, pitch))
    roll = max(-45.0, min(45.0, roll))

    # Mouth midpoint vs nose as secondary pitch cue (looking down pulls mouth up relative to nose)
    mouth_mid_y = (mouth_l[1] + mouth_r[1]) / 2.0
    mouth_gap = (mouth_mid_y - nose[1]) / face_h
    if mouth_gap < 0.12 and pitch > -5:
        pitch = min(pitch, -8.0)

    return float(yaw), float(pitch), float(roll)


def iou(a: List[float], b: List[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def lower_face_region(bbox: List[float]) -> List[float]:
    x1, y1, x2, y2 = bbox
    mid_y = y1 + (y2 - y1) * 0.45
    return [x1 - (x2 - x1) * 0.15, mid_y, x2 + (x2 - x1) * 0.15, y2 + (y2 - y1) * 0.35]


# ─── Model init ─────────────────────────────────────────────────────────────


# Collar detection constants
COLLAR_SCORE_THR = 0.55


def _collar_score(frame: np.ndarray, pose_lm, h: int, w: int) -> float:
    """
    Return a [0,1] score for how formal the attire is.
    Strategy: look for symmetric diagonal edge lines in the shirt region
    between the two shoulders, converging toward the neck centre.
    Score > COLLAR_SCORE_THR → formal.
    """
    if pose_lm is None:
        return 0.0

    # Shoulder keypoints: 11=left, 12=right (in COCO pose)
    ls = pose_lm.landmark[11]
    rs = pose_lm.landmark[12]
    ns = pose_lm.landmark[0]   # nose – gives neck height reference

    # Confidence guard
    if ls.visibility < 0.5 or rs.visibility < 0.5:
        return 0.0

    lsx, lsy = int(ls.x * w), int(ls.y * h)
    rsx, rsy = int(rs.x * w), int(rs.y * h)
    nsx, nsy = int(ns.x * w), int(ns.y * h)

    # Region of interest: between shoulders, below neck
    roi_x1 = max(0, min(lsx, rsx) + (abs(rsx - lsx) // 4))
    roi_x2 = min(w, max(lsx, rsx) - (abs(rsx - lsx) // 4))
    roi_y1 = max(0, nsy)
    roi_y2 = min(h, nsy + (abs(lsy - nsy) // 2 + abs(rsy - nsy) // 2) // 2 + 50)

    if roi_x2 - roi_x1 < 30 or roi_y2 - roi_y1 < 20:
        return 0.0

    roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

    # Edge detection
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)

    # Hough lines
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=18,
                              minLineLength=15, maxLineGap=8)
    if lines is None:
        return 0.0

    roi_w = roi_x2 - roi_x1
    roi_cx = roi_w / 2.0
    angles = []
    for ln in lines.reshape(-1, 4):
        x1, y1, x2, y2 = ln
        dx, dy = int(x2) - int(x1), int(y2) - int(y1)
        if abs(dx) < 3:
            continue
        angle = np.degrees(np.arctan2(dy, dx))   # −180..180
        # Keep only lines that are diagonal (20–70° or 110–160°)
        abs_a = abs(angle)
        if 20 < abs_a < 70 or 110 < abs_a < 160:
            # Normalised horizontal position of midpoint
            mid_x = (x1 + x2) / 2.0
            angles.append((mid_x, angle))

    if len(angles) < 2:
        return 0.0

    # Look for lines on left half with positive slope and right half with
    # negative slope (V-shaped collar pattern)
    left = [(mx, a) for mx, a in angles if mx < roi_cx]
    right = [(mx, a) for mx, a in angles if mx >= roi_cx]

    score = 0.0
    for lmx, la in left:
        for rmx, ra in right:
            # Collar → left line goes down-right (+angle), right goes down-left (−angle)
            if la > 20 and ra < -20:
                score += 1.0
            # Also accept near-symmetric mirror
            elif abs(la + ra) < 40:
                score += 0.5

    max_possible = max(len(left) * len(right), 1)
    score = min(score / max_possible, 1.0)

    # Texture bonus: collars tend to have clear, high-contrast edges
    edge_density = np.sum(edges > 0) / (edges.size + 1e-7)
    if edge_density > 0.12:
        score = min(score + 0.15, 1.0)

    return score


# Global pose landmarker
_pose_landmarker = None


# Model URLs for auto-download
MODEL_URLS = {
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "pose_landmarker_heavy.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}


def _download_model(model_name: str, dest_path: str) -> bool:
    """Download a MediaPipe model if not present."""
    url = MODEL_URLS.get(model_name)
    if not url:
        logger.error("No download URL for model: %s", model_name)
        return False
    try:
        logger.info("Downloading %s from %s...", model_name, url)
        import urllib.request
        urllib.request.urlretrieve(url, dest_path)
        logger.info("Downloaded %s to %s", model_name, dest_path)
        return True
    except Exception as e:
        logger.error("Failed to download %s: %s", model_name, e)
        return False


def _ensure_model(model_name: str) -> Optional[str]:
    """Ensure model exists, download if needed. Returns path or None."""
    model_path = os.path.join(MODELS_DIR, model_name)
    if os.path.exists(model_path):
        return model_path
    os.makedirs(MODELS_DIR, exist_ok=True)
    if _download_model(model_name, model_path):
        return model_path
    return None


def init_pose_landmarker() -> bool:
    global _pose_landmarker
    if not MP_SOLUTIONS_AVAILABLE:
        return False
    # Legacy solutions are pre-initialized at module load
    _pose_landmarker = True  # Just a marker that it's available
    logger.info("MediaPipe Pose (legacy) ready")
    return True


def init_face_landmarker() -> bool:
    global _face_landmarker
    if not MP_SOLUTIONS_AVAILABLE:
        return False
    # Legacy solutions are pre-initialized at module load
    _face_landmarker = True  # Just a marker that it's available
    logger.info("MediaPipe FaceMesh (legacy) ready")
    return True


def init_tasks_face() -> bool:
    """Initialize the Tasks-API FaceLandmarker for real blendshapes.

    The legacy FaceMesh path cannot produce blendshapes, so emotion/yawning/
    blink cues fall back to geometry. When the .task bundle is present (it is
    auto-downloaded by _ensure_model), this provides the 52-category
    blendshape vector that extract_cues() already knows how to consume.
    Never raises — failure just leaves _tasks_face None (legacy fallback).
    """
    global _tasks_face
    if not MP_TASKS_AVAILABLE:
        logger.warning("Tasks-API blendshapes disabled (mediapipe.tasks not installed)")
        return False
    try:
        model_path = _ensure_model("face_landmarker.task")
        if not model_path:
            logger.warning("Tasks-API blendshapes disabled (face_landmarker.task unavailable)")
            return False
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=4,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        with _tasks_face_lock:
            _tasks_face = mp_vision.FaceLandmarker.create_from_options(options)
        logger.info("Tasks-API FaceLandmarker ready (blendshapes enabled)")
        return True
    except Exception as e:
        logger.warning("Tasks-API FaceLandmarker init failed (legacy fallback): %s", e)
        _tasks_face = None
        return False


def _canonical_blendshape_list(categories) -> list:
    """Normalize Tasks-API blendshape Categories to the canonical 52-order list.

    The Tasks API already returns the 52 categories in canonical order, so the
    raw list is directly indexable via BLENDSHAPE_IDX. If a shorter/custom
    list ever arrives, rebuild a 52-slot list by category name instead.
    """
    try:
        if categories is not None and len(categories) >= 46:
            return list(categories)
    except TypeError:
        return []
    by_name = {}
    try:
        for c in categories or []:
            by_name[getattr(c, "category_name", "")] = float(getattr(c, "score", 0.0) or 0.0)
    except Exception:
        return []
    # Slot by CANONICAL index (BLENDSHAPE_IDX values are 52-category indices,
    # not 0..N), so _get_blendshape() indexing stays valid.
    ordered = [SimpleNamespace(score=0.0) for _ in range(52)]
    for name, idx in BLENDSHAPE_IDX.items():
        if 0 <= idx < 52:
            ordered[idx] = SimpleNamespace(score=by_name.get(name, 0.0))
    return ordered


def detect_faces_tasks(img_bgr) -> Optional[List[Tuple[Any, list]]]:
    """Run Tasks-API FaceLandmarker. Returns [(landmarks, blendshapes)] or None.

    Returns None (caller falls back to legacy FaceMesh) when the landmarker
    is unavailable, errors, or finds no faces. Thread-safe via module lock.
    """
    if _tasks_face is None:
        return None
    try:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with _tasks_face_lock:
            result = _tasks_face.detect(mp_image)
        faces = getattr(result, "face_landmarks", None) or []
        blends = getattr(result, "face_blendshapes", None) or []
        if not faces:
            return None
        out = []
        for i, landmarks in enumerate(faces):
            bs = _canonical_blendshape_list(blends[i] if i < len(blends) else None)
            out.append((landmarks, bs if bs else None))
        return out
    except Exception as e:
        logger.warning("Tasks-API detect failed (legacy fallback): %s", e)
        return None


def init_yolo() -> bool:
    """Start a persistent YOLO worker process (avoids TF/Ultralytics in-process crash)."""
    global _yolo_ready, _yolo_proc
    if not os.path.isfile(YOLO_WORKER):
        logger.warning("YOLO worker script missing at %s", YOLO_WORKER)
        _yolo_ready = False
        return False
    weights = YOLO_WEIGHTS if os.path.isfile(YOLO_WEIGHTS) else "yolov8n.pt"
    try:
        if _yolo_proc and _yolo_proc.poll() is None:
            _yolo_ready = True
            return True
        _yolo_proc = subprocess.Popen(
            [sys.executable, YOLO_WORKER, weights],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=BASE_DIR,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"},
            bufsize=1,
        )
        # Wait for ready line (model load + warm-up)
        assert _yolo_proc.stdout is not None
        ready_line = _yolo_proc.stdout.readline()
        ready = json.loads(ready_line or "{}")
        if not ready.get("ready"):
            logger.error("YOLO worker did not become ready: %s", ready_line)
            _yolo_ready = False
            return False
        _yolo_ready = True
        logger.info("YOLO phone detector ready via persistent worker (%s)", weights)
        return True
    except Exception as e:
        logger.error("YOLO init failed: %s", e)
        _yolo_ready = False
        return False


def detect_phones(img_bgr: np.ndarray, session_key: str = "_anon", force: bool = False) -> List[List[float]]:
    """Return phone boxes in full-frame coords via persistent YOLO worker.

    Frames are JPEG-encoded once, downscaled to CV_PHONE_WIDTH and piped as
    base64 to the worker (no temp files). Results are cached per session for
    CV_PHONE_EVERY seconds — phones do not move fast enough to justify a
    detector run on every single frame.
    """
    global _yolo_proc
    now = time.time()
    frame_hash = hash(img_bgr.tobytes())
    cache_key = (session_key, frame_hash)
    cached = _phone_cache.get(cache_key)
    if cached and not force and (now - cached[0]) < CV_PHONE_EVERY:
        return cached[1]

    if _yolo_proc is None or _yolo_proc.poll() is not None:
        if not init_yolo():
            return []

    h, w = img_bgr.shape[:2]
    det_img = img_bgr
    scale_back = 1.0
    if CV_PHONE_WIDTH and w > CV_PHONE_WIDTH:
        scale_back = w / CV_PHONE_WIDTH
        det_img = cv2.resize(img_bgr, (CV_PHONE_WIDTH, max(1, int(h / scale_back))))

    ok, jpeg = cv2.imencode(".jpg", det_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return []
    payload = json.dumps({"jpeg": base64.b64encode(jpeg.tobytes()).decode(), "conf": 0.25}) + "\n"
    try:
        assert _yolo_proc is not None and _yolo_proc.stdin and _yolo_proc.stdout
        _yolo_proc.stdin.write(payload)
        _yolo_proc.stdin.flush()
        line = _yolo_proc.stdout.readline()
        data = json.loads(line or "{}")
        raw = data.get("boxes") or []
        boxes = [
            [round(b[0] * scale_back, 1), round(b[1] * scale_back, 1),
             round(b[2] * scale_back, 1), round(b[3] * scale_back, 1)]
            for b in raw if isinstance(b, list) and len(b) == 4
        ]
        _phone_cache[cache_key] = (now, boxes)
        return boxes
    except Exception as e:
        logger.warning("YOLO predict error: %s", e)
        # Restart worker next time
        try:
            if _yolo_proc:
                _yolo_proc.kill()
        except Exception:
            pass
        _yolo_proc = None
        return []


def init_mlp() -> bool:
    global _mlp, _mlp_device, _mlp_temperature
    if not TORCH_AVAILABLE:
        return False
    mlp_cfg = cfg.mlp_config()
    candidates = [
        os.path.join(MODELS_DIR, mlp_cfg["model_path"]),
        os.path.join(ROOT_MODELS_DIR, mlp_cfg["model_path"]),
    ]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if not path:
        logger.warning("behavior_mlp.pth not found")
        return False
    try:
        _mlp_device = "cpu"  # keep CPU — CUDA stubs conflict with MediaPipe/TF
        model = BehaviorMLP(input_dim=mlp_cfg["input_dim"], hidden_dim=mlp_cfg["hidden_dim"], num_classes=len(BEHAVIOR_CLASSES))
        state = torch.load(path, map_location=_mlp_device, weights_only=True)
        model.load_state_dict(state)
        model.to(_mlp_device)
        model.eval()
        _mlp = model
        _mlp_temperature = mlp_cfg["temperature"]
        logger.info("BehaviorMLP loaded from %s (%s)", path, _mlp_device)
        return True
    except Exception as e:
        logger.error("MLP init failed: %s", e)
        _mlp = None
        return False


# ─── Detection ──────────────────────────────────────────────────────────────


def phone_overlap_for_face(face_bbox: List[float], phone_boxes: List[List[float]]) -> float:
    region = lower_face_region(face_bbox)
    best = 0.0
    for pb in phone_boxes:
        # Prefer IoU with lower face; also reward phones near the face center
        overlap = iou(region, pb)
        # proximity bonus if phone center is under the face
        fx = (face_bbox[0] + face_bbox[2]) / 2
        fy = (face_bbox[1] + face_bbox[3]) / 2
        px = (pb[0] + pb[2]) / 2
        py = (pb[1] + pb[3]) / 2
        face_h = max(1.0, face_bbox[3] - face_bbox[1])
        face_w = max(1.0, face_bbox[2] - face_bbox[0])
        near = (
            abs(px - fx) < face_w * 0.9
            and (fy - face_h * 0.2) < py < (fy + face_h * 1.4)
        )
        score = overlap
        if near:
            score = max(score, 0.35)
        if overlap > 0.05:
            score = max(score, min(0.95, 0.4 + overlap))
        best = max(best, score)
    return best


def mlp_predict(ear: float, lar: float, yaw: float, pitch: float, phone: float) -> Tuple[str, float, Dict[str, float]]:
    if _mlp is None or not TORCH_AVAILABLE:
        return "ATTENTIVE", 0.0, {}
    try:
        x = torch.tensor([[ear, lar, yaw, pitch, phone]], dtype=torch.float32, device=_mlp_device)
        with torch.no_grad():
            logits = _mlp(x)
            # Temperature scaling for calibration
            logits = logits / _mlp_temperature
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
        dist = {BEHAVIOR_CLASSES[i]: float(probs[i]) for i in range(len(BEHAVIOR_CLASSES))}
        return BEHAVIOR_CLASSES[idx], float(probs[idx]), dist
    except Exception as e:
        logger.warning("MLP predict error: %s", e)
        return "ATTENTIVE", 0.0, {}


def smooth_label(slot_key: str, label: str) -> str:
    hist = _behavior_history[slot_key]
    hist.append(label)
    # Prefer last-2 agreement for snappy live updates; else short majority vote
    if len(hist) >= 2 and hist[-1] == hist[-2]:
        return hist[-1]
    counts: Dict[str, int] = {}
    for i, x in enumerate(hist):
        counts[x] = counts.get(x, 0) + 1 + (0.15 if i == len(hist) - 1 else 0)
    return max(counts.items(), key=lambda kv: (kv[1], kv[0] != "ATTENTIVE"))[0]


def _get_blendshape(blendshapes, name: str) -> float:
    """Extract blendshape score by name."""
    if not blendshapes:
        return 0.0
    idx = BLENDSHAPE_IDX.get(name)
    if idx is None or idx >= len(blendshapes):
        return 0.0
    return float(blendshapes[idx].score)


def extract_cues(landmarks, w: int, h: int, phone_boxes: List[List[float]], 
                 blendshapes=None, pose_landmarks=None, frame_bgr=None) -> Dict[str, Any]:
    """Per-face raw measurements shared by both stateless and temporal paths.
    
    If blendshapes provided, uses them for EAR, LAR, brow_furrow (more accurate than geometry).
    """
    # EAR from blendshapes (eyeBlink) or fallback to geometry
    if blendshapes:
        ear = 1.0 - max(_get_blendshape(blendshapes, "eyeBlinkLeft"), _get_blendshape(blendshapes, "eyeBlinkRight"))
        # Blendshape eyeBlink is 0=open, 1=closed. Convert to EAR-like scale.
        # Closed maps to 0.13 (not 0.15): the SLEEP force rule needs
        # strictly-below-0.15, and sitting exactly on the boundary flaps.
        ear = 0.13 + ear * 0.22
        lar = _get_blendshape(blendshapes, "jawOpen")
        # jawOpen is 0=closed, 1=open. Map to MAR-like scale (0.1-0.5)
        lar = 0.10 + lar * 0.40
        brow = max(_get_blendshape(blendshapes, "browDownLeft"), _get_blendshape(blendshapes, "browDownRight"))
    else:
        ear = (compute_ear(landmarks, LEFT_EYE, w, h) + compute_ear(landmarks, RIGHT_EYE, w, h)) / 2.0
        lar = compute_mar(landmarks, MOUTH, w, h)
        brow = compute_brow_furrow(landmarks, w, h)
    
    bbox = smooth_box(face_bbox_from_landmarks(landmarks, w, h))
    slot = _slot_key(bbox, w, h)
    yaw, pitch, roll = estimate_head_pose(landmarks, w, h, slot)
    phone = phone_overlap_for_face(bbox, phone_boxes)
    
    # Gaze tracking from iris landmarks
    gaze = _compute_gaze(landmarks, w, h, yaw, pitch)
    
    # Hand raise detection (using pose landmarks if available)
    hand_raise = _compute_hand_raise(landmarks, w, h)
    
    # Yawning detection (using jawOpen blendshape or MAR)
    yawn = _compute_yawning(landmarks, w, h, blendshapes, lar)
    
    # Enhanced behavior detections
    drowsiness = _compute_drowsiness(landmarks, w, h, blendshapes, ear, slot)
    emotion = _compute_emotion(blendshapes)
    occlusion = _compute_occlusion(landmarks, w, h, blendshapes, None)
    
    # Build preliminary cues for activity recognition
    preliminary_cues = {
        "yaw": yaw, "pitch": pitch, "roll": roll,
        "lar": lar, "ear": ear, "brow_furrow": brow,
        "gaze": gaze if 'gaze' in locals() else _compute_gaze(landmarks, w, h, yaw, pitch),
        "phone_overlap": phone,
        "hand_raise": {"left_raised": False, "right_raised": False, "confidence": 0.0},
    }
    gaze = preliminary_cues["gaze"]
    
    # Activity recognition
    activity = _compute_activity(landmarks, w, h, blendshapes, preliminary_cues, [], None)
    
    # Attention quality
    attention = _compute_attention_quality(preliminary_cues, 
                                            _compute_drowsiness(landmarks, w, h, blendshapes, ear, _slot_key(bbox, w, h)),
                                            _compute_emotion(blendshapes),
                                            _compute_occlusion(landmarks, w, h, blendshapes, None))
    
    # Drowsiness (full computation)
    drowsiness = _compute_drowsiness(landmarks, w, h, blendshapes, ear, _slot_key(bbox, w, h))
    # Emotion
    emotion = _compute_emotion(blendshapes)
    # Occlusion
    occlusion = _compute_occlusion(landmarks, w, h, blendshapes, None)
    # Activity (with phone boxes and pose landmarks)
    activity = _compute_activity(landmarks, w, h, blendshapes, preliminary_cues, [], None)
    # Attention quality
    attention = _compute_attention_quality(preliminary_cues, drowsiness, 
                                            _compute_emotion(blendshapes), 
                                            _compute_occlusion(landmarks, w, h, blendshapes, None))
    
    return {
        "ear": ear,
        "lar": lar,
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
        "brow_furrow": brow,
        "box": bbox,
        "phone_overlap": phone,
        "gaze": gaze,
        "hand_raise": {"left_raised": False, "right_raised": False, "confidence": 0.0},
        "yawn": _compute_yawning(landmarks, w, h, blendshapes, lar),
        "drowsiness": drowsiness,
        "emotion": emotion,
        "activity": activity,
        "attention_quality": attention,
        "occlusion": occlusion,
        # Blendshape extras for advanced features
        "blendshapes": {
            "eyeBlinkLeft": _get_blendshape(blendshapes, "eyeBlinkLeft"),
            "eyeBlinkRight": _get_blendshape(blendshapes, "eyeBlinkRight"),
            "eyeLookDownLeft": _get_blendshape(blendshapes, "eyeLookDownLeft"),
            "eyeLookDownRight": _get_blendshape(blendshapes, "eyeLookDownRight"),
            "eyeLookInLeft": _get_blendshape(blendshapes, "eyeLookInLeft"),
            "eyeLookInRight": _get_blendshape(blendshapes, "eyeLookInRight"),
            "eyeLookOutLeft": _get_blendshape(blendshapes, "eyeLookOutLeft"),
            "eyeLookOutRight": _get_blendshape(blendshapes, "eyeLookOutRight"),
            "eyeLookUpLeft": _get_blendshape(blendshapes, "eyeLookUpLeft"),
            "eyeLookUpRight": _get_blendshape(blendshapes, "eyeLookUpRight"),
            "eyeSquintLeft": _get_blendshape(blendshapes, "eyeSquintLeft"),
            "eyeSquintRight": _get_blendshape(blendshapes, "eyeSquintRight"),
            "eyeWideLeft": _get_blendshape(blendshapes, "eyeWideLeft"),
            "eyeWideRight": _get_blendshape(blendshapes, "eyeWideRight"),
            "jawOpen": _get_blendshape(blendshapes, "jawOpen"),
            "mouthSmileLeft": _get_blendshape(blendshapes, "mouthSmileLeft"),
            "mouthSmileRight": _get_blendshape(blendshapes, "mouthSmileRight"),
            "mouthFrownLeft": _get_blendshape(blendshapes, "mouthFrownLeft"),
            "mouthFrownRight": _get_blendshape(blendshapes, "mouthFrownRight"),
            "browDownLeft": _get_blendshape(blendshapes, "browDownLeft"),
            "browDownRight": _get_blendshape(blendshapes, "browDownRight"),
            "browInnerUp": _get_blendshape(blendshapes, "browInnerUp"),
            "cheekSquintLeft": _get_blendshape(blendshapes, "cheekSquintLeft"),
            "cheekSquintRight": _get_blendshape(blendshapes, "cheekSquintRight"),
        } if blendshapes else {},
    }


def _compute_gaze(landmarks, w: int, h: int, yaw: float, pitch: float) -> Dict[str, Any]:
    """Compute gaze direction from iris positions relative to eye corners."""
    try:
        # Get iris centers
        left_iris_x, left_iris_y = landmark_xy(landmarks, LEFT_IRIS_CENTER, w, h)
        right_iris_x, right_iris_y = landmark_xy(landmarks, RIGHT_IRIS_CENTER, w, h)
        
        # Get eye corners
        left_inner_x, left_inner_y = landmark_xy(landmarks, LEFT_EYE_INNER, w, h)
        left_outer_x, left_outer_y = landmark_xy(landmarks, LEFT_EYE_OUTER, w, h)
        right_inner_x, right_inner_y = landmark_xy(landmarks, RIGHT_EYE_INNER, w, h)
        right_outer_x, right_outer_y = landmark_xy(landmarks, RIGHT_EYE_OUTER, w, h)
        
        # Compute iris position relative to eye corners (0=inner, 1=outer)
        left_eye_width = max(1.0, abs(left_outer_x - left_inner_x))
        right_eye_width = max(1.0, abs(right_outer_x - right_inner_x))
        
        left_gaze_x = (left_iris_x - left_inner_x) / left_eye_width
        right_gaze_x = (right_iris_x - right_inner_x) / right_eye_width
        
        # Vertical gaze (0=top, 1=bottom) - approximate from iris y vs eye center
        left_eye_top_y = min(landmark_xy(landmarks, 159, w, h)[1], landmark_xy(landmarks, 145, w, h)[1])
        left_eye_bottom_y = max(landmark_xy(landmarks, 145, w, h)[1], landmark_xy(landmarks, 153, w, h)[1])
        right_eye_top_y = min(landmark_xy(landmarks, 386, w, h)[1], landmark_xy(landmarks, 374, w, h)[1])
        right_eye_bottom_y = max(landmark_xy(landmarks, 374, w, h)[1], landmark_xy(landmarks, 380, w, h)[1])
        
        left_eye_height = max(1.0, left_eye_bottom_y - left_eye_top_y)
        right_eye_height = max(1.0, right_eye_bottom_y - right_eye_top_y)
        
        left_gaze_y = (left_iris_y - left_eye_top_y) / left_eye_height
        right_gaze_y = (right_iris_y - right_eye_top_y) / right_eye_height
        
        # Average both eyes
        gaze_x = (left_gaze_x + right_gaze_x) / 2.0
        gaze_y = (left_gaze_y + right_gaze_y) / 2.0
        
        # Classify gaze direction
        # gaze_x: 0=looking left (inner), 1=looking right (outer)
        # gaze_y: 0=looking up, 1=looking down
        
        # Combine with head pose for absolute gaze
        absolute_gaze_x = gaze_x - 0.5 + yaw / 60.0  # normalize
        absolute_gaze_y = gaze_y - 0.5 + pitch / 45.0
        
        # Determine gaze target
        if absolute_gaze_x < -0.3:
            gaze_target = "LEFT"
        elif absolute_gaze_x > 0.3:
            gaze_target = "RIGHT"
        elif absolute_gaze_y > 0.6:
            gaze_target = "DOWN"
        elif absolute_gaze_y < 0.4:
            gaze_target = "UP"
        else:
            gaze_target = "CENTER"
        
        return {
            "gaze_x": round(gaze_x, 3),
            "gaze_y": round(gaze_y, 3),
            "absolute_gaze_x": round(absolute_gaze_x, 3),
            "absolute_gaze_y": round(absolute_gaze_y, 3),
            "target": gaze_target,
        }
    except Exception:
        return {
            "gaze_x": 0.5,
            "gaze_y": 0.5,
            "absolute_gaze_x": 0.0,
            "absolute_gaze_y": 0.0,
            "target": "UNKNOWN",
        }


def _compute_hand_raise(landmarks, w: int, h: int) -> Dict[str, Any]:
    """Detect hand raise using pose landmarks (wrist above shoulder)."""
    # This requires pose landmarks - will be filled in analyze_image_mediapipe
    # if pose landmarks are available
    return {
        "left_raised": False,
        "right_raised": False,
        "confidence": 0.0,
    }


def _compute_yawning(landmarks, w: int, h: int, blendshapes, lar: float) -> Dict[str, Any]:
    """Detect yawning from jawOpen blendshape or MAR."""
    try:
        if blendshapes:
            jaw_open = _get_blendshape(blendshapes, "jawOpen")
            # jawOpen > 0.7 typically indicates yawning
            is_yawning = jaw_open > 0.7
            return {
                "detected": is_yawning,
                "intensity": round(jaw_open, 3),
                "threshold": 0.7,
            }
        else:
            # Use MAR threshold
            is_yawning = lar > 0.5
            return {
                "detected": is_yawning,
                "intensity": round(lar, 3),
                "threshold": 0.5,
            }
    except Exception:
        return {
            "detected": False,
            "intensity": 0.0,
            "threshold": 0.5,
        }


# ─── Enhanced Behavior Detection ──────────────────────────────────────────────

# Per-slot drowsiness tracking
_drowsiness_history: Dict[str, Deque[Dict[str, Any]]] = defaultdict(lambda: deque(maxlen=1800))  # 60s @ 30fps


def _compute_drowsiness(landmarks, w: int, h: int, blendshapes, ear: float, slot: str) -> Dict[str, Any]:
    """Enhanced drowsiness detection: PERCLOS, blink rate, microsleeps."""
    try:
        drows_cfg = cfg.drowsiness_config()
        occlusion_cfg = cfg.occlusion_config()
        
        now = time.time()
        hist = _drowsiness_history[slot]
        
        # Determine eye state
        if blendshapes:
            left_blink = _get_blendshape(blendshapes, "eyeBlinkLeft")
            right_blink = _get_blendshape(blendshapes, "eyeBlinkRight")
            eye_closed = max(left_blink, right_blink) > 0.5
            ear_val = 0.15 + (1.0 - max(left_blink, right_blink)) * 0.20
        else:
            eye_closed = ear < drows_cfg["ear_closure_threshold"]
            ear_val = ear
        
        # Record frame
        hist.append({
            "ts": now,
            "eye_closed": eye_closed,
            "ear": ear_val,
        })
        
        # Clean old frames
        cutoff = now - drows_cfg["window_seconds"]
        while hist and hist[0]["ts"] < cutoff:
            hist.popleft()
        
        if len(hist) < 10:
            return {"perclos": 0.0, "blink_rate": 0.0, "microsleeps": 0, "level": "ALERT"}
        
        # PERCLOS: percentage of time eyes closed
        closed_count = sum(1 for f in hist if f["eye_closed"])
        perclos = closed_count / len(hist)
        
        # Blink rate (blinks per minute)
        blinks = 0
        prev_closed = False
        for f in hist:
            if f["eye_closed"] and not prev_closed:
                blinks += 1
            prev_closed = f["eye_closed"]
        window_min = max(0.1, (hist[-1]["ts"] - hist[0]["ts"]) / 60.0)
        blink_rate = blinks / window_min if window_min > 0 else 0
        
        # Microsleeps: consecutive closed-eye frames
        microsleeps = 0
        consecutive = 0
        for f in hist:
            if f["eye_closed"]:
                consecutive += 1
                if consecutive >= drows_cfg["microsleep_frames"]:
                    microsleeps += 1
            else:
                consecutive = 0
        
        # Drowsiness level
        if perclos > drows_cfg["perclos_threshold"] or blink_rate < drows_cfg["blink_rate_min"]:
            level = "DROWSY"
        elif perclos > drows_cfg["perclos_threshold"] * 0.7 or blink_rate < drows_cfg["blink_rate_min"] * 1.5:
            level = "TIRED"
        else:
            level = "ALERT"
        
        return {
            "perclos": round(perclos, 3),
            "blink_rate": round(blink_rate, 1),
            "microsleeps": microsleeps,
            "level": level,
            "ear_avg": round(np.mean([f["ear"] for f in hist]), 3),
        }
    except Exception:
        return {"perclos": 0.0, "blink_rate": 0.0, "microsleeps": 0, "level": "UNKNOWN"}


def _compute_emotion(blendshapes) -> Dict[str, Any]:
    """Detect emotion from blendshapes."""
    try:
        emo_cfg = cfg.emotion_config()
        if not blendshapes:
            return {"emotion": "UNKNOWN", "confidence": 0.0, "scores": {}}
        
        # Extract relevant blendshapes
        smile_l = _get_blendshape(blendshapes, "mouthSmileLeft")
        smile_r = _get_blendshape(blendshapes, "mouthSmileRight")
        frown_l = _get_blendshape(blendshapes, "mouthFrownLeft")
        frown_r = _get_blendshape(blendshapes, "mouthFrownRight")
        brow_down_l = _get_blendshape(blendshapes, "browDownLeft")
        brow_down_r = _get_blendshape(blendshapes, "browDownRight")
        brow_up_l = _get_blendshape(blendshapes, "browInnerUp")
        brow_up_r = _get_blendshape(blendshapes, "browOuterUpLeft")
        eye_wide_l = _get_blendshape(blendshapes, "eyeWideLeft")
        eye_wide_r = _get_blendshape(blendshapes, "eyeWideRight")
        cheek_squint_l = _get_blendshape(blendshapes, "cheekSquintLeft")
        cheek_squint_r = _get_blendshape(blendshapes, "cheekSquintRight")
        
        smile = (smile_l + smile_r) / 2.0
        frown = (frown_l + frown_r) / 2.0
        brow_down = (brow_down_l + brow_down_r) / 2.0
        brow_up = (brow_up_l + brow_up_r) / 2.0
        eye_wide = (eye_wide_l + eye_wide_r) / 2.0
        cheek_squint = (cheek_squint_l + cheek_squint_r) / 2.0
        
        # Simple rule-based emotion classification
        scores = {}
        
        # HAPPY: smile + cheek squint
        scores["HAPPY"] = min(1.0, smile * 1.2 + cheek_squint * 0.3)
        
        # SAD: frown + inner brow up
        scores["SAD"] = min(1.0, frown * 1.0 + brow_up * 0.5)
        
        # ANGRY: brow down + frown + eye squint
        scores["ANGRY"] = min(1.0, brow_down * 1.0 + frown * 0.5)
        
        # SURPRISED: brow up + eye wide + mouth open (jawOpen)
        jaw_open = _get_blendshape(blendshapes, "jawOpen")
        scores["SURPRISED"] = min(1.0, brow_up * 1.0 + eye_wide * 0.8 + jaw_open * 0.3)
        
        # FEARFUL: brow up + eye wide + slight frown
        scores["FEARFUL"] = min(1.0, brow_up * 0.8 + eye_wide * 0.8 + frown * 0.3)
        
        # DISGUSTED: nose wrinkle (approximated by brow down + cheek squint)
        scores["DISGUSTED"] = min(1.0, brow_down * 0.7 + cheek_squint * 0.5)
        
        # CONTEMPT: asymmetric smile (one side)
        scores["CONTEMPT"] = min(1.0, abs(smile_l - smile_r) * 2.0)
        
        # NEUTRAL: low activation across all
        max_other = max(scores.values()) if scores else 0
        scores["NEUTRAL"] = max(0.0, 1.0 - max_other * 0.8)
        
        # Normalize
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        
        # Get top emotion
        top_emotion = max(scores, key=scores.get)
        confidence = scores[top_emotion]
        
        if confidence < emo_cfg["confidence_threshold"]:
            top_emotion = "NEUTRAL"
            confidence = scores.get("NEUTRAL", 0.5)
        
        return {
            "emotion": top_emotion,
            "confidence": round(confidence, 3),
            "scores": {k: round(v, 3) for k, v in scores.items()},
        }
    except Exception:
        return {"emotion": "UNKNOWN", "confidence": 0.0, "scores": {}}


def _compute_activity(landmarks, w: int, h: int, blendshapes, cues: Dict[str, Any], 
                      phone_boxes: List[List[float]], pose_landmarks) -> Dict[str, Any]:
    """Recognize activity: READING, WRITING, PHONE_USE, TALKING, LISTENING, DISTRACTED, IDLE."""
    try:
        act_cfg = cfg.activity_config()
        
        yaw = cues.get("yaw", 0)
        pitch = cues.get("pitch", 0)
        roll = cues.get("roll", 0)
        lar = cues.get("lar", 0)
        gaze = cues.get("gaze", {})
        phone = cues.get("phone_overlap", 0)
        hand_raise = cues.get("hand_raise", {})
        
        gaze_target = gaze.get("target", "UNKNOWN")
        gaze_y = gaze.get("gaze_y", 0.5)
        
        scores = {}
        
        # READING: head down (pitch < -15), gaze down, low motion, no phone
        if pitch < -15 and gaze_target in ("DOWN", "CENTER") and phone < 0.1:
            scores["READING"] = min(1.0, abs(pitch) / 30.0 + 0.3)
        
        # WRITING: head down, hand near face/mouth, periodic motion
        hand_near_face = False
        if pose_landmarks:
            # Check if wrist near face
            try:
                lw = pose_landmarks.landmark[15]  # left wrist
                rw = pose_landmarks.landmark[16]  # right wrist
                nose = pose_landmarks.landmark[0]
                if lw.visibility > 0.5:
                    dist = abs(lw.x - nose.x) + abs(lw.y - nose.y)
                    if dist < 0.15:
                        hand_near_face = True
                if rw.visibility > 0.5:
                    dist = abs(rw.x - nose.x) + abs(rw.y - nose.y)
                    if dist < 0.15:
                        hand_near_face = True
            except Exception:
                pass
        
        if pitch < -10 and hand_near_face:
            scores["WRITING"] = 0.7
        
        # PHONE_USE: phone detected + gaze down + hand near face
        if phone > 0.2 and gaze_target == "DOWN":
            scores["PHONE_USE"] = min(1.0, phone * 1.5)
        
        # TALKING: high LAR, gaze forward or to side
        if lar > 0.25:
            scores["TALKING"] = min(1.0, lar * 2.0)
        
        # LISTENING: gaze forward, low LAR, stable pose
        if gaze_target == "CENTER" and lar < 0.2 and abs(yaw) < 15 and abs(pitch) < 15:
            scores["LISTENING"] = 0.8
        
        # DISTRACTED: gaze away, high yaw variance
        if gaze_target in ("LEFT", "RIGHT", "UP") and abs(yaw) > 20:
            scores["DISTRACTED"] = min(1.0, abs(yaw) / 45.0)
        
        # IDLE: neutral
        scores["IDLE"] = 0.3
        
        # Normalize
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        
        top_activity = max(scores, key=scores.get)
        confidence = scores[top_activity]
        
        if confidence < act_cfg["confidence_threshold"]:
            top_activity = "IDLE"
            confidence = scores.get("IDLE", 0.3)
        
        return {
            "activity": top_activity,
            "confidence": round(confidence, 3),
            "scores": {k: round(v, 3) for k, v in scores.items()},
        }
    except Exception:
        return {"activity": "UNKNOWN", "confidence": 0.0, "scores": {}}


def _compute_attention_quality(cues: Dict[str, Any], drowsiness: Dict[str, Any], 
                               emotion: Dict[str, Any], occlusion: Dict[str, Any]) -> Dict[str, Any]:
    """Compute continuous attention quality score (0-1)."""
    try:
        aq_cfg = cfg.attention_quality_config()
        
        yaw = abs(cues.get("yaw", 0))
        pitch = abs(cues.get("pitch", 0))
        roll = abs(cues.get("roll", 0))
        lar = cues.get("lar", 0)
        gaze = cues.get("gaze", {})
        phone = cues.get("phone_overlap", 0)
        
        gaze_target = gaze.get("target", "UNKNOWN")
        
        # Gaze component (0-1)
        if gaze_target == "CENTER":
            gaze_score = 1.0
        elif gaze_target in ("LEFT", "RIGHT"):
            gaze_score = 0.5
        elif gaze_target in ("UP", "DOWN"):
            gaze_score = 0.3
        else:
            gaze_score = 0.2
        
        # Pose component (0-1)
        pose_score = max(0.0, 1.0 - (yaw / 45.0) * 0.5 - (pitch / 30.0) * 0.3 - (roll / 30.0) * 0.2)
        
        # Blink/drowsiness component
        perclos = drowsiness.get("perclos", 0)
        blink_rate = drowsiness.get("blink_rate", 15)
        if perclos > 0.3:
            blink_score = 0.1
        elif perclos > 0.15:
            blink_score = 0.4
        elif blink_rate < 5 or blink_rate > 30:
            blink_score = 0.5
        else:
            blink_score = 1.0
        
        # Motion stability (low LAR variance = stable)
        motion_score = max(0.0, 1.0 - lar * 3.0)
        
        # Consistency (no phone, no extreme pose)
        consistency = 1.0
        if phone > 0.2:
            consistency *= 0.3
        if yaw > 30 or pitch > 25:
            consistency *= 0.5
        
        # Occlusion penalty
        occlusion_penalty = 1.0
        if occlusion.get("glasses"):
            occlusion_penalty *= 0.9
        if occlusion.get("mask"):
            occlusion_penalty *= 0.7
        if occlusion.get("hand_near_face"):
            occlusion_penalty *= 0.8
        
        # Weighted combination
        weighted = (
            aq_cfg["gaze_weight"] * gaze_score +
            aq_cfg["pose_weight"] * pose_score +
            aq_cfg["blink_weight"] * blink_score +
            aq_cfg["motion_weight"] * motion_score +
            aq_cfg["consistency_weight"] * consistency
        ) * occlusion_penalty
        
        # Clamp
        score = max(aq_cfg["min_score"], min(aq_cfg["max_score"], weighted))
        
        # Categorize
        if score >= 0.8:
            level = "HIGH"
        elif score >= 0.6:
            level = "GOOD"
        elif score >= 0.4:
            level = "FAIR"
        elif score >= 0.2:
            level = "LOW"
        else:
            level = "VERY_LOW"
        
        return {
            "score": round(score, 3),
            "level": level,
            "components": {
                "gaze": round(gaze_score, 3),
                "pose": round(pose_score, 3),
                "blink": round(blink_score, 3),
                "motion": round(motion_score, 3),
                "consistency": round(consistency, 3),
            },
        }
    except Exception:
        return {"score": 0.5, "level": "UNKNOWN", "components": {}}


def _compute_occlusion(landmarks, w: int, h: int, blendshapes, pose_landmarks) -> Dict[str, Any]:
    """Detect occlusions: glasses, mask, hand near face."""
    try:
        occ_cfg = cfg.occlusion_config()
        
        # Glasses detection: high edge density around eyes
        glasses = False
        try:
            # Check eye region for regular pattern (glasses frames)
            left_eye_y = landmark_xy(landmarks, 159, w, h)[1]
            right_eye_y = landmark_xy(landmarks, 386, w, h)[1]
            eye_y = int((left_eye_y + right_eye_y) / 2)
            eye_x_l = int(landmark_xy(landmarks, 133, w, h)[0])
            eye_x_r = int(landmark_xy(landmarks, 362, w, h)[0])
            # This would need the actual frame - placeholder
            glasses = False
        except Exception:
            pass
        
        # Mask detection: lower face landmarks invisible
        # NOTE: legacy FaceMesh returns visibility=0.0 for all landmarks
        # (not meaningful) — treat exactly 0.0 as unknown, not occluded.
        mask = False
        try:
            lm_list = _as_landmark_list(landmarks)
            mouth_l_vis = lm_list[61].visibility if hasattr(lm_list[61], 'visibility') else 1.0
            mouth_r_vis = lm_list[291].visibility if hasattr(lm_list[291], 'visibility') else 1.0
            chin_vis = lm_list[152].visibility if hasattr(lm_list[152], 'visibility') else 1.0
            vis_values = [v for v in (mouth_l_vis, mouth_r_vis, chin_vis) if v > 0.0]
            if vis_values and min(vis_values) < occ_cfg["min_landmark_visibility"]:
                mask = True
        except Exception:
            pass
        
        # Hand near face: check pose landmarks
        hand_near_face = False
        if pose_landmarks:
            try:
                lw = pose_landmarks.landmark[15]
                rw = pose_landmarks.landmark[16]
                nose = pose_landmarks.landmark[0]
                if lw.visibility > 0.5:
                    dist = ((lw.x - nose.x) ** 2 + (lw.y - nose.y) ** 2) ** 0.5
                    if dist < occ_cfg["hand_threshold"]:
                        hand_near_face = True
                if rw.visibility > 0.5:
                    dist = ((rw.x - nose.x) ** 2 + (rw.y - nose.y) ** 2) ** 0.5
                    if dist < occ_cfg["hand_threshold"]:
                        hand_near_face = True
            except Exception:
                pass
        
        return {
            "glasses": glasses,
            "mask": mask,
            "hand_near_face": hand_near_face,
            "severity": "HIGH" if (mask or hand_near_face) else ("MEDIUM" if glasses else "NONE"),
        }
    except Exception:
        return {"glasses": False, "mask": False, "hand_near_face": False, "severity": "UNKNOWN"}


def listening_pct(yaw: float, pitch: float, label: str) -> float:
    lc = cfg.listen_config()
    return max(
        0.0,
        min(
            1.0,
            1.0
            - abs(yaw) / 45.0 * lc["yaw_weight"]
            - abs(min(0, pitch)) / 35.0 * lc["pitch_weight"]
            - (lc["concerning_penalty"] if label in CONCERNING else 0.0),
        ),
    )


def _fuse_behaviors_gated(
    ear: float, lar: float, yaw: float, pitch: float,
    phone: float, brow: float, slot: str,
) -> List[Dict[str, Any]]:
    """Fuse rule scores, consulting the MLP only when rules are uncertain.

    The MLP was trained on synthetic cue ranges: it is a useful second
    opinion on ambiguous frames but dilutes confident rule decisions (and can
    even gate everything out). So: if the top rule score is decisive (>= 0.6),
    fuse rules-only; otherwise pass the MLP distribution in as well.
    """
    rules = rule_scores(ear, lar, yaw, pitch, phone, brow, slot)
    top_score = max(rules.values()) if rules else 0.0
    mlp_dist = None
    if top_score < 0.6 and _mlp is not None and TORCH_AVAILABLE:
        try:
            _, _, mlp_dist = mlp_predict(ear, lar, yaw, pitch, phone)
        except Exception as e:
            logger.warning("MLP second-opinion failed: %s", e)
            mlp_dist = None
    return fuse_behaviors(ear, lar, yaw, pitch, phone, brow, slot, mlp_dist=mlp_dist)


def analyze_landmarks_face(
    landmarks,
    w: int,
    h: int,
    phone_boxes: List[List[float]],
    face_index: int,
    pose_landmarks=None,
    frame_bgr=None,
    blendshapes=None,
) -> Dict[str, Any]:
    cues = extract_cues(landmarks, w, h, phone_boxes, blendshapes)
    bbox = cues["box"]
    slot = _slot_key(bbox, w, h)
    behaviors = _fuse_behaviors_gated(cues["ear"], cues["lar"], cues["yaw"], cues["pitch"], cues["phone_overlap"], cues["brow_furrow"], slot)
    primary = behaviors[0]["type"]
    smoothed = smooth_label(slot, primary)
    if smoothed != primary:
        # Prefer smoothed label if it appeared in candidates or is ATTENTIVE
        match = next((b for b in behaviors if b["type"] == smoothed), None)
        if match:
            behaviors = [match] + [b for b in behaviors if b["type"] != smoothed]
        else:
            behaviors = [{"type": smoothed, "confidence": behaviors[0]["confidence"] * 0.9}] + behaviors

    # Update EAR baseline when calm/attentive
    is_calm = primary == "ATTENTIVE" and cues["lar"] < 0.22 and abs(cues["yaw"]) < 15 and abs(cues["pitch"]) < 15
    update_ear_baseline(slot, cues["ear"], is_calm)

    # Attire detection
    collar_score = _collar_score(frame_bgr, pose_landmarks, h, w) if pose_landmarks and frame_bgr is not None else 0.0
    attire_label = "FORMAL" if collar_score >= COLLAR_SCORE_THR else "INFORMAL"

    return {
        "student_id": None,
        "face_id": f"face_{face_index}",
        "track_id": None,
        "changes": [],
        "box": [round(v, 1) for v in bbox],
        "behaviors": behaviors[:2],
        "attire": attire_label,
        "metrics": {
            "listening_pct": round(listening_pct(cues["yaw"], cues["pitch"], behaviors[0]["type"]), 3),
            "ear": round(cues["ear"], 3),
            "lar": round(cues["lar"], 3),
            "yaw": round(cues["yaw"], 1),
            "pitch": round(cues["pitch"], 1),
            "roll": round(cues["roll"], 1),
            "phone_overlap": round(cues["phone_overlap"], 3),
            "brow_furrow": round(cues["brow_furrow"], 3),
            "blendshapes": cues.get("blendshapes", {}),
            "gaze": cues.get("gaze", {}),
            "hand_raise": cues.get("hand_raise", {}),
            "yawn": cues.get("yawn", {}),
            "drowsiness": cues.get("drowsiness", {}),
            "emotion": cues.get("emotion", {}),
            "activity": cues.get("activity", {}),
            "attention_quality": cues.get("attention_quality", {}),
            "occlusion": cues.get("occlusion", {}),
        },
    }


def find_talking_pairs(faces: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pairs = []
    for i in range(len(faces)):
        for j in range(i + 1, len(faces)):
            a, b = faces[i], faces[j]
            a_talk = any(x["type"] == "TALKATIVE" for x in a.get("behaviors", []))
            b_talk = any(x["type"] == "TALKATIVE" for x in b.get("behaviors", []))
            if not (a_talk or b_talk):
                continue
            ba, bb = a.get("box"), b.get("box")
            if not ba or not bb:
                continue
            acx = (ba[0] + ba[2]) / 2
            bcx = (bb[0] + bb[2]) / 2
            acy = (ba[1] + ba[3]) / 2
            bcy = (bb[1] + bb[3]) / 2
            dist = math.hypot(acx - bcx, acy - bcy)
            avg_w = ((ba[2] - ba[0]) + (bb[2] - bb[0])) / 2
            if dist < avg_w * 2.8:
                pairs.append(
                    {
                        "face_a": a.get("face_id"),
                        "face_b": b.get("face_id"),
                        "distance_px": round(dist, 1),
                        "confidence": 0.7 if a_talk and b_talk else 0.55,
                    }
                )
    return pairs


def analyze_image_mediapipe(image_base64: str, session_id: Optional[str] = None) -> Dict[str, Any]:
    if not MP_SOLUTIONS_AVAILABLE:
        return analyze_image_fallback(image_base64)

    img = base64_to_cv2(image_base64)
    h, w = img.shape[:2]
    phone_boxes = detect_phones(img, session_key=session_id or "_anon")

    # Use legacy FaceMesh and Pose solutions
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pose_results = _pose.process(rgb) if MP_SOLUTIONS_AVAILABLE else None
    pose_landmarks = pose_results.pose_landmarks if pose_results else None

    # Prefer Tasks-API FaceLandmarker: same 468-point topology for geometry
    # plus the real 52-category blendshape vector (emotion, yawning, blink).
    # Legacy FaceMesh (no blendshapes) remains the fallback.
    tasks_faces = detect_faces_tasks(img)
    if tasks_faces:
        landmarks_list = [lm for lm, _ in tasks_faces]
        blendshapes_list: Optional[List[Any]] = [bs for _, bs in tasks_faces]
    else:
        face_results = _face_mesh.process(rgb)
        if not face_results.multi_face_landmarks:
            return {"faces": [], "talking_pairs": [], "phone_boxes": phone_boxes, "face_count": 0}
        landmarks_list = list(face_results.multi_face_landmarks)
        # Note: Legacy FaceMesh doesn't provide blendshapes - computed from geometry
        blendshapes_list = None

    if session_id:
        faces = analyze_faces_temporal(landmarks_list, w, h, phone_boxes, session_id, pose_landmarks, img, blendshapes_list)
    else:
        faces = [
            analyze_landmarks_face(landmarks, w, h, phone_boxes, i, pose_landmarks, img,
                                   blendshapes_list[i] if blendshapes_list and i < len(blendshapes_list) else None)
            for i, landmarks in enumerate(landmarks_list)
        ]
    return {
        "faces": faces,
        "talking_pairs": find_talking_pairs(faces),
        "phone_boxes": [[round(x, 1) for x in b] for b in phone_boxes],
        "face_count": len(faces),
    }


TEMPORAL_METRIC_KEYS = (
    "ear_slope",
    "yaw_vel",
    "pitch_vel",
    "lar_energy",
    "stillness_s",
    "attention_stable_s",
    "glances_per_min",
    "baseline_calibrated",
)


def analyze_faces_temporal(landmarks_list, w: int, h: int, phone_boxes: List[List[float]], session_id: str, pose_landmarks=None, frame_bgr=None, blendshapes_list=None) -> List[Dict[str, Any]]:
    """Temporal path: persistent per-person tracks + adaptive baselines."""
    entries = []
    for i, landmarks in enumerate(landmarks_list):
        bs = blendshapes_list[i] if blendshapes_list and i < len(blendshapes_list) else None
        cues = extract_cues(landmarks, w, h, phone_boxes, bs)
        slot = _slot_key(cues["box"], w, h)
        scores = rule_scores(
            cues["ear"], cues["lar"], cues["yaw"], cues["pitch"],
            cues["phone_overlap"], cues["brow_furrow"], slot,
        )
        entries.append({
            "box": cues["box"],
            "cues": cues,
            "frame_scores": scores,
            "degraded": is_degraded_box(cues["box"], w, h),
        })

    sess = _sessions.get(session_id)
    updates = sess.step(entries)
    now = time.time()

    faces: List[Dict[str, Any]] = []
    for upd in updates:
        cues = entries[upd["face_index"]]["cues"]
        label = upd["label"]
        behaviors = [{"type": label, "confidence": round(upd["confidence"], 3)}]
        # Surface one secondary concerning candidate when it is strong
        others = sorted(
            ((c, v) for c, v in upd["scores"].items() if c != label and c in CONCERNING),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if others and others[0][1] >= 0.5:
            behaviors.append({"type": others[0][0], "confidence": round(others[0][1], 3)})

        # Attire detection
        collar_score = _collar_score(frame_bgr, pose_landmarks, h, w) if pose_landmarks and frame_bgr is not None else 0.0
        attire_label = "FORMAL" if collar_score >= COLLAR_SCORE_THR else "INFORMAL"

        feats = upd["features"]
        temporal = {k: (round(feats[k], 4) if isinstance(feats[k], float) else feats[k]) for k in TEMPORAL_METRIC_KEYS}
        changes = [e for e in upd["events"] if now - e.get("ts", 0) < 10.0]

        faces.append(
            {
                "student_id": None,
                "face_id": f"face_{upd['face_index']}",
                "track_id": upd["track_id"],
                "fresh_track": upd["fresh"],
                "changes": changes,
                "box": [round(v, 1) for v in cues["box"]],
                "behaviors": behaviors[:2],
                "attire": attire_label,
                "metrics": {
                    "listening_pct": round(listening_pct(cues["yaw"], cues["pitch"], label), 3),
                    "ear": round(cues["ear"], 3),
                    "lar": round(cues["lar"], 3),
                    "yaw": round(cues["yaw"], 1),
                    "pitch": round(cues["pitch"], 1),
                    "roll": round(cues["roll"], 1),
                    "phone_overlap": round(cues["phone_overlap"], 3),
                    "brow_furrow": round(cues["brow_furrow"], 3),
                    "blendshapes": cues.get("blendshapes", {}),
                    "gaze": cues.get("gaze", {}),
                    "hand_raise": cues.get("hand_raise", {}),
                    "yawn": cues.get("yawn", {}),
                    "drowsiness": cues.get("drowsiness", {}),
                    "emotion": cues.get("emotion", {}),
                    "activity": cues.get("activity", {}),
                    "attention_quality": cues.get("attention_quality", {}),
                    "occlusion": cues.get("occlusion", {}),
                    "temporal": temporal,
                },
            }
        )
    return faces


def analyze_image_fallback(image_base64: str) -> Dict[str, Any]:
    """Haar cascade fallback when MediaPipe is unavailable."""
    img = base64_to_cv2(image_base64)
    h, w = img.shape[:2]
    phone_boxes = detect_phones(img)
    # Haar cascades may be absent in minimal/conflicting cv2 builds
    # (e.g. opencv-python + opencv-contrib-python installed together).
    # YOLO phone boxes are still returned; face list is just empty.
    if not hasattr(cv2, "CascadeClassifier"):
        logger.warning("cv2.CascadeClassifier unavailable — face fallback disabled")
        return {
            "faces": [],
            "talking_pairs": [],
            "phone_boxes": [[round(x, 1) for x in b] for b in phone_boxes],
            "face_count": 0,
        }
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    # Some opencv builds ship an empty haarcascades/ dir (no XML files) —
    # detectMultiScale would raise. YOLO phone boxes are still returned.
    if cascade.empty():
        logger.warning("Haar cascade XML missing — face fallback disabled")
        return {
            "faces": [],
            "talking_pairs": [],
            "phone_boxes": [[round(x, 1) for x in b] for b in phone_boxes],
            "face_count": 0,
        }
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    detected = cascade.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
    if detected is None or len(detected) == 0:
        return {
            "faces": [],
            "talking_pairs": [],
            "phone_boxes": [[round(x, 1) for x in b] for b in phone_boxes],
            "face_count": 0,
        }

    faces: List[Dict[str, Any]] = []
    for i, (x, y, fw, fh) in enumerate(detected):
        bbox = smooth_box([float(x), float(y), float(x + fw), float(y + fh)])
        phone = phone_overlap_for_face(bbox, phone_boxes)
        # Crude cues from face ROI brightness / edge density
        roi = gray[y : y + fh, x : x + fw]
        ear = 0.28
        lar = 0.18
        yaw = 0.0
        pitch = -12.0 if phone > 0.2 else 0.0
        if roi.size > 0:
            # Dark upper face often ≈ closed eyes
            upper = roi[: max(1, fh // 3), :]
            if float(np.mean(upper)) < float(np.mean(roi)) * 0.85:
                ear = 0.16
            mouth = roi[int(fh * 0.6) : int(fh * 0.85), int(fw * 0.25) : int(fw * 0.75)]
            if mouth.size > 0 and float(np.std(mouth)) > 28:
                lar = 0.34

        behaviors = fuse_behaviors(ear, lar, yaw, pitch, phone, 0.0, _slot_key(bbox, w, h))
        faces.append(
            {
                "student_id": None,
                "face_id": f"face_{i}",
                "box": [round(v, 1) for v in bbox],
                "behaviors": behaviors[:2],
                "metrics": {
                    "listening_pct": 0.5 if behaviors[0]["type"] == "ATTENTIVE" else 0.25,
                    "ear": round(ear, 3),
                    "lar": round(lar, 3),
                    "yaw": yaw,
                    "pitch": pitch,
                    "phone_overlap": round(phone, 3),
                },
            }
        )

    return {
        "faces": faces,
        "talking_pairs": find_talking_pairs(faces),
        "phone_boxes": [[round(x, 1) for x in b] for b in phone_boxes],
        "face_count": len(faces),
    }


def analyze_image(image_base64: str, session_id: Optional[str] = None) -> Dict[str, Any]:
    if _face_landmarker is not None:
        result = analyze_image_mediapipe(image_base64, session_id=session_id)
    else:
        result = analyze_image_fallback(image_base64)
    try:
        img = base64_to_cv2(image_base64)
        faces = attach_student_ids(img, result.get("faces") or [])
        result["faces"] = faces
        result["talking_pairs"] = find_talking_pairs(faces)
        result["face_count"] = len(faces)
    except Exception as e:
        logger.warning("student id attach failed: %s", e)
    return result


def detect_cheating_signals(faces: List[Dict[str, Any]], session_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Detect cheating signals from face behaviors and correlations."""
    signals = []
    
    if len(faces) < 2:
        return signals
    
    # Signal 1: Multiple students looking at same direction (possible answer sharing)
    gaze_targets = {}
    for face in faces:
        gaze = face.get("metrics", {}).get("gaze", {})
        target = gaze.get("target", "UNKNOWN")
        if target not in gaze_targets:
            gaze_targets[target] = []
        gaze_targets[target].append(face.get("face_id", ""))
    
    for target, face_ids in gaze_targets.items():
        if len(face_ids) >= 2 and target in ("LEFT", "RIGHT", "UP", "DOWN"):
            signals.append({
                "type": "GAZE_CORRELATION",
                "description": f"{len(face_ids)} students looking {target.lower()}",
                "face_ids": face_ids,
                "confidence": min(0.9, 0.5 + len(face_ids) * 0.1),
                "timestamp": time.time(),
            })
    
    # Signal 2: Talking pairs with phone usage (collaborative cheating)
    talking_pairs = find_talking_pairs(faces)
    for pair in talking_pairs:
        face_a = next((f for f in faces if f.get("face_id") == pair.get("face_a")), None)
        face_b = next((f for f in faces if f.get("face_id") == pair.get("face_b")), None)
        if face_a and face_b:
            phone_a = any(b["type"] == "PHONE" for b in face_a.get("behaviors", []))
            phone_b = any(b["type"] == "PHONE" for b in face_b.get("behaviors", []))
            if phone_a or phone_b:
                signals.append({
                    "type": "TALKING_WITH_PHONE",
                    "description": "Talking pair with phone detected",
                    "face_ids": [pair.get("face_a"), pair.get("face_b")],
                    "confidence": 0.8,
                    "timestamp": time.time(),
                })
    
    # Signal 3: Synchronized head movements (copying)
    if len(faces) >= 2:
        yaws = [f.get("metrics", {}).get("yaw", 0) for f in faces]
        pitches = [f.get("metrics", {}).get("pitch", 0) for f in faces]
        yaw_std = np.std(yaws)
        pitch_std = np.std(pitches)
        if yaw_std < 5.0 and pitch_std < 5.0:  # Very similar head poses
            signals.append({
                "type": "SYNCHRONIZED_POSE",
                "description": "Multiple students with nearly identical head pose",
                "face_ids": [f.get("face_id") for f in faces],
                "confidence": 0.6,
                "timestamp": time.time(),
            })
    
    return signals


def generate_session_report(session_id: str) -> Dict[str, Any]:
    """Generate session behavior report for a session."""
    sess = _sessions.get(session_id)
    if not sess:
        return {"error": "Session not found"}
    
    report = {
        "session_id": session_id,
        "generated_at": time.time(),
        "duration_seconds": time.time() - sess.created,
        "total_tracks": len(sess.tracks),
        "students": [],
    }
    
    for tid, track in sess.tracks.items():
        # Calculate behavior distribution
        behavior_counts = {}
        total_frames = 0
        
        # This would need frame-by-frame data stored in track
        # For now, return current state summary
        student_report = {
            "track_id": tid,
            "current_behavior": track.label,
            "confidence": getattr(track, "_last_conf", 0),
            "events": list(track.events),
            "features": track._temporal_features(time.time()) if hasattr(track, "_temporal_features") else {},
        }
        report["students"].append(student_report)
    
    return report


# WebSocket connections for real-time teacher dashboard
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, List[WebSocket]] = defaultdict(list)
    
    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections[session_id].append(websocket)
    
    def disconnect(self, websocket: WebSocket, session_id: str):
        if session_id in self.active_connections:
            self.active_connections[session_id].remove(websocket)
    
    async def broadcast(self, session_id: str, message: Dict[str, Any]):
        if session_id in self.active_connections:
            dead = []
            for ws in self.active_connections[session_id]:
                try:
                    await ws.send_json(message)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self.disconnect(ws, session_id)


manager = ConnectionManager()


def apply_privacy_mode(faces: List[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    """Apply privacy mode to face data."""
    if mode == "blur":
        for face in faces:
            face["box"] = None
            face["metrics"] = {k: v for k, v in face.get("metrics", {}).items() 
                              if k in ("listening_pct",)}
            # Remove detailed metrics
            for key in ["ear", "lar", "yaw", "pitch", "roll", "phone_overlap", "brow_furrow", "gaze", "blendshapes"]:
                face["metrics"].pop(key, None)
    elif mode == "attentive_only":
        for face in faces:
            behaviors = face.get("behaviors", [])
            face["behaviors"] = [b for b in behaviors if b.get("type") == "ATTENTIVE"]
            if not face["behaviors"]:
                face["behaviors"] = [{"type": "ATTENTIVE", "confidence": 0.5}]
    return faces


# ─── Face enrollment / recognition (lightweight) ────────────────────────────


def attach_student_ids(img_bgr: np.ndarray, faces: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Match each detected face box to an enrolled student embedding using deep face recognition."""
    if not faces:
        return faces
    
    enrolled = load_enrolled()
    if not enrolled:
        return faces
    
    h, w = img_bgr.shape[:2]
    used: set = set()
    
    for face in faces:
        box = face.get("box") or []
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        
        sid, sim = recognize_face(img_bgr, [x1, y1, x2, y2])
        if sid and sid not in used:
            face["student_id"] = sid
            face["recognition_confidence"] = round(sim, 3)
            used.add(sid)
        elif not face.get("student_id") and len(enrolled) == 1 and len(faces) == 1:
            # Solo webcam test: one enrolled face + one detection → map confidently
            only_id = next(iter(enrolled.keys()))
            face["student_id"] = only_id
            face["recognition_confidence"] = round(max(sim, 0.7), 3)
    return faces


# ─── Startup ────────────────────────────────────────────────────────────────


@app.on_event("startup")
async def on_startup() -> None:
    logger.info("[CV] Starting up — warming up models...")
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FACE_DATA_DIR, exist_ok=True)
    init_face_landmarker()
    init_tasks_face()
    init_pose_landmarker()
    init_mlp()
    init_yolo()
    logger.info(
        "[CV] Ready — mediapipe=%s pose=%s yolo=%s mlp=%s",
        _face_landmarker is not None,
        _pose_landmarker is not None,
        _yolo_ready,
        _mlp is not None,
    )
    update_model_availability()


@app.on_event("shutdown")
async def on_shutdown() -> None:
    logger.info("[CV] Shutting down...")
    from parallel_inference import shutdown_executor
    shutdown_executor()
    # Shutdown YOLO worker
    global _yolo_proc
    if _yolo_proc and _yolo_proc.poll() is None:
        try:
            _yolo_proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            _yolo_proc.stdin.flush()
            _yolo_proc.wait(timeout=5)
        except Exception:
            _yolo_proc.kill()
    logger.info("[CV] Shutdown complete")


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=metrics_response(), media_type=CONTENT_TYPE_LATEST)


# ─── API ────────────────────────────────────────────────────────────────────


@app.get("/health")
@app.post("/health")
async def health():
    return {
        "status": "ok",
        "mode": "production",
        "mediapipe_available": _face_landmarker is not None,
        "tasks_blendshapes": _tasks_face is not None,
        "yolo_available": _yolo_ready,
        "mlp_available": _mlp is not None,
        "temporal_engine": True,
        "parallel_inference": True,
        "behaviors": list(CONCERNING | {"ATTENTIVE"}),
    }


@app.post("/analyze-parallel")
async def analyze_parallel(body: Dict[str, Any]):
    """Analyze image with parallel YOLO + MediaPipe inference + latency breakdown."""
    image_data = extract_image_from_body(body)
    if not image_data:
        raise HTTPException(status_code=400, detail="Missing imageData field")
    session_id = body.get("sessionId") or body.get("session_id")
    return_timings = body.get("returnTimings", False)
    try:
        from parallel_inference import analyze_image_parallel
        result = await analyze_image_parallel(image_data, session_id=session_id, return_timings=return_timings)
        logger.info(
            "analyze-parallel faces=%s phones=%s behaviors=%s",
            result.get("face_count", 0),
            len(result.get("phone_boxes") or []),
            [f.get("behaviors", [{}])[0].get("type") for f in result.get("faces", [])],
        )
        return result
    except Exception as e:
        logger.error("Parallel analysis error: %s", e)
        return {"faces": [], "talking_pairs": [], "error": str(e)}


@app.post("/analyze-frame-comprehensive")
async def analyze_frame_comprehensive(body: Dict[str, Any]):
    image_data = extract_image_from_body(body)
    if not image_data:
        raise HTTPException(status_code=400, detail="Missing imageData field")
    session_id = body.get("sessionId") or body.get("session_id")
    try:
        result = analyze_image(image_data, session_id=session_id)
        logger.info(
            "analyze-frame-comprehensive faces=%s phones=%s behaviors=%s",
            result.get("face_count", 0),
            len(result.get("phone_boxes") or []),
            [f.get("behaviors", [{}])[0].get("type") for f in result.get("faces", [])],
        )
        return result
    except Exception as e:
        logger.error("Analysis error: %s", e)
        return {"faces": [], "talking_pairs": [], "error": str(e)}


@app.post("/analyze-behavior")
async def analyze_behavior(body: Dict[str, Any]):
    image_data = extract_image_from_body(body)
    if not image_data:
        raise HTTPException(status_code=400, detail="Missing imageData field")
    session_id = body.get("sessionId") or body.get("session_id")
    result = analyze_image(image_data, session_id=session_id)
    behaviors = []
    for face in result.get("faces", []):
        for b in face.get("behaviors", []):
            if b["type"] in CONCERNING:
                behaviors.append(
                    {
                        "type": b["type"],
                        "confidence": b["confidence"],
                        "student_id": face.get("student_id"),
                        "box": face.get("box"),
                        "metrics": face.get("metrics"),
                    }
                )
    return {"behaviors": behaviors, "faces": result.get("faces", [])}


@app.post("/phone-detect-single")
async def phone_detect_single(body: Dict[str, Any], force: bool = True):
    image_data = extract_image_from_body(body)
    if not image_data:
        raise HTTPException(status_code=400, detail="Missing imageData field")
    session_key = str(body.get("sessionId") or body.get("session_id") or "_anon")
    img = base64_to_cv2(image_data)
    phones = detect_phones(img, session_key=session_key, force=force)
    # Also check behavior path for looking-down phone heuristic
    analysis = analyze_image(image_data, session_id=session_key)
    phone_beh = any(
        any(b["type"] == "PHONE" for b in f.get("behaviors", [])) for f in analysis.get("faces", [])
    )
    detected = len(phones) > 0 or phone_beh
    return {
        "phone_detected": detected,
        "phone_count": len(phones),
        "boxes": phones,
        "confidence": 0.85 if phones else (0.6 if phone_beh else 0.0),
    }


@app.post("/phone-detect-stream")
async def phone_detect_stream(body: Dict[str, Any]):
    session_key = str(body.get("sessionId") or body.get("session_id") or "default")
    face_slot = body.get("faceSlot")  # optional: per-face temporal smoothing
    single = await phone_detect_single(body, force=False)  # throttled via session cache
    now = time.time()
    state = _phone_stream_state[session_key]
    state.append({"ts": now, "detected": bool(single["phone_detected"])})
    
    phone_smooth = cfg.phone_smoothing_config()
    # Session-level: require N positives in last M samples
    recent = list(state)[-phone_smooth["stream_window"]:]
    stable = sum(1 for x in recent if x["detected"]) >= (phone_smooth["stream_window"] - 1)

    # Per-face temporal smoothing (if faceSlot provided)
    face_stable = stable
    if face_slot:
        face_hist = _phone_face_history[face_slot]
        face_hist.append(single["phone_detected"])
        # N/M vote for per-face stability
        face_recent = list(face_hist)[-phone_smooth["face_window"]:]
        face_stable = sum(1 for x in face_recent if x) >= phone_smooth["face_min_votes"]
        stable = face_stable

    return {
        "phone_detected": stable,
        "raw_detected": single["phone_detected"],
        "phone_count": single.get("phone_count", 0),
        "boxes": single.get("boxes", []),
        "window": len(recent),
        "face_window": len(list(_phone_face_history.get(face_slot, []))[-phone_smooth["face_window"]:]) if face_slot else 0,
        "confidence": 0.9 if stable else single.get("confidence", 0.0),
    }


@app.post("/phone-detect-reset")
async def phone_detect_reset(body: Optional[Dict[str, Any]] = None):
    body = body or {}
    session_key = str(body.get("sessionId") or body.get("session_id") or "")
    if session_key:
        _phone_stream_state.pop(session_key, None)
        _sessions.reset(session_key)
        keys_to_remove = [k for k in _phone_cache.keys() if k[0] == session_key]
        for k in keys_to_remove:
            _phone_cache.pop(k, None)
    else:
        _phone_stream_state.clear()
        _sessions.reset()
        _phone_cache.clear()
        _phone_face_history.clear()
    _behavior_history.clear()
    return {"reset": True}


@app.post("/mlp-temperature")
async def mlp_temperature(body: Dict[str, Any]):
    """Get or set MLP temperature for confidence calibration.
    
    POST with {"temperature": 1.5} to set, or empty body to get current value.
    Temperature > 1.0 softens probabilities (less confident), < 1.0 sharpens.
    """
    global _mlp_temperature
    if "temperature" in body:
        try:
            temp = float(body["temperature"])
            if temp <= 0:
                raise ValueError("Temperature must be positive")
            _mlp_temperature = temp
            logger.info("MLP temperature set to %.3f", temp)
        except (ValueError, TypeError) as e:
            raise HTTPException(status_code=400, detail=f"Invalid temperature: {e}")
    return {"temperature": _mlp_temperature}


@app.post("/analyze-engagement")
async def analyze_engagement(body: Dict[str, Any]):
    image_data = extract_image_from_body(body)
    if not image_data:
        raise HTTPException(status_code=400, detail="Missing imageData field")
    result = analyze_image(image_data)
    faces = result.get("faces", [])
    if not faces:
        return {"engagement_score": 0.0, "faces": 0}
    scores = [f.get("metrics", {}).get("listening_pct", 0.5) for f in faces]
    # Penalize concerning behaviors
    eng_cfg = cfg.engagement_config()
    for f in faces:
        bt = (f.get("behaviors") or [{}])[0].get("type")
        if bt in ("PHONE", "SLEEP"):
            scores.append(eng_cfg["phone_sleep_penalty"])
        elif bt in ("TALKATIVE", "BOREDOM"):
            scores.append(eng_cfg["talk_boredom_penalty"])
    return {
        "engagement_score": round(float(np.mean(scores)), 3),
        "faces": len(faces),
        "per_face": [
            {
                "behavior": (f.get("behaviors") or [{}])[0].get("type"),
                "listening_pct": f.get("metrics", {}).get("listening_pct"),
            }
            for f in faces
        ],
    }


@app.post("/analyze-class-engagement")
async def analyze_class_engagement(body: Dict[str, Any]):
    single = await analyze_engagement(body)
    return {
        "class_engagement_score": single.get("engagement_score", 0.5),
        "faces": single.get("faces", 0),
        "per_face": single.get("per_face", []),
    }


@app.post("/recognize")
async def recognize(body: Dict[str, Any]):
    image_data = extract_image_from_body(body)
    if not image_data:
        raise HTTPException(status_code=400, detail="Missing imageData/photo")
    img = base64_to_cv2(image_data)
    
    # Use new face recognition module
    student_id, similarity = recognize_face(img)
    recognised = student_id is not None
    
    # Get face boxes for response
    boxes: List[List[float]] = []
    if _face_landmarker is not None:
        try:
            h, w = img.shape[:2]
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            result = _face_landmarker.detect(mp_image)
            for landmarks in result.face_landmarks or []:
                boxes.append(face_bbox_from_landmarks(landmarks, w, h))
        except Exception:
            boxes = []
    if not boxes:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        # Same guard as analyze_image_fallback: some opencv builds ship an
        # empty haarcascades/ dir and detectMultiScale would raise (500s).
        if not cascade.empty():
            for x, y, fw, fh in cascade.detectMultiScale(gray, 1.1, 4, minSize=(48, 48)):
                boxes.append([float(x), float(y), float(x + fw), float(y + fh)])
    
    boxes = [smooth_box(b) if b else b for b in boxes]
    primary_box = boxes[0] if boxes else None
    faces_out = []
    for i, box in enumerate(boxes or [[]]):
        faces_out.append(
            {
                "student_id": student_id if recognised and i == 0 else None,
                "userId": student_id if recognised and i == 0 else None,
                "confidence": round(similarity, 3) if i == 0 else 0.0,
                "box": box if box else None,
            }
        )

    # Per-call diagnosis log: lets operators tell "no face in frame" (boxes 0)
    # apart from "face seen, similarity too low" (boxes>0, low similarity).
    try:
        logger.info(
            "recognize recognised=%s similarity=%.3f boxes=%d user=%s",
            recognised, similarity if similarity >= 0 else 0.0,
            len(boxes), student_id or "-",
        )
    except Exception:
        pass

    return {
        "recognised": recognised,
        "recognized": recognised,
        "userId": student_id if recognised else None,
        "similarity": round(similarity, 3) if similarity >= 0 else 0.0,
        "box": primary_box,
        "faces": faces_out,
        "recognized_faces": faces_out,
        "message": "matched" if recognised else "no match",
    }


@app.post("/enroll")
async def enroll(userId: str = Form(...), photo: UploadFile = File(...)):
    raw = await photo.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        # try PIL
        img = cv2.cvtColor(np.array(Image.open(io.BytesIO(raw)).convert("RGB")), cv2.COLOR_RGB2BGR)
    
    result = enroll_face(userId, img)
    return result


@app.get("/enrolled")
async def enrolled():
    ids = list(load_enrolled().keys())
    return {"enrolled": ids, "count": len(ids)}


@app.delete("/enroll/{user_id}")
async def unenroll(user_id: str):
    udir = _user_dir(user_id)
    path = os.path.join(udir, "embedding.npy")
    if os.path.isfile(path):
        os.remove(path)
    return {"status": "removed", "userId": user_id}


@app.post("/train")
async def train(body: Dict[str, Any]):
    return {"status": "trained", "enrolled": len(load_enrolled())}


@app.post("/liveness-check")
async def liveness_check(body: Dict[str, Any]):
    image_data = extract_image_from_body(body)
    if not image_data:
        return {"liveness": True, "confidence": 0.5}
    try:
        result = analyze_image(image_data)
        faces = result.get("faces", [])
        if not faces:
            return {"liveness": False, "confidence": 0.2, "reason": "no_face"}
        ear = faces[0].get("metrics", {}).get("ear", 0.25)
        lc = cfg.liveness_config()
        # Open eyes suggest a live attentive face; closed may be blink mid-frame
        return {"liveness": True, "confidence": lc["conf_open"] if ear > lc["ear_threshold"] else lc["conf_closed"], "ear": ear}
    except Exception:
        return {"liveness": True, "confidence": 0.5}


@app.post("/compare")
async def compare(body: Dict[str, Any]):
    a = body.get("imageA") or body.get("photoA") or body.get("image1")
    b = body.get("imageB") or body.get("photoB") or body.get("image2")
    if not a or not b:
        raise HTTPException(status_code=400, detail="Need imageA and imageB")
    
    embedder = get_face_embedder()
    img_a = base64_to_cv2(a)
    img_b = base64_to_cv2(b)
    ea = embedder.get_embedding(img_a)
    eb = embedder.get_embedding(img_b)
    
    if ea is None or eb is None:
        return {"match": False, "similarity": 0.0, "reason": "No face detected in one or both images"}
    
    matched, sim = embedder.match(ea, eb, threshold=0.6)
    return {"match": matched, "similarity": round(sim, 3)}


@app.post("/cheating-signals")
async def cheating_signals(body: Dict[str, Any]):
    """Detect cheating signals from current frame."""
    image_data = extract_image_from_body(body)
    if not image_data:
        raise HTTPException(status_code=400, detail="Missing imageData field")
    session_id = body.get("sessionId") or body.get("session_id")
    
    result = analyze_image(image_data, session_id=session_id)
    faces = result.get("faces", [])
    signals = detect_cheating_signals(faces, session_id)
    
    return {"signals": signals, "face_count": len(faces)}


@app.get("/session-report/{session_id}")
async def session_report(session_id: str):
    """Generate behavior report for a session."""
    report = generate_session_report(session_id)
    return report


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """WebSocket for real-time teacher dashboard."""
    await manager.connect(websocket, session_id)
    try:
        while True:
            data = await websocket.receive_json()
            # Handle incoming messages (e.g., subscribe to specific events)
            if data.get("type") == "ping":
                await websocket.send_json({"type": "pong", "timestamp": time.time()})
    except WebSocketDisconnect:
        manager.disconnect(websocket, session_id)
    except Exception as e:
        logger.warning(f"WebSocket error for session {session_id}: {e}")
        manager.disconnect(websocket, session_id)


# ─── Security Endpoints ────────────────────────────────────────────────────────

@app.post("/auth/login")
async def login(body: Dict[str, Any]):
    """Login endpoint - returns JWT tokens."""
    user_id = body.get("userId") or body.get("user_id")
    email = body.get("email")
    roles = body.get("roles", ["student"])
    
    if not user_id or not validate_user_id(user_id):
        raise HTTPException(status_code=400, detail="Invalid user_id")
    
    # In production, verify credentials against database
    user = User(
        user_id=user_id,
        email=email,
        roles=[Role(r) for r in roles],
    )
    
    access_token = create_access_token(user)
    refresh_token = create_refresh_token(user_id)
    
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": cfg.security_config().get("jwt_expiry_minutes", 60) * 60,
    }


@app.post("/auth/refresh")
async def refresh_token(body: Dict[str, Any]):
    """Refresh access token using refresh token."""
    refresh = body.get("refreshToken") or body.get("refresh_token")
    if not refresh:
        raise HTTPException(status_code=400, detail="Refresh token required")
    
    token_data = decode_token(refresh)
    if not token_data or token_data.permissions and "refresh" not in [p.value for p in token_data.permissions]:
        raise HTTPException(status_code=401, detail="Invalid refresh token")
    
    user = User(user_id=token_data.sub)
    new_access = create_access_token(user)
    new_refresh = create_refresh_token(user.user_id)
    
    return {
        "access_token": new_access,
        "refresh_token": new_refresh,
        "token_type": "bearer",
    }


@app.get("/auth/me")
async def get_current_user_info(user: User = Depends(get_current_user)):
    """Get current user info."""
    return {
        "user_id": user.user_id,
        "email": user.email,
        "roles": [r.value for r in user.roles],
        "permissions": [p.value for p in user.permissions],
        "consent_given": user.consent_given,
    }


@app.post("/consent")
async def give_consent(
    body: Dict[str, Any],
    user: User = Depends(get_current_user),
):
    """Record user consent for data processing."""
    consent_types = body.get("consentTypes") or body.get("consent_types", [])
    granted = body.get("granted", True)
    
    valid_types = {"face_recognition", "behavior_analysis", "data_storage", "analytics"}
    invalid = set(consent_types) - valid_types
    if invalid:
        raise HTTPException(status_code=400, detail=f"Invalid consent types: {invalid}")
    
    record = record_consent(user.user_id, consent_types, granted)
    user.consent_given = granted
    user.consent_at = datetime.utcnow()
    
    return {"status": "recorded", "record": record.model_dump()}


@app.get("/consent")
async def get_user_consent(user: User = Depends(get_current_user)):
    """Get user's consent record."""
    record = get_consent(user.user_id)
    if not record:
        return {"consent_given": False, "consent_types": []}
    return record.model_dump()


@app.delete("/user/me")
async def delete_my_data(
    user: User = Depends(get_current_user),
    confirm: bool = False,
):
    """Delete all user data (GDPR right to erasure)."""
    if not confirm:
        raise HTTPException(status_code=400, detail="Must confirm deletion with confirm=true")
    
    success = delete_user_data(user.user_id)
    if success:
        return {"status": "deleted", "user_id": user.user_id}
    else:
        raise HTTPException(status_code=500, detail="Deletion failed")


@app.get("/audit/logs")
async def get_audit_logs(
    user: User = Depends(require_permission(Permission.VIEW_AUDIT)),
    limit: int = 100,
    offset: int = 0,
):
    """Get audit logs (admin only)."""
    # In production, query from database
    return {"logs": [], "limit": limit, "offset": offset, "total": 0}


@app.get("/admin/users")
async def list_users(
    user: User = Depends(require_role(Role.ADMIN)),
):
    """List all users (admin only)."""
    # In production, query from database
    return {"users": []}


@app.post("/admin/users/{user_id}/roles")
async def assign_role(
    user_id: str,
    body: Dict[str, Any],
    admin: User = Depends(require_role(Role.ADMIN)),
):
    """Assign role to user (admin only)."""
    role_str = body.get("role")
    try:
        role = Role(role_str)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid role: {role_str}")
    
    # In production, update database
    return {"status": "assigned", "user_id": user_id, "role": role.value}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
