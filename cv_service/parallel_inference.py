"""Parallel inference pipeline for CV Service."""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from face_recognition import get_face_embedder
from frame_scorer import rule_scores, fuse_behaviors, _slot_key
from behavior_engine import is_degraded_box

# Global thread pool for parallel inference
_executor: Optional[ThreadPoolExecutor] = None


def get_executor() -> ThreadPoolExecutor:
    """Get or create thread pool executor."""
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=4)
    return _executor


async def run_in_thread(func, *args, **kwargs):
    """Run a blocking function in thread pool."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(get_executor(), lambda: func(*args, **kwargs))


class InferenceTimings:
    """Track per-stage inference latencies."""
    def __init__(self):
        self.landmark_ms = 0.0
        self.yolo_ms = 0.0
        self.pose_ms = 0.0
        self.engine_ms = 0.0
        self.total_ms = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "landmark_ms": round(self.landmark_ms, 1),
            "yolo_ms": round(self.yolo_ms, 1),
            "pose_ms": round(self.pose_ms, 1),
            "engine_ms": round(self.engine_ms, 1),
            "total_ms": round(self.total_ms, 1),
        }


async def analyze_image_parallel(
    image_base64: str,
    session_id: Optional[str] = None,
    return_timings: bool = False,
) -> Dict[str, Any]:
    """Analyze image with parallel YOLO + MediaPipe inference."""
    from main import (
        _face_landmarker, _face_mesh, _pose, _yolo_ready,
        detect_faces_tasks,
        detect_phones, base64_to_cv2,
        analyze_image_fallback, analyze_faces_temporal,
        analyze_landmarks_face, find_talking_pairs,
        extract_cues, listening_pct,
    )

    if _face_landmarker is None:
        return await run_in_thread(analyze_image_fallback, image_base64)
    
    timings = InferenceTimings()
    start_total = time.perf_counter()
    
    img = base64_to_cv2(image_base64)
    h, w = img.shape[:2]

    # Run MediaPipe and YOLO in parallel.
    # NOTE: main._face_landmarker/_pose_landmarker are boolean availability
    # markers, not Task objects. Landmarks come from detect_faces_tasks()
    # (Tasks API, with blendshapes) with legacy FaceMesh as fallback, and
    # legacy Pose. Face+pose run sequentially inside ONE thread because
    # MediaPipe solution objects are not thread-safe; the parallelism that
    # matters (YOLO vs landmarks) is preserved.
    async def run_mediapipe():
        t0 = time.perf_counter()

        def _landmarks():
            tasks_faces = detect_faces_tasks(img)
            if tasks_faces:
                landmarks_list = [lm for lm, _ in tasks_faces]
                blendshapes_list = [bs for _, bs in tasks_faces]
            else:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                face_res = _face_mesh.process(rgb)
                landmarks_list = (
                    list(face_res.multi_face_landmarks)
                    if face_res and face_res.multi_face_landmarks
                    else []
                )
                blendshapes_list = None
            pose_landmarks = None
            if _pose is not None:
                try:
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    pose_res = _pose.process(rgb)
                    pose_landmarks = pose_res.pose_landmarks if pose_res else None
                except Exception:
                    pose_landmarks = None
            return landmarks_list, blendshapes_list, pose_landmarks

        try:
            landmarks_list, blendshapes_list, pose_landmarks = await run_in_thread(_landmarks)
            timings.landmark_ms = (time.perf_counter() - t0) * 1000
            return landmarks_list, blendshapes_list, pose_landmarks
        except Exception as e:
            timings.landmark_ms = (time.perf_counter() - t0) * 1000
            raise e
    
    async def run_yolo():
        t0 = time.perf_counter()
        if _yolo_ready:
            try:
                boxes = await run_in_thread(detect_phones, img, session_id or "_anon")
                timings.yolo_ms = (time.perf_counter() - t0) * 1000
                return boxes
            except Exception:
                timings.yolo_ms = (time.perf_counter() - t0) * 1000
                return []
        timings.yolo_ms = (time.perf_counter() - t0) * 1000
        return []
    
    # Run both in parallel
    (landmarks_list, blendshapes_list, pose_landmarks), phone_boxes = await asyncio.gather(
        run_mediapipe(),
        run_yolo(),
    )

    if not landmarks_list:
        empty: Dict[str, Any] = {"faces": [], "talking_pairs": [], "phone_boxes": phone_boxes, "face_count": 0}
        if return_timings:
            timings.total_ms = (time.perf_counter() - start_total) * 1000
            empty["timings"] = timings.to_dict()
        return empty

    # Process faces (can also be parallelized per-face)
    if session_id:
        faces = await run_in_thread(
            analyze_faces_temporal,
            landmarks_list, w, h, phone_boxes, session_id,
            pose_landmarks, img, blendshapes_list
        )
    else:
        # Process each face in parallel
        tasks = [
            run_in_thread(
                analyze_landmarks_face,
                landmarks, w, h, phone_boxes, i,
                pose_landmarks, img,
                blendshapes_list[i] if blendshapes_list and i < len(blendshapes_list) else None,
            )
            for i, landmarks in enumerate(landmarks_list)
        ]
        faces = await asyncio.gather(*tasks)
    
    timings.engine_ms = (time.perf_counter() - start_total - timings.landmark_ms/1000 - timings.yolo_ms/1000) * 1000
    timings.total_ms = (time.perf_counter() - start_total) * 1000
    
    result = {
        "faces": faces,
        "talking_pairs": find_talking_pairs(faces),
        "phone_boxes": [[round(x, 1) for x in b] for b in phone_boxes],
        "face_count": len(faces),
    }
    
    if return_timings:
        result["timings"] = timings.to_dict()
    
    return result


def shutdown_executor():
    """Shutdown thread pool on app shutdown."""
    global _executor
    if _executor:
        _executor.shutdown(wait=True)
        _executor = None