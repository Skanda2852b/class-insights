"""Prometheus metrics for CV Service."""
from __future__ import annotations

import time
from typing import Dict, Optional

from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

# Request metrics
REQUEST_COUNT = Counter(
    "cv_requests_total",
    "Total number of requests",
    ["endpoint", "method", "status"]
)

REQUEST_LATENCY = Histogram(
    "cv_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)

# Inference stage metrics
INFERENCE_STAGE_LATENCY = Histogram(
    "cv_inference_stage_latency_seconds",
    "Inference stage latency in seconds",
    ["stage"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

INFERENCE_TOTAL_LATENCY = Histogram(
    "cv_inference_total_latency_seconds",
    "Total inference latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
)

# Face detection metrics
FACES_DETECTED = Histogram(
    "cv_faces_detected",
    "Number of faces detected per request",
    buckets=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
)

# Behavior distribution
BEHAVIOR_DETECTED = Counter(
    "cv_behavior_detected_total",
    "Total behaviors detected",
    ["behavior"]
)

# Active sessions
ACTIVE_SESSIONS = Gauge(
    "cv_active_sessions",
    "Number of active tracking sessions"
)

# Phone detections
PHONE_DETECTED = Counter(
    "cv_phone_detected_total",
    "Total phone detections",
    ["method"]  # "yolo" or "heuristic"
)

# Error metrics
ERROR_COUNT = Counter(
    "cv_errors_total",
    "Total errors",
    ["endpoint", "error_type"]
)

# Model availability
MODEL_AVAILABLE = Gauge(
    "cv_model_available",
    "Model availability (1=available, 0=unavailable)",
    ["model"]
)


class MetricsMiddleware:
    """ASGI middleware for automatic request metrics."""
    
    def __init__(self, app):
        self.app = app
    
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        
        start = time.perf_counter()
        path = scope.get("path", "unknown")
        method = scope.get("method", "GET")
        
        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status = message.get("status", 200)
                REQUEST_COUNT.labels(endpoint=path, method=method, status=str(status)).inc()
            await send(message)
        
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            latency = time.perf_counter() - start
            REQUEST_LATENCY.labels(endpoint=path).observe(latency)


def update_model_availability():
    """Update model availability gauges."""
    from main import _face_landmarker, _pose_landmarker, _yolo_ready, _mlp
    MODEL_AVAILABLE.labels(model="face_landmarker").set(1 if _face_landmarker else 0)
    MODEL_AVAILABLE.labels(model="pose_landmarker").set(1 if _pose_landmarker else 0)
    MODEL_AVAILABLE.labels(model="yolo").set(1 if _yolo_ready else 0)
    MODEL_AVAILABLE.labels(model="mlp").set(1 if _mlp else 0)


def record_inference_timings(timings: Dict[str, float]):
    """Record per-stage inference timings."""
    if "landmark_ms" in timings:
        INFERENCE_STAGE_LATENCY.labels(stage="landmark").observe(timings["landmark_ms"] / 1000)
    if "yolo_ms" in timings:
        INFERENCE_STAGE_LATENCY.labels(stage="yolo").observe(timings["yolo_ms"] / 1000)
    if "pose_ms" in timings:
        INFERENCE_STAGE_LATENCY.labels(stage="pose").observe(timings["pose_ms"] / 1000)
    if "engine_ms" in timings:
        INFERENCE_STAGE_LATENCY.labels(stage="engine").observe(timings["engine_ms"] / 1000)
    if "total_ms" in timings:
        INFERENCE_TOTAL_LATENCY.observe(timings["total_ms"] / 1000)


def record_faces_detected(count: int):
    FACES_DETECTED.observe(count)


def record_behavior(behavior: str):
    BEHAVIOR_DETECTED.labels(behavior=behavior).inc()


def record_phone_detected(method: str):
    PHONE_DETECTED.labels(method=method).inc()


def set_active_sessions(count: int):
    ACTIVE_SESSIONS.set(count)


def record_error(endpoint: str, error_type: str):
    ERROR_COUNT.labels(endpoint=endpoint, error_type=error_type).inc()


def metrics_response() -> bytes:
    """Generate Prometheus metrics response."""
    return generate_latest()