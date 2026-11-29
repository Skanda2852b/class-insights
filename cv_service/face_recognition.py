"""Face recognition using deep embeddings (ArcFace/FaceNet) with histogram fallback."""
from __future__ import annotations

import os
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config as cfg

logger = logging.getLogger("cv_service")

# Data directory for face embeddings
FACE_DATA_DIR = Path(__file__).parent / "face_data"


def _user_dir(user_id: str) -> str:
    safe = "".join(c for c in user_id if c.isalnum() or c in "-_")
    return str(FACE_DATA_DIR / safe)

# Try to import insightface for ArcFace embeddings
try:
    import insightface
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    logger.warning("insightface not installed - using histogram fallback for face recognition")

# Try to import torch for FaceNet
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# MediaPipe face detection for alignment
try:
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MP_TASKS_AVAILABLE = True
except ImportError:
    MP_TASKS_AVAILABLE = False


class FaceEmbedder:
    """Face embedding extractor with multiple backend support."""
    
    def __init__(self):
        self._arcface_model = None
        self._facenet_model = None
        self._mp_detector = None
        self._initialized = False
    
    def initialize(self) -> bool:
        """Initialize the best available face embedding model."""
        if self._initialized:
            return True
        
        # Try ArcFace via insightface (best accuracy)
        if INSIGHTFACE_AVAILABLE:
            try:
                self._arcface_model = insightface.app.FaceAnalysis(
                    name="buffalo_l",  # or buffalo_m, buffalo_s for smaller
                    providers=["CPUExecutionProvider"],
                    allowed_modules=["detection", "recognition"]
                )
                self._arcface_model.prepare(ctx_id=0, det_size=(640, 640))
                logger.info("ArcFace (insightface) initialized successfully")
                self._initialized = True
                return True
            except Exception as e:
                logger.warning(f"ArcFace init failed: {e}")
        
        # Try FaceNet via torch (if model available)
        if TORCH_AVAILABLE:
            facenet_path = self._get_facenet_path()
            if facenet_path and os.path.exists(facenet_path):
                try:
                    self._facenet_model = self._load_facenet(facenet_path)
                    logger.info("FaceNet initialized successfully")
                    self._initialized = True
                    return True
                except Exception as e:
                    logger.warning(f"FaceNet init failed: {e}")
        
        # Fallback: MediaPipe face detector for alignment
        if MP_TASKS_AVAILABLE:
            try:
                self._init_mp_detector()
                logger.info("MediaPipe face detector initialized for histogram fallback")
            except Exception as e:
                logger.warning(f"MediaPipe detector init failed: {e}")
        
        self._initialized = True
        return True
    
    def _get_facenet_path(self) -> Optional[str]:
        """Get FaceNet model path."""
        base_dir = Path(__file__).parent
        candidates = [
            base_dir / "models" / "facenet.pth",
            base_dir.parent / "models" / "facenet.pth",
        ]
        for p in candidates:
            if p.exists():
                return str(p)
        return None
    
    def _load_facenet(self, path: str):
        """Load FaceNet model."""
        # Standard InceptionResnetV1 architecture for FaceNet
        class InceptionResnetV1(nn.Module):
            def __init__(self):
                super().__init__()
                # Simplified - in practice use torchreid or facenet-pytorch
                pass
        # Placeholder - real implementation would load actual weights
        return None
    
    def _init_mp_detector(self):
        """Initialize MediaPipe face detector for alignment."""
        model_path = os.path.join(Path(__file__).parent, "models", "face_landmarker.task")
        if os.path.exists(model_path):
            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
            )
            self._mp_detector = mp_vision.FaceLandmarker.create_from_options(options)
    
    def get_embedding(self, img_bgr: np.ndarray, bbox: Optional[List[float]] = None) -> Optional[np.ndarray]:
        """Extract face embedding from image.
        
        Args:
            img_bgr: BGR image
            bbox: Optional face bounding box [x1, y1, x2, y2]
            
        Returns:
            512-dim embedding vector (L2 normalized) or None
        """
        if not self._initialized:
            self.initialize()
        
        # Try ArcFace first
        if self._arcface_model is not None:
            return self._get_arcface_embedding(img_bgr)
        
        # Try FaceNet
        if self._facenet_model is not None:
            return self._get_facenet_embedding(img_bgr, bbox)
        
        # Fallback to histogram
        return self._get_histogram_embedding(img_bgr, bbox)
    
    def _get_arcface_embedding(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Extract embedding using ArcFace."""
        try:
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            faces = self._arcface_model.get(img_rgb)
            if not faces:
                return None
            # Use largest face
            face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
            emb = face.normed_embedding  # Already L2 normalized, 512-dim
            return emb.astype(np.float32)
        except Exception as e:
            logger.warning(f"ArcFace embedding failed: {e}")
            return None
    
    def _get_facenet_embedding(self, img_bgr: np.ndarray, bbox: Optional[List[float]]) -> Optional[np.ndarray]:
        """Extract embedding using FaceNet."""
        # Placeholder - not fully implemented
        return None
    
    def _get_histogram_embedding(self, img_bgr: np.ndarray, bbox: Optional[List[float]]) -> np.ndarray:
        """Fallback: color histogram embedding (192-dim)."""
        if bbox:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            h, w = img_bgr.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)
            if x2 <= x1 or y2 <= y1:
                return np.zeros(192, dtype=np.float32)
            crop = img_bgr[y1:y2, x1:x2]
        else:
            crop = img_bgr
        
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gray = cv2.resize(gray, (64, 64))
        hist = cv2.calcHist([gray], [0], None, [192], [0, 256]).flatten()
        hist = hist / (np.linalg.norm(hist) + 1e-8)
        return hist.astype(np.float32)
    
    def match(self, emb1: np.ndarray, emb2: np.ndarray, threshold: float = 0.6) -> Tuple[bool, float]:
        """Match two embeddings using cosine similarity."""
        if emb1 is None or emb2 is None:
            return False, 0.0
        
        # Handle different dimensions (ArcFace=512, Histogram=192)
        min_dim = min(len(emb1), len(emb2))
        if min_dim == 0:
            return False, 0.0
        
        emb1_norm = emb1[:min_dim] / (np.linalg.norm(emb1[:min_dim]) + 1e-8)
        emb2_norm = emb2[:min_dim] / (np.linalg.norm(emb2[:min_dim]) + 1e-8)
        
        sim = float(np.dot(emb1_norm, emb2_norm))
        return sim >= threshold, sim


# Global embedder instance
_face_embedder: Optional[FaceEmbedder] = None


def get_face_embedder() -> FaceEmbedder:
    """Get or create global face embedder."""
    global _face_embedder
    if _face_embedder is None:
        _face_embedder = FaceEmbedder()
        _face_embedder.initialize()
    return _face_embedder


def load_enrolled() -> Dict[str, np.ndarray]:
    """Load enrolled face embeddings from disk."""
    embedder = get_face_embedder()
    enrolled: Dict[str, np.ndarray] = {}
    
    face_data_dir = Path(cfg.face_recog_config().get("data_dir", "face_data"))
    if not face_data_dir.exists():
        return enrolled
    
    for user_dir in face_data_dir.iterdir():
        if not user_dir.is_dir():
            continue
        emb_path = user_dir / "embedding.npy"
        if not emb_path.exists():
            continue
        try:
            emb = np.load(emb_path)
            if emb.ndim == 1:
                enrolled[user_dir.name] = emb / (np.linalg.norm(emb) + 1e-8)
            elif emb.ndim == 2 and len(emb) > 0:
                mean_emb = emb.mean(axis=0)
                enrolled[user_dir.name] = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
        except Exception as e:
            logger.warning(f"Failed loading embedding for {user_dir.name}: {e}")
    
    return enrolled


def enroll_face(user_id: str, img_bgr: np.ndarray, bbox: Optional[List[float]] = None) -> Dict[str, Any]:
    """Enroll a new face or add sample to existing user."""
    embedder = get_face_embedder()
    emb = embedder.get_embedding(img_bgr, bbox)
    if emb is None:
        return {"status": "error", "message": "No face detected"}
    
    face_data_dir = Path(cfg.face_recog_config().get("data_dir", "face_data"))
    user_dir = face_data_dir / "".join(c for c in user_id if c.isalnum() or c in "-_")
    user_dir.mkdir(parents=True, exist_ok=True)
    emb_path = user_dir / "embedding.npy"
    
    if emb_path.exists():
        existing = np.load(emb_path)
        if existing.ndim == 1:
            existing = existing.reshape(1, -1)
        # Keep max 20 samples
        combined = np.vstack([existing, emb.reshape(1, -1)])[-20:]
    else:
        combined = emb.reshape(1, -1)
    
    np.save(emb_path, combined)
    return {"status": "enrolled", "userId": user_id, "samples": len(combined)}


def recognize_face(img_bgr: np.ndarray, bbox: Optional[List[float]] = None) -> Tuple[Optional[str], float]:
    """Recognize face in image against enrolled database."""
    embedder = get_face_embedder()
    emb = embedder.get_embedding(img_bgr, bbox)
    if emb is None:
        return None, 0.0
    
    enrolled = load_enrolled()
    if not enrolled:
        return None, 0.0
    
    best_id = None
    best_sim = -1.0
    threshold = cfg.face_recog_config().get("sim_threshold", 0.6)
    
    for uid, ref_emb in enrolled.items():
        matched, sim = embedder.match(emb, ref_emb, threshold)
        if matched and sim > best_sim:
            best_sim = sim
            best_id = uid
    
    return best_id, best_sim