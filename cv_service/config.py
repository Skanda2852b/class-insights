"""Configuration loader for CV Service - loads from config.yaml with env override."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml

_CONFIG: Dict[str, Any] = {}
_LOADED = False


def _load_config() -> Dict[str, Any]:
    """Load config.yaml, merge with env vars."""
    global _CONFIG, _LOADED
    if _LOADED:
        return _CONFIG

    base_dir = Path(__file__).parent
    config_path = base_dir / "config.yaml"

    if config_path.exists():
        with open(config_path, "r") as f:
            _CONFIG = yaml.safe_load(f) or {}
    else:
        _CONFIG = {}

    # Env var overrides (prefix CV_)
    env_prefix = "CV_"
    for key, value in os.environ.items():
        if key.startswith(env_prefix):
            config_key = key[len(env_prefix):].lower()
            # Type conversion
            if isinstance(_CONFIG.get(config_key), bool):
                _CONFIG[config_key] = value.lower() in ("true", "1", "yes")
            elif isinstance(_CONFIG.get(config_key), int):
                _CONFIG[config_key] = int(value)
            elif isinstance(_CONFIG.get(config_key), float):
                _CONFIG[config_key] = float(value)
            elif isinstance(_CONFIG.get(config_key), list):
                _CONFIG[config_key] = value.split(",")
            else:
                _CONFIG[config_key] = value

    _LOADED = True
    return _CONFIG


def get_config(key: str, default: Any = None) -> Any:
    """Get config value with optional default."""
    config = _load_config()
    return config.get(key, default)


def get_config_section(section: str) -> Dict[str, Any]:
    """Get entire config section."""
    config = _load_config()
    return config.get(section, {})


# Convenience accessors for common values
def face_width() -> int:
    return get_config("cv_face_width", 640)


def phone_width() -> int:
    return get_config("cv_phone_width", 960)


def phone_every() -> float:
    return get_config("cv_phone_every", 0.4)


def session_ttl() -> float:
    return get_config("cv_session_ttl", 600)


def face_landmarker_model() -> str:
    return get_config("face_landmarker_model", "face_landmarker.task")


def pose_landmarker_model() -> str:
    return get_config("pose_landmarker_model", "pose_landmarker_lite.task")


def yolo_weights() -> str:
    return get_config("yolo_weights", "yolov8n.pt")


def yolo_phone_class() -> int:
    return get_config("yolo_phone_class", 67)


def yolo_conf() -> float:
    return get_config("yolo_conf", 0.25)


# EAR baselines
def ear_baseline_alpha() -> float:
    return get_config("ear_baseline_alpha", 0.02)


def ear_baseline_min_frames() -> int:
    return get_config("ear_baseline_min_frames", 30)


def ear_z_sleep() -> float:
    return get_config("ear_z_sleep", -1.5)


def ear_z_attentive() -> float:
    return get_config("ear_z_attentive", 0.5)


def ear_prior_mu() -> float:
    return get_config("ear_prior_mu", 0.26)


def ear_prior_sd() -> float:
    return get_config("ear_prior_sd", 0.04)


# Behavior thresholds
def sleep_thresholds() -> Dict[str, Any]:
    return {
        "ear_closed": get_config("sleep_ear_closed", 0.15),
        "ear_droopy_pitch": get_config("sleep_ear_droopy_pitch", -10),
        "ear_very_droopy": get_config("sleep_ear_very_droopy", 0.17),
        "ear_droopy_pitch2": get_config("sleep_ear_droopy_pitch2", -16),
        "ear_slightly_closed": get_config("sleep_ear_slightly_closed", 0.17),
    }


def phone_thresholds() -> Dict[str, Any]:
    return {
        "overlap_high": get_config("phone_overlap_high", 0.28),
        "overlap_med": get_config("phone_overlap_med", 0.12),
        "pitch_thresh": get_config("phone_pitch_thresh", -6),
        "pitch_strong": get_config("phone_pitch_strong", -14),
        "ear_min": get_config("phone_ear_min", 0.17),
        "lar_max": get_config("phone_lar_max", 0.30),
    }


def talk_thresholds() -> Dict[str, Any]:
    return {
        "lar_high": get_config("talk_lar_high", 0.32),
        "lar_med": get_config("talk_lar_med", 0.24),
        "lar_low": get_config("talk_lar_low", 0.20),
        "yaw_thresh": get_config("talk_yaw_thresh", 10),
    }


def confusion_thresholds() -> Dict[str, Any]:
    return {
        "brow_high": get_config("confusion_brow_high", 0.35),
        "yaw_max": get_config("confusion_yaw_max", 22),
        "lar_max": get_config("confusion_lar_max", 0.32),
        "ear_min": get_config("confusion_ear_min", 0.16),
        "brow_very_high": get_config("confusion_brow_very_high", 0.5),
        "yaw_max2": get_config("confusion_yaw_max2", 28),
    }


def boredom_thresholds() -> Dict[str, Any]:
    return {
        "yaw_high": get_config("boredom_yaw_high", 18),
        "ear_min": get_config("boredom_ear_min", 0.17),
        "lar_max": get_config("boredom_lar_max", 0.30),
        "yaw_med": get_config("boredom_yaw_med", 14),
        "pitch_thresh": get_config("boredom_pitch_thresh", -6),
        "phone_max": get_config("boredom_phone_max", 0.15),
        "pitch_back": get_config("boredom_pitch_back", 14),
        "ear_min2": get_config("boredom_ear_min2", 0.16),
    }


def attentive_thresholds() -> Dict[str, Any]:
    return {
        "ear_min": get_config("attentive_ear_min", 0.19),
        "lar_max": get_config("attentive_lar_max", 0.22),
        "yaw_max": get_config("attentive_yaw_max", 12),
        "pitch_range": get_config("attentive_pitch_range", 10),
        "phone_max": get_config("attentive_phone_max", 0.12),
        "brow_max": get_config("attentive_brow_max", 0.35),
        "ear_min2": get_config("attentive_ear_min2", 0.17),
        "lar_max2": get_config("attentive_lar_max2", 0.24),
        "yaw_max2": get_config("attentive_yaw_max2", 16),
        "pitch_range2": get_config("attentive_pitch_range2", 14),
        "phone_max2": get_config("attentive_phone_max2", 0.15),
        "min_score": get_config("attentive_min_score", 0.18),
    }


def fusion_config() -> Dict[str, Any]:
    return {
        "rule_weight": get_config("fusion_rule_weight", 0.65),
        "mlp_weight": get_config("fusion_mlp_weight", 0.35),
        "mlp_boost_thresh": get_config("fusion_mlp_boost_thresh", 0.45),
        "mlp_boost_factor": get_config("fusion_mlp_boost_factor", 0.75),
    }


def veto_config() -> Dict[str, Any]:
    return {
        "sleep_ear_open": get_config("veto_sleep_ear_open", 0.22),
        "sleep_max": get_config("veto_sleep_max", 0.25),
        "sleep_ear_closed": get_config("veto_sleep_ear_closed", 0.15),
        "sleep_force": get_config("veto_sleep_force", 0.9),
        "attentive_max": get_config("veto_attentive_max", 0.2),
        "phone_no_overlap": get_config("veto_phone_no_overlap", 0.10),
        "phone_pitch": get_config("veto_phone_pitch", -8),
        "phone_max": get_config("veto_phone_max", 0.32),
        "talk_lar_min": get_config("veto_talk_lar_min", 0.18),
        "talk_max": get_config("veto_talk_max", 0.3),
        "confusion_brow_min": get_config("veto_confusion_brow_min", 0.28),
        "confusion_max": get_config("veto_confusion_max", 0.3),
    }


def behavior_priority() -> list:
    return get_config("behavior_priority", ["PHONE", "SLEEP", "TALKATIVE", "CONFUSION", "BOREDOM", "ATTENTIVE"])


def confidence_config() -> Dict[str, Any]:
    return {
        "gate_attentive": get_config("conf_gate_attentive", 0.48),
        "gate_concerning": get_config("conf_gate_concerning", 0.48),
        "min": get_config("conf_min", 0.3),
        "max": get_config("conf_max", 0.99),
    }


def temporal_smoothing_config() -> Dict[str, Any]:
    return {
        "history_len": get_config("behavior_history_len", 3),
        "smooth_last2_agree": get_config("smooth_last2_agree", True),
    }


def temporal_engine_config() -> Dict[str, Any]:
    return {
        "hist_max": get_config("hist_max", 90),
        "short_w": get_config("short_w", 4),
        "window_w": get_config("window_w", 14),
        "hyst_frames": get_config("hyst_frames", 2),
        "baseline_min": get_config("baseline_min", 6),
        "baseline_alpha_m": get_config("baseline_alpha_m", 0.08),
        "baseline_alpha_v": get_config("baseline_alpha_v", 0.05),
        "calm_yaw_vel": get_config("calm_yaw_vel", 10.0),
        "calm_lar_energy": get_config("calm_lar_energy", 0.09),
        "drift_z": get_config("drift_z", 2.2),
        "drift_cooldown_s": get_config("drift_cooldown_s", 8.0),
        "track_ttl_s": get_config("track_ttl_s", 3.0),
        "max_tracks": get_config("max_tracks", 24),
        "event_max": get_config("event_max", 12),
    }


def pose_config() -> Dict[str, Any]:
    return {
        "ema_alpha": get_config("pose_ema_alpha", 0.3),
        "history_len": get_config("pose_history_len", 5),
    }


def collar_config() -> Dict[str, Any]:
    return {
        "score_thr": get_config("collar_score_thr", 0.55),
    }


def phone_smoothing_config() -> Dict[str, Any]:
    return {
        "stream_window": get_config("phone_stream_window", 3),
        "face_window": get_config("phone_face_window", 5),
        "face_min_votes": get_config("phone_face_min_votes", 3),
    }


def mlp_config() -> Dict[str, Any]:
    return {
        "model_path": get_config("mlp_model_path", "behavior_mlp.pth"),
        "input_dim": get_config("mlp_input_dim", 5),
        "hidden_dim": get_config("mlp_hidden_dim", 16),
        "temperature": get_config("mlp_temperature", 1.0),
    }


def face_recog_config() -> Dict[str, Any]:
    return {
        "sim_threshold": get_config("face_recog_sim_threshold", 0.78),
        "solo_boost": get_config("face_recog_solo_boost", 0.7),
    }


def listen_config() -> Dict[str, Any]:
    return {
        "yaw_weight": get_config("listen_yaw_weight", 0.45),
        "pitch_weight": get_config("listen_pitch_weight", 0.35),
        "concerning_penalty": get_config("listen_concerning_penalty", 0.35),
    }


def engagement_config() -> Dict[str, Any]:
    return {
        "phone_sleep_penalty": get_config("engagement_phone_sleep_penalty", 0.1),
        "talk_boredom_penalty": get_config("engagement_talk_boredom_penalty", 0.35),
    }


def liveness_config() -> Dict[str, Any]:
    return {
        "ear_threshold": get_config("liveness_ear_threshold", 0.15),
        "conf_open": get_config("liveness_conf_open", 0.9),
        "conf_closed": get_config("liveness_conf_closed", 0.6),
    }


def drowsiness_config() -> Dict[str, Any]:
    return {
        "perclos_threshold": get_config("drowsiness_perclos_threshold", 0.35),
        "blink_rate_min": get_config("drowsiness_blink_rate_min", 3),
        "blink_rate_max": get_config("drowsiness_blink_rate_max", 30),
        "microsleep_frames": get_config("drowsiness_microsleep_frames", 3),
        "ear_closure_threshold": get_config("drowsiness_ear_closure_threshold", 0.18),
        "window_seconds": get_config("drowsiness_window_seconds", 60),
    }


def emotion_config() -> Dict[str, Any]:
    return {
        "confidence_threshold": get_config("emotion_confidence_threshold", 0.4),
        "enabled": get_config("emotions_enabled", [
            "NEUTRAL", "HAPPY", "SAD", "ANGRY", "SURPRISED", "FEARFUL", "DISGUSTED", "CONTEMPT"
        ]),
    }


def activity_config() -> Dict[str, Any]:
    return {
        "confidence_threshold": get_config("activity_confidence_threshold", 0.5),
        "activities": get_config("activities", [
            "READING", "WRITING", "PHONE_USE", "TALKING", "LISTENING", "DISTRACTED", "IDLE"
        ]),
    }


def attention_quality_config() -> Dict[str, Any]:
    return {
        "gaze_weight": get_config("attention_gaze_weight", 0.35),
        "pose_weight": get_config("attention_pose_weight", 0.25),
        "blink_weight": get_config("attention_blink_weight", 0.15),
        "motion_weight": get_config("attention_motion_weight", 0.15),
        "consistency_weight": get_config("attention_consistency_weight", 0.10),
        "min_score": get_config("attention_min_score", 0.0),
        "max_score": get_config("attention_max_score", 1.0),
    }


def occlusion_config() -> Dict[str, Any]:
    return {
        "glasses_threshold": get_config("occlusion_glasses_threshold", 0.5),
        "mask_threshold": get_config("occlusion_mask_threshold", 0.6),
        "hand_threshold": get_config("occlusion_hand_threshold", 0.4),
        "min_landmark_visibility": get_config("occlusion_min_landmark_visibility", 0.5),
    }


def behavior_smoothing_config() -> Dict[str, Any]:
    return {
        "ema_alpha": get_config("behavior_ema_alpha", 0.2),
        "min_duration_frames": get_config("behavior_min_duration_frames", 5),
    }


def security_config() -> Dict[str, Any]:
    return {
        "jwt_expiry_minutes": get_config("jwt_expiry_minutes", 60),
        "jwt_refresh_expiry_days": get_config("jwt_refresh_expiry_days", 7),
        "rate_limit_requests": get_config("rate_limit_requests", 100),
        "rate_limit_window_seconds": get_config("rate_limit_window_seconds", 60),
        "data_retention_days": get_config("data_retention_days", 30),
        "face_data_retention_days": get_config("face_data_retention_days", 90),
        "audit_log_path": get_config("audit_log_path", "logs/audit.log"),
    }


# Initialize on import
_load_config()