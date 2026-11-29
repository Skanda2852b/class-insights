"""Unified frame-level behavior scorer - single source of truth for rule-based classification."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

import config as cfg

BEHAVIOR_CLASSES = ["ATTENTIVE", "SLEEP", "TALKATIVE", "PHONE", "CONFUSION", "BOREDOM"]
CONCERNING = {"PHONE", "SLEEP", "TALKATIVE", "CONFUSION", "BOREDOM"}


def _slot_key(bbox: List[float], w: int, h: int) -> str:
    """Generate spatial slot key from face bounding box."""
    return f"{int((bbox[0] + bbox[2]) / 2 / max(1, w) * 8)}_{int((bbox[1] + bbox[3]) / 2 / max(1, h) * 6)}"


# EAR baseline config
_ear_cfg = {
    "alpha": cfg.ear_baseline_alpha(),
    "min_frames": cfg.ear_baseline_min_frames(),
    "z_sleep": cfg.ear_z_sleep(),
    "z_attentive": cfg.ear_z_attentive(),
    "prior_mu": cfg.ear_prior_mu(),
    "prior_sd": cfg.ear_prior_sd(),
    "var_floor": 0.0004,
}

# Per-slot EAR baselines
_ear_baselines: Dict[str, Dict[str, float]] = {}


def _get_ear_baseline(slot: str) -> Dict[str, float]:
    if slot not in _ear_baselines:
        _ear_baselines[slot] = {"mu": _ear_cfg["prior_mu"], "var": _ear_cfg["prior_sd"] ** 2, "n": 0}
    return _ear_baselines[slot]


def update_ear_baseline(slot: str, ear: float, is_calm: bool) -> Tuple[float, float]:
    """Update per-slot EAR baseline (EMA). Returns (mu, sd)."""
    bl = _get_ear_baseline(slot)
    mu, var, n = bl["mu"], bl["var"], bl["n"]
    if n == 0:
        mu, var = ear, _ear_cfg["prior_sd"] ** 2
    elif is_calm:
        mu = mu + _ear_cfg["alpha"] * (ear - mu)
        var = var + _ear_cfg["alpha"] * ((ear - mu) ** 2 - var)
    n += 1
    bl["mu"], bl["var"], bl["n"] = mu, max(var, _ear_cfg["var_floor"]), n
    return mu, np.sqrt(max(var, 1e-6))


def ear_zscore(slot: str, ear: float) -> float:
    bl = _get_ear_baseline(slot)
    if bl["n"] < _ear_cfg["min_frames"]:
        return (ear - _ear_cfg["prior_mu"]) / _ear_cfg["prior_sd"]
    return (ear - bl["mu"]) / np.sqrt(max(bl["var"], 1e-6))


class FrameScorer:
    """Stateless frame-level behavior scoring using configurable thresholds."""

    def __init__(self):
        self.sleep_t = cfg.sleep_thresholds()
        self.phone_t = cfg.phone_thresholds()
        self.talk_t = cfg.talk_thresholds()
        self.confusion_t = cfg.confusion_thresholds()
        self.boredom_t = cfg.boredom_thresholds()
        self.attentive_t = cfg.attentive_thresholds()
        self.fusion_cfg = cfg.fusion_config()
        self.veto_cfg = cfg.veto_config()
        self.priority = cfg.behavior_priority()
        self.conf_cfg = cfg.confidence_config()

    def score_frame(
        self,
        ear: float,
        lar: float,
        yaw: float,
        pitch: float,
        phone: float,
        brow_furrow: float,
        slot: Optional[str] = None,
    ) -> Dict[str, float]:
        """Return raw scores for each behavior class (0-1)."""
        abs_yaw = abs(yaw)
        scores = {c: 0.0 for c in BEHAVIOR_CLASSES}

        # Adaptive EAR thresholds via per-slot baseline
        ear_z = ear_zscore(slot, ear) if slot else (ear - _ear_cfg["prior_mu"]) / _ear_cfg["prior_sd"]
        ear_sleep_thresh = ear_z < _ear_cfg["z_sleep"]
        ear_attentive_thresh = ear_z > _ear_cfg["z_attentive"]

        # SLEEP
        if ear_sleep_thresh:
            scores["SLEEP"] = 0.94
        elif ear < self.sleep_t["ear_very_droopy"] and pitch < self.sleep_t["ear_droopy_pitch"]:
            scores["SLEEP"] = 0.82
        elif ear < 0.20 and pitch < self.sleep_t["ear_droopy_pitch2"]:
            scores["SLEEP"] = 0.72
        elif ear < self.sleep_t["ear_slightly_closed"]:
            scores["SLEEP"] = 0.78

        # PHONE
        if phone >= self.phone_t["overlap_high"]:
            scores["PHONE"] = min(0.97, 0.55 + phone * 0.5)
        elif phone >= self.phone_t["overlap_med"] and pitch < self.phone_t["pitch_thresh"]:
            scores["PHONE"] = 0.74
        elif pitch < self.phone_t["pitch_strong"] and ear > self.phone_t["ear_min"] and lar < self.phone_t["lar_max"]:
            scores["PHONE"] = 0.58 + min(0.28, (-pitch - 14) / 35)

        # TALKATIVE
        if lar >= self.talk_t["lar_high"]:
            scores["TALKATIVE"] = 0.9
        elif lar >= self.talk_t["lar_med"]:
            scores["TALKATIVE"] = 0.62 + (lar - self.talk_t["lar_med"]) * 2.2
        elif lar >= self.talk_t["lar_low"] and abs_yaw > self.talk_t["yaw_thresh"]:
            scores["TALKATIVE"] = 0.55

        # CONFUSION
        if (brow_furrow > self.confusion_t["brow_high"] and abs_yaw < self.confusion_t["yaw_max"]
                and lar < self.confusion_t["lar_max"] and ear > self.confusion_t["ear_min"]):
            scores["CONFUSION"] = 0.55 + brow_furrow * 0.4
        elif brow_furrow > self.confusion_t["brow_very_high"] and abs_yaw < self.confusion_t["yaw_max2"]:
            scores["CONFUSION"] = 0.52 + brow_furrow * 0.3

        # BOREDOM
        if abs_yaw > self.boredom_t["yaw_high"] and ear > self.boredom_t["ear_min"] and lar < self.boredom_t["lar_max"]:
            scores["BOREDOM"] = 0.55 + min(0.38, (abs_yaw - self.boredom_t["yaw_high"]) / 35)
        elif (abs_yaw > self.boredom_t["yaw_med"] and pitch < self.boredom_t["pitch_thresh"]
                and ear > self.boredom_t["ear_min"] and lar < 0.28 and phone < self.boredom_t["phone_max"]):
            scores["BOREDOM"] = 0.6
        elif pitch > self.boredom_t["pitch_back"] and ear > self.boredom_t["ear_min2"]:
            scores["BOREDOM"] = 0.62

        # ATTENTIVE
        if (ear_attentive_thresh
                and lar < self.attentive_t["lar_max"]
                and abs_yaw < self.attentive_t["yaw_max"]
                and -self.attentive_t["pitch_range"] <= pitch <= self.attentive_t["pitch_range"]
                and phone < self.attentive_t["phone_max"]
                and brow_furrow < self.attentive_t["brow_max"]):
            scores["ATTENTIVE"] = 0.88
        elif (ear >= self.attentive_t["ear_min2"] and lar < self.attentive_t["lar_max2"]
                and abs_yaw < self.attentive_t["yaw_max2"]
                and abs(pitch) < self.attentive_t["pitch_range2"]
                and phone < self.attentive_t["phone_max2"]):
            scores["ATTENTIVE"] = 0.62
        else:
            scores["ATTENTIVE"] = max(scores["ATTENTIVE"], self.attentive_t["min_score"])

        return scores

    def fuse_and_rank(
        self,
        rules: Dict[str, float],
        mlp_dist: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        """Fuse rules with optional MLP, apply vetoes, rank by priority."""
        fused = dict(rules)

        if mlp_dist:
            for k, v in mlp_dist.items():
                fused[k] = self.fusion_cfg["rule_weight"] * rules.get(k, 0.0) + self.fusion_cfg["mlp_weight"] * v
            mlp_label = max(mlp_dist, key=mlp_dist.get)
            mlp_conf = mlp_dist[mlp_label]
            if rules.get(mlp_label, 0) < self.fusion_cfg["mlp_boost_thresh"] and mlp_conf > self.fusion_cfg["mlp_boost_thresh"]:
                fused[mlp_label] = max(fused.get(mlp_label, 0), mlp_conf * self.fusion_cfg["mlp_boost_factor"])

        # Hard vetoes
        if fused.get("SLEEP", 0) > 0:
            pass  # vetoes applied below with ear/phone/lar/brow from caller context
        # Note: vetoes require raw cues, so caller should apply them

        ranked = sorted(self.priority, key=lambda c: (fused.get(c, 0.0), -self.priority.index(c)), reverse=True)

        behaviors: List[Dict[str, Any]] = []
        for label in ranked:
            conf = float(fused.get(label, 0.0))
            if label == "ATTENTIVE":
                if conf >= self.conf_cfg["gate_attentive"] and not behaviors:
                    behaviors.append({"type": label, "confidence": round(min(self.conf_cfg["max"], conf), 3)})
                continue
            if conf >= self.conf_cfg["gate_concerning"]:
                behaviors.append({"type": label, "confidence": round(min(self.conf_cfg["max"], conf), 3)})

        # Guarantee: never return an empty ranking (callers index [0]).
        # Fall back to the top fused label with a floor confidence.
        if not behaviors and ranked:
            top = ranked[0]
            conf = float(fused.get(top, 0.0))
            behaviors.append({"type": top, "confidence": round(min(self.conf_cfg["max"], max(0.3, conf)), 3)})

        return behaviors

    def apply_vetoes(
        self,
        fused: Dict[str, float],
        ear: float,
        lar: float,
        phone: float,
        pitch: float,
        brow_furrow: float,
    ) -> Dict[str, float]:
        """Apply hard vetoes based on raw cues."""
        if ear >= self.veto_cfg["sleep_ear_open"]:
            fused["SLEEP"] = min(fused.get("SLEEP", 0.0), self.veto_cfg["sleep_max"])
        if ear < self.veto_cfg["sleep_ear_closed"]:
            fused["SLEEP"] = max(fused.get("SLEEP", 0.0), self.veto_cfg["sleep_force"])
            fused["ATTENTIVE"] = min(fused.get("ATTENTIVE", 0.0), self.veto_cfg["attentive_max"])
        if phone < self.veto_cfg["phone_no_overlap"] and pitch > self.veto_cfg["phone_pitch"]:
            fused["PHONE"] = min(fused.get("PHONE", 0.0), self.veto_cfg["phone_max"])
        if lar < self.veto_cfg["talk_lar_min"]:
            fused["TALKATIVE"] = min(fused.get("TALKATIVE", 0.0), self.veto_cfg["talk_max"])
        if brow_furrow < self.veto_cfg["confusion_brow_min"]:
            fused["CONFUSION"] = min(fused.get("CONFUSION", 0.0), self.veto_cfg["confusion_max"])
        return fused


# Global instance for backward compatibility
_default_scorer = FrameScorer()


def rule_scores(
    ear: float,
    lar: float,
    yaw: float,
    pitch: float,
    phone: float,
    brow_furrow: float,
    slot: Optional[str] = None,
) -> Dict[str, float]:
    """Backward-compatible function."""
    return _default_scorer.score_frame(ear, lar, yaw, pitch, phone, brow_furrow, slot)


def fuse_behaviors(
    ear: float,
    lar: float,
    yaw: float,
    pitch: float,
    phone: float,
    brow_furrow: float,
    slot: Optional[str] = None,
    mlp_dist: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Backward-compatible function."""
    rules = _default_scorer.score_frame(ear, lar, yaw, pitch, phone, brow_furrow, slot)
    fused = _default_scorer.apply_vetoes(rules, ear, lar, phone, pitch, brow_furrow)
    return _default_scorer.fuse_and_rank(fused, mlp_dist)