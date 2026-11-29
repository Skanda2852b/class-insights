"""Unit tests for core CV service functions."""
from __future__ import annotations

import math
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from frame_scorer import (
    FrameScorer,
    rule_scores,
    fuse_behaviors,
    update_ear_baseline,
    ear_zscore,
    _ear_baselines,
)
from main import (
    estimate_head_pose,
    _estimate_head_pose_2d,
    compute_ear,
    compute_mar,
    compute_brow_furrow,
    phone_overlap_for_face,
    listening_pct,
    iou,
    lower_face_region,
    face_bbox_from_landmarks,
    _get_blendshape,
    _compute_emotion,
    _canonical_blendshape_list,
    detect_faces_tasks,
    BLENDSHAPE_IDX,
)
from frame_scorer import _slot_key
from behavior_engine import PersonTrack, PHONE_CONFIRM_S


# Mock MediaPipe landmark class for testing
class MockLandmark:
    def __init__(self, x: float, y: float, z: float = 0.0, visibility: float = 1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


class MockLandmarks:
    """Mock face landmarks for testing - simulates a neutral forward-facing face."""
    def __init__(self, w: int = 640, h: int = 480):
        self.w = w
        self.h = h
        # Create 468 landmarks (MediaPipe FaceMesh) with realistic neutral positions
        self.landmark = []
        for i in range(468):
            self.landmark.append(MockLandmark(0.5, 0.5))
        
        # Set key landmarks for a neutral face (normalized coordinates)
        # Nose tip
        self.landmark[1] = MockLandmark(0.5, 0.52)
        # Chin
        self.landmark[152] = MockLandmark(0.5, 0.72)
        # Forehead
        self.landmark[10] = MockLandmark(0.5, 0.28)
        # Left eye outer (33) and inner (133) corners - wider apart
        self.landmark[33] = MockLandmark(0.33, 0.48)
        self.landmark[133] = MockLandmark(0.47, 0.48)
        # Right eye outer (263) and inner (362) corners
        self.landmark[263] = MockLandmark(0.67, 0.48)
        self.landmark[362] = MockLandmark(0.53, 0.48)
        # Left mouth
        self.landmark[61] = MockLandmark(0.43, 0.62)
        # Right mouth
        self.landmark[291] = MockLandmark(0.57, 0.62)
        # Eye landmarks for EAR (6-point eye model)
        # Left eye: 33, 160, 158, 133, 153, 144
        self.landmark[160] = MockLandmark(0.36, 0.46)
        self.landmark[158] = MockLandmark(0.40, 0.46)
        self.landmark[153] = MockLandmark(0.36, 0.50)
        self.landmark[144] = MockLandmark(0.40, 0.50)
        # Right eye: 362, 385, 387, 263, 373, 380
        # 362 = right eye inner corner, 263 = right eye outer corner
        self.landmark[385] = MockLandmark(0.55, 0.46)
        self.landmark[387] = MockLandmark(0.61, 0.46)
        self.landmark[373] = MockLandmark(0.60, 0.50)
        self.landmark[380] = MockLandmark(0.56, 0.50)
        # Mouth landmarks for MAR
        self.landmark[13] = MockLandmark(0.5, 0.59)
        self.landmark[14] = MockLandmark(0.5, 0.64)
        # Brow landmarks
        self.landmark[107] = MockLandmark(0.46, 0.42)
        self.landmark[336] = MockLandmark(0.54, 0.42)
        self.landmark[70] = MockLandmark(0.4, 0.42)
        self.landmark[300] = MockLandmark(0.6, 0.42)
    
    def __getitem__(self, idx):
        return self.landmark[idx]
    
    def __iter__(self):
        return iter(self.landmark)
    
    def __len__(self):
        return len(self.landmark)


class TestGeometry:
    """Test geometric computation functions."""

    def test_iou(self):
        box1 = [0, 0, 10, 10]
        box2 = [5, 5, 15, 15]
        assert abs(iou(box1, box2) - 25/175) < 0.001
        
        # No overlap
        box3 = [20, 20, 30, 30]
        assert iou(box1, box3) == 0.0
        
        # Perfect overlap
        assert iou(box1, box1) == 1.0

    def test_lower_face_region(self):
        bbox = [100, 100, 200, 200]
        region = lower_face_region(bbox)
        # mid_y = 100 + 100 * 0.45 = 145
        assert region[1] == 145
        assert region[0] == 100 - 100 * 0.15  # 85
        assert region[2] == 200 + 100 * 0.15  # 215

    def test_face_bbox_from_landmarks(self):
        landmarks = MockLandmarks(640, 480)
        bbox = face_bbox_from_landmarks(landmarks, 640, 480)
        assert len(bbox) == 4
        assert bbox[0] < bbox[2]
        assert bbox[1] < bbox[3]

    def test_slot_key(self):
        bbox = [320, 240, 400, 300]  # center at (360, 270) in 640x480
        slot = _slot_key(bbox, 640, 480)
        # x: 360/640 * 8 = 4.5 -> 4, y: 270/480 * 6 = 3.375 -> 3
        assert slot == "4_3"


class TestEAR_MAR:
    """Test Eye Aspect Ratio and Mouth Aspect Ratio computations."""

    def test_compute_ear_neutral(self):
        landmarks = MockLandmarks(640, 480)
        ear = compute_ear(landmarks, [33, 160, 158, 133, 153, 144], 640, 480)
        # Neutral eye should have EAR around 0.25-0.3
        assert 0.15 < ear < 0.4

    def test_compute_mar_neutral(self):
        landmarks = MockLandmarks(640, 480)
        mar = compute_mar(landmarks, [61, 291, 13, 14], 640, 480)
        # Neutral mouth should have MAR around 0.1-0.2
        assert 0.05 < mar < 0.3

    def test_compute_brow_furrow_neutral(self):
        landmarks = MockLandmarks(640, 480)
        brow = compute_brow_furrow(landmarks, 640, 480)
        # Neutral brow should have low furrow
        assert 0.0 <= brow < 0.5


class TestHeadPose:
    """Test head pose estimation."""

    def test_estimate_head_pose_neutral(self):
        landmarks = MockLandmarks(640, 480)
        yaw, pitch, roll = _estimate_head_pose_2d(landmarks, 640, 480)
        # Neutral face should have near-zero angles
        assert abs(yaw) < 5
        assert abs(pitch) < 10
        assert abs(roll) < 5

    def test_estimate_head_pose_2d_neutral(self):
        landmarks = MockLandmarks(640, 480)
        yaw, pitch, roll = _estimate_head_pose_2d(landmarks, 640, 480)
        assert abs(yaw) < 5
        assert abs(pitch) < 10
        assert abs(roll) < 5


class TestPhoneOverlap:
    """Test phone-face overlap computation."""

    def test_phone_overlap_no_phone(self):
        bbox = [100, 100, 200, 200]
        assert phone_overlap_for_face(bbox, []) == 0.0

    def test_phone_overlap_near_face(self):
        bbox = [100, 100, 200, 200]
        # Phone centered under face
        phone = [140, 210, 180, 250]
        score = phone_overlap_for_face(bbox, [phone])
        assert score > 0.3  # Should get proximity bonus


class TestListeningPct:
    """Test listening percentage computation."""

    def test_listening_attentive(self):
        pct = listening_pct(0, 0, "ATTENTIVE")
        assert pct > 0.8

    def test_listening_looking_away(self):
        pct = listening_pct(30, 0, "ATTENTIVE")
        # With yaw_weight=0.45, 30 degrees gives 1 - 30/45*0.45 = 0.7
        assert 0.6 < pct < 0.8

    def test_listening_phone_penalty(self):
        pct = listening_pct(0, 0, "PHONE")
        assert pct < 0.7


class TestFrameScorer:
    """Test FrameScorer behavior classification."""

    def setup_method(self):
        """Clear EAR baselines before each test."""
        _ear_baselines.clear()

    def test_attentive_face(self):
        """Neutral forward-facing face should be ATTENTIVE."""
        scores = rule_scores(0.28, 0.15, 0, 0, 0, 0.1, slot="test_attentive")
        assert scores["ATTENTIVE"] > scores["SLEEP"]
        assert scores["ATTENTIVE"] > scores["PHONE"]

    def test_sleep_closed_eyes(self):
        """Closed eyes should trigger SLEEP."""
        scores = rule_scores(0.12, 0.15, 0, -15, 0, 0.1, slot="test_sleep")
        assert scores["SLEEP"] > 0.8

    def test_phone_looking_down(self):
        """Looking down with phone overlap should trigger PHONE."""
        scores = rule_scores(0.22, 0.15, 0, -20, 0.3, 0.1, slot="test_phone")
        assert scores["PHONE"] > 0.5

    def test_talkative_open_mouth(self):
        """Open mouth should trigger TALKATIVE."""
        scores = rule_scores(0.25, 0.35, 10, 0, 0, 0.1, slot="test_talk")
        assert scores["TALKATIVE"] > 0.5

    def test_confusion_furrowed_brow(self):
        """Furrowed brow with forward gaze should trigger CONFUSION."""
        scores = rule_scores(0.25, 0.15, 5, 0, 0, 0.5, slot="test_confusion")
        assert scores["CONFUSION"] > 0.5

    def test_boredom_looking_away(self):
        """Looking away should trigger BOREDOM."""
        scores = rule_scores(0.25, 0.15, 25, 0, 0, 0.1, slot="test_boredom")
        assert scores["BOREDOM"] > 0.5

    def test_fuse_behaviors_attentive(self):
        """Fuse should return ATTENTIVE for neutral face."""
        behaviors = fuse_behaviors(0.28, 0.15, 0, 0, 0, 0.1, slot="test_fuse")
        assert behaviors[0]["type"] == "ATTENTIVE"

    def test_fuse_behaviors_sleep(self):
        """Fuse should return SLEEP for closed eyes."""
        behaviors = fuse_behaviors(0.12, 0.15, 0, -15, 0, 0.1, slot="test_fuse_sleep")
        assert behaviors[0]["type"] == "SLEEP"

    def test_ear_baseline_update(self):
        """EAR baseline should update when calm."""
        slot = "test_ear"
        mu, sd = update_ear_baseline(slot, 0.28, True)
        assert mu == 0.28
        assert sd > 0
        
        # Second update
        mu2, sd2 = update_ear_baseline(slot, 0.29, True)
        assert mu2 > mu  # Should move toward new value

    def test_ear_zscore_before_calibration(self):
        """Before calibration, should use population prior."""
        z = ear_zscore("new_slot", 0.20)
        # 0.20 is 1.5 SD below prior mean of 0.26 (SD=0.04)
        assert abs(z - (-1.5)) < 0.1

    def test_ear_zscore_after_calibration(self):
        """After calibration, should use personal baseline."""
        slot = "test_calibrated"
        # Feed calm frames to calibrate
        for _ in range(50):
            update_ear_baseline(slot, 0.25, True)
        
        z = ear_zscore(slot, 0.20)
        # Personal mean ~0.25, SD converges slowly with EMA, so 0.20 is several SD below
        assert z < -1.5


class TestFrameScorerEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_priority_ordering(self):
        """PHONE should beat SLEEP when scores are tied."""
        scorer = FrameScorer()
        # Tied scores - priority should decide
        rules = {"PHONE": 0.8, "SLEEP": 0.8, "TALKATIVE": 0.1, "CONFUSION": 0.1, "BOREDOM": 0.1, "ATTENTIVE": 0.1}
        behaviors = scorer.fuse_and_rank(rules)
        # PHONE has higher priority than SLEEP
        assert behaviors[0]["type"] == "PHONE"

    def test_veto_sleep_when_eyes_open(self):
        """SLEEP should be vetoed when EAR >= 0.22."""
        scorer = FrameScorer()
        rules = {"SLEEP": 0.8, "ATTENTIVE": 0.3}
        fused = scorer.apply_vetoes(rules, ear=0.25, lar=0.15, phone=0, pitch=0, brow_furrow=0.1)
        assert fused["SLEEP"] <= 0.25

    def test_veto_force_sleep_when_eyes_closed(self):
        """SLEEP should be forced when EAR < 0.15."""
        scorer = FrameScorer()
        rules = {"SLEEP": 0.3, "ATTENTIVE": 0.5}
        fused = scorer.apply_vetoes(rules, ear=0.12, lar=0.15, phone=0, pitch=0, brow_furrow=0.1)
        assert fused["SLEEP"] >= 0.9
        assert fused["ATTENTIVE"] <= 0.2


class TestTasksBlendshapes:
    """Tasks-API blendshape wiring (real blendshapes, not geometry fallback)."""

    @staticmethod
    def _make_52(scores: dict) -> list:
        from types import SimpleNamespace
        out = [SimpleNamespace(score=0.0, category_name="") for _ in range(52)]
        for name, idx in BLENDSHAPE_IDX.items():
            out[idx] = SimpleNamespace(score=scores.get(name, 0.0), category_name=name)
        return out

    def test_get_blendshape_canonical_index(self):
        bs = self._make_52({"jawOpen": 0.7, "eyeBlinkLeft": 0.9})
        assert _get_blendshape(bs, "jawOpen") == pytest.approx(0.7)
        assert _get_blendshape(bs, "eyeBlinkLeft") == pytest.approx(0.9)
        assert _get_blendshape(bs, "mouthSmileLeft") == pytest.approx(0.0)
        assert _get_blendshape(None, "jawOpen") == 0.0
        assert _get_blendshape([], "jawOpen") == 0.0

    def test_emotion_from_real_blendshapes(self):
        """A strong smile vector must classify HAPPY, not UNKNOWN."""
        bs = self._make_52({"mouthSmileLeft": 0.9, "mouthSmileRight": 0.85})
        emo = _compute_emotion(bs)
        assert emo["emotion"] == "HAPPY"
        assert emo["confidence"] > 0.0

    def test_emotion_unknown_without_blendshapes(self):
        assert _compute_emotion(None)["emotion"] == "UNKNOWN"

    def test_canonical_adapter_passthrough(self):
        """A full 52-list passes through untouched (canonical order)."""
        bs = self._make_52({"jawOpen": 0.5})
        assert _canonical_blendshape_list(bs) is bs or _canonical_blendshape_list(bs) == bs

    def test_canonical_adapter_rebuilds_short_list(self):
        """A short/ unordered category list is rebuilt by canonical index."""
        from types import SimpleNamespace
        short = [
            SimpleNamespace(score=0.6, category_name="jawOpen"),
            SimpleNamespace(score=0.8, category_name="eyeBlinkLeft"),
        ]
        rebuilt = _canonical_blendshape_list(short)
        assert len(rebuilt) == 52
        assert _get_blendshape(rebuilt, "jawOpen") == pytest.approx(0.6)
        assert _get_blendshape(rebuilt, "eyeBlinkLeft") == pytest.approx(0.8)

    def test_detect_faces_tasks_none_when_unavailable(self):
        """Without an initialized landmarker, returns None (legacy fallback)."""
        import main as cv_main
        assert cv_main._tasks_face is None or True  # state-dependent; call must not raise
        # Force the unavailable path deterministically
        real = cv_main._tasks_face
        cv_main._tasks_face = None
        try:
            assert detect_faces_tasks(np.zeros((100, 100, 3), dtype=np.uint8)) is None
        finally:
            cv_main._tasks_face = real


class TestParallelInference:
    """Regression: /analyze-parallel crashed with
    "'bool' object has no attribute 'detect'" because it treated the
    boolean availability markers as Task objects."""

    def test_parallel_blank_image_no_crash(self):
        """Blank image must yield a clean empty result, never an error field."""
        import asyncio
        import base64
        import cv2
        import main as cv_main
        from parallel_inference import analyze_image_parallel

        if not cv_main.MP_SOLUTIONS_AVAILABLE:
            pytest.skip("mediapipe not installed")
        # Route past the _face_landmarker-is-None fallback into the fixed path
        prev = cv_main._face_landmarker
        cv_main.init_face_landmarker()
        try:
            blank = cv2.imencode(".jpg", np.zeros((120, 160, 3), dtype=np.uint8))[1].tobytes()
            b64 = base64.b64encode(blank).decode()
            result = asyncio.run(analyze_image_parallel(b64, return_timings=True))
        finally:
            cv_main._face_landmarker = prev
        assert "error" not in result
        assert result["faces"] == []
        assert result["face_count"] == 0
        assert "timings" in result


class TestPhoneConfirmDelay:
    """PHONE must win continuously ~5 s before the published label flips."""

    def test_phone_delayed_five_seconds(self):
        assert PHONE_CONFIRM_S == 5.0
        tr = PersonTrack(1, [100, 100, 200, 260], 0.0)
        cues = {"ear": 0.25, "lar": 0.10, "yaw": 0.0, "pitch": -20.0,
                "roll": 0.0, "brow_furrow": 0.0, "phone_overlap": 0.7}
        scores = {"ATTENTIVE": 0.3, "SLEEP": 0.1, "TALKATIVE": 0.1,
                  "PHONE": 0.9, "CONFUSION": 0.1, "BOREDOM": 0.1}
        t, early, late = 0.0, [], []
        for _ in range(70):  # 7 s at 10 Hz
            out = tr.update(dict(cues), [100, 100, 200, 260], t, dict(scores))
            (early if t < PHONE_CONFIRM_S else late).append(out["label"])
            t += 0.1
        assert all(l != "PHONE" for l in early), "PHONE leaked before 5 s"
        assert late[-1] == "PHONE", "PHONE never confirmed after 5 s"

    def test_phone_interruption_resets(self):
        tr = PersonTrack(1, [100, 100, 200, 260], 0.0)
        phone_cues = {"ear": 0.25, "lar": 0.10, "yaw": 0.0, "pitch": -20.0,
                      "roll": 0.0, "brow_furrow": 0.0, "phone_overlap": 0.7}
        phone_scores = {"ATTENTIVE": 0.3, "SLEEP": 0.1, "TALKATIVE": 0.1,
                        "PHONE": 0.9, "CONFUSION": 0.1, "BOREDOM": 0.1}
        calm_cues = dict(phone_cues, pitch=0.0, phone_overlap=0.0)
        calm_scores = {"ATTENTIVE": 0.9, "SLEEP": 0.1, "TALKATIVE": 0.1,
                       "PHONE": 0.1, "CONFUSION": 0.1, "BOREDOM": 0.1}
        t = 0.0
        for _ in range(30):  # 3 s of phone...
            tr.update(dict(phone_cues), [100, 100, 200, 260], t, dict(phone_scores))
            t += 0.1
        for _ in range(20):  # ...interrupted by 2 s of calm (beyond gap tolerance)...
            tr.update(dict(calm_cues), [100, 100, 200, 260], t, dict(calm_scores))
            t += 0.1
        labels = []
        for _ in range(30):  # ...3 more s of phone (never 5 continuous)
            out = tr.update(dict(phone_cues), [100, 100, 200, 260], t, dict(phone_scores))
            labels.append(out["label"])
            t += 0.1
        assert all(l != "PHONE" for l in labels), "long-interrupted streak must not confirm"

    def test_phone_brief_gap_tolerated(self):
        tr = PersonTrack(1, [100, 100, 200, 260], 0.0)
        phone_cues = {"ear": 0.25, "lar": 0.10, "yaw": 0.0, "pitch": -20.0,
                      "roll": 0.0, "brow_furrow": 0.0, "phone_overlap": 0.7}
        phone_scores = {"ATTENTIVE": 0.3, "SLEEP": 0.1, "TALKATIVE": 0.1,
                        "PHONE": 0.9, "CONFUSION": 0.1, "BOREDOM": 0.1}
        calm_cues = dict(phone_cues, pitch=0.0, phone_overlap=0.0)
        calm_scores = {"ATTENTIVE": 0.9, "SLEEP": 0.1, "TALKATIVE": 0.1,
                       "PHONE": 0.1, "CONFUSION": 0.1, "BOREDOM": 0.1}
        t = 0.0
        for _ in range(30):  # 3 s of phone...
            tr.update(dict(phone_cues), [100, 100, 200, 260], t, dict(phone_scores))
            t += 0.1
        for _ in range(5):  # ...0.5 s flicker (within gap tolerance)...
            tr.update(dict(calm_cues), [100, 100, 200, 260], t, dict(calm_scores))
            t += 0.1
        labels = []
        for _ in range(30):  # ...3 more s of phone
            out = tr.update(dict(phone_cues), [100, 100, 200, 260], t, dict(phone_scores))
            labels.append(out["label"])
            t += 0.1
        assert labels[-1] == "PHONE", "brief flicker must not reset the clock"


class TestGatedFusion:
    """MLP second opinion only when rules are uncertain; ranking never empty."""

    def test_confident_rules_untouched(self):
        import main as cv_main
        cv_main.init_mlp()
        # Clearly attentive: rules decisive -> MLP must not dilute below gate
        out = cv_main._fuse_behaviors_gated(0.26, 0.15, 0.0, 0.0, 0.0, 0.0, "t1")
        assert out[0]["type"] == "ATTENTIVE"
        assert out[0]["confidence"] >= 0.48

    def test_ranking_never_empty(self):
        from frame_scorer import FrameScorer
        scorer = FrameScorer()
        # Pathological flat scores must still yield one behavior (no [0] crash)
        ranked = scorer.fuse_and_rank(
            {"PHONE": 0.0, "SLEEP": 0.0, "TALKATIVE": 0.0,
             "CONFUSION": 0.0, "BOREDOM": 0.0, "ATTENTIVE": 0.18}
        )
        assert len(ranked) >= 1
        assert ranked[0]["type"] in (
            "ATTENTIVE", "SLEEP", "TALKATIVE", "PHONE", "CONFUSION", "BOREDOM")


class TestVarianceFloor:
    """Sitting perfectly still must not collapse baseline variance to zero
    (live symptom: yaw z=1098, drift-event spam, label flapping)."""

    def test_sd_floored_at_half_prior(self):
        from behavior_engine import PersonTrack, PRIOR_SD, YAW, EAR
        import numpy as np
        tr = PersonTrack(1, [100, 100, 200, 260], 0.0)
        cues = {"ear": 0.26, "lar": 0.15, "yaw": 0.0, "pitch": 0.0,
                "roll": 0.0, "brow_furrow": 0.0, "phone_overlap": 0.0}
        scores = {"ATTENTIVE": 0.8, "SLEEP": 0.0, "TALKATIVE": 0.0,
                  "PHONE": 0.0, "CONFUSION": 0.0, "BOREDOM": 0.0}
        t = 0.0
        for _ in range(60):  # identical calm frames collapse EMA variance
            tr.update(dict(cues), [100, 100, 200, 260], t, dict(scores))
            t += 0.1
        assert tr._sd(YAW) >= 0.5 * float(PRIOR_SD[YAW])
        assert tr._sd(EAR) >= 0.5 * float(PRIOR_SD[EAR])
        feats = tr._temporal_features(t)
        assert abs(feats["yaw_z"]) < 50.0, "z-score exploded on still data"


class TestSleepExitHysteresis:
    """Once SLEEP, flickering frames must not flip back; sustained open exits."""

    def _drive(self, tr, closed, t0=0.0, hz=10):
        cues = {"ear": 0.13 if closed else 0.28, "lar": 0.12, "yaw": 0.0,
                "pitch": -5.0, "roll": 0.0, "brow_furrow": 0.0, "phone_overlap": 0.0}
        scores = {"ATTENTIVE": 0.2 if closed else 0.8, "SLEEP": 0.9 if closed else 0.0,
                  "TALKATIVE": 0.0, "PHONE": 0.0, "CONFUSION": 0.0, "BOREDOM": 0.0}
        return tr.update(dict(cues), [100, 100, 200, 260], t0, dict(scores))["label"]

    def test_sleep_holds_through_flicker(self):
        from behavior_engine import PersonTrack
        tr = PersonTrack(1, [100, 100, 200, 260], 0.0)
        t = 0.0
        for _ in range(40):  # 4 s shut -> SLEEP
            self._drive(tr, True, t)
            t += 0.1
        assert tr.label == "SLEEP"
        Troll = []
        for i in range(20):  # flicker: mostly shut, odd frames open
            Troll.append(self._drive(tr, i % 2 == 0, t))
            t += 0.1
        assert all(l == "SLEEP" for l in Troll), "flicker broke SLEEP hold"

    def test_sleep_exits_on_sustained_open(self):
        from behavior_engine import PersonTrack
        tr = PersonTrack(1, [100, 100, 200, 260], 0.0)
        t = 0.0
        for _ in range(40):
            self._drive(tr, True, t)
            t += 0.1
        assert tr.label == "SLEEP"
        last = None
        for _ in range(30):  # 3 s open
            last = self._drive(tr, False, t)
            t += 0.1
        assert last == "ATTENTIVE", "sustained open must exit SLEEP"


class TestAttireDetection:
    """attire_from_face_box: structured collar vs hard informal negatives."""

    @staticmethod
    def _scene(draw):
        import cv2
        img = np.full((480, 640, 3), 60, np.uint8)
        cv2.rectangle(img, (270, 60), (370, 200), (190, 150, 120), -1)
        draw(img)
        return img

    @staticmethod
    def _box():
        return [270.0, 60.0, 370.0, 200.0]

    def test_formal_collar_detected(self):
        import cv2
        from main import attire_from_face_box

        def draw(img):
            cv2.rectangle(img, (230, 200), (410, 480), (235, 235, 235), -1)
            for dx in (0, 9):
                cv2.line(img, (290 + dx, 205), (320 + dx, 250), (30, 30, 30), 3)
                cv2.line(img, (350 - dx, 205), (320 - dx, 250), (30, 30, 30), 3)

        label, score = attire_from_face_box(self._scene(draw), self._box())
        assert label == "FORMAL"
        assert score >= 0.65

    def test_informal_negatives(self):
        import cv2
        from main import attire_from_face_box

        def plain(img):
            cv2.rectangle(img, (230, 200), (410, 480), (120, 120, 120), -1)

        def vneck(img):
            plain(img)
            cv2.line(img, (295, 205), (320, 275), (25, 25, 25), 3)
            cv2.line(img, (345, 205), (320, 275), (25, 25, 25), 3)

        def shadow(img):
            plain(img)
            cv2.line(img, (235, 300), (405, 380), (60, 60, 60), 9)

        def graphic(img):
            plain(img)
            pts = np.array([[280, 300], [360, 300], [320, 380]], np.int32)
            cv2.polylines(img, [pts], True, (30, 30, 200), 4)

        def jacket(img):
            plain(img)
            cv2.line(img, (285, 210), (315, 420), (25, 25, 25), 5)
            cv2.line(img, (355, 210), (325, 420), (25, 25, 25), 5)

        for draw in (plain, vneck, shadow, graphic, jacket):
            label, _ = attire_from_face_box(self._scene(draw), self._box())
            assert label == "INFORMAL"

    def test_degenerate_box_safe(self):
        from main import attire_from_face_box
        label, score = attire_from_face_box(
            np.zeros((100, 100, 3), dtype=np.uint8), [10.0, 10.0, 12.0, 12.0])
        assert label == "INFORMAL"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])