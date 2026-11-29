#!/usr/bin/env python3
"""Temporal behavior engine for classroom analysis.

Turns a stream of per-face cue measurements into stable per-person behavior
states with sensitivity to *subtle* changes:

  - Persons are matched across frames (IoU + centroid proximity) so every face
    keeps a persistent track id and its own signal history.
  - Each track learns an adaptive personal baseline (EMA mean/std per signal,
    updated only while the person is calm) and scores deviations as z-scores.
    This is what makes small individual drift observable despite wide
    population variance.
  - Temporal features (head velocity, EAR trend, mouth-motion energy,
    stillness, downward-glance rate) modulate the frame-level rule scores.
  - A hysteresis state machine debounces labels; notable transitions and
    threshold breaches are surfaced as change events.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

# Signal vector layout
EAR, LAR, YAW, PITCH, ROLL, BROW, PHONE = range(7)
SIG_NAMES = ("ear", "lar", "yaw", "pitch", "roll", "brow", "phone")
N_SIG = len(SIG_NAMES)

BEHAVIOR_CLASSES = ["ATTENTIVE", "SLEEP", "TALKATIVE", "PHONE", "CONFUSION", "BOREDOM"]
PRIORITY = ["PHONE", "SLEEP", "TALKATIVE", "CONFUSION", "BOREDOM", "ATTENTIVE"]

# Tunables (kept module-level so they can be tweaked from one place)
HIST_MAX = 90              # samples kept per person (~30-45 s at typical cadence)
SHORT_W = 4                # samples for velocity slopes (~1-2 s)
WINDOW_W = 14              # samples for ratios/energies (~4-7 s)
HYST_FRAMES = 2            # consecutive wins needed to switch label
PHONE_CONFIRM_S = 5.0      # PHONE must win ~continuously this long before the
                           # published label flips (kills single-glance false
                           # positives: show PHONE only after ~5 s of evidence)
PHONE_GAP_TOL_S = 1.0      # brief interruptions (<1 s) don't reset the
                           # confirmation clock; real head-down signals flicker
BASELINE_MIN = 6           # calm samples before z-scores activate
BASELINE_ALPHA_M = 0.08    # EMA rate for baseline mean
BASELINE_ALPHA_V = 0.05    # EMA rate for baseline variance
CALM_YAW_VEL = 10.0        # deg/s under which head motion counts as calm
CALM_LAR_ENERGY = 0.09     # mouth-motion energy under which person counts as quiet
DRIFT_Z = 2.2              # z-score that raises a drift event
DRIFT_COOLDOWN_S = 8.0
TRACK_TTL_S = 3.0          # forget a person unseen this long
MAX_TRACKS = 24
EVENT_MAX = 12
# Prior per-signal std used until the personal baseline has enough samples
PRIOR_SD = np.array([0.04, 0.05, 10.0, 10.0, 6.0, 0.08, 0.15])


def _slope(ts: np.ndarray, vals: np.ndarray) -> float:
    """Least-squares slope of vals over timestamps (per second)."""
    if len(ts) < 3 or ts[-1] - ts[0] < 1e-3:
        return 0.0
    t = ts - ts[0]
    tm = t.mean()
    denom = ((t - tm) ** 2).sum()
    if denom < 1e-9:
        return 0.0
    return float(((t - tm) * (vals - vals.mean())).sum() / denom)


def is_degraded_box(box: List[float], frame_w: int, frame_h: int) -> bool:
    """A face clipped by the frame edge or implausibly small yields garbage cues."""
    x1, y1, x2, y2 = box
    margin = 6.0
    if x1 < margin or y1 < margin or x2 > frame_w - margin or y2 > frame_h - margin:
        return True
    return (x2 - x1) < 24 or (y2 - y1) < 24


class PersonTrack:
    """One person's rolling signals, personal baseline, state and events."""

    def __init__(self, tid: int, box: List[float], t: float):
        self.tid = tid
        self.box = [float(v) for v in box]
        self.center = self._center(self.box)
        self.size = max(1.0, self.box[2] - self.box[0], self.box[3] - self.box[1])
        self.signals: Deque[Tuple[float, np.ndarray]] = deque(maxlen=HIST_MAX)

        self.base_mu = None  # type: Optional[np.ndarray]
        self.base_var = None  # type: Optional[np.ndarray]
        self.calm_samples = 0

        self.label = "ATTENTIVE"
        self.pending_label = "ATTENTIVE"
        self.pending_streak = 0
        self._phone_since: Optional[float] = None
        self._phone_last_win: Optional[float] = None
        self.state_since = t
        self.last_nonattentive_ts = 0.0

        self.events: Deque[Dict[str, Any]] = deque(maxlen=EVENT_MAX)
        self._last_drift_ts: Dict[str, float] = {}
        self._drowsiness_flagged_until = 0.0
        self._phone_pattern_ts = float("-inf")
        self.last_seen = t
        self.last_motion_t = t

    # -- geometry ---------------------------------------------------------
    @staticmethod
    def _center(box: List[float]) -> Tuple[float, float]:
        return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

    def iou_with(self, box: List[float]) -> float:
        ax1, ay1, ax2, ay2 = self.box
        bx1, by1, bx2, by2 = box
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def centroid_ok(self, box: List[float], dt: float) -> bool:
        c = self._center(box)
        size = max(1.0, box[2] - box[0], box[3] - box[1])
        tol = size * (0.45 + 0.35 * min(dt, 3.0))
        return (c[0] - self.center[0]) ** 2 + (c[1] - self.center[1]) ** 2 <= tol * tol

    # -- update -----------------------------------------------------------
    def update(
        self,
        cues: Dict[str, float],
        box: List[float],
        t: float,
        frame_scores: Dict[str, float],
        degraded: bool = False,
    ) -> Dict[str, Any]:
        self.last_seen = t
        vec = np.array(
            [cues["ear"], cues["lar"], cues["yaw"], cues["pitch"],
             cues.get("roll", 0.0), cues.get("brow_furrow", 0.0), cues.get("phone_overlap", 0.0)],
            dtype=np.float64,
        )
        new_center = self._center(box)
        moved = ((new_center[0] - self.center[0]) ** 2 + (new_center[1] - self.center[1]) ** 2) ** 0.5
        if moved > self.size * 0.04:
            self.last_motion_t = t
        self.box = [float(v) for v in box]
        self.center = new_center
        self.size = max(1.0, self.box[2] - self.box[0], self.box[3] - self.box[1])

        # Partial / clipped faces yield garbage cues: keep identity alive but
        # do not let them touch baselines, classification or event logic.
        if degraded:
            return {
                "label": self.label,
                "confidence": max(0.3, self._last_conf if hasattr(self, "_last_conf") else 0.5),
                "scores": getattr(self, "_last_scores", {}),
                "features": self._temporal_features(t),
                "events": list(self.events),
                "degraded": True,
            }
        self.signals.append((t, vec))

        feats = self._temporal_features(t)
        self._maybe_update_baseline(feats)
        label, conf, scores = self._classify(frame_scores, feats, t)
        self._last_conf, self._last_scores = conf, scores
        self._emit_subtle_events(feats, t)
        return {
            "label": label,
            "confidence": conf,
            "scores": scores,
            "features": feats,
            "events": list(self.events),
            "degraded": False,
        }

    # -- temporal features -------------------------------------------------
    def _temporal_features(self, t_now: float) -> Dict[str, Any]:
        if not self.signals:
            return {
                "yaw_vel": 0.0, "pitch_vel": 0.0, "ear_slope": 0.0,
                "lar_energy": 0.0, "roll_var": 0.0, "yaw_z": 0.0, "ear_z": 0.0,
                "base_yaw": 0.0, "base_ear": 0.26,
                "away_ratio": 0.0, "down_ratio": 0.0, "eyes_closed_ratio": 0.0,
                "glances_per_min": 0.0, "nodding": False,
                "stillness_s": t_now - self.last_motion_t,
                "attention_stable_s": t_now - self.state_since if self.label == "ATTENTIVE" else 0.0,
                "baseline_calibrated": False,
                "cur_yaw": 0.0, "cur_pitch": 0.0, "cur_ear": 0.26,
            }
        n = len(self.signals)
        arr = np.array([v for _, v in self.signals])
        ts = np.array([tt for tt, _ in self.signals])

        k_short = min(SHORT_W, n)
        k_win = min(WINDOW_W, n)
        yaw_vel = _slope(ts[-k_short:], arr[-k_short:, YAW])
        pitch_vel = _slope(ts[-k_short:], arr[-k_short:, PITCH])
        ear_slope = _slope(ts[-k_win:], arr[-k_win:, EAR])
        lar_energy = float(arr[-k_win:, LAR].std()) if k_win >= 4 else 0.0
        roll_var = float(arr[-k_win:, ROLL].std()) if k_win >= 4 else 0.0

        win_yaw = arr[-k_win:, YAW]
        win_pitch = arr[-k_pitch_guard(k_win):, PITCH] if False else arr[-k_win:, PITCH]
        win_ear = arr[-k_win:, EAR]

        base_yaw = float(self.base_mu[YAW]) if self.base_mu is not None else 0.0
        base_ear = float(self.base_mu[EAR]) if self.base_mu is not None else 0.26
        sd_yaw = self._sd(YAW)
        sd_ear = self._sd(EAR)

        cur_yaw = float(arr[-1, YAW])
        cur_pitch = float(arr[-1, PITCH])
        cur_ear = float(arr[-1, EAR])

        yaw_z = (cur_yaw - base_yaw) / sd_yaw
        ear_z = (cur_ear - base_ear) / sd_ear

        away_ratio = float((np.abs(win_yaw - base_yaw) > 16.0).mean())
        down_ratio = float((win_pitch < -13.0).mean())
        eyes_closed_ratio = float((win_ear < 0.17).mean())

        # Downward glances: rising edges across pitch=-12deg in the window
        below = win_pitch < -12.0
        glances = int(((~below[:-1]) & below[1:]).sum()) if len(below) >= 3 else 0
        span_s = max(0.5, float(ts[-1] - ts[-k_win])) if k_win >= 2 else 1.0
        glances_per_min = glances * 60.0 / span_s

        # Nodding: pitch velocity sign flips while eyes getting heavier
        dts = np.diff(ts[-k_win:])
        pv = np.diff(arr[-k_win:, PITCH]) / np.maximum(dts, 1e-3)
        flips = int((pv[:-1] * pv[1:] < 0).sum()) if len(pv) >= 3 else 0
        nodding = flips >= 3 and ear_slope < -0.005

        stillness_s = t_now - self.last_motion_t
        attention_stable_s = t_now - self.state_since if self.label == "ATTENTIVE" else 0.0

        return {
            "yaw_vel": yaw_vel,
            "pitch_vel": pitch_vel,
            "ear_slope": ear_slope,
            "lar_energy": lar_energy,
            "roll_var": roll_var,
            "yaw_z": yaw_z,
            "ear_z": ear_z,
            "base_yaw": base_yaw,
            "base_ear": base_ear,
            "away_ratio": away_ratio,
            "down_ratio": down_ratio,
            "eyes_closed_ratio": eyes_closed_ratio,
            "glances_per_min": glances_per_min,
            "nodding": bool(nodding),
            "stillness_s": stillness_s,
            "attention_stable_s": attention_stable_s,
            "baseline_calibrated": self.base_mu is not None,
            "cur_yaw": cur_yaw,
            "cur_pitch": cur_pitch,
            "cur_ear": cur_ear,
        }

    # -- baseline -----------------------------------------------------------
    def _maybe_update_baseline(self, feats: Dict[str, Any]) -> None:
        # Never adapt toward a deviating sample: sustained drift must keep
        # growing the z-score instead of being absorbed into the baseline.
        if self.base_mu is not None:
            vec_now = self.signals[-1][1]
            sd = np.maximum(np.sqrt(self.base_var), 1e-6)
            z = np.abs((vec_now - self.base_mu) / sd)
            # Heading must be truly stationary to re-center (slow drift would
            # otherwise be absorbed); physio signals tolerate natural wander.
            gates = np.full(N_SIG, 1.5)
            gates[YAW] = gates[PITCH] = 0.8
            gates[PHONE] = 99.0
            if np.any(z > gates):
                return
        calm = (
            abs(feats["yaw_vel"]) < CALM_YAW_VEL
            and abs(feats["pitch_vel"]) < CALM_YAW_VEL
            and feats["lar_energy"] < CALM_LAR_ENERGY
            and self.label not in ("PHONE", "SLEEP")
        )
        if not calm:
            return
        vec = self.signals[-1][1]
        if self.base_mu is None:
            self.base_mu = vec.copy()
            self.base_var = np.full(N_SIG, 1e-4)
        else:
            prev = self.base_mu
            self.base_mu = prev + BASELINE_ALPHA_M * (vec - prev)
            self.base_var = self.base_var + BASELINE_ALPHA_V * (
                (vec - prev) * (vec - prev) - self.base_var
            )
        self.calm_samples += 1
        if self.calm_samples >= BASELINE_MIN and self.base_var is not None:
            # Floor variances so z-scores stay finite and meaningful
            floors = np.array([6e-4, 4e-4, 9.0, 9.0, 4.0, 4e-3, 4e-3])
            self.base_var = np.maximum(self.base_var, floors)

    def _sd(self, idx: int) -> float:
        if self.base_var is None:
            return float(PRIOR_SD[idx])
        # Floor at half the population prior: a perfectly still person drives
        # EMA variance toward zero, which explodes z-scores into the hundreds
        # (seen live: yaw z=1098) and spams drift events / erratic boosts.
        return float(max(np.sqrt(self.base_var[idx]), 0.5 * PRIOR_SD[idx]))

    # -- classification ------------------------------------------------------
    def _classify(
        self,
        frame_scores: Dict[str, float],
        f: Dict[str, Any],
        t_now: float,
    ) -> Tuple[str, float, Dict[str, float]]:
        s = {c: float(frame_scores.get(c, 0.0)) for c in BEHAVIOR_CLASSES}

        # SLEEP: eye-closure trend + sustained closure + head droop/nodding
        if f["eyes_closed_ratio"] > 0.55:
            s["SLEEP"] = max(s["SLEEP"], 0.9)
        elif f["ear_z"] < -1.2 and f["ear_slope"] < -0.004:
            s["SLEEP"] = max(s["SLEEP"], min(0.85, s["SLEEP"] + 0.22))
        if f["nodding"]:
            s["SLEEP"] = max(s["SLEEP"], 0.72)

        # PHONE: sustained device evidence, repeated downward glances
        if f["down_ratio"] > 0.5 and f["cur_pitch"] < -10:
            s["PHONE"] = max(s["PHONE"], min(0.9, s["PHONE"] + 0.12))
        if f["glances_per_min"] >= 5 and f["yaw_z"] < 1.5:
            s["PHONE"] = max(s["PHONE"], 0.62)
            if t_now - self._phone_pattern_ts > 20.0:
                self._phone_pattern_ts = t_now
                self.events.append(
                    {
                        "kind": "phone_pattern",
                        "glances_per_min": round(f["glances_per_min"], 1),
                        "ts": round(t_now, 3),
                    }
                )

        # TALKATIVE: recurring mouth motion, not just one open-mouth frame
        if f["lar_energy"] > 0.07:
            s["TALKATIVE"] = max(s["TALKATIVE"], min(0.88, 0.5 + f["lar_energy"] * 3))
        if f["lar_energy"] > 0.05 and f["away_ratio"] > 0.3:
            s["TALKATIVE"] = max(s["TALKATIVE"], 0.66)

        # CONFUSION: brow furrow held steady with a still, forward gaze
        brow_vec = np.array([v[BROW] for _, v in self.signals])[-WINDOW_W:]
        if len(brow_vec) >= 5 and (brow_vec > 0.35).mean() > 0.4 and f["roll_var"] < 1.5:
            s["CONFUSION"] = max(s["CONFUSION"], min(0.85, s["CONFUSION"] + 0.15))

        # BOREDOM: sustained deviation from own nominal heading / long stillness
        if f["away_ratio"] > 0.5 and abs(f["yaw_z"]) > 1.5:
            s["BOREDOM"] = max(s["BOREDOM"], min(0.88, s["BOREDOM"] + 0.2))
        if f["stillness_s"] > 20.0 and f["away_ratio"] > 0.25:
            s["BOREDOM"] = max(s["BOREDOM"], 0.62)

        # ATTENTIVE: stability around personal baseline is rewarded
        if (
            f["baseline_calibrated"]
            and abs(f["yaw_z"]) < 1.0
            and abs(f["ear_z"]) < 1.2
            and f["lar_energy"] < CALM_LAR_ENERGY
            and f["away_ratio"] < 0.2
        ):
            s["ATTENTIVE"] = max(s["ATTENTIVE"], 0.72)

        # Hard vetoes carried over from the field-tested frame logic
        if f["cur_ear"] >= 0.22:
            s["SLEEP"] = min(s["SLEEP"], 0.25)
        if f["cur_ear"] < 0.15 and f["eyes_closed_ratio"] > 0.4:
            s["SLEEP"] = max(s["SLEEP"], 0.9)
            s["ATTENTIVE"] = min(s["ATTENTIVE"], 0.2)

        ranked = sorted(PRIORITY, key=lambda c: (s[c], -PRIORITY.index(c)), reverse=True)
        winner = ranked[0]

        # SLEEP exit hysteresis: leaving SLEEP needs clearly-open eyes, not
        # one flickering frame. Without this, measurement flicker on closed
        # eyes flips SLEEP->ATTENTIVE->SLEEP every few frames.
        if self.label == "SLEEP" and winner != "SLEEP":
            if not (f["eyes_closed_ratio"] < 0.25 and f["cur_ear"] >= 0.20):
                winner = "SLEEP"

        # PHONE confirmation delay: track how long PHONE has won, tolerating
        # sub-second gaps (real signals flicker at the threshold). Hold the
        # current label until the evidence has persisted PHONE_CONFIRM_S.
        if winner == "PHONE":
            if self._phone_since is None:
                self._phone_since = t_now
            self._phone_last_win = t_now
        elif (
            self._phone_last_win is None
            or (t_now - self._phone_last_win) > PHONE_GAP_TOL_S
        ):
            self._phone_since = None
        if (
            winner == "PHONE"
            and self.label != "PHONE"
            and (t_now - (self._phone_since if self._phone_since is not None else t_now)) < PHONE_CONFIRM_S
        ):
            winner = self.label

        # Hysteresis: require HYST_FRAMES consecutive agreeing winners to switch
        if winner == self.label:
            self.pending_label, self.pending_streak = self.label, 0
        elif winner == self.pending_label:
            self.pending_streak += 1
        else:
            self.pending_label, self.pending_streak = winner, 1

        conf = max(s[winner], 0.35)
        if self.pending_streak >= HYST_FRAMES and self.pending_label != self.label:
            prev = self.label
            self.label = self.pending_label
            self.pending_streak = 0
            self.state_since = t_now
            if self.label != "ATTENTIVE":
                self.last_nonattentive_ts = t_now
            self.events.append(
                {"kind": "state", "from": prev, "to": self.label, "ts": round(t_now, 3)}
            )

        # Confidence nudged by temporal agreement with the winner
        agree = self._agreement(winner, f)
        conf = float(min(0.99, max(0.3, conf * (0.9 + 0.2 * agree))))
        return self.label, conf, {k: round(v, 3) for k, v in s.items()}

    @staticmethod
    def _agreement(label: str, f: Dict[str, Any]) -> float:
        if label == "SLEEP":
            return float(min(1.0, f["eyes_closed_ratio"] * 1.4))
        if label == "PHONE":
            return float(min(1.0, f["down_ratio"] * 1.5))
        if label == "TALKATIVE":
            return float(min(1.0, f["lar_energy"] * 12))
        if label == "BOREDOM":
            return float(min(1.0, f["away_ratio"] * 1.6))
        if label == "CONFUSION":
            return 0.5
        return 0.7

    # -- subtle change events -----------------------------------------------
    def _emit_subtle_events(self, f: Dict[str, Any], t_now: float) -> None:
        if not f["baseline_calibrated"]:
            return
        checks = [("yaw", f["yaw_z"]), ("ear", f["ear_z"])]
        for name, z in checks:
            if abs(z) > DRIFT_Z:
                last = self._last_drift_ts.get(name, 0.0)
                if t_now - last > DRIFT_COOLDOWN_S:
                    self._last_drift_ts[name] = t_now
                    self.events.append(
                        {
                            "kind": "drift",
                            "signal": name,
                            "z": round(float(z), 2),
                            "direction": "up" if z > 0 else "down",
                            "ts": round(t_now, 3),
                        }
                    )
        # Drowsiness onset: eyes trending down from personal norm
        if f["ear_z"] < -1.0 and f["ear_slope"] < -0.006:
            if t_now > self._drowsiness_flagged_until:
                self._drowsiness_flagged_until = t_now + 30.0
                self.events.append(
                    {
                        "kind": "drowsiness_onset",
                        "ear_slope": round(f["ear_slope"], 4),
                        "ear_z": round(f["ear_z"], 2),
                        "ts": round(t_now, 3),
                    }
                )


class BehaviorSession:
    """Tracks people within one client session and classifies them."""

    def __init__(self, session_key: str):
        self.key = session_key
        self.tracks: Dict[int, PersonTrack] = {}
        self._next_id = 1
        self.created = time.time()
        self.last_active = self.created

    def step(
        self,
        faces: List[Dict[str, Any]],
        t: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """faces: [{box:[x1,y1,x2,y2], cues:{...}, frame_scores:{...}}]"""
        t = t if t is not None else time.time()
        self.last_active = t

        # prune stale tracks
        for tid in [tid for tid, tr in self.tracks.items() if t - tr.last_seen > TRACK_TTL_S]:
            del self.tracks[tid]
        if len(self.tracks) > MAX_TRACKS:
            oldest = sorted(self.tracks.items(), key=lambda kv: kv[1].last_seen)
            for tid, _ in oldest[: len(self.tracks) - MAX_TRACKS]:
                del self.tracks[tid]

        unmatched = dict(self.tracks)
        results: List[Dict[str, Any]] = []

        # Greedy match by IoU first (identity-preserving when boxes overlap)
        pairs: List[Tuple[float, int, int]] = []
        for fi, face in enumerate(faces):
            for tid, tr in unmatched.items():
                iou = tr.iou_with(face["box"])
                if iou >= 0.2:
                    pairs.append((iou, fi, tid))
        used_faces: set = set()
        used_ids: set = set()
        for iou, fi, tid in sorted(pairs, reverse=True):
            if fi in used_faces or tid in used_ids:
                continue
            used_faces.add(fi)
            used_ids.add(tid)
            results.append(self._advance(fi, tid, faces[fi], t))
            del unmatched[tid]

        # Remaining faces: centroid match (handles detector jitter / no overlap)
        for fi, face in enumerate(faces):
            if fi in used_faces:
                continue
            dt = min(t - tr.last_seen for tr in unmatched.values()) if unmatched else 0.0
            best_tid, best_d = None, None
            for tid, tr in unmatched.items():
                if tr.centroid_ok(face["box"], dt):
                    d = (tr.center[0] - PersonTrack._center(face["box"])[0]) ** 2 + (
                        tr.center[1] - PersonTrack._center(face["box"])[1]
                    ) ** 2
                    if best_d is None or d < best_d:
                        best_tid, best_d = tid, d
            if best_tid is not None:
                del unmatched[best_tid]
                results.append(self._advance(fi, best_tid, face, t))
            else:
                results.append(self._spawn(fi, face, t))

        results.sort(key=lambda r: r["face_index"])
        return results

    def _advance(self, fi: int, tid: int, face: Dict[str, Any], t: float) -> Dict[str, Any]:
        tr = self.tracks[tid]
        out = tr.update(
            face["cues"], face["box"], t, face["frame_scores"],
            degraded=bool(face.get("degraded")),
        )
        out.update({"face_index": fi, "track_id": tid, "fresh": False})
        return out

    def _spawn(self, fi: int, face: Dict[str, Any], t: float) -> Dict[str, Any]:
        tid = self._next_id
        self._next_id += 1
        tr = PersonTrack(tid, face["box"], t)
        self.tracks[tid] = tr
        out = tr.update(
            face["cues"], face["box"], t, face["frame_scores"],
            degraded=bool(face.get("degraded")),
        )
        out.update({"face_index": fi, "track_id": tid, "fresh": True})
        return out


class SessionRegistry:
    """Thread-safe session store with idle eviction."""

    def __init__(self, ttl_s: float = 600.0):
        self._sessions: Dict[str, BehaviorSession] = {}
        self._lock = threading.Lock()
        self._ttl = ttl_s

    def get(self, key: str) -> BehaviorSession:
        now = time.time()
        with self._lock:
            self._gc(now)
            sess = self._sessions.get(key)
            if sess is None:
                sess = BehaviorSession(key)
                self._sessions[key] = sess
            return sess

    def reset(self, key: Optional[str] = None) -> None:
        with self._lock:
            if key:
                self._sessions.pop(key, None)
            else:
                self._sessions.clear()

    def _gc(self, now: float) -> None:
        stale = [k for k, s in self._sessions.items() if now - s.last_active > self._ttl]
        for k in stale:
            del self._sessions[k]
