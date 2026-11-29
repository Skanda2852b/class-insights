#!/usr/bin/env python3
"""Live camera behavior monitor with face-mesh overlay.

Runs the same detection stack as the service in-process (FaceLandmarker +
phone worker + temporal engine) and draws:
  - face mesh (contours + irises by default, --mesh tessellation for full)
  - per-person box, persistent track id, behavior label + confidence
  - personal-baseline status and live motion metrics
  - recent subtle-change events (drift / drowsiness / phone pattern)

Usage:
  python3 live_camera.py                     # webcam 0
  python3 live_camera.py --source 1          # second camera
  python3 live_camera.py --source clip.mp4   # video file
  python3 live_camera.py --mesh none         # boxes only
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2

import main as svc
from behavior_engine import BehaviorSession, is_degraded_box

LABEL_COLORS = {
    "ATTENTIVE": (80, 220, 80),
    "SLEEP": (60, 60, 230),
    "PHONE": (50, 50, 235),
    "TALKATIVE": (40, 160, 255),
    "CONFUSION": (60, 130, 255),
    "BOREDOM": (90, 90, 240),
}
MESHES = {
    "tessellation": mp.solutions.face_mesh.FACEMESH_TESSELATION,
    "contours": mp.solutions.face_mesh.FACEMESH_CONTOURS,
    "irises": mp.solutions.face_mesh.FACEMESH_IRISES,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default="0", help="camera index or video path")
    ap.add_argument("--session", default="live-cam", help="engine session key")
    ap.add_argument("--mesh", default="contours", choices=list(MESHES) + ["none"])
    ap.add_argument("--out", default=None, help="write annotated video here")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--width", type=int, default=480,
                    help="landmark input width (smaller = faster; coords stay full-res)")
    ap.add_argument("--phone-every", type=int, default=5,
                    help="run YOLO phone detection every N frames (phones move slowly)")
    ap.add_argument("--no-audio", action="store_true",
                    help="disable microphone noise monitoring")
    ap.add_argument("--noise-threshold", type=float, default=70.0,
                    help="ambient-noise alert threshold in dB (65-85 demo range)")
    ap.add_argument("--mic-device", default="default",
                    help="ALSA device for arecord (e.g. hw:0,0)")
    args = ap.parse_args()

    svc.init_face_landmarker()
    svc.init_tasks_face()
    svc.init_mlp()
    svc.init_yolo()
    if svc._face_landmarker is None:
        print("FATAL: FaceLandmarker failed to init")
        return 1
    session = BehaviorSession(args.session)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"FATAL: cannot open source {args.source!r}")
        return 1
    # Cap capture resolution: 720p+ frames waste landmark/YOLO time with no
    # accuracy gain for a 1-to-1 demo.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_idx = 0
    last_phone_boxes: list = []

    # Ambient-noise monitor (mic RMS level, display alarm only). Runs in a
    # daemon thread; any failure degrades to monitor-off, never breaks video.
    # Scale: 0 dBFS is treated as ~90 dB SPL, so a quiet room reads ~30-50,
    # conversation ~60-70, and loud noise/claps 70+. Default threshold 70 dB.
    noise = {"db": 0.0, "noisy": False}
    noise_lock = threading.Lock()

    def _noise_loop() -> None:
        import math
        while True:
            try:
                proc = subprocess.Popen(
                    ["arecord", "-D", args.mic_device, "-f", "S16_LE",
                     "-r", "16000", "-c", "1", "-t", "raw", "-q"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
            except Exception as e:
                print(f"noise monitor off (mic unavailable: {e})", flush=True)
                return
            got_data = False
            try:
                import numpy as _np
                while True:
                    chunk = proc.stdout.read(3200) if proc.stdout else b""
                    if not chunk:
                        break
                    got_data = True
                    pcm = _np.frombuffer(chunk, dtype=_np.int16).astype(_np.float64)
                    if pcm.size == 0:
                        continue
                    rms = float((_np.mean(pcm * pcm)) ** 0.5) / 32768.0
                    db = 20.0 * math.log10(rms) + 90.0 if rms > 0 else 0.0
                    with noise_lock:
                        noise["db"] = max(0.0, db)
                        noise["noisy"] = db > args.noise_threshold
            except Exception:
                pass
            finally:
                try:
                    proc.kill()
                except Exception:
                    pass
            if not got_data:
                print("noise monitor: mic busy or silent device, retrying…", flush=True)
            time.sleep(2.0)

    if not args.no_audio:
        threading.Thread(target=_noise_loop, daemon=True).start()

    writer = None
    fps_ema, last_events_shown = 0.0, {}
    last_engine_t = 0.0
    last_updates: list = []
    # Attire changes rarely: refresh per track every ~3 s (30 engine steps).
    attire_by_track: dict = {}
    print("running… press 'q' to quit, 's' to save a frame")

    while True:
        t_loop = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]

        # Same inference path as the service: Tasks-API landmarker first
        # (real blendshapes), legacy FaceMesh fallback. NOTE: main's
        # _face_landmarker is a boolean availability marker, not a Task
        # object — never call .detect() on it.
        # Landmarks run on a downscaled copy (normalized coords keep full-res
        # mapping exact); YOLO runs every --phone-every frames, reused between.
        lm_input = frame
        if args.width and W > args.width:
            lm_input = cv2.resize(frame, (args.width, max(1, int(H * args.width / W))))
        tasks_faces = svc.detect_faces_tasks(lm_input)
        if tasks_faces:
            face_landmarks = [lm for lm, _ in tasks_faces]
            face_blendshapes = [bs for _, bs in tasks_faces]
        elif svc._face_mesh is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = svc._face_mesh.process(rgb)
            face_landmarks = list(res.multi_face_landmarks) if res and res.multi_face_landmarks else []
            face_blendshapes = None
        else:
            landmarks_list, face_blendshapes = [], []
        if svc._yolo_ready and frame_idx % max(1, args.phone_every) == 0:
            last_phone_boxes = svc.detect_phones(frame, session_key=args.session)
        phone_boxes = last_phone_boxes
        frame_idx += 1

        entries, meshes_to_draw = [], []
        for i, lm in enumerate(face_landmarks):
            bs = face_blendshapes[i] if face_blendshapes and i < len(face_blendshapes) else None
            cues = svc.extract_cues(lm, W, H, phone_boxes, bs)
            slot = svc._slot_key(cues["box"], W, H)
            scores = svc.rule_scores(
                cues["ear"], cues["lar"], cues["yaw"], cues["pitch"],
                cues["phone_overlap"], cues["brow_furrow"], slot,
            )
            entries.append({
                "box": cues["box"],
                "cues": cues,
                "frame_scores": scores,
                "degraded": is_degraded_box(cues["box"], W, H),
            })
            # Normalize: Tasks API yields plain lists, legacy FaceMesh yields
            # NormalizedLandmarkList (not directly iterable).
            meshes_to_draw.append(svc._as_landmark_list(lm))

        # The temporal engine's windows are tuned for ~10 Hz cadence; at 40 fps
        # every window shrinks 4x and labels flap. Gate engine steps to ~10 Hz
        # (display/draw still runs full-rate).
        now = time.perf_counter()
        if entries and (now - last_engine_t >= 0.1):
            last_engine_t = now
            last_updates = session.step(entries)
            # Refresh attire per track about every 3 s (cheap V-collar check
            # on the torso ROI below each face box).
            for u in last_updates:
                tid = u.get("track_id")
                rec = attire_by_track.get(tid, (None, 0.0))
                if rec[0] is None or now - rec[1] > 3.0:
                    try:
                        label, _ = svc.attire_from_face_box(
                            frame, entries[u["face_index"]]["box"])
                    except Exception:
                        label = "INFORMAL"
                    attire_by_track[tid] = (label, now)
                u["attire"] = attire_by_track[tid][0]
        elif not entries:
            last_updates = []
        updates = last_updates
        by_index = {u["face_index"]: u for u in updates}

        if args.mesh != "none":
            style = mp.solutions.drawing_styles.get_default_face_mesh_contours_style()
            tess_style = mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
            for lm in meshes_to_draw:
                proto = landmark_pb2.NormalizedLandmarkList()
                for p in lm:
                    pl = proto.landmark.add()
                    pl.x, pl.y, pl.z, pl.visibility = p.x, p.y, p.z, p.visibility
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, proto, MESHES[args.mesh], None,
                    tess_style if args.mesh == "tessellation" else style,
                )

        for u in updates:
            i = u["face_index"]
            # Engine steps are throttled (~10 Hz) while frames run full-rate:
            # a stale update may reference a face the current frame lacks.
            if i >= len(entries):
                continue
            x1, y1, x2, y2 = [int(v) for v in entries[i]["box"]]
            color = LABEL_COLORS.get(u["label"], (200, 200, 200))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            f = u["features"]
            # Minimal overlay: identity + verdict + the one live cue that
            # matters for the phone demo (pitch). Everything else stays in
            # the API response / logs, not on screen.
            lines = [
                f"ID {u['track_id']}  {u['label']}  {u['confidence']*100:.0f}%",
                f"pitch {f['cur_pitch']:+.0f}  {u.get('attire', 'INFORMAL')}",
            ]
            for j, txt in enumerate(lines):
                cv2.putText(frame, txt, (x1, y1 - 34 + j * 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            fresh = [e for e in u["events"] if e["ts"] > time.time() - 6]
            for j, e in enumerate(fresh[-3:]):
                desc = {"state": f"{e.get('from')}→{e.get('to')}",
                        "drift": f"{e.get('signal')} drift z={e.get('z')}",
                        "drowsiness_onset": "eyes getting heavy",
                        "phone_pattern": f"glances {e.get('glances_per_min')}/min"}.get(e["kind"], e["kind"])
                cv2.putText(frame, f"⚡ {desc}", (x1, y2 + 20 + j * 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 1, cv2.LINE_AA)
                key = (u["track_id"], e["ts"])
                if last_events_shown.get(key) is None:
                    last_events_shown[key] = True
                    print(f"[event] person {u['track_id']}: {e['kind']} {e.get('to') or desc}")

        inst = 1.0 / max(1e-6, time.perf_counter() - t_loop)
        fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
        if frame_idx % 150 == 0:
            print(f"[perf] {fps_ema:.1f} fps (width={args.width} phone_every={args.phone_every})", flush=True)
        cv2.putText(frame, f"{fps_ema:.0f} FPS  faces {len(updates)}",
                    (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # Ambient-noise alarm: big banner when surroundings exceed threshold.
        if not args.no_audio:
            with noise_lock:
                _db, _noisy = noise["db"], noise["noisy"]
            _ntxt = f"NOISE {_db:.0f} dB"
            _ncol = (0, 0, 255) if _noisy else (200, 200, 200)
            cv2.putText(frame, _ntxt, (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, _ncol, 2, cv2.LINE_AA)
            if _noisy:
                _msg = "MORE NOISE"
                (mtw, mth), _ = cv2.getTextSize(
                    _msg, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
                mx, my = (W - mtw) // 2, 60
                cv2.rectangle(frame, (mx - 14, my - mth - 14),
                              (mx + mtw + 14, my + 12), (0, 0, 255), -1)
                cv2.putText(frame, _msg, (mx, my),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3,
                            cv2.LINE_AA)

        if writer is None and args.out and ok:
            writer = cv2.VideoWriter(
                args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                cap.get(cv2.CAP_PROP_FPS) or 25.0, (frame.shape[1], frame.shape[0]),
            )
        if writer:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("Behavior Monitor (q quit | s save)", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                fn = f"snapshot_{int(time.time())}.jpg"
                cv2.imwrite(fn, frame)
                print("saved", fn)

    cap.release()
    if writer:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
