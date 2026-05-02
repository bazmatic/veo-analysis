"""Enhanced stitch-then-radar pipeline for Veo dual-lens footage.

Pipeline:
  1. Stitch each frame using the calibrated `veo_panorama` shader port.
  2. Detect players + ball on the stitched broadcast-style frame using the
     existing Roboflow YOLO models.
  3. Detect pitch keypoints once on a representative frame and re-use the
     resulting homography for every frame (camera is fixed; keypoints don't
     move). This eliminates per-frame radar jitter.
  4. Track players in pixel space with ByteTrack.
  5. Maintain a persistent tracks dict keyed by tracker_id with:
       - velocity-clamped multi-step smoothing of pitch-coord position
       - majority-vote over class & team
  6. Render the radar from the persistent tracks using kit colours derived
     from the team-classifier's fit-pass crops.

Improvements over `examples/soccer/main.py`:
  - Anti-flicker via track persistence (5-frame EMA + outlier rejection)
  - Feet-offset extrapolation (corrects bbox-clipping bias)
  - Pitch-bounds gating (no off-pitch phantoms)
  - Stable homography (camera is fixed; no per-frame keypoint jitter)
  - Kit-coloured radar dots (computed from the actual crops)

Usage:
    python veo_stitched_radar.py SOURCE.mp4 OUTPUT.mp4 \\
        --device mps --ss 00:50:00 --t 60 \\
        --fit-ss 00:45:00 --fit-t 600 --stride 30
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import pickle
import subprocess
import sys
import time
from typing import Optional

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from veo_panorama import build_remap, stitch_frame  # noqa: E402

sys.path.insert(0, str(HERE / "examples" / "soccer"))
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch  # noqa: E402
from sports.common.team import TeamClassifier  # noqa: E402
from sports.common.view import ViewTransformer  # noqa: E402
from sports.configs.soccer import SoccerPitchConfiguration  # noqa: E402

PARENT = HERE / "examples" / "soccer"
PLAYER_MODEL_PATH = PARENT / "data" / "football-player-detection.pt"
PITCH_MODEL_PATH = PARENT / "data" / "football-pitch-detection.pt"

BALL_CLASS_ID = 0
GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3

CONFIG = SoccerPitchConfiguration()


# ---------------------------------------------------------------------------
# Stitched-frame video I/O (re-uses veo_panorama's stitcher)
# ---------------------------------------------------------------------------

def _ffprobe_video(src: str) -> tuple[int, int, float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate",
         "-of", "csv=p=0", src],
        check=True, capture_output=True, text=True,
    )
    w, h, fps = out.stdout.strip().split(",")
    n, d = fps.split("/")
    return int(w), int(h), float(n) / float(d)


def _open_decoder(
    src: str, ss: Optional[str], t: Optional[str], frame_stride: int = 1,
):
    """Open an ffmpeg decoder. If `frame_stride > 1`, ffmpeg drops all
    frames except every Nth one BEFORE we receive them, which avoids the
    cost of stitching frames we'll throw away."""
    cmd = ["ffmpeg", "-loglevel", "error"]
    if ss:
        cmd += ["-ss", ss]
    cmd += ["-i", src]
    if t:
        cmd += ["-t", t]
    if frame_stride > 1:
        cmd += ["-vf", f"select='not(mod(n\\,{frame_stride}))'", "-vsync", "0"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-vcodec", "rawvideo", "-an", "pipe:1"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE)


def _open_encoder(dst: str, w: int, h: int, fps: float):
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", dst,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# ---------------------------------------------------------------------------
# Stitched-frame iterator: yields panoramas read from raw bytes
# ---------------------------------------------------------------------------

def _stitched_frame_iter(
    src: str, ss: Optional[str], t: Optional[str],
    pano_w: int, pano_h: int, frame_stride: int = 1,
    lm=None, rm=None, bl=None,
):
    """Yield (frame_count, stitched_panorama, fps) for the source video.

    `frame_stride > 1` makes ffmpeg drop frames before sending them, so we
    don't waste effort stitching frames we won't use.

    `lm/rm/bl` allow callers to share a pre-built LUT across multiple iter
    invocations.
    """
    sw, sh, fps = _ffprobe_video(src)
    if (sw, sh) != (2048, 2048):
        raise SystemExit(f"Expected 2048x2048 dual-lens source; got {sw}x{sh}")
    if lm is None or rm is None or bl is None:
        print(f"Building stitch LUT ({pano_w}x{pano_h})…", flush=True)
        lm, rm, bl = build_remap(pano_w, pano_h)
    decoder = _open_decoder(src, ss, t, frame_stride=frame_stride)
    frame_size = sw * sh * 3
    fc = 0
    try:
        while True:
            buf = decoder.stdout.read(frame_size)
            if len(buf) < frame_size:
                break
            raw = np.frombuffer(buf, dtype=np.uint8).reshape((sh, sw, 3))
            pano = stitch_frame(raw, lm, rm, bl)
            yield fc, pano, fps
            fc += 1
    finally:
        decoder.stdout.close()
        decoder.wait()


# ---------------------------------------------------------------------------
# Team classifier + kit-colour computation
# ---------------------------------------------------------------------------

def _crop_dominant_colour(crop: np.ndarray) -> Optional[np.ndarray]:
    """Estimate the dominant chest-band jersey colour of a player crop.

    Returns BGR uint8, or None if too few chromatic non-grass pixels survive.
    """
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if h < 8 or w < 4:
        return None
    y0, y1 = int(h * 0.30), int(h * 0.60)
    x0, x1 = int(w * 0.25), int(w * 0.75)
    band = crop[y0:y1, x0:x1]
    if band.size == 0:
        return None
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    H = hsv[..., 0].astype(int)
    S = hsv[..., 1].astype(int)
    V = hsv[..., 2].astype(int)
    chromatic = (S >= 60) & (V >= 60) & (V <= 240)
    not_grass = ~((H >= 35) & (H <= 85))
    mask = chromatic & not_grass
    if mask.sum() < 30:
        return None
    h_med = float(np.median(H[mask]))
    s_med = float(np.median(S[mask]))
    v_med = float(np.median(V[mask]))
    bgr = cv2.cvtColor(
        np.array([[[h_med, s_med, v_med]]], dtype=np.uint8), cv2.COLOR_HSV2BGR
    )[0, 0]
    return bgr


def _compute_team_colours(crops: list, classifier) -> dict[int, tuple[int, int, int]]:
    if len(crops) == 0:
        return {}
    cluster_ids = classifier.predict(crops)
    per_team: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for crop, cid in zip(crops, cluster_ids):
        c = _crop_dominant_colour(crop)
        if c is None:
            continue
        per_team.setdefault(int(cid), []).append(c)
    out = {}
    for tid, cs in per_team.items():
        if not cs:
            continue
        med = np.median(np.array(cs), axis=0).astype(np.uint8)
        out[tid] = tuple(int(v) for v in med)
    return out


def _collect_team_crops(src: str, ss, t, stride: int, pano_w: int, pano_h: int, model: YOLO):
    """Collect player crops from the stitched panorama for team-classifier
    fitting. ffmpeg only delivers every `stride`th frame so we don't waste
    cycles stitching frames we'd skip."""
    crops = []
    for _fc, pano, _fps in _stitched_frame_iter(
        src, ss, t, pano_w, pano_h, frame_stride=stride
    ):
        r = model(pano, imgsz=1280, verbose=False)[0]
        d = sv.Detections.from_ultralytics(r)
        if len(d) == 0:
            continue
        players = d[d.class_id == PLAYER_CLASS_ID]
        for box in players.xyxy:
            x1, y1, x2, y2 = box.astype(int)
            crop = pano[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
            if crop.size > 0:
                crops.append(crop)
    return crops


def _load_or_fit_team_classifier(
    source: str, fit_ss, fit_t, stride: int, pano_w: int, pano_h: int,
    device: str, player_model: YOLO, cache_dir: pathlib.Path, no_cache: bool,
):
    src_mtime = os.path.getmtime(source)
    key_blob = (
        f"stitched|{os.path.abspath(source)}|{src_mtime}|{fit_ss}|{fit_t}|"
        f"{stride}|{pano_w}x{pano_h}"
    ).encode()
    key = hashlib.sha1(key_blob).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"stitched_team_{key}.pkl"

    if cache_path.exists() and not no_cache:
        print(f"Loading cached team classifier+colours from {cache_path.name}…", flush=True)
        try:
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            if isinstance(cached, tuple) and len(cached) == 2:
                return cached
        except Exception as e:
            print(f"  Cache load failed ({e}); refitting.")

    print(f"Collecting fit crops (window: ss={fit_ss}, t={fit_t}, stride={stride})…", flush=True)
    crops = _collect_team_crops(source, fit_ss, fit_t, stride, pano_w, pano_h, player_model)
    print(f"  Collected {len(crops)} crops; fitting team classifier…", flush=True)
    if len(crops) == 0:
        return None, {}
    classifier = TeamClassifier(device=device)
    classifier.fit(crops)
    print("  Computing per-team kit colours…", flush=True)
    team_colours = _compute_team_colours(crops, classifier)
    for tid, c in team_colours.items():
        print(f"    team {tid}: BGR={c}")
    if not no_cache:
        try:
            with open(cache_path, "wb") as f:
                pickle.dump((classifier, team_colours), f)
        except Exception as e:
            print(f"  Cache write failed: {e}")
    return classifier, team_colours


# ---------------------------------------------------------------------------
# Pitch homography from a representative frame (camera is fixed)
# ---------------------------------------------------------------------------

def _build_pitch_homography(
    source: str, ss, pano_w: int, pano_h: int, device: str, n_samples: int = 30,
) -> Optional[ViewTransformer]:
    """Average pitch keypoints over a few stitched frames and fit a single
    ViewTransformer. Returns None if not enough keypoints were found."""
    print("Sampling pitch keypoints for fixed homography…", flush=True)
    pitch_model = YOLO(str(PITCH_MODEL_PATH)).to(device=device)

    # Sample n_samples evenly through the first ~5 minutes of the render
    # window. Each frame contributes its keypoints; we'll average those that
    # are detected reliably (mask out keypoints that drop below 1, 1).
    accumulated: list[np.ndarray] = []
    valid_mask: Optional[np.ndarray] = None
    # Sample every 30th frame from a 30-second window
    for _fc, pano, _fps in _stitched_frame_iter(
        source, ss, "30", pano_w, pano_h, frame_stride=30
    ):
        result = pitch_model(pano, verbose=False)[0]
        keypoints = sv.KeyPoints.from_ultralytics(result)
        if len(keypoints.xy) == 0:
            continue
        kp = keypoints.xy[0]  # (N_kp, 2)
        accumulated.append(kp.copy())
        m = (kp[:, 0] > 1) & (kp[:, 1] > 1)
        valid_mask = m if valid_mask is None else (valid_mask & m)
        if len(accumulated) >= n_samples:
            break

    if not accumulated or valid_mask is None or valid_mask.sum() < 6:
        print(f"  Only got {len(accumulated)} samples or {valid_mask.sum() if valid_mask is not None else 0} valid kps; "
              "homography too weak. Using per-frame keypoints instead.", flush=True)
        return None

    arr = np.stack(accumulated, axis=0)  # (S, N, 2)
    mean_kp = arr.mean(axis=0)  # (N, 2)
    src_pts = mean_kp[valid_mask].astype(np.float32)
    tgt_pts = np.array(CONFIG.vertices)[valid_mask].astype(np.float32)
    print(f"  Fit homography from {valid_mask.sum()} keypoints averaged over {len(accumulated)} frames", flush=True)
    return ViewTransformer(source=src_pts, target=tgt_pts)


# ---------------------------------------------------------------------------
# Radar render + persistent tracks
# ---------------------------------------------------------------------------

def _render_radar_from_tracks(
    tracks: dict, frame_count: int, persist_frames: int,
    team_colours_bgr: dict,
) -> np.ndarray:
    """Render radar pitch dots for all currently-live tracks, using their
    stable smoothed pitch position and stable team_id."""
    pitch = draw_pitch(config=CONFIG)
    DEFAULT_BGR = {0: (147, 20, 255), 1: (255, 191, 0), 2: (0, 215, 255)}
    palette = dict(DEFAULT_BGR)
    palette.update(team_colours_bgr or {})

    # Group live tracks by team for batched draw
    by_team: dict[int, list[tuple[int, np.ndarray]]] = {0: [], 1: [], 2: []}
    for tid, t in tracks.items():
        if frame_count - t["last_seen"] > persist_frames:
            continue
        by_team.setdefault(int(t["team_id"]), []).append((tid, t["pitch_xy"]))

    scale_x = pitch.shape[1] / CONFIG.length
    scale_y = pitch.shape[0] / CONFIG.width
    for team_id, items in by_team.items():
        if not items:
            continue
        xy = np.array([p for _, p in items], dtype=np.float32)
        b, g, r = palette.get(team_id, DEFAULT_BGR.get(team_id, (255, 255, 255)))
        pitch = draw_points_on_pitch(
            config=CONFIG,
            xy=xy,
            face_color=sv.Color(r=int(r), g=int(g), b=int(b)),
            radius=20,
            pitch=pitch,
        )
        # IDs
        for tid, (px_cm, py_cm) in items:
            px = int(px_cm * scale_x) + 22
            py = int(py_cm * scale_y) + 6
            cv2.putText(
                pitch, str(int(tid)), (px, py),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
            )
    return pitch


def _bottom_center_with_feet_offset(det: sv.Detections, factor: float) -> np.ndarray:
    if len(det) == 0:
        return np.zeros((0, 2))
    cx = (det.xyxy[:, 0] + det.xyxy[:, 2]) / 2.0
    by = det.xyxy[:, 3]
    if factor != 0.0:
        bh = det.xyxy[:, 3] - det.xyxy[:, 1]
        by = by + factor * bh
    return np.stack([cx, by], axis=1)


def _resolve_goalkeepers_team_id(players_xy, players_team_id, goalkeepers_xy):
    if len(players_xy) == 0 or len(goalkeepers_xy) == 0:
        return np.zeros(len(goalkeepers_xy), dtype=int)
    t0 = players_xy[players_team_id == 0]
    t1 = players_xy[players_team_id == 1]
    if len(t0) == 0 or len(t1) == 0:
        return np.zeros(len(goalkeepers_xy), dtype=int)
    c0 = t0.mean(axis=0)
    c1 = t1.mean(axis=0)
    out = []
    for g in goalkeepers_xy:
        out.append(0 if np.linalg.norm(g - c0) < np.linalg.norm(g - c1) else 1)
    return np.array(out, dtype=int)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    PANO_W, PANO_H = 1920, 1080
    print(f"Pitch dimensions: {args.pitch_length:.0f}m x {args.pitch_width:.0f}m", flush=True)
    global CONFIG
    CONFIG = SoccerPitchConfiguration(
        length=int(args.pitch_length * 100),
        width=int(args.pitch_width * 100),
    )

    print("Loading models…", flush=True)
    player_model = YOLO(str(PLAYER_MODEL_PATH)).to(device=args.device)

    # Fit team classifier (with kit-colour palette) over the fit window
    fit_ss = args.fit_ss or args.ss
    fit_t = args.fit_t or args.t
    if not args.skip_team_classifier:
        team_classifier, team_colours = _load_or_fit_team_classifier(
            args.source, fit_ss, fit_t, args.stride, PANO_W, PANO_H,
            args.device, player_model, HERE / ".cache", args.no_cache,
        )
    else:
        team_classifier, team_colours = None, {}

    # Build a stable homography by averaging keypoints over a 30s window at
    # the start of the render. The Veo camera is physically fixed, so a
    # single homography is correct for the entire match.
    homography = _build_pitch_homography(args.source, args.ss, PANO_W, PANO_H, args.device)

    # Render canvas: panorama on top + radar on bottom
    sw, sh, fps = _ffprobe_video(args.source)
    OUT_W = PANO_W
    RADAR_H = 780
    OUT_H = PANO_H + RADAR_H
    encoder = _open_encoder(args.target, OUT_W, OUT_H, fps)

    # Per-frame pitch model fallback (used when stable homography is None)
    if homography is None:
        pitch_model = YOLO(str(PITCH_MODEL_PATH)).to(device=args.device)
    else:
        pitch_model = None

    print("Rendering…", flush=True)
    tracker = sv.ByteTrack(
        minimum_consecutive_frames=3,
        lost_track_buffer=int(fps * 1.5),
    )

    # Persistent tracks dict, keyed by tracker_id.
    # Each value:
    #   pitch_xy: smoothed (x, y) on pitch (cm), shifted so (0,0) is top-left
    #             of the pitch image
    #   raw_history: deque of last K raw pitch_xy measurements (for velocity)
    #   class_id, team_id: majority-vote stable classifications
    #   class_history, team_history: vote buffers
    #   last_seen: frame_count of last detection
    HISTORY = 15
    POS_HISTORY = 8
    PERSIST_FRAMES = int(fps * 0.5)
    MAX_STEP_CM = (15.0 / fps) * 100  # 15 m/s -> per-frame max step in cm
    OUTLIER_THRESHOLD_CM = 500  # 5 m disagreement = outlier
    tracks: dict[int, dict] = {}

    pitch_max_x_cm = CONFIG.length + 200  # +2m slack (cm)
    pitch_max_y_cm = CONFIG.width + 200
    pitch_min_x_cm = -200
    pitch_min_y_cm = -200

    frame_count_render = 0
    t0 = time.time()
    for fc, pano, _fps in _stitched_frame_iter(args.source, args.ss, args.t, PANO_W, PANO_H):
        # Detect players on the panorama
        r = player_model(pano, imgsz=1280, verbose=False)[0]
        det = sv.Detections.from_ultralytics(r)
        if args.detection_threshold > 0 and len(det) > 0:
            det = det[det.confidence >= args.detection_threshold]

        det = tracker.update_with_detections(det)

        # Compute pitch coords (cm) for every kept detection using a stable
        # homography (or per-frame keypoints if no stable one).
        if len(det) > 0:
            bottom_xy = _bottom_center_with_feet_offset(det, args.feet_offset_factor)
            if homography is not None:
                pitch_cm = homography.transform_points(points=bottom_xy.astype(np.float32))
            else:
                # Per-frame fallback
                pr = pitch_model(pano, verbose=False)[0]
                kps = sv.KeyPoints.from_ultralytics(pr)
                if len(kps.xy) == 0:
                    pitch_cm = np.full_like(bottom_xy, np.nan)
                else:
                    kp = kps.xy[0]
                    m = (kp[:, 0] > 1) & (kp[:, 1] > 1)
                    if m.sum() < 4:
                        pitch_cm = np.full_like(bottom_xy, np.nan)
                    else:
                        ft = ViewTransformer(
                            source=kp[m].astype(np.float32),
                            target=np.array(CONFIG.vertices)[m].astype(np.float32),
                        )
                        pitch_cm = ft.transform_points(points=bottom_xy.astype(np.float32))
        else:
            pitch_cm = np.zeros((0, 2))

        # Pitch-bounds gating: drop detections that project outside the
        # pitch (these are usually subs/coaches on the touchline)
        if len(det) > 0:
            in_bounds = (
                (pitch_cm[:, 0] >= pitch_min_x_cm) & (pitch_cm[:, 0] <= pitch_max_x_cm)
                & (pitch_cm[:, 1] >= pitch_min_y_cm) & (pitch_cm[:, 1] <= pitch_max_y_cm)
                & ~np.any(np.isnan(pitch_cm), axis=1)
            )
            if not in_bounds.all():
                det = det[in_bounds]
                pitch_cm = pitch_cm[in_bounds]

        # Team classification per frame (raw class -> per-frame team for vote)
        if team_classifier is not None and len(det) > 0:
            teamable = (det.class_id == PLAYER_CLASS_ID) | (det.class_id == GOALKEEPER_CLASS_ID)
            teamable_idx = np.where(teamable)[0]
            if len(teamable_idx) > 0:
                crops = []
                for i in teamable_idx:
                    x1, y1, x2, y2 = det.xyxy[i].astype(int)
                    crop = pano[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
                    if crop.size == 0:
                        crop = np.zeros((4, 4, 3), dtype=np.uint8)
                    crops.append(crop)
                team_preds = team_classifier.predict(crops)
            else:
                team_preds = np.array([], dtype=int)
            frame_team = np.full(len(det), 2, dtype=int)
            frame_team[teamable_idx] = team_preds
        else:
            frame_team = np.full(len(det), 0, dtype=int)

        # Update tracks dict (smoothing + voting)
        if det.tracker_id is not None and len(det) > 0:
            for i in range(len(det)):
                tid = det.tracker_id[i]
                if tid is None or tid < 0:
                    continue
                tid = int(tid)
                meas_xy = pitch_cm[i].astype(np.float64)  # cm
                t = tracks.get(tid)
                if t is None:
                    tracks[tid] = {
                        "pitch_xy": meas_xy.copy(),
                        "raw_history": [meas_xy.copy()],
                        "class_id": int(det.class_id[i]),
                        "team_id": int(frame_team[i]),
                        "class_history": [int(det.class_id[i])],
                        "team_history": [int(frame_team[i])],
                        "last_seen": fc,
                    }
                    continue
                raw = t["raw_history"]
                if len(raw) >= 3:
                    deltas = np.array([raw[k] - raw[k - 1] for k in range(1, len(raw))])
                    velocity = np.median(deltas, axis=0)
                else:
                    velocity = np.zeros(2)
                predicted = t["pitch_xy"] + velocity
                disagreement = float(np.linalg.norm(meas_xy - predicted))
                if disagreement > OUTLIER_THRESHOLD_CM:
                    target = predicted
                else:
                    target = 0.5 * predicted + 0.5 * meas_xy
                step = target - t["pitch_xy"]
                step_norm = float(np.linalg.norm(step))
                if step_norm > MAX_STEP_CM:
                    step = step * (MAX_STEP_CM / step_norm)
                t["pitch_xy"] = t["pitch_xy"] + step

                raw.append(meas_xy.copy())
                if len(raw) > POS_HISTORY:
                    raw.pop(0)
                t["class_history"].append(int(det.class_id[i]))
                t["team_history"].append(int(frame_team[i]))
                if len(t["class_history"]) > HISTORY:
                    t["class_history"].pop(0)
                    t["team_history"].pop(0)
                t["class_id"] = max(set(t["class_history"]), key=t["class_history"].count)
                t["team_id"] = max(set(t["team_history"]), key=t["team_history"].count)
                t["last_seen"] = fc

        # Garbage-collect tracks that haven't been seen for a long time
        for tid in list(tracks.keys()):
            if fc - tracks[tid]["last_seen"] > PERSIST_FRAMES * 6:
                del tracks[tid]

        # Render
        radar = _render_radar_from_tracks(tracks, fc, PERSIST_FRAMES, team_colours)
        radar_resized = cv2.resize(radar, (OUT_W, RADAR_H))
        canvas = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
        canvas[:PANO_H] = pano
        canvas[PANO_H:] = radar_resized
        encoder.stdin.write(canvas.tobytes())

        frame_count_render += 1
        if frame_count_render % 30 == 0:
            dt = time.time() - t0
            print(f"  frame {frame_count_render}  ({frame_count_render/dt:.1f} fps)", end="\r", flush=True)

    encoder.stdin.close()
    encoder.wait()
    print(f"\nWrote {args.target} ({frame_count_render} frames)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Veo dual-lens 2048x2048 mp4")
    parser.add_argument("target", help="Output mp4 (panorama + radar)")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--ss", default=None)
    parser.add_argument("--t", default=None)
    parser.add_argument("--fit-ss", default=None)
    parser.add_argument("--fit-t", default=None)
    parser.add_argument("--stride", type=int, default=60)
    parser.add_argument("--skip-team-classifier", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--pitch-length", type=float, default=80.0)
    parser.add_argument("--pitch-width", type=float, default=51.0)
    parser.add_argument("--detection-threshold", type=float, default=0.45)
    parser.add_argument("--feet-offset-factor", type=float, default=0.12)
    args = parser.parse_args()
    main(args)
