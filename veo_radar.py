"""Per-lens detection + world-coordinate radar for Veo dual-lens footage.

This bypasses the panorama stitching entirely. Instead it:
  1. Splits each 2048x2048 source frame into the two lens halves.
  2. Runs YOLO player detection on each half independently.
  3. Maps every player's bottom-centre pixel to a world (x, z) ground point
     using the calibrated VeoCalibration model.
  4. Deduplicates detections that appear in both lenses' overlap region (by
     world-coordinate distance threshold).
  5. Renders a stitched preview (top) + top-down world-coordinate radar
     (bottom) with team colours.

Usage:
    python veo_radar.py <input_2048x2048.mp4> <output.mp4> \
        [--ss HH:MM:SS] [--t SECONDS] \
        [--fit-ss HH:MM:SS] [--fit-t SECONDS]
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

# Repo-local imports
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from veo_calibration import VeoCalibration
from veo_panorama import build_remap, stitch_frame

sys.path.insert(0, str(HERE / "examples" / "soccer"))
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch  # noqa: E402
from sports.common.team import TeamClassifier  # noqa: E402
from sports.configs.soccer import SoccerPitchConfiguration  # noqa: E402

PARENT = HERE / "examples" / "soccer"
PLAYER_MODEL_PATH = PARENT / "data" / "football-player-detection.pt"

BALL_CLASS_ID = 0
GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3

# Default pitch dimensions are youth/junior (U13 Australian football is
# typically ~95-100m x 60m). Override with --pitch-length / --pitch-width.
DEFAULT_PITCH_LENGTH_M = 95.0
DEFAULT_PITCH_WIDTH_M = 60.0


def _make_config(length_m: float, width_m: float) -> SoccerPitchConfiguration:
    """Build a pitch config scaled to the actual ground dimensions.

    The supplied SoccerPitchConfiguration is in centimetres and proportional
    fields (penalty box, goal box) are absolute lengths, not ratios. For
    youth pitches those don't proportionally shrink the same way so we keep
    them at their adult-ish defaults; the player-dot positions will still be
    geometrically correct since we map metres to centimetres directly.
    """
    return SoccerPitchConfiguration(length=int(length_m * 100), width=int(width_m * 100))


# Module-level placeholder; overwritten in main() with the configured pitch.
CONFIG = SoccerPitchConfiguration()


def _split_lens_halves(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a 2048x2048 dual-lens frame into (left_half, right_half)
    sub-images of 2048x1024 each. Left = top half (rows 0..1023)."""
    h, w = frame.shape[:2]
    if (h, w) != (2048, 2048):
        raise ValueError(f"Expected 2048x2048 dual-lens source, got {h}x{w}")
    return frame[: h // 2], frame[h // 2 :]


def _make_rectify_maps(calibration: VeoCalibration, half_w: int = 2048, half_h: int = 1024):
    """Build cv2 rectification maps for each lens half.

    Returns a dict {lens: (map1, map2)} where (map1[y,x], map2[y,x]) is the
    *source-image* pixel coordinate that the rectified pixel (x, y) is
    sampled from. So this map directly converts rectified-image pixels back
    to raw-image pixels for any further calibration math.
    """
    maps = {}
    for lens, K_4k, dist_d in [
        ("left", calibration.intrinsic_left, calibration.distortion_left),
        ("right", calibration.intrinsic_right, calibration.distortion_right),
    ]:
        # Scale 4K intrinsics down to half-image (3840x2160 -> half_w x half_h).
        # This is approximate -- it ignores the shader's non-uniform vertical
        # resampling (top 19/45 dest <-> top 19/32 src) -- but the
        # rectification only needs to make the lens edges look approximately
        # rectilinear so that YOLO can recognise players there.
        sx = half_w / 3840.0
        sy = half_h / 2160.0
        K = K_4k.copy()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] *= sx
        K[1, 2] *= sy
        dist_vec = np.array([
            dist_d["k1"], dist_d["k2"], dist_d["p1"], dist_d["p2"],
            dist_d["k3"], dist_d["k4"], dist_d["k5"], dist_d["k6"],
        ], dtype=np.float64)
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist_vec, (half_w, half_h), alpha=0)
        m1, m2 = cv2.initUndistortRectifyMap(
            K, dist_vec, np.eye(3), new_K, (half_w, half_h), cv2.CV_32FC1
        )
        maps[lens] = (m1, m2)
    return maps


def _run_lens_detection(
    model: YOLO,
    half: np.ndarray,
    lens_y_offset: int,
    rectify_maps: Optional[tuple] = None,
) -> sv.Detections:
    """Run player detection on one lens half. Returns sv.Detections in
    *full source-frame* pixel coordinates.

    When `rectify_maps` is supplied (a (map1, map2) tuple from cv2's
    initUndistortRectifyMap), the lens half is first rectified for
    detection. The returned bounding boxes are then **converted back to
    raw-image pixel coordinates** using the same maps so downstream
    pixel-to-world math works on raw-pixel coords without needing to
    invert anything.
    """
    if rectify_maps is None:
        result = model(half, imgsz=1280, verbose=False)[0]
        det = sv.Detections.from_ultralytics(result)
        if len(det) == 0:
            return det
        boxes = det.xyxy.copy()
        boxes[:, 1] += lens_y_offset
        boxes[:, 3] += lens_y_offset
        det.xyxy = boxes
        return det

    # Rectified path
    map1, map2 = rectify_maps
    rectified = cv2.remap(half, map1, map2, cv2.INTER_LINEAR)
    result = model(rectified, imgsz=1280, verbose=False)[0]
    det = sv.Detections.from_ultralytics(result)
    if len(det) == 0:
        return det

    # Convert each bbox corner back to raw-half coordinates.
    # map1[y, x] = raw_x, map2[y, x] = raw_y for each rectified pixel (x, y).
    H, W = map1.shape
    boxes = det.xyxy.copy()
    new_boxes = np.empty_like(boxes)
    for i in range(boxes.shape[0]):
        x1, y1, x2, y2 = boxes[i]
        # Sample the four corners of the rectified bbox; clamp to map bounds.
        def sample(x, y):
            xi = int(np.clip(x, 0, W - 1))
            yi = int(np.clip(y, 0, H - 1))
            return float(map1[yi, xi]), float(map2[yi, xi])
        rx1, ry1 = sample(x1, y1)
        rx2, ry2 = sample(x2, y2)
        # Use the bottom edge from the rectified-bottom-corners since that's
        # what the world-projection cares about. Take min/max for the box
        # extent in raw coords.
        new_boxes[i, 0] = min(rx1, rx2)
        new_boxes[i, 1] = min(ry1, ry2)
        new_boxes[i, 2] = max(rx1, rx2)
        new_boxes[i, 3] = max(ry1, ry2)
    new_boxes[:, 1] += lens_y_offset
    new_boxes[:, 3] += lens_y_offset
    det.xyxy = new_boxes
    return det


def _bottom_center_pixel(det: sv.Detections, feet_offset_factor: float = 0.12) -> np.ndarray:
    """Return (N, 2) feet-anchor pixel of each box in source-frame coords.

    YOLO bounding boxes often clip at the shorts/knees rather than the actual
    feet (especially when the player is in motion). The feet are typically at
    `bbox_bottom + feet_offset_factor * bbox_height`. This systematic
    extrapolation avoids a multi-metre error on the projected world position
    when the model misses the lower legs.

    Set feet_offset_factor=0.0 to use the literal bbox bottom.
    """
    if len(det) == 0:
        return np.zeros((0, 2))
    cx = (det.xyxy[:, 0] + det.xyxy[:, 2]) / 2.0
    by = det.xyxy[:, 3]
    if feet_offset_factor != 0.0:
        bh = det.xyxy[:, 3] - det.xyxy[:, 1]
        by = by + feet_offset_factor * bh
    return np.stack([cx, by], axis=1)


def _project_to_world(
    det: sv.Detections, lens: str, calibration: VeoCalibration,
    feet_offset_factor: float = 0.12,
) -> np.ndarray:
    """Return (N, 3) world-space ground points for each detection's
    feet-anchor pixel. NaN where the projection is invalid (e.g. ray
    going upward, or bottom of box above the horizon)."""
    if len(det) == 0:
        return np.zeros((0, 3))
    bc = _bottom_center_pixel(det, feet_offset_factor=feet_offset_factor)
    return calibration.pixel_to_world_ground(bc, lens)


def _fuse_detections(
    left_det: sv.Detections,
    left_world: np.ndarray,
    right_det: sv.Detections,
    right_world: np.ndarray,
    dedup_radius_m: float = 1.5,
    pitch_bounds: Optional[tuple[float, float]] = None,
    pitch_buffer_m: float = 2.0,
) -> tuple[sv.Detections, np.ndarray, np.ndarray]:
    """Merge detections from both lenses, deduplicating those that are
    within `dedup_radius_m` metres of each other in world coords.

    pitch_bounds: optional (length_m, width_m). If supplied, candidates whose
        world (x, z) lands outside the pitch (with `pitch_buffer_m` slack)
        are rejected. This filters touchline subs and coaches.
    """
    # Build candidate lists with provenance
    candidates = []  # list of dicts per detection
    if len(left_det) > 0:
        for i in range(len(left_det)):
            candidates.append(
                {
                    "lens": "L",
                    "i": i,
                    "world": left_world[i],
                    "xyxy": left_det.xyxy[i],
                    "class_id": int(left_det.class_id[i]),
                    "confidence": float(left_det.confidence[i]) if left_det.confidence is not None else 1.0,
                }
            )
    if len(right_det) > 0:
        for i in range(len(right_det)):
            candidates.append(
                {
                    "lens": "R",
                    "i": i,
                    "world": right_world[i],
                    "xyxy": right_det.xyxy[i],
                    "class_id": int(right_det.class_id[i]),
                    "confidence": float(right_det.confidence[i]) if right_det.confidence is not None else 1.0,
                }
            )

    # Drop candidates with NaN world position (off-pitch / above-horizon)
    candidates = [c for c in candidates if not np.any(np.isnan(c["world"]))]

    # Drop candidates that project outside the pitch (touchline subs/coaches)
    if pitch_bounds is not None:
        L, W = pitch_bounds
        max_x = L / 2.0 + pitch_buffer_m
        max_z = W / 2.0 + pitch_buffer_m
        candidates = [
            c for c in candidates
            if abs(c["world"][0]) <= max_x and abs(c["world"][2]) <= max_z
        ]

    # Greedy dedup: prefer the higher-confidence candidate when two are within
    # the radius. We dedup regardless of class because the same player seen
    # by both lenses can be classified differently (e.g. one lens sees them
    # as PLAYER, the other as GOALKEEPER). Two detections within the radius
    # are physically the same person; the higher-confidence one wins.
    candidates.sort(key=lambda c: -c["confidence"])
    kept = []
    for c in candidates:
        is_dup = False
        for k in kept:
            d = np.linalg.norm(c["world"][[0, 2]] - k["world"][[0, 2]])
            if d < dedup_radius_m:
                is_dup = True
                break
        if not is_dup:
            kept.append(c)

    if not kept:
        return sv.Detections.empty(), np.zeros((0, 3)), np.array([], dtype="<U1")

    xyxy = np.array([c["xyxy"] for c in kept])
    class_id = np.array([c["class_id"] for c in kept])
    confidence = np.array([c["confidence"] for c in kept])
    world = np.array([c["world"] for c in kept])
    lens_mask = np.array([c["lens"] for c in kept], dtype="<U1")

    merged = sv.Detections(xyxy=xyxy, class_id=class_id, confidence=confidence)
    return merged, world, lens_mask


def _render_radar(
    world_points_xz: np.ndarray,
    team_ids: np.ndarray,
    calibration: VeoCalibration,
    track_ids: Optional[np.ndarray] = None,
    team_colours_bgr: Optional[dict] = None,
) -> np.ndarray:
    """Draw a top-down pitch with team-coloured dots at each player's world
    position.

    world_points_xz: (N, 3) world ground points (x, y=0, z).
    team_ids: (N,) ints in {0, 1, 2}.  0/1 are real teams; 2 is referee/other.
    team_colours_bgr: optional {0: (B,G,R), 1: (B,G,R)} computed from the
        fitting crops. When supplied, replaces the default pink/cyan palette.
    track_ids: (N,) optional int track ids; if supplied, drawn as labels.
    """
    pitch_metric = calibration.world_to_pitch_metric(world_points_xz)  # (N, 2) in m
    pitch_cm = pitch_metric * 100.0
    half_l = CONFIG.length / 2.0
    half_w = CONFIG.width / 2.0
    pitch_cm[:, 0] += half_l
    pitch_cm[:, 1] += half_w

    pitch = draw_pitch(config=CONFIG)
    # Default palette (used when colour computation didn't yield a result).
    DEFAULT_BGR = {0: (147, 20, 255), 1: (255, 191, 0), 2: (0, 215, 255)}
    palette_bgr = dict(DEFAULT_BGR)
    if team_colours_bgr:
        for k, v in team_colours_bgr.items():
            palette_bgr[k] = v

    for tid in (0, 1, 2):
        sel = team_ids == tid
        if not np.any(sel):
            continue
        b, g, r = palette_bgr.get(tid, DEFAULT_BGR[tid])
        pitch = draw_points_on_pitch(
            config=CONFIG,
            xy=pitch_cm[sel],
            face_color=sv.Color(r=int(r), g=int(g), b=int(b)),
            radius=20,
            pitch=pitch,
        )

    # Draw track id labels next to each dot.
    if track_ids is not None and len(track_ids) > 0:
        scale_x = pitch.shape[1] / CONFIG.length
        scale_y = pitch.shape[0] / CONFIG.width
        for i, tid in enumerate(track_ids):
            if tid is None or tid < 0:
                continue
            px = int(pitch_cm[i, 0] * scale_x) + 22
            py = int(pitch_cm[i, 1] * scale_y) + 6
            cv2.putText(
                pitch, str(int(tid)), (px, py),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
            )
    return pitch


def _ffprobe_video(src: str) -> tuple[int, int, float]:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "csv=p=0",
            src,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    w, h, fps = out.stdout.strip().split(",")
    n, d = fps.split("/")
    return int(w), int(h), float(n) / float(d)


def _open_decoder(src: str, ss: Optional[str], t: Optional[str]):
    cmd = ["ffmpeg", "-loglevel", "error"]
    if ss:
        cmd += ["-ss", ss]
    cmd += ["-i", src]
    if t:
        cmd += ["-t", t]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-vcodec", "rawvideo", "-an", "pipe:1"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE)


def _open_encoder(dst: str, w: int, h: int, fps: float):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps}",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        dst,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main(args):
    global CONFIG
    CONFIG = _make_config(args.pitch_length, args.pitch_width)
    print(
        f"Pitch: {args.pitch_length:.1f}m x {args.pitch_width:.1f}m "
        f"({CONFIG.length} x {CONFIG.width} cm)", flush=True
    )
    print("Loading models and calibration…", flush=True)
    calibration = VeoCalibration()
    player_model = YOLO(str(PLAYER_MODEL_PATH)).to(device=args.device)

    # Output canvas: stitched panorama on top, radar on bottom.
    # We reuse veo_panorama for the stitched preview only (analysis is
    # already done in world coords).
    PANO_W, PANO_H = 1920, 720  # narrower vertical for the preview band
    print(f"Building stitch LUT for preview ({PANO_W}x{PANO_H})…", flush=True)
    lm, rm, bl = build_remap(PANO_W, PANO_H)

    sw, sh, fps = _ffprobe_video(args.source)
    print(f"Source: {sw}x{sh} @ {fps:.3f} fps", flush=True)

    OUT_W, OUT_H = 1920, 1500  # 720 panorama + 780 radar canvas
    decoder = _open_decoder(args.source, args.ss, args.t)
    encoder = _open_encoder(args.target, OUT_W, OUT_H, fps)

    # Build rectification maps once if requested. We do this before fitting
    # the team classifier so the fit pass also benefits.
    if args.rectify:
        print("Building lens rectification maps…", flush=True)
        rectify_maps = _make_rectify_maps(calibration)
    else:
        rectify_maps = None

    # Build the team classifier on a stride-pass: collect crops by running
    # detection on every Nth frame across the fit window. The fit window can
    # be wider than the render window (default: same as render); a wider
    # window gives the clusterer more variety so the two team kits separate
    # cleanly.
    if not args.skip_team_classifier:
        fit_ss = args.fit_ss or args.ss
        fit_t = args.fit_t or args.t
        team_classifier, team_colours = _load_or_fit_team_classifier(
            source=args.source,
            fit_ss=fit_ss,
            fit_t=fit_t,
            stride=args.stride,
            device=args.device,
            player_model=player_model,
            cache_dir=HERE / ".cache",
            no_cache=args.no_cache,
            rectify_maps=rectify_maps,
        )
    else:
        team_classifier = None
        team_colours = {}

    print("Second pass: per-frame detection + tracking + projection…", flush=True)

    # Tracker keeps detections only after `minimum_consecutive_frames` matches:
    # this is the primary anti-flicker mechanism. Tracks live for `lost_track_buffer`
    # frames after going missing so brief occlusions don't reset IDs.
    tracker = sv.ByteTrack(
        minimum_consecutive_frames=3,
        lost_track_buffer=int(fps * 1.5),  # 1.5 seconds of grace
    )

    # Per-tracker rolling-history for class/team stabilisation, plus a
    # persistent tracks dict for object persistence on the radar. Each entry:
    #   tracks[tid] = {
    #       'world_xz': np.array([x, z]),       # EMA-smoothed world position
    #       'class_id': int,                     # majority-vote class
    #       'team_id': int,                      # majority-vote team
    #       'class_history': list[int],
    #       'team_history': list[int],
    #       'last_seen': int,                    # frame_count of last detection
    #   }
    HISTORY = 15  # frames over which class/team votes are tallied
    PERSIST_FRAMES = int(fps * 0.5)  # keep showing a track for 0.5s after last seen
    FEET_OFFSET = args.feet_offset_factor
    tracks: dict[int, dict] = {}

    pitch_bounds = (args.pitch_length, args.pitch_width)

    frame_size = sw * sh * 3
    frame_count = 0
    t0 = time.time()
    while True:
        buf = decoder.stdout.read(frame_size)
        if len(buf) < frame_size:
            break
        frame = np.frombuffer(buf, dtype=np.uint8).reshape((sh, sw, 3))

        # Detect on each lens (optionally rectified for the model)
        left_half, right_half = _split_lens_halves(frame)
        left_det = _run_lens_detection(
            player_model, left_half, lens_y_offset=0,
            rectify_maps=rectify_maps["left"] if rectify_maps else None,
        )
        right_det = _run_lens_detection(
            player_model, right_half, lens_y_offset=1024,
            rectify_maps=rectify_maps["right"] if rectify_maps else None,
        )

        # Filter by confidence threshold
        if args.detection_threshold > 0 and len(left_det) > 0:
            left_det = left_det[left_det.confidence >= args.detection_threshold]
        if args.detection_threshold > 0 and len(right_det) > 0:
            right_det = right_det[right_det.confidence >= args.detection_threshold]

        # Project each detection to world coords (using feet-anchor pixel)
        left_world = _project_to_world(left_det, "left", calibration, FEET_OFFSET)
        right_world = _project_to_world(right_det, "right", calibration, FEET_OFFSET)

        # Fuse + dedup. Pitch-bounds gating drops touchline subs.
        merged, _world_dropped, _lens_dropped = _fuse_detections(
            left_det, left_world, right_det, right_world,
            pitch_bounds=pitch_bounds,
        )

        # Track in pixel space. ByteTrack returns a possibly-filtered
        # Detections with tracker_id populated. We then re-project the kept
        # boxes' bottom-centres to world coords so `world` is naturally
        # aligned with the kept rows.
        merged = tracker.update_with_detections(merged)
        if len(merged) > 0:
            bc = _bottom_center_pixel(merged, feet_offset_factor=FEET_OFFSET)
            # Each box came from one of the lenses; use the same y-split rule
            # we used at detection time: if y is in the top half, it was the
            # left lens's box (lens_y_offset=0), else right (1024).
            world = np.zeros((len(merged), 3))
            for i in range(len(merged)):
                y = bc[i, 1]
                if y < 1024:
                    pt = calibration.pixel_to_world_ground(bc[i:i+1], "left")[0]
                else:
                    pt = calibration.pixel_to_world_ground(bc[i:i+1], "right")[0]
                world[i] = pt
            # Drop any whose re-projection now lands outside pitch (edge case).
            valid = ~np.any(np.isnan(world), axis=1)
            if pitch_bounds is not None:
                L, W = pitch_bounds
                valid &= (np.abs(world[:, 0]) <= L / 2 + 2.0)
                valid &= (np.abs(world[:, 2]) <= W / 2 + 2.0)
            if not np.all(valid):
                merged = merged[valid]
                world = world[valid]
        else:
            world = np.zeros((0, 3))

        # Per-frame team classification on every player AND goalkeeper.
        # (The YOLO model often confuses player with goalkeeper, especially
        # at youth level. Both classes belong to a team, so we classify
        # team for both. Only the referee class stays as "team 2 / other".)
        if team_classifier is not None and len(merged) > 0:
            teamable_mask = (
                (merged.class_id == PLAYER_CLASS_ID) |
                (merged.class_id == GOALKEEPER_CLASS_ID)
            )
            teamable_idx = np.where(teamable_mask)[0]
            if len(teamable_idx) > 0:
                player_crops = []
                for i in teamable_idx:
                    x1, y1, x2, y2 = merged.xyxy[i].astype(int)
                    crop = frame[max(y1, 0): max(y2, 0), max(x1, 0): max(x2, 0)]
                    if crop.size == 0:
                        crop = np.zeros((4, 4, 3), dtype=np.uint8)
                    player_crops.append(crop)
                team_ids_players = team_classifier.predict(player_crops)
            else:
                team_ids_players = np.array([], dtype=int)
            frame_team_ids = np.full(len(merged), 2, dtype=int)  # default = referee/other
            frame_team_ids[teamable_idx] = team_ids_players
        else:
            frame_team_ids = np.full(len(merged), 0, dtype=int)

        # Update the persistent tracks dict for tracks seen this frame.
        # Smoothing strategy:
        #  - keep last POS_HISTORY raw measurements per track
        #  - compute predicted next pos = last_smoothed + median_velocity
        #  - clamp how far the smoothed position can move per frame
        #    to MAX_STEP_M (15 m/s × frame_time, very generous for footballers)
        #  - reject measurements that disagree with the prediction by more
        #    than OUTLIER_THRESHOLD_M (treat as noise; don't update history)
        POS_HISTORY = 8         # ~0.27s at 30fps
        MAX_STEP_M = 15.0 / fps  # cap per-frame smoothed displacement
        OUTLIER_THRESHOLD_M = 5.0  # measurement-vs-prediction disagreement that flags an outlier
        if merged.tracker_id is not None and len(merged) > 0:
            for i, tid in enumerate(merged.tracker_id):
                if tid is None or tid < 0:
                    continue
                tid = int(tid)
                new_xz = np.array([world[i, 0], world[i, 2]], dtype=np.float64)
                t = tracks.get(tid)
                if t is None:
                    t = {
                        "world_xz": new_xz,
                        "raw_history": [new_xz.copy()],
                        "class_id": int(merged.class_id[i]),
                        "team_id": int(frame_team_ids[i]),
                        "class_history": [int(merged.class_id[i])],
                        "team_history": [int(frame_team_ids[i])],
                        "last_seen": frame_count,
                    }
                    tracks[tid] = t
                else:
                    # Predict where the track should be, using median velocity
                    # over the recent history. Falls back to "no movement"
                    # when history is too short.
                    raw = t["raw_history"]
                    if len(raw) >= 3:
                        # frame-to-frame deltas; median is robust to one-off jumps
                        deltas = np.array([raw[k] - raw[k - 1] for k in range(1, len(raw))])
                        velocity = np.median(deltas, axis=0)
                    else:
                        velocity = np.zeros(2)
                    predicted = t["world_xz"] + velocity

                    # Outlier detection: if the new measurement disagrees
                    # with the prediction by more than the threshold, don't
                    # let it pull the smoothed position. Still record it in
                    # raw_history so a sustained move eventually wins.
                    disagreement = np.linalg.norm(new_xz - predicted)
                    if disagreement > OUTLIER_THRESHOLD_M:
                        # Reject: keep predicted position, no measurement update
                        target = predicted
                    else:
                        # Accept: average prediction with measurement, weighted
                        # by inverse disagreement. Clamp displacement.
                        weight = 0.5  # equal weight when measurement is plausible
                        target = (1.0 - weight) * predicted + weight * new_xz

                    # Clamp displacement to MAX_STEP_M
                    step = target - t["world_xz"]
                    step_norm = np.linalg.norm(step)
                    if step_norm > MAX_STEP_M:
                        step = step * (MAX_STEP_M / step_norm)
                    t["world_xz"] = t["world_xz"] + step

                    # Update raw history (always, so velocity estimation
                    # learns about even sudden actual movement after a few frames)
                    raw.append(new_xz.copy())
                    if len(raw) > POS_HISTORY:
                        raw.pop(0)

                    t["class_history"].append(int(merged.class_id[i]))
                    t["team_history"].append(int(frame_team_ids[i]))
                    if len(t["class_history"]) > HISTORY:
                        t["class_history"].pop(0)
                        t["team_history"].pop(0)
                    t["class_id"] = max(set(t["class_history"]), key=t["class_history"].count)
                    t["team_id"] = max(set(t["team_history"]), key=t["team_history"].count)
                    t["last_seen"] = frame_count

        # Garbage-collect stale tracks (haven't been seen for a long time)
        # and pick the live ones to render.
        live_tids: list[int] = []
        for tid, t in list(tracks.items()):
            if frame_count - t["last_seen"] > PERSIST_FRAMES * 6:
                # ~3 seconds with no detection -> drop entirely
                del tracks[tid]
            elif frame_count - t["last_seen"] <= PERSIST_FRAMES:
                live_tids.append(tid)

        # Render
        pano = stitch_frame(frame, lm, rm, bl)

        if live_tids:
            world_xyz = np.zeros((len(live_tids), 3))
            team_arr = np.zeros(len(live_tids), dtype=int)
            track_arr = np.array(live_tids, dtype=int)
            for i, tid in enumerate(live_tids):
                t = tracks[tid]
                world_xyz[i, 0] = t["world_xz"][0]
                world_xyz[i, 2] = t["world_xz"][1]
                team_arr[i] = t["team_id"]
            radar = _render_radar(
                world_xyz, team_arr, calibration,
                track_ids=track_arr, team_colours_bgr=team_colours,
            )
        else:
            radar = draw_pitch(config=CONFIG)
        # Resize radar to fit the bottom band
        radar_resized = cv2.resize(radar, (OUT_W, OUT_H - PANO_H))

        canvas = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
        canvas[:PANO_H] = pano
        canvas[PANO_H:] = radar_resized
        encoder.stdin.write(canvas.tobytes())

        frame_count += 1
        if frame_count % 30 == 0:
            dt = time.time() - t0
            print(f"  frame {frame_count}  ({frame_count/dt:.1f} fps)", end="\r", flush=True)

    decoder.stdout.close()
    encoder.stdin.close()
    decoder.wait()
    encoder.wait()
    print(f"\nWrote {args.target} ({frame_count} frames)")


def _collect_team_crops(src, ss, t, stride, model, rectify_maps=None):
    """Run a stride-skip pass to collect player crops for team classifier
    fitting. Uses lens halves so the crop quality is the same as analysis."""
    sw, sh, fps = _ffprobe_video(src)
    decoder = _open_decoder(src, ss, t)
    frame_size = sw * sh * 3
    crops = []
    i = 0
    while True:
        buf = decoder.stdout.read(frame_size)
        if len(buf) < frame_size:
            break
        if i % stride != 0:
            i += 1
            continue
        frame = np.frombuffer(buf, dtype=np.uint8).reshape((sh, sw, 3))
        left_half, right_half = _split_lens_halves(frame)
        for lens_name, half in (("left", left_half), ("right", right_half)):
            if rectify_maps is not None:
                m1, m2 = rectify_maps[lens_name]
                detect_image = cv2.remap(half, m1, m2, cv2.INTER_LINEAR)
            else:
                detect_image = half
            r = model(detect_image, imgsz=1280, verbose=False)[0]
            d = sv.Detections.from_ultralytics(r)
            if len(d) == 0:
                continue
            players = d[d.class_id == PLAYER_CLASS_ID]
            for box in players.xyxy:
                x1, y1, x2, y2 = box.astype(int)
                # Crop from the same image we detected on (rectified or raw).
                crop = detect_image[max(y1, 0): max(y2, 0), max(x1, 0): max(x2, 0)]
                if crop.size > 0:
                    crops.append(crop)
        i += 1
    decoder.stdout.close()
    decoder.wait()
    return crops


def _crop_dominant_colour(crop: np.ndarray) -> Optional[np.ndarray]:
    """Estimate the dominant *jersey* colour of a single player crop.

    Strategy:
      - Sample only the chest band (vertical 30%-60%, horizontal 25%-75%)
        which is mostly jersey, not grass / face / legs.
      - Convert to HSV and mask out: low-saturation (grey/white/black skin
        and grass-blur), very dark (shadow), and grass hues.
      - Return the median (H, S, V) of remaining pixels, converted back to
        BGR. Returns None if too few pixels survive.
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
    return bgr  # uint8 BGR


def _compute_team_colours(
    crops: list, classifier: TeamClassifier
) -> dict[int, tuple[int, int, int]]:
    """Compute one BGR colour per team cluster.

    Predicts cluster (0/1) for each crop via the classifier, then medians
    each cluster's per-crop dominant colour.
    """
    if len(crops) == 0:
        return {}
    cluster_ids = classifier.predict(crops)
    per_team_colours: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for crop, cid in zip(crops, cluster_ids):
        c = _crop_dominant_colour(crop)
        if c is None:
            continue
        per_team_colours.setdefault(int(cid), []).append(c)
    out = {}
    for tid, cs in per_team_colours.items():
        if not cs:
            continue
        arr = np.array(cs)  # (N, 3) BGR
        med = np.median(arr, axis=0).astype(np.uint8)
        out[tid] = tuple(int(v) for v in med)
    return out


def _load_or_fit_team_classifier(
    source: str,
    fit_ss: Optional[str],
    fit_t: Optional[str],
    stride: int,
    device: str,
    player_model: YOLO,
    cache_dir: pathlib.Path,
    no_cache: bool,
    rectify_maps=None,
) -> tuple[Optional[TeamClassifier], dict[int, tuple[int, int, int]]]:
    """Load a fitted TeamClassifier (and cluster-colour palette) from cache,
    or fit one and cache it.

    Cache holds (classifier, team_colours) where team_colours is
    {cluster_id: (B, G, R)}. Returns the same tuple to the caller.
    """
    src_mtime = os.path.getmtime(source)
    key_blob = f"{os.path.abspath(source)}|{src_mtime}|{fit_ss}|{fit_t}|{stride}".encode()
    key = hashlib.sha1(key_blob).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"team_classifier_{key}.pkl"

    if cache_path.exists() and not no_cache:
        print(f"Loading cached team classifier from {cache_path.name}…", flush=True)
        try:
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            # Backwards-compat: older cache files stored only the classifier.
            if isinstance(cached, tuple) and len(cached) == 2:
                return cached
            return cached, {}
        except Exception as e:
            print(f"  Cache load failed ({e}); refitting.")

    print(f"Collecting team-classifier crops (window: ss={fit_ss}, t={fit_t}, stride={stride})…", flush=True)
    crops = _collect_team_crops(source, fit_ss, fit_t, stride, player_model, rectify_maps=rectify_maps)
    print(f"  Collected {len(crops)} crops, fitting team classifier…", flush=True)
    if len(crops) == 0:
        print("  No crops collected -- team classification disabled")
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
            print(f"  Cached classifier+colours to {cache_path.name}")
        except Exception as e:
            print(f"  Cache write failed: {e}")
    return classifier, team_colours


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input 2048x2048 Veo dual-lens mp4")
    parser.add_argument("target", help="Output mp4 with stitched preview + world-coord radar")
    parser.add_argument("--device", default="mps", help="Torch device (mps, cuda, cpu)")
    parser.add_argument("--ss", default=None, help="Render start time HH:MM:SS")
    parser.add_argument("--t", default=None, help="Render duration in seconds")
    parser.add_argument("--fit-ss", default=None, help="Team-classifier fit start time HH:MM:SS (defaults to --ss)")
    parser.add_argument("--fit-t", default=None, help="Team-classifier fit duration in seconds (defaults to --t)")
    parser.add_argument("--stride", type=int, default=60, help="Frame stride for fit pass (lower = more crops, slower)")
    parser.add_argument("--skip-team-classifier", action="store_true", help="Skip team classification (uses single colour)")
    parser.add_argument("--no-cache", action="store_true", help="Do not read or write the team-classifier cache")
    parser.add_argument("--pitch-length", type=float, default=DEFAULT_PITCH_LENGTH_M, help="Pitch length in metres (default 95)")
    parser.add_argument("--pitch-width", type=float, default=DEFAULT_PITCH_WIDTH_M, help="Pitch width in metres (default 60)")
    parser.add_argument("--detection-threshold", type=float, default=0.45, help="Min YOLO confidence to keep a detection (default 0.45)")
    parser.add_argument("--rectify", action="store_true", help="Run YOLO on rectified (lens-corrected) halves; bbox coords are mapped back to raw pixels for world projection.")
    parser.add_argument("--feet-offset-factor", type=float, default=0.12, help="Extrapolate bbox bottom toward feet by this fraction of bbox height (default 0.12). YOLO often clips at shorts/knees; this corrects the systematic bias before world projection.")
    args = parser.parse_args()
    main(args)
