"""Replicate Veo's panorama stitching pipeline offline.

Ports the fragment shader at veo-shader/fragment.glsl (verbatim logic) plus the
calibrated uniforms at veo-shader/uniforms.json into a numpy/OpenCV pipeline.

The shader runs per output pixel; we precompute a (map_x, map_y) lookup once per
output resolution and then apply cv2.remap to each frame.
"""
from __future__ import annotations

import json
import pathlib
import numpy as np
import cv2

SHADER_DIR = pathlib.Path(__file__).parent / "veo-shader"


def _load_uniforms() -> dict:
    return json.loads((SHADER_DIR / "uniforms.json").read_text())


def _colmajor_to_np(values: list[float], rows: int, cols: int) -> np.ndarray:
    """GLSL stores matrices in column-major order. Reshape to numpy row-major."""
    a = np.array(values, dtype=np.float64).reshape(cols, rows).T
    return a


def _distort(xy: np.ndarray, intrinsic: np.ndarray, dist: dict) -> np.ndarray:
    """Apply the rational radial + tangential distortion model from the shader.

    xy: (N, 2) ideal normalised image-plane coordinates (camspace_dir.xy / .z).
    Returns (N, 2) pixel coordinates in the intrinsic's image space (here 4K).
    """
    x = xy[:, 0]
    y = xy[:, 1]
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2

    num = 1.0 + dist["k1"] * r2 + dist["k2"] * r4 + dist["k3"] * r6
    den = 1.0 + dist["k4"] * r2 + dist["k5"] * r4 + dist["k6"] * r6
    radial = num / den

    tx = dist["p2"] * (r2 + 2.0 * x * x) + 2.0 * dist["p1"] * x * y
    ty = dist["p1"] * (r2 + 2.0 * y * y) + 2.0 * dist["p2"] * x * y

    distorted = np.stack([x * radial + tx, y * radial + ty, np.ones_like(x)], axis=1)
    # intrinsic is a 3x3 matrix. coord = intrinsic @ distorted.T -> 3xN
    coord = (intrinsic @ distorted.T).T
    return coord[:, :2]  # x, y in 4K pixel space


def _get_uv(camspace_dir_xy_z: np.ndarray, intrinsic: np.ndarray, dist: dict) -> np.ndarray:
    """Replicates the shader's getUV(): perspective-divide, distort, normalise to [0,1].

    camspace_dir_xy_z: (N, 3) camera-space ray (pre divide). Last column is z.
    Returns (N, 2) UV in the lens's own [0,1] space, mapped against the 4K
    intrinsic frame.
    """
    z = camspace_dir_xy_z[:, 2:3]
    xy_over_z = camspace_dir_xy_z[:, :2] / z
    coord = _distort(xy_over_z, intrinsic, dist)
    # Intrinsics calibrated for 3840x2160 (per shader comment "1920*2 x 1080*2")
    coord[:, 0] /= 1920.0 * 2.0
    coord[:, 1] /= 1080.0 * 2.0
    return coord


def _get_image_uv(uv: np.ndarray, is_left: bool) -> np.ndarray:
    """Replicates the shader's getImage() input remap: vertical resampling +
    placement into the 2048x2048 dual-lens layout.

    uv: (N, 2) lens-frame UV in [0,1].
    is_left: True for top half, False for bottom half.
    Returns (N, 2) UV in the source 2048x2048 texture, with NaN where out of
    bounds (caller must mask).
    """
    out = uv.copy()
    top_dest_ratio = 19.0 / 45.0
    top_src_ratio = 19.0 / 32.0
    bot_dest_ratio = 1.0 - top_dest_ratio
    bot_src_ratio = 1.0 - top_src_ratio

    y = uv[:, 1]
    new_y = np.where(
        y < top_dest_ratio,
        y / top_dest_ratio * top_src_ratio,
        (y - top_dest_ratio) / bot_dest_ratio * bot_src_ratio + top_src_ratio,
    )
    out[:, 1] = new_y

    # Out of bounds in the dewarped lens frame -> mark NaN
    invalid = (out[:, 0] < 0.0) | (out[:, 0] > 1.0) | (out[:, 1] < 0.0) | (out[:, 1] > 1.0)

    # Place into stacked layout: each lens occupies half the height
    out[:, 1] = out[:, 1] * 0.5
    if not is_left:
        out[:, 1] = out[:, 1] + 0.5

    out[invalid] = np.nan
    return out


def build_remap(
    out_width: int,
    out_height: int,
    src_width: int = 2048,
    src_height: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute the remap LUTs for a given panorama output size.

    Returns (map_x_left, map_y_left, blend) and (map_x_right, map_y_right) as a
    single fused pair: we collapse the two-sample blend into a single sampling
    pass per side and combine results with the blend weight.

    Returned tuple: (left_map_xy, right_map_xy, blend) where each *_map_xy is
    a (H, W, 2) float32 array suitable for cv2.remap.
    """
    u = _load_uniforms()

    intr_left = _colmajor_to_np(u["intrinsic_left_colmajor"], 3, 3)
    intr_right = _colmajor_to_np(u["intrinsic_right_colmajor"], 3, 3)
    dist_left = u["distortion_left"]
    dist_right = u["distortion_right"]
    cam2world = _colmajor_to_np(u["camera2world_colmajor"], 4, 4)
    cam2pres = _colmajor_to_np(u["camera2presentation_colmajor"], 4, 4)
    lens_left2cam = _colmajor_to_np(u["lens_left2camera_colmajor"], 4, 4)
    lens_right2cam = _colmajor_to_np(u["lens_right2camera_colmajor"], 4, 4)
    va = u["view_angles_radians"]

    # Sample at pixel centers, normalised to [0,1] with origin top-left.
    # GLSL textures use bottom-left origin, but v_texcoord here comes from a
    # full-screen quad and we don't know which convention the vertex shader
    # used. The reference panorama orients the pitch with sky-up, so we'll use
    # GL convention (uv.y=0 at the bottom) and verify against the screenshot.
    px = (np.arange(out_width, dtype=np.float64) + 0.5) / out_width
    py = (np.arange(out_height, dtype=np.float64) + 0.5) / out_height
    # py inverted because GL UV origin is bottom-left while image-pixel origin
    # is top-left in our output buffer.
    py = py[::-1]

    uu, vv = np.meshgrid(px, py)  # both (H, W)
    uv_flat = np.stack([uu.ravel(), vv.ravel()], axis=1)  # (N, 2)

    lon = uv_flat[:, 0] * (va["va_right"] - va["va_left"]) + va["va_left"]
    lat = uv_flat[:, 1] * (va["va_top"] - va["va_bottom"]) + va["va_bottom"]

    # Direction vector: rotMatY(lon) * rotMatX(lat) * (0,0,1,0)
    cl, sl = np.cos(lon), np.sin(lon)
    ca, sa = np.cos(lat), np.sin(lat)
    # rotMatX(lat) * (0,0,1,0) = (0, sin(lat), cos(lat), 0)
    # rotMatY(lon) * that = (cos(lon)*0 + sin(lon)*cos(lat), sin(lat), -sin(lon)*0 + cos(lon)*cos(lat), 0)
    # Wait — the GLSL rotMatY in the shader is actually unusual. Let me re-derive
    # using the column-major shader convention.
    # GLSL rotMatY = mat4(ccc,0,-sss,0,  0,1,0,0,  sss,0,ccc,0,  0,0,0,1)
    # The mat4 constructor is column-major, so column 0 = (ccc, 0, -sss, 0).
    # When applied as rotMatY(lon) * v, this is M @ v with M's COLUMNS as listed.
    # M = [[ccc, 0, sss, 0],
    #      [0, 1, 0, 0],
    #      [-sss, 0, ccc, 0],
    #      [0, 0, 0, 1]]
    # rotMatX = mat4(1,0,0,0,  0,ccc,sss,0,  0,-sss,ccc,0,  0,0,0,1)
    # M = [[1,0,0,0],
    #      [0,ccc,-sss,0],
    #      [0,sss,ccc,0],
    #      [0,0,0,1]]
    # rotMatX @ (0,0,1,0).T = (0, -sss_lat, ccc_lat, 0)
    # => after rotMatY: (ccc_lon*0 + sss_lon*ccc_lat, -sss_lat, -sss_lon*0 + ccc_lon*ccc_lat, 0)
    #                 = (sin(lon)*cos(lat), -sin(lat), cos(lon)*cos(lat), 0)
    pres_dir = np.stack(
        [sl * ca, -sa, cl * ca, np.zeros_like(sl)], axis=1
    )  # (N, 4) "presentation-space" direction

    # cam2pres @ pres_dir, then cam2world @ that. Both with .w = 0 (direction).
    world_dir = (cam2world @ cam2pres @ pres_dir.T).T  # (N, 4)

    # World-space camera position
    cam_pos_world = (cam2world @ np.array([0, 0, 0, 1.0])).reshape(1, 4)  # (1, 4)

    # Plane-intersect (y=0, the pitch). The shader's convention: positive
    # world-space y points toward the pitch from the camera (camera y is
    # negative in cam_pos_world). A ray with dir.y > 0 points toward the
    # ground; the shader's `up_down = (sign(dir.y) + 1)/2 == 1` then uses
    # the plane intersection t = -cam_y/dir.y. Sky-bound rays (dir.y < 0)
    # use the projection bubble.
    yhat = world_dir[:, 1]
    y_cam = cam_pos_world[0, 1]
    hits_ground = yhat > 0  # matches shader's up_down == 1
    t_ground = -y_cam / np.where(np.abs(yhat) < 1e-9, 1e-9, yhat)
    PROJECTION_BUBBLE_RADIUS = 1000.0
    t = np.where(hits_ground, t_ground, PROJECTION_BUBBLE_RADIUS)
    proj_dir = world_dir * t[:, None]
    proj_target = cam_pos_world + proj_dir
    proj_target[:, 3] = 1.0

    # Blend bubble logic (only used for the side-blend weight)
    inv_c2w_pres = np.linalg.inv(cam2world @ cam2pres)
    blend_target = (inv_c2w_pres @ proj_dir.T).T  # (N, 4)
    blend_target[:, 3] = 1.0

    BLEND_BUBBLE_RADIUS = 20.0
    BLEND_DISTANCE = 0.3
    pd_len = np.linalg.norm(proj_dir[:, :3], axis=1)
    use_bubble = (pd_len > BLEND_BUBBLE_RADIUS) | (proj_dir[:, 1] < 0)
    bt_len = np.linalg.norm(blend_target[:, :3], axis=1)
    bt_len = np.where(bt_len < 1e-9, 1e-9, bt_len)
    blend_target_scaled = blend_target.copy()
    scale = BLEND_BUBBLE_RADIUS / bt_len
    blend_target_scaled[:, :3] = blend_target[:, :3] * scale[:, None]
    blend_target_final = np.where(
        use_bubble[:, None], blend_target_scaled, blend_target
    )
    blend = np.clip(blend_target_final[:, 0] / BLEND_DISTANCE + 0.5, 0.0, 1.0)

    # Lens world positions
    lens_left_world = (cam2world @ lens_left2cam @ np.array([0, 0, 0, 1.0])).reshape(1, 4)
    lens_right_world = (cam2world @ lens_right2cam @ np.array([0, 0, 0, 1.0])).reshape(1, 4)

    # World-space rays from each lens to the projection target
    dir_left_world = proj_target - lens_left_world  # (N, 4)
    dir_right_world = proj_target - lens_right_world

    # Transform to each lens's camera frame: inverse(cam2world @ lens?2cam) @ dir
    inv_world2lens_left = np.linalg.inv(cam2world @ lens_left2cam)
    inv_world2lens_right = np.linalg.inv(cam2world @ lens_right2cam)
    cam_left = (inv_world2lens_left @ dir_left_world.T).T  # (N, 4)
    cam_right = (inv_world2lens_right @ dir_right_world.T).T

    # Project through the (intrinsic + distortion) and return UV in lens's frame.
    eps = 1e-9

    def _distort_and_normalise(camspace_dir_4: np.ndarray, intrinsic: np.ndarray, dist: dict) -> np.ndarray:
        z = camspace_dir_4[:, 2:3]
        z = np.where(np.abs(z) < eps, eps, z)
        x = camspace_dir_4[:, 0:1] / z
        y = camspace_dir_4[:, 1:2] / z
        x = x.ravel()
        y = y.ravel()
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        radial = (1.0 + dist["k1"] * r2 + dist["k2"] * r4 + dist["k3"] * r6) / (
            1.0 + dist["k4"] * r2 + dist["k5"] * r4 + dist["k6"] * r6
        )
        tx = dist["p2"] * (r2 + 2.0 * x * x) + 2.0 * dist["p1"] * x * y
        ty = dist["p1"] * (r2 + 2.0 * y * y) + 2.0 * dist["p2"] * x * y
        xd = x * radial + tx
        yd = y * radial + ty
        ones = np.ones_like(xd)
        pre = np.stack([xd, yd, ones], axis=1)  # (N, 3)
        coord = (intrinsic @ pre.T).T  # (N, 3)
        # Normalise to [0,1] in 4K
        coord[:, 0] /= 1920.0 * 2.0
        coord[:, 1] /= 1080.0 * 2.0
        # Mask points that were behind the camera
        behind = camspace_dir_4[:, 2] <= 0
        coord[behind] = np.nan
        return coord[:, :2]

    left_uv = _distort_and_normalise(cam_left, intr_left, dist_left)
    right_uv = _distort_and_normalise(cam_right, intr_right, dist_right)

    # Apply the getImage() vertical remap + half-stack placement
    left_src_uv = _get_image_uv(left_uv, is_left=True)
    right_src_uv = _get_image_uv(right_uv, is_left=False)

    # Convert UV in [0,1] to pixel indices in src texture.
    # GL UVs are bottom-left origin; OpenCV image origin is top-left.
    # cv2.remap expects pixel coords in image space. We flip y.
    def _uv_to_xy(uv_arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(uv_arr)
        out[:, 0] = uv_arr[:, 0] * src_width
        out[:, 1] = uv_arr[:, 1] * src_height
        return out

    left_xy_pix = _uv_to_xy(left_src_uv).astype(np.float32)
    right_xy_pix = _uv_to_xy(right_src_uv).astype(np.float32)

    # Reshape to (H, W, 2)
    left_map = left_xy_pix.reshape(out_height, out_width, 2)
    right_map = right_xy_pix.reshape(out_height, out_width, 2)
    blend_map = blend.reshape(out_height, out_width).astype(np.float32)

    return left_map, right_map, blend_map


def stitch_frame(frame_2048x2048: np.ndarray, left_map: np.ndarray, right_map: np.ndarray, blend: np.ndarray) -> np.ndarray:
    """Apply the precomputed remap to one source frame and blend.

    frame_2048x2048: BGR uint8 image, source layout (top half = left lens, bottom = right).
    left_map, right_map: (H, W, 2) float32 sampling coords for cv2.remap.
    blend: (H, W) float32, the blend weight per output pixel (0=all left, 1=all right).
    Returns: (H, W, 3) BGR uint8 panorama.
    """
    # cv2.remap with a NaN coord returns whatever - we clamp by checking validity.
    # We split the (x,y) maps and pre-clean NaNs:
    left_x = np.where(np.isnan(left_map[..., 0]), -1.0, left_map[..., 0]).astype(np.float32)
    left_y = np.where(np.isnan(left_map[..., 1]), -1.0, left_map[..., 1]).astype(np.float32)
    right_x = np.where(np.isnan(right_map[..., 0]), -1.0, right_map[..., 0]).astype(np.float32)
    right_y = np.where(np.isnan(right_map[..., 1]), -1.0, right_map[..., 1]).astype(np.float32)

    left_sample = cv2.remap(
        frame_2048x2048, left_x, left_y, interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    right_sample = cv2.remap(
        frame_2048x2048, right_x, right_y, interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )

    b = blend[..., None]
    out = left_sample.astype(np.float32) * (1.0 - b) + right_sample.astype(np.float32) * b
    return np.clip(out, 0, 255).astype(np.uint8)


def stitch_video(src: str, dst: str, width: int, height: int, ss: str | None = None, t: str | None = None) -> None:
    """Stitch a Veo dual-lens mp4 to a flat panorama mp4.

    Streams via ffmpeg both ways to avoid temp files.
    """
    import subprocess

    print(f"Building remap LUTs for {width}x{height}…", flush=True)
    lm, rm, bl = build_remap(width, height)

    # Start ffmpeg as decoder writing raw BGR24 to stdout.
    in_cmd = ["ffmpeg", "-loglevel", "error"]
    if ss is not None:
        in_cmd += ["-ss", ss]
    in_cmd += ["-i", src]
    if t is not None:
        in_cmd += ["-t", t]
    in_cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-vcodec", "rawvideo", "-an", "pipe:1"]

    # Probe source frame size; we expect 2048x2048
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate",
         "-of", "csv=p=0", src],
        check=True, capture_output=True, text=True,
    )
    sw_str, sh_str, fps_str = probe.stdout.strip().split(",")
    sw, sh = int(sw_str), int(sh_str)
    if (sw, sh) != (2048, 2048):
        print(f"Warning: source is {sw}x{sh}, expected 2048x2048; remap was built for the latter.")
    num, den = fps_str.split("/")
    fps = float(num) / float(den)
    print(f"Source: {sw}x{sh} @ {fps:.3f} fps", flush=True)

    out_cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", f"{fps}", "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", dst,
    ]

    decoder = subprocess.Popen(in_cmd, stdout=subprocess.PIPE)
    encoder = subprocess.Popen(out_cmd, stdin=subprocess.PIPE)

    frame_size = sw * sh * 3
    frame_count = 0
    try:
        while True:
            buf = decoder.stdout.read(frame_size)
            if len(buf) < frame_size:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((sh, sw, 3))
            out = stitch_frame(frame, lm, rm, bl)
            encoder.stdin.write(out.tobytes())
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"  frame {frame_count}", end="\r", flush=True)
    finally:
        decoder.stdout.close()
        encoder.stdin.close()
        decoder.wait()
        encoder.wait()
    print(f"\nWrote {dst} ({frame_count} frames)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python veo_panorama.py <input.jpg|png> <output.png> [W] [H]")
        print("  python veo_panorama.py <input.mp4> <output.mp4> [W] [H] [--ss HH:MM:SS] [--t SECS]")
        sys.exit(1)
    src = sys.argv[1]
    dst = sys.argv[2]
    rest = sys.argv[3:]
    W = 1920
    H = 1080
    ss = None
    t = None
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--ss":
            ss = rest[i + 1]
            i += 2
        elif a == "--t":
            t = rest[i + 1]
            i += 2
        elif W == 1920 and H == 1080 and a.isdigit():
            W = int(a)
            i += 1
            if i < len(rest) and rest[i].isdigit():
                H = int(rest[i])
                i += 1
        else:
            i += 1

    if src.lower().endswith((".jpg", ".png", ".jpeg")):
        print(f"Building remap LUTs for {W}x{H}…")
        lm, rm, bl = build_remap(W, H)
        frame = cv2.imread(src)
        if frame is None:
            raise SystemExit(f"Could not load {src}")
        out = stitch_frame(frame, lm, rm, bl)
        cv2.imwrite(dst, out)
        print(f"Wrote {dst}")
    else:
        stitch_video(src, dst, W, H, ss=ss, t=t)
