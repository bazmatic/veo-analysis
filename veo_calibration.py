"""Calibrated pixel <-> world transformations for the Veo dual-lens camera.

Uses the per-lens intrinsics, distortion, and lens-to-camera-to-world transforms
captured from Veo's shader (see veo-shader/uniforms.json).

The world coordinate frame matches the shader's: y is the vertical axis with the
pitch at y=0 and the camera at negative y (i.e. "above" the pitch). x and z lie
in the pitch plane. The camera is on the halfway line.

Key public helpers:
    pixel_to_world_ground(px, py, lens) -> (X, Z) in metres on the pitch
    pitch_origin_in_world() -> the world (x, z) position directly under the camera
    world_to_pitch_metric(world_xz) -> centred-on-pitch (xc, yc) in metres for radar

The distortion model in the shader is rational radial. We invert it by
iteration (the same approach OpenCV uses internally).
"""
from __future__ import annotations

import json
import pathlib
import numpy as np

SHADER_DIR = pathlib.Path(__file__).parent / "veo-shader"


def _colmajor_to_np(values: list, rows: int, cols: int) -> np.ndarray:
    return np.array(values, dtype=np.float64).reshape(cols, rows).T


class VeoCalibration:
    """Calibrated camera model. All transforms operate on numpy arrays
    of shape (N, 2) for points or (N, 3)/(N, 4) for vectors."""

    def __init__(self, uniforms_path: pathlib.Path | str | None = None):
        if uniforms_path is None:
            uniforms_path = SHADER_DIR / "uniforms.json"
        u = json.loads(pathlib.Path(uniforms_path).read_text())

        self.intrinsic_left = _colmajor_to_np(u["intrinsic_left_colmajor"], 3, 3)
        self.intrinsic_right = _colmajor_to_np(u["intrinsic_right_colmajor"], 3, 3)
        self.distortion_left = u["distortion_left"]
        self.distortion_right = u["distortion_right"]
        self.cam2world = _colmajor_to_np(u["camera2world_colmajor"], 4, 4)
        self.lens_left2cam = _colmajor_to_np(u["lens_left2camera_colmajor"], 4, 4)
        self.lens_right2cam = _colmajor_to_np(u["lens_right2camera_colmajor"], 4, 4)

        # Composite: world->lens for each side
        self.world2lens_left = np.linalg.inv(self.cam2world @ self.lens_left2cam)
        self.world2lens_right = np.linalg.inv(self.cam2world @ self.lens_right2cam)
        self.lens_left2world = self.cam2world @ self.lens_left2cam
        self.lens_right2world = self.cam2world @ self.lens_right2cam

        # Lens optical-centre positions in world coords
        self.lens_left_pos_world = (self.lens_left2world @ np.array([0, 0, 0, 1.0]))[:3]
        self.lens_right_pos_world = (self.lens_right2world @ np.array([0, 0, 0, 1.0]))[:3]

        # Camera body position in world
        self.cam_pos_world = (self.cam2world @ np.array([0, 0, 0, 1.0]))[:3]

        # Source-image conventions:
        # - The Veo dual-lens mp4 is 2048x2048 with left lens in rows 0..1023
        #   (the "top" half) and right lens in rows 1024..2047 (the "bottom").
        # - Inside each half the shader applies a non-uniform vertical resampling
        #   (top 19/45 of dest <-> top 19/32 of src, etc). For pixel<->world we
        #   need to undo that resampling when going from a pixel observation
        #   in the source mp4 to "ideal lens UV" space.
        # The shader resamples destination uv.y (in [0,1]) into source uv.y; the
        # inverse for our purposes maps source uv.y back into destination uv.y.

    # --- Source <-> ideal-lens-UV conversions ---------------------------------

    @staticmethod
    def src_y_to_ideal_y(src_y_norm: np.ndarray) -> np.ndarray:
        """Map an in-half normalised y in [0,1] from the source-frame layout
        back into ideal lens-frame y. This inverts getImage()'s vertical map.

        Forward map (in shader):
          if dest_y < 19/45: src_y = dest_y * (19/32)/(19/45) = dest_y * 45/32 * 19/19 = dest_y * 45/32... wait
        Re-deriving:
          if dest_y < 19/45: src_y = dest_y / (19/45) * (19/32) = dest_y * (45/32)... but only when dest_y < 19/45. So src_y < 19/32 in that branch.
          else: src_y = (dest_y - 19/45)/(26/45) * (13/32) + 19/32 = (dest_y - 19/45) * (45/26) * (13/32) + 19/32
        Inverse:
          if src_y < 19/32: dest_y = src_y * (19/45)/(19/32) = src_y * 32/45... wait, simpler: dest_y/src_y = (19/45)/(19/32) = 32/45. So dest_y = src_y * 32/45 when src_y < 19/32.
          else: dest_y = (src_y - 19/32) * (26/45)/(13/32) + 19/45 = (src_y - 19/32) * (26*32)/(45*13) + 19/45
        """
        top_dest = 19.0 / 45.0
        top_src = 19.0 / 32.0
        bot_dest = 1.0 - top_dest
        bot_src = 1.0 - top_src
        return np.where(
            src_y_norm < top_src,
            src_y_norm * (top_dest / top_src),
            (src_y_norm - top_src) * (bot_dest / bot_src) + top_dest,
        )

    def source_pixel_to_ideal_pixel(self, src_xy: np.ndarray, lens: str) -> np.ndarray:
        """Convert a pixel coordinate in the 2048x2048 source mp4 to a pixel
        coordinate in the lens's "ideal" 4K frame (the frame the intrinsics
        live in).

        src_xy: (N, 2) pixel coords with origin at top-left of the 2048x2048 mp4.
        lens: 'left' or 'right'.
        """
        if lens not in ("left", "right"):
            raise ValueError("lens must be 'left' or 'right'")
        SRC_W, SRC_H = 2048, 2048
        # Step 1: normalise into [0,1] within the half belonging to this lens.
        x_norm = src_xy[:, 0] / SRC_W
        y_pix = src_xy[:, 1]
        if lens == "left":
            # left lens occupies rows 0..1023. (Note: the shader uses GL UV
            # convention where uv.y=0 is the bottom; in OpenCV pixel-space the
            # top row is y=0. The shader reads left-lens from uv.y in [0,0.5]
            # which maps to BL-origin texels; the texture itself is loaded from
            # the mp4, where left-lens is stored in pixel rows 0..1023, i.e.
            # the *top* half. So in pixel y, left lens is rows [0, 1024).)
            y_in_half = y_pix / (SRC_H / 2)  # [0,1]
        else:
            y_in_half = (y_pix - SRC_H / 2) / (SRC_H / 2)

        # Both halves: but the shader places left at uv.y in [0, 0.5] (bottom
        # half of GL texture, top half of mp4 pixel grid) -- so y_in_half here
        # already corresponds to the in-lens normalised "src_y_norm" in the
        # vertical-resample formulas.
        y_norm_src = y_in_half  # already in [0,1] within the half
        # The shader's getImage computes uv.y in GL convention then halves +
        # offsets. When we read a *pixel*, we naturally don't have a GL flip.
        # However, the resample formula is symmetric in [0,1], so it doesn't
        # matter which "end" is which provided we are consistent. We choose
        # the convention that matches the GL pipeline: y_norm_src here is in
        # the same orientation as the shader's `uv.y` AFTER the vertical
        # remap. i.e. our task is "src_y -> ideal_y". For that we use
        # src_y_to_ideal_y above.
        y_norm_ideal = self.src_y_to_ideal_y(y_norm_src)

        # Step 2: convert ideal-lens normalised UV to ideal-lens 4K pixel coords.
        # In the shader:  return coord.xy / vec2(3840, 2160);
        # so coord_4k = uv * (3840, 2160).
        ideal_x = x_norm * 3840.0
        ideal_y = y_norm_ideal * 2160.0
        return np.stack([ideal_x, ideal_y], axis=1)

    # --- Distortion inversion ------------------------------------------------

    def _undistort(self, ideal_pixel_4k: np.ndarray, lens: str, max_iter: int = 10, tol: float = 1e-6) -> np.ndarray:
        """Given a pixel coordinate in the lens's 4K ideal frame (a
        *distorted* observed pixel), recover the corresponding ideal
        normalised image-plane (x, y) such that

            distort([x, y, 1]) -> 4K pixel coord matches input.

        The shader's `distort()`:
            radial = (1 + k1 r2 + k2 r4 + k3 r6) / (1 + k4 r2 + k5 r4 + k6 r6)
            x_d = x*radial + p2*(r2 + 2x^2) + 2 p1 x y
            y_d = y*radial + p1*(r2 + 2y^2) + 2 p2 x y
            then result = K @ (x_d, y_d, 1)

        We solve for (x, y) by Newton-style fixed-point iteration. Start by
        assuming radial = 1 (i.e. no distortion), then refine.
        """
        if lens == "left":
            K = self.intrinsic_left
            d = self.distortion_left
        else:
            K = self.intrinsic_right
            d = self.distortion_right

        # First, "remove" the intrinsic: the distorted normalised coord is K^-1 @ (px, py, 1)
        Kinv = np.linalg.inv(K)
        homog = np.stack([ideal_pixel_4k[:, 0], ideal_pixel_4k[:, 1], np.ones(ideal_pixel_4k.shape[0])], axis=1)
        distorted = (Kinv @ homog.T).T[:, :2]  # (N, 2) - this is (x_d, y_d) above

        # Fixed-point iteration: assume tangential is small, recover undistorted radial coord
        x = distorted[:, 0].copy()
        y = distorted[:, 1].copy()
        k1, k2, k3 = d["k1"], d["k2"], d["k3"]
        k4, k5, k6 = d["k4"], d["k5"], d["k6"]
        p1, p2 = d["p1"], d["p2"]
        for _ in range(max_iter):
            r2 = x * x + y * y
            r4 = r2 * r2
            r6 = r4 * r2
            radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6)
            tx = p2 * (r2 + 2 * x * x) + 2 * p1 * x * y
            ty = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            new_x = (distorted[:, 0] - tx) / radial
            new_y = (distorted[:, 1] - ty) / radial
            change = np.max(np.abs(new_x - x) + np.abs(new_y - y))
            x, y = new_x, new_y
            if change < tol:
                break
        return np.stack([x, y], axis=1)

    # --- Pixel -> world ray --------------------------------------------------

    def pixel_to_world_ray(self, src_xy: np.ndarray, lens: str) -> tuple[np.ndarray, np.ndarray]:
        """Returns the world-space ray origin (lens optical centre) and a
        normalised direction for each input pixel.

        src_xy: (N, 2) pixel coords in the 2048x2048 source mp4.
        Returns (origin, direction): origin (3,), direction (N, 3).
        """
        ideal_4k = self.source_pixel_to_ideal_pixel(src_xy, lens)
        normd = self._undistort(ideal_4k, lens)  # (N, 2) ideal (x, y) at z=1
        # Direction in lens-camera frame is (x, y, 1)
        dirs_lens = np.stack([normd[:, 0], normd[:, 1], np.ones(normd.shape[0])], axis=1)
        # Transform direction to world. Use 0 in homogeneous w to skip translation.
        # We have lens2world = cam2world @ lens?2cam; the rotation part transforms
        # directions, the translation gives the origin.
        L2W = self.lens_left2world if lens == "left" else self.lens_right2world
        dirs_world = (L2W[:3, :3] @ dirs_lens.T).T  # (N, 3)
        # Normalise
        dirs_world = dirs_world / np.linalg.norm(dirs_world, axis=1, keepdims=True)
        origin = self.lens_left_pos_world if lens == "left" else self.lens_right_pos_world
        return origin, dirs_world

    def pixel_to_world_ground(self, src_xy: np.ndarray, lens: str) -> np.ndarray:
        """Project a pixel observation onto the pitch ground plane (y=0) in
        world coordinates. Returns (N, 3) world points; rays that don't hit
        the ground (i.e. point upward) get NaN.
        """
        origin, dirs = self.pixel_to_world_ray(src_xy, lens)
        # Plane y = 0. Ray: P(t) = origin + t * dir. y = origin.y + t*dir.y = 0
        # so t = -origin.y / dir.y. Need t > 0 (forward).
        dy = dirs[:, 1]
        # In the shader's convention, positive world.y points DOWN to the ground
        # (camera is at y = -4.46 m, ground at y = 0). So a ray with dir.y > 0
        # heads toward the ground.
        t = np.where(np.abs(dy) > 1e-9, -origin[1] / dy, np.inf)
        # Reject upward-going (negative t) and tiny-dy (near-horizon) rays
        valid = (t > 0) & np.isfinite(t)
        out = origin[None, :] + dirs * t[:, None]
        out[~valid] = np.nan
        return out

    # --- World -> pitch-metric (for radar drawing) --------------------------

    def world_to_pitch_metric(self, world_xyz: np.ndarray) -> np.ndarray:
        """Convert world-space ground points to pitch-centred (X, Y) metres,
        in radar-display orientation.

        Veo's world frame: origin at pitch centre, y down toward ground,
        camera at negative y (above) and negative z (behind one touchline).
        World x runs goal-to-goal. Positive world z is *away from the
        camera* (toward the far touchline).

        Radar convention (top-down map seen by viewer): the far side of
        the pitch should be drawn at the top of the radar (smaller Y),
        the near side (where the camera sits) at the bottom (larger Y).
        We flip the z axis to match, so a player far from the camera has
        a smaller radar Y than a player near the camera.
        """
        out = np.empty((world_xyz.shape[0], 2))
        out[:, 0] = world_xyz[:, 0]   # goal-to-goal
        out[:, 1] = -world_xyz[:, 2]  # near-far, flipped for radar convention
        return out


if __name__ == "__main__":
    # Quick sanity check: project the centre pixel of each lens half.
    cal = VeoCalibration()
    # left lens centre: (1024, 512) in the 2048x2048 mp4
    # right lens centre: (1024, 1536)
    pts = np.array([[1024, 512], [1024, 1536]], dtype=np.float64)
    print("Left lens half centre pixel ->")
    p1 = cal.pixel_to_world_ground(pts[:1], "left")
    print(f"  world: {p1[0]}")
    print(f"  pitch metric (m): {cal.world_to_pitch_metric(p1)[0]}")
    print("Right lens half centre pixel ->")
    p2 = cal.pixel_to_world_ground(pts[1:], "right")
    print(f"  world: {p2[0]}")
    print(f"  pitch metric (m): {cal.world_to_pitch_metric(p2)[0]}")
    print(f"\nCamera pos: {cal.cam_pos_world}")
    print(f"Left lens pos: {cal.lens_left_pos_world}")
    print(f"Right lens pos: {cal.lens_right_pos_world}")
