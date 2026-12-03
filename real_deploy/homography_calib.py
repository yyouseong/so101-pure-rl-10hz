"""Anisotropic-stretch-safe homography & HSV color calibration for SO-101 Top Camera.

Handles the exact Week 7 top_camera_publisher geometry:
  CSI 1920x1080 (16:9) -> resized to 640x480 (4:3) via cv2.INTER_AREA.
Computes pixel->world homography from checkerboard intersections (60x60 mm grid,
including red reference dot at (0.270, 0.000) m) using cv2.findHomography(..., RANSAC),
verifies reprojection error < 2.0 mm, and removes 16:9->4:3 stretch angle distortion
by transforming corners/contours into metric world (X, Y) BEFORE computing yaw.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import yaml

from pure_rl.kinematics import CUBE_HALF, SURFACE_Z, yaw_mod_90

# Default 9 checkerboard intersections (60 x 60 mm pitch) spanning spawn [0.270..0.330]
# and target (0.390, 0.000), explicitly including the red printed reference dot (0.270, 0.000).
DEFAULT_CHECKER_POINTS_WORLD_M: tuple[tuple[float, float], ...] = (
    (0.270, 0.060),
    (0.270, 0.000),  # Red reference dot on physical worksheet
    (0.270, -0.060),
    (0.330, 0.060),
    (0.330, 0.000),
    (0.330, -0.060),
    (0.390, 0.060),
    (0.390, 0.000),  # Advanced target square center
    (0.390, -0.060),
)

# OpenCV HSV ranges: H in [0, 179], S in [0, 255], V in [0, 255].
# Each color maps to a list of [lower, upper] pairs (red uses two Hue bands across 0/179).
HSV_COLOR_PRESETS: dict[str, list[dict[str, list[int]]]] = {
    "green": [
        {"lower": [35, 60, 40], "upper": [85, 255, 255]},
    ],
    "blue": [
        {"lower": [95, 70, 45], "upper": [132, 255, 255]},
    ],
    "red": [
        {"lower": [0, 80, 50], "upper": [10, 255, 255]},
        {"lower": [170, 80, 50], "upper": [179, 255, 255]},
    ],
    "yellow": [
        {"lower": [18, 80, 60], "upper": [35, 255, 255]},
    ],
    "orange": [
        {"lower": [8, 90, 60], "upper": [22, 255, 255]},
    ],
}


def build_hsv_mask(frame_bgr: np.ndarray, hsv_ranges: Sequence[dict[str, Sequence[int]]]) -> np.ndarray:
    """Create binary mask from one or more HSV [lower, upper] bands."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for band in hsv_ranges:
        lo = np.asarray(band["lower"], dtype=np.uint8)
        hi = np.asarray(band["upper"], dtype=np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
    return mask


def calibrate_hsv_from_samples(
    bgr_pixels: np.ndarray,
    *,
    h_margin: int = 12,
    s_margin: int = 45,
    v_margin: int = 45,
    min_s: int = 50,
    min_v: int = 35,
) -> list[dict[str, list[int]]]:
    """Derive OpenCV HSV range(s) from sampled BGR pixels (handles red wrap-around)."""
    arr = np.asarray(bgr_pixels, dtype=np.uint8).reshape(-1, 1, 3)
    if arr.shape[0] == 0:
        raise ValueError("At least one BGR pixel sample is required.")
    hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float64)
    h_vals = hsv[:, 0]
    s_vals = hsv[:, 1]
    v_vals = hsv[:, 2]

    # Circular mean/spread on Hue in [0, 180)
    angles = h_vals * (2.0 * np.pi / 180.0)
    mean_ang = float(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))
    mean_h = (mean_ang * 180.0 / (2.0 * np.pi)) % 180.0
    diffs = ((h_vals - mean_h + 90.0) % 180.0) - 90.0
    h_lo_raw = mean_h + float(np.percentile(diffs, 5)) - h_margin
    h_hi_raw = mean_h + float(np.percentile(diffs, 95)) + h_margin

    s_lo = int(np.clip(np.percentile(s_vals, 5) - s_margin, min_s, 255))
    s_hi = int(np.clip(np.percentile(s_vals, 95) + s_margin, s_lo + 10, 255))
    v_lo = int(np.clip(np.percentile(v_vals, 5) - v_margin, min_v, 255))
    v_hi = int(np.clip(np.percentile(v_vals, 95) + v_margin, v_lo + 10, 255))

    if h_lo_raw < 0.0:
        return [
            {"lower": [0, s_lo, v_lo], "upper": [int(min(179, round(h_hi_raw))), s_hi, v_hi]},
            {"lower": [int(max(0, round(180.0 + h_lo_raw))), s_lo, v_lo], "upper": [179, s_hi, v_hi]},
        ]
    if h_hi_raw > 179.0:
        return [
            {"lower": [int(max(0, round(h_lo_raw))), s_lo, v_lo], "upper": [179, s_hi, v_hi]},
            {"lower": [0, s_lo, v_lo], "upper": [int(min(179, round(h_hi_raw - 180.0))), s_hi, v_hi]},
        ]
    return [
        {
            "lower": [int(max(0, round(h_lo_raw))), s_lo, v_lo],
            "upper": [int(min(179, round(h_hi_raw))), s_hi, v_hi],
        }
    ]


@dataclass
class HomographyMetrics:
    rmse_mm: float
    max_mm: float
    per_point_err_mm: list[float]
    inlier_count: int
    total_points: int
    passed: bool


@dataclass
class HomographyCalibrator:
    """Pixel <-> World (work surface) homography with optional height parallax correction."""

    H_px_to_m: np.ndarray
    image_size: tuple[int, int] = (640, 480)
    surface_z_m: float = SURFACE_Z
    camera_pos_world: Optional[np.ndarray] = None
    default_cube_height_offset_m: float = 0.0
    metrics: Optional[HomographyMetrics] = None
    pixel_points: Optional[np.ndarray] = None
    world_points: Optional[np.ndarray] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.H_px_to_m = np.asarray(self.H_px_to_m, dtype=np.float64).reshape(3, 3)
        if abs(self.H_px_to_m[2, 2]) > 1e-12:
            self.H_px_to_m = self.H_px_to_m / self.H_px_to_m[2, 2]
        self.H_m_to_px = np.linalg.inv(self.H_px_to_m)
        if self.camera_pos_world is not None:
            self.camera_pos_world = np.asarray(self.camera_pos_world, dtype=np.float64).reshape(3)

    @classmethod
    def from_correspondences(
        cls,
        pixel_pts: Sequence[Sequence[float]] | np.ndarray,
        world_pts: Sequence[Sequence[float]] | np.ndarray,
        *,
        image_size: tuple[int, int] = (640, 480),
        surface_z_m: float = SURFACE_Z,
        camera_pos_world: Optional[Sequence[float] | np.ndarray] = None,
        default_cube_height_offset_m: float = 0.0,
        ransac_reproj_thresh_mm: float = 3.0,
        max_allowed_error_mm: float = 2.0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> "HomographyCalibrator":
        """Compute pixel->world homography via cv2.findHomography(..., RANSAC)."""
        px = np.asarray(pixel_pts, dtype=np.float64).reshape(-1, 2)
        wd = np.asarray(world_pts, dtype=np.float64).reshape(-1, 2)
        if px.shape[0] != wd.shape[0] or px.shape[0] < 4:
            raise ValueError(f"Need >= 4 matching points, got px={px.shape}, wd={wd.shape}")

        # Work in millimeters during RANSAC so ransacReprojThreshold is well-scaled.
        wd_mm = wd * 1000.0
        H_mm, inlier_mask = cv2.findHomography(
            px, wd_mm, method=cv2.RANSAC, ransacReprojThreshold=float(ransac_reproj_thresh_mm)
        )
        if H_mm is None:
            raise RuntimeError("cv2.findHomography failed to find a valid homography.")

        # Refine with all inliers using least-squares (method=0) for minimal RMSE.
        inliers = (
            inlier_mask.reshape(-1).astype(bool)
            if inlier_mask is not None
            else np.ones(px.shape[0], dtype=bool)
        )
        if int(np.sum(inliers)) >= 4:
            H_ref, _ = cv2.findHomography(px[inliers], wd_mm[inliers], method=0)
            if H_ref is not None:
                H_mm = H_ref

        scale = np.diag([1e-3, 1e-3, 1.0])
        H_m = scale @ H_mm
        if abs(H_m[2, 2]) > 1e-12:
            H_m = H_m / H_m[2, 2]

        cal = cls(
            H_px_to_m=H_m,
            image_size=tuple(map(int, image_size)),
            surface_z_m=float(surface_z_m),
            camera_pos_world=(
                np.asarray(camera_pos_world, dtype=np.float64)
                if camera_pos_world is not None
                else None
            ),
            default_cube_height_offset_m=float(default_cube_height_offset_m),
            pixel_points=px.copy(),
            world_points=wd.copy(),
            metadata=dict(metadata or {}),
        )
        pred_wd = cal.pixel_points_to_world_xy(px, height_offset_m=0.0)
        errs_mm = np.linalg.norm(pred_wd - wd, axis=1) * 1000.0
        rmse_mm = float(np.sqrt(np.mean(errs_mm ** 2)))
        max_mm = float(np.max(errs_mm))
        cal.metrics = HomographyMetrics(
            rmse_mm=rmse_mm,
            max_mm=max_mm,
            per_point_err_mm=[float(e) for e in errs_mm],
            inlier_count=int(np.sum(inliers)),
            total_points=int(px.shape[0]),
            passed=bool(rmse_mm < max_allowed_error_mm and max_mm < max_allowed_error_mm),
        )
        return cal

    def _apply_parallax(self, xy_surface: np.ndarray, height_offset_m: Optional[float]) -> np.ndarray:
        h = self.default_cube_height_offset_m if height_offset_m is None else float(height_offset_m)
        if abs(h) < 1e-9 or self.camera_pos_world is None:
            return xy_surface
        cam_h = float(self.camera_pos_world[2] - self.surface_z_m)
        if cam_h <= 1e-3:
            return xy_surface
        scale = 1.0 - h / cam_h
        cam_xy = self.camera_pos_world[:2]
        return cam_xy + (xy_surface - cam_xy) * scale

    def pixel_points_to_world_xy(
        self,
        pts_uv: np.ndarray,
        *,
        height_offset_m: Optional[float] = None,
    ) -> np.ndarray:
        """Transform (N, 2) pixel coordinates to (N, 2) world meters on z = surface_z + h."""
        pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
        ones = np.ones((pts.shape[0], 1), dtype=np.float64)
        hom = np.hstack([pts, ones]) @ self.H_px_to_m.T
        w = np.where(np.abs(hom[:, 2:3]) > 1e-12, hom[:, 2:3], 1e-12)
        xy_surf = hom[:, :2] / w
        return self._apply_parallax(xy_surf, height_offset_m)

    def pixel_to_world_xy(
        self,
        u: float,
        v: float,
        *,
        height_offset_m: Optional[float] = None,
    ) -> tuple[float, float]:
        """Transform a single pixel (u, v) to world (x, y) meters."""
        xy = self.pixel_points_to_world_xy(
            np.array([[float(u), float(v)]], dtype=np.float64),
            height_offset_m=height_offset_m,
        )[0]
        return float(xy[0]), float(xy[1])

    def world_points_to_pixel(
        self,
        pts_xy: np.ndarray,
        *,
        height_offset_m: float = 0.0,
    ) -> np.ndarray:
        """Transform (N, 2) world meters (optionally at z = surface_z + h) to (N, 2) pixel (u, v)."""
        pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
        if abs(height_offset_m) > 1e-9 and self.camera_pos_world is not None:
            cam_h = float(self.camera_pos_world[2] - self.surface_z_m)
            if cam_h > height_offset_m + 1e-3:
                cam_xy = self.camera_pos_world[:2]
                pts = cam_xy + (pts - cam_xy) * (cam_h / (cam_h - height_offset_m))
        ones = np.ones((pts.shape[0], 1), dtype=np.float64)
        hom = np.hstack([pts, ones]) @ self.H_m_to_px.T
        w = np.where(np.abs(hom[:, 2:3]) > 1e-12, hom[:, 2:3], 1e-12)
        return hom[:, :2] / w

    def world_xy_to_pixel(
        self,
        x: float,
        y: float,
        *,
        height_offset_m: float = 0.0,
    ) -> tuple[float, float]:
        uv = self.world_points_to_pixel(
            np.array([[float(x), float(y)]], dtype=np.float64),
            height_offset_m=height_offset_m,
        )[0]
        return float(uv[0]), float(uv[1])

    def box_points_to_world_xy_yaw(
        self,
        box4_uv: np.ndarray,
        *,
        height_offset_m: Optional[float] = None,
    ) -> tuple[float, float, float]:
        """Map 4 ordered pixel corners (from cv2.boxPoints) to world (x, y, yaw_mod_90_rad).

        Transforms the 4 corners via homography into metric world space FIRST, then computes
        the 4-fold symmetric edge angle so 16:9->4:3 anisotropic stretch distortion is removed.
        """
        box4 = np.asarray(box4_uv, dtype=np.float64).reshape(4, 2)
        wpts = self.pixel_points_to_world_xy(box4, height_offset_m=height_offset_m)
        cx, cy = float(np.mean(wpts[:, 0])), float(np.mean(wpts[:, 1]))
        edges = np.roll(wpts, -1, axis=0) - wpts
        lengths = np.linalg.norm(edges, axis=1)
        angles = np.arctan2(edges[:, 1], edges[:, 0])
        c4 = float(np.sum(lengths * np.cos(4.0 * angles)))
        s4 = float(np.sum(lengths * np.sin(4.0 * angles)))
        yaw_m90 = float(0.25 * np.arctan2(s4, c4))
        return cx, cy, yaw_mod_90(yaw_m90)

    def contour_to_world_xy_yaw(
        self,
        contour_uv: np.ndarray,
        *,
        height_offset_m: Optional[float] = None,
    ) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        """Project pixel contour to world metric space FIRST, then fit cv2.minAreaRect.

        Eliminates even the 45-degree rhombus skew that occurs when fitting an orthogonal
        rectangle in 16:9->4:3 stretched pixel space.

        Returns:
            (cx_m, cy_m, yaw_mod_90_rad, world_box4_m, pixel_box4_uv)
        """
        pts_uv = np.asarray(contour_uv, dtype=np.float64).reshape(-1, 2)
        h = self.default_cube_height_offset_m if height_offset_m is None else float(height_offset_m)
        wpts_m = self.pixel_points_to_world_xy(pts_uv, height_offset_m=h)
        wpts_mm = (wpts_m * 1000.0).astype(np.float32)

        rect = cv2.minAreaRect(wpts_mm)
        world_box4_mm = cv2.boxPoints(rect).astype(np.float64)
        world_box4_m = world_box4_mm * 1e-3

        # Project metric box back to pixels for visualization & verification
        pixel_box4_uv = self.world_points_to_pixel(world_box4_m, height_offset_m=h)

        # Compute center & 4-fold symmetric edge angle directly in metric world space
        cx, cy = float(np.mean(world_box4_m[:, 0])), float(np.mean(world_box4_m[:, 1]))
        edges = np.roll(world_box4_m, -1, axis=0) - world_box4_m
        lengths = np.linalg.norm(edges, axis=1)
        angles = np.arctan2(edges[:, 1], edges[:, 0])
        c4 = float(np.sum(lengths * np.cos(4.0 * angles)))
        s4 = float(np.sum(lengths * np.sin(4.0 * angles)))
        yaw_m90 = yaw_mod_90(float(0.25 * np.arctan2(s4, c4)))
        return cx, cy, yaw_m90, world_box4_m, pixel_box4_uv

    def save_yaml(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "surface_z_m": float(self.surface_z_m),
            "default_cube_height_offset_m": float(self.default_cube_height_offset_m),
            "camera_pos_world": (
                [float(v) for v in self.camera_pos_world]
                if self.camera_pos_world is not None
                else None
            ),
            "H_px_to_m": [[float(v) for v in row] for row in self.H_px_to_m],
            "metadata": self.metadata,
        }
        if self.pixel_points is not None and self.world_points is not None:
            payload["correspondences"] = {
                "pixel_uv": [[float(v) for v in row] for row in self.pixel_points],
                "world_xy_m": [[float(v) for v in row] for row in self.world_points],
            }
        if self.metrics is not None:
            payload["metrics"] = {
                "rmse_mm": round(self.metrics.rmse_mm, 4),
                "max_mm": round(self.metrics.max_mm, 4),
                "inlier_count": self.metrics.inlier_count,
                "total_points": self.metrics.total_points,
                "passed": self.metrics.passed,
            }
        out_path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load_yaml(cls, path: str | Path) -> "HomographyCalibrator":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        H = np.asarray(raw["H_px_to_m"], dtype=np.float64).reshape(3, 3)
        img_sz = tuple(int(v) for v in raw.get("image_size", [640, 480]))
        cam_pos = raw.get("camera_pos_world")
        corr = raw.get("correspondences") or {}
        px_pts = np.asarray(corr["pixel_uv"], dtype=np.float64) if "pixel_uv" in corr else None
        wd_pts = np.asarray(corr["world_xy_m"], dtype=np.float64) if "world_xy_m" in corr else None
        m_raw = raw.get("metrics")
        metrics = None
        if isinstance(m_raw, dict) and "rmse_mm" in m_raw:
            metrics = HomographyMetrics(
                rmse_mm=float(m_raw["rmse_mm"]),
                max_mm=float(m_raw["max_mm"]),
                per_point_err_mm=[],
                inlier_count=int(m_raw.get("inlier_count", 0)),
                total_points=int(m_raw.get("total_points", 0)),
                passed=bool(m_raw.get("passed", False)),
            )
        return cls(
            H_px_to_m=H,
            image_size=(img_sz[0], img_sz[1]),
            surface_z_m=float(raw.get("surface_z_m", SURFACE_Z)),
            camera_pos_world=np.asarray(cam_pos, dtype=np.float64) if cam_pos is not None else None,
            default_cube_height_offset_m=float(raw.get("default_cube_height_offset_m", 0.0)),
            metrics=metrics,
            pixel_points=px_pts,
            world_points=wd_pts,
            metadata=dict(raw.get("metadata") or {}),
        )


def project_world_to_mujoco_camera_pixel(
    model: Any,
    data: Any,
    world_xyz: np.ndarray,
    *,
    cam_name: str = "top_view",
    capture_wh: tuple[int, int] = (1280, 720),
    output_wh: tuple[int, int] = (640, 480),
) -> np.ndarray:
    """Exact pinhole projection from MuJoCo world XYZ to stretched output_wh pixel (u, v)."""
    cam_id = int(model.camera(cam_name).id)
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()  # columns are cam X(right), Y(up), Z(back)
    fovy_rad = np.radians(float(model.cam_fovy[cam_id]))

    cap_w, cap_h = float(capture_wh[0]), float(capture_wh[1])
    out_w, out_h = float(output_wh[0]), float(output_wh[1])
    fy = 0.5 * cap_h / np.tan(0.5 * fovy_rad)
    fx = fy  # MuJoCo square pixels in capture frame

    pts = np.asarray(world_xyz, dtype=np.float64).reshape(-1, 3)
    # World -> Camera coordinates: p_cam = R^T (p_world - cam_pos)
    p_cam = (pts - cam_pos) @ cam_mat
    # MuJoCo camera looks down -Z; +X is right, +Y is up (so image v goes downward = -Y)
    depth = -p_cam[:, 2]
    u_cap = fx * (p_cam[:, 0] / depth) + 0.5 * cap_w
    v_cap = -fy * (p_cam[:, 1] / depth) + 0.5 * cap_h

    # Stretch capture_wh (e.g. 16:9 1280x720) -> output_wh (4:3 640x480)
    u_out = u_cap * (out_w / cap_w)
    v_out = v_cap * (out_h / cap_h)
    return np.stack([u_out, v_out], axis=1)


def calibrate_from_mujoco_camera(
    model: Any,
    data: Any,
    *,
    cam_name: str = "top_view",
    capture_wh: tuple[int, int] = (1280, 720),
    output_wh: tuple[int, int] = (640, 480),
    world_points_xy: Sequence[tuple[float, float]] = DEFAULT_CHECKER_POINTS_WORLD_M,
    cube_height_offset_m: float = 2 * CUBE_HALF,
    pixel_noise_std: float = 0.0,
    seed: int = 0,
) -> HomographyCalibrator:
    """Compute exact checkerboard homography from MuJoCo top_view stretched 16:9->4:3 image."""
    wd_xy = np.asarray(world_points_xy, dtype=np.float64).reshape(-1, 2)
    wd_xyz = np.column_stack([wd_xy, np.full((wd_xy.shape[0], 1), SURFACE_Z, dtype=np.float64)])
    px_uv = project_world_to_mujoco_camera_pixel(
        model, data, wd_xyz, cam_name=cam_name, capture_wh=capture_wh, output_wh=output_wh
    )
    if pixel_noise_std > 0.0:
        rng = np.random.default_rng(seed)
        px_uv = px_uv + rng.normal(0.0, pixel_noise_std, size=px_uv.shape)
    cam_id = int(model.camera(cam_name).id)
    cam_pos = data.cam_xpos[cam_id].copy()
    return HomographyCalibrator.from_correspondences(
        px_uv,
        wd_xy,
        image_size=output_wh,
        surface_z_m=SURFACE_Z,
        camera_pos_world=cam_pos,
        default_cube_height_offset_m=cube_height_offset_m,
        metadata={
            "source": "mujoco_top_view",
            "capture_wh": list(capture_wh),
            "output_wh": list(output_wh),
            "aspect_stretch_ratio": round((output_wh[0] / capture_wh[0]) / (output_wh[1] / capture_wh[1]), 4),
        },
    )


def interactive_click_homography(
    image_bgr: np.ndarray,
    world_points_xy: Sequence[tuple[float, float]] = DEFAULT_CHECKER_POINTS_WORLD_M,
    *,
    camera_pos_world: Optional[Sequence[float]] = None,
    cube_height_offset_m: float = 0.0,
) -> HomographyCalibrator:
    """Interactive OpenCV GUI to click checkerboard intersections in order."""
    clicked: list[tuple[float, float]] = []
    win_name = "SO-101 Checkerboard Homography Calibration"

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < len(world_points_xy):
            clicked.append((float(x), float(y)))
        elif event == cv2.EVENT_RBUTTONDOWN and clicked:
            clicked.pop()

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, _on_mouse)

    while True:
        vis = image_bgr.copy()
        for idx, (u, v) in enumerate(clicked):
            wx, wy = world_points_xy[idx]
            cv2.circle(vis, (int(round(u)), int(round(v))), 5, (0, 255, 0), -1)
            cv2.putText(
                vis,
                f"P{idx}({wx*1000:.0f},{wy*1000:.0f})",
                (int(round(u)) + 6, int(round(v)) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        if len(clicked) < len(world_points_xy):
            wx, wy = world_points_xy[len(clicked)]
            tag = " [RED DOT]" if abs(wx - 0.270) < 1e-4 and abs(wy) < 1e-4 else ""
            prompt = f"Click P{len(clicked)}: X={wx*1000:.0f}mm, Y={wy*1000:.0f}mm{tag} (R-click undo, q quit)"
        else:
            prompt = "All points clicked! Press ENTER/SPACE to compute, R-click to undo."
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(vis, prompt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win_name, vis)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            cv2.destroyWindow(win_name)
            raise KeyboardInterrupt("Homography calibration cancelled by user.")
        if key in (13, 32) and len(clicked) == len(world_points_xy):
            break

    cv2.destroyWindow(win_name)
    h, w = image_bgr.shape[:2]
    return HomographyCalibrator.from_correspondences(
        clicked,
        world_points_xy,
        image_size=(w, h),
        camera_pos_world=camera_pos_world,
        default_cube_height_offset_m=cube_height_offset_m,
        metadata={"source": "interactive_click", "camera_position_measured": camera_pos_world is not None},
    )


def capture_ros_top_cam_snapshot(topic: str = "/top_cam", timeout_s: float = 5.0) -> np.ndarray:
    """Capture one BGR frame from ROS 2 /top_cam topic (requires rclpy & cv_bridge)."""
    import time
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge

    rclpy.init()
    bridge = CvBridge()
    holder: dict[str, Optional[np.ndarray]] = {"frame": None}

    class _SnapNode(Node):
        def __init__(self) -> None:
            super().__init__("homography_snapshot")
            self.create_subscription(Image, topic, self._cb, qos_profile_sensor_data)

        def _cb(self, msg: Image) -> None:
            if holder["frame"] is None:
                holder["frame"] = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    node = _SnapNode()
    t0 = time.monotonic()
    try:
        while holder["frame"] is None and (time.monotonic() - t0) < timeout_s:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if holder["frame"] is None:
        raise TimeoutError(f"Timed out waiting for image on {topic} ({timeout_s:.1f}s)")
    return holder["frame"]


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="SO-101 Top-Camera Homography & HSV Calibrator")
    parser.add_argument("--output", type=Path, help="Output YAML (default: homography_real.yaml for a real camera)")
    parser.add_argument("--from-sim", action="store_true", help="Compute homography from MuJoCo top_view")
    parser.add_argument("--image", type=str, default="", help="Input BGR snapshot image path")
    parser.add_argument("--ros-snapshot", action="store_true", help="Capture live snapshot from /top_cam")
    parser.add_argument("--points-json", type=str, default="", help="JSON file with pixel_uv & optional world_xy_m")
    camera_args = parser.add_mutually_exclusive_group()
    camera_args.add_argument("--camera-pos-world", type=float, nargs=3, metavar=("X", "Y", "Z"),
                             help="Measured camera position in base_link (m)")
    camera_args.add_argument("--camera-z-m", type=float, help="Measured Z override for camera_pos_world in --points-json")
    parser.add_argument("--cube-height-offset-m", type=float,
                        help="Measured target height for parallax (default: PDF cube top with a known camera position)")
    parser.add_argument("--preset-color", choices=sorted(HSV_COLOR_PRESETS), default="", help="Print HSV preset")
    args = parser.parse_args(argv)

    if args.preset_color:
        print(yaml.safe_dump({args.preset_color: HSV_COLOR_PRESETS[args.preset_color]}, sort_keys=False))
        if not (args.from_sim or args.image or args.ros_snapshot or args.points_json):
            return

    height = args.cube_height_offset_m
    if height is not None and (not np.isfinite(height) or height < 0):
        parser.error("--cube-height-offset-m must be finite and non-negative")
    if args.from_sim:
        import mujoco
        repo_root = Path(__file__).resolve().parents[1]
        model = mujoco.MjModel.from_xml_path(str(repo_root / "models_pick_place" / "pick_place_scene.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        cal = calibrate_from_mujoco_camera(model, data, cube_height_offset_m=2 * CUBE_HALF if height is None else height)
    else:
        raw = json.loads(Path(args.points_json).read_text(encoding="utf-8")) if args.points_json else {}
        cam_pos = args.camera_pos_world or raw.get("camera_pos_world")
        if args.camera_z_m is not None:
            if cam_pos is None:
                parser.error("--camera-z-m needs the measured camera_pos_world in --points-json; use --camera-pos-world for an image")
            cam_pos = [*cam_pos[:2], args.camera_z_m]
        if height is None:
            height = 2 * CUBE_HALF if cam_pos is not None else 0.0
        if cam_pos is not None and (len(cam_pos) != 3 or not np.all(np.isfinite(cam_pos)) or cam_pos[2] <= SURFACE_Z + height):
            parser.error("Provide a finite measured camera position above the selected projection plane")
        if height and cam_pos is None:
            parser.error("Parallax correction requires a measured --camera-pos-world or camera_pos_world in --points-json")
        if args.points_json:
            cal = HomographyCalibrator.from_correspondences(
                raw["pixel_uv"],
                raw.get("world_xy_m", DEFAULT_CHECKER_POINTS_WORLD_M),
                image_size=tuple(raw.get("image_size", [640, 480])),
                camera_pos_world=cam_pos,
                default_cube_height_offset_m=height,
                metadata={"source": "points_json", "camera_position_measured": cam_pos is not None},
            )
        else:
            if args.ros_snapshot:
                frame = capture_ros_top_cam_snapshot()
            elif args.image:
                frame = cv2.imread(args.image)
                if frame is None:
                    raise FileNotFoundError(f"Could not read image: {args.image}")
            else:
                parser.error("Specify one of --from-sim, --image, --ros-snapshot, or --points-json")
            cal = interactive_click_homography(frame, camera_pos_world=cam_pos, cube_height_offset_m=height)

    assert cal.metrics is not None
    print(
        f"[Homography] RMSE={cal.metrics.rmse_mm:.4f} mm | Max={cal.metrics.max_mm:.4f} mm | "
        f"Inliers={cal.metrics.inlier_count}/{cal.metrics.total_points} | PASS(<2mm)={cal.metrics.passed}"
    )
    if not cal.metrics.passed:
        raise RuntimeError(
            f"Homography reprojection error exceeds 2.0 mm (max={cal.metrics.max_mm:.3f} mm). Re-calibrate!"
        )
    default_name = "homography.yaml" if args.from_sim else "homography_real.yaml"
    out = cal.save_yaml(args.output or Path("real_deploy/config") / default_name)
    print(f"[Homography] Saved to {out}")


if __name__ == "__main__":
    main()
