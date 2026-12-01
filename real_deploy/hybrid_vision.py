"""Hybrid Top-Camera Cube Vision (YOLO ROI + HSV/MORPH_OPEN/minAreaRect) + Median + Latching.

Supports 3 configurable modes:
  - hybrid   : YOLO bbox (+padding) ROI -> HSV + MORPH_OPEN(3x3 ellipse) + largest contour
               -> metric-world minAreaRect via homography -> (x, y, yaw_mod_90_rad).
  - hsv_only : Homography-projected workspace polygon ROI -> same HSV + MORPH_OPEN + contour pipeline.
  - sim_mock : MuJoCo top_view EGL renderer (1280x720 16:9 -> 640x480 4:3 stretch + lighting/noise)
               feeding into the exact same detector for offline loopback verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from pure_rl.kinematics import CUBE_HALF, SPAWN_X, SPAWN_Y, TARGET_HALF, TARGET_XY, yaw_mod_90
from .homography_calib import HSV_COLOR_PRESETS, HomographyCalibrator, build_hsv_mask


@dataclass
class VisionDetection:
    detected: bool
    x_m: float = 0.0
    y_m: float = 0.0
    yaw_mod_90_rad: float = 0.0
    contour_area_px: float = 0.0
    center_uv: tuple[float, float] = (0.0, 0.0)
    box4_uv: Optional[np.ndarray] = None
    world_box4_m: Optional[np.ndarray] = None
    mode_used: str = "none"
    confidence: float = 0.0
    roi_bbox: Optional[tuple[int, int, int, int]] = None


class MultiFramePoseFilter:
    """N-frame median filter with 4-fold circular median for square-cube yaw."""

    def __init__(self, window_size: int = 5) -> None:
        self.window_size = max(1, int(window_size))
        self._detections: list[VisionDetection] = []

    def reset(self) -> None:
        self._detections.clear()

    def push(self, det: VisionDetection) -> None:
        if det.detected:
            self._detections.append(det)
            if len(self._detections) > self.window_size:
                self._detections.pop(0)

    def aggregate(self) -> VisionDetection:
        if not self._detections:
            return VisionDetection(detected=False, mode_used="multiframe_empty")
        xs = np.array([d.x_m for d in self._detections], dtype=np.float64)
        ys = np.array([d.y_m for d in self._detections], dtype=np.float64)
        yaws = np.array([d.yaw_mod_90_rad for d in self._detections], dtype=np.float64)
        areas = np.array([d.contour_area_px for d in self._detections], dtype=np.float64)
        confs = np.array([d.confidence for d in self._detections], dtype=np.float64)

        x_med = float(np.median(xs))
        y_med = float(np.median(ys))
        # 4-fold symmetric circular median: atan2(median(sin4θ), median(cos4θ)) / 4
        s4_med = float(np.median(np.sin(4.0 * yaws)))
        c4_med = float(np.median(np.cos(4.0 * yaws)))
        yaw_med = yaw_mod_90(float(0.25 * np.arctan2(s4_med, c4_med)))

        last = self._detections[-1]
        return VisionDetection(
            detected=True,
            x_m=x_med,
            y_m=y_med,
            yaw_mod_90_rad=yaw_med,
            contour_area_px=float(np.median(areas)),
            center_uv=last.center_uv,
            box4_uv=last.box4_uv,
            world_box4_m=last.world_box4_m,
            mode_used=f"{last.mode_used}_median{len(self._detections)}",
            confidence=float(np.median(confs)),
            roi_bbox=last.roi_bbox,
        )


@dataclass
class VisionLatchState:
    """Phase 0 Probe 0-C occlusion-safe pose latching rule."""

    latched_xy: np.ndarray
    latched_yaw: float
    is_latched: bool = False
    min_dxy_m: float = 0.090
    min_area_px: float = 200.0
    last_area_px: float = 0.0
    last_dxy_m: float = 999.0

    @classmethod
    def initial(cls, min_dxy_m: float = 0.090, min_area_px: float = 200.0) -> "VisionLatchState":
        return cls(
            latched_xy=np.array([0.30, 0.0], dtype=np.float64),
            latched_yaw=0.0,
            is_latched=False,
            min_dxy_m=float(min_dxy_m),
            min_area_px=float(min_area_px),
        )

    def update(
        self,
        det: VisionDetection,
        tcp_xy: np.ndarray,
        *,
        force: bool = False,
    ) -> tuple[np.ndarray, float, bool]:
        """Update latched pose if unoccluded (or forced at ready), otherwise latch previous."""
        tcp_2d = np.asarray(tcp_xy, dtype=np.float64).reshape(2)
        ref_xy = np.array([det.x_m, det.y_m], dtype=np.float64) if det.detected else self.latched_xy
        d_xy = float(np.linalg.norm(tcp_2d - ref_xy))
        self.last_dxy_m = d_xy
        self.last_area_px = float(det.contour_area_px)

        can_update = det.detected and (
            force or (d_xy >= self.min_dxy_m and det.contour_area_px >= self.min_area_px)
        )
        if can_update:
            self.latched_xy = np.array([det.x_m, det.y_m], dtype=np.float64)
            self.latched_yaw = float(det.yaw_mod_90_rad)
            self.is_latched = False
        else:
            self.is_latched = True
        return self.latched_xy.copy(), self.latched_yaw, self.is_latched


class MuJoCoStretchedTopCam:
    """Offline MuJoCo EGL top_view camera replicating 16:9 -> 640x480 4:3 stretch + perturbations."""

    def __init__(
        self,
        model: Any,
        *,
        cam_name: str = "top_view",
        capture_wh: tuple[int, int] = (1280, 720),
        output_wh: tuple[int, int] = (640, 480),
        brightness_range: tuple[float, float] = (1.0, 1.0),
        noise_sigma: float = 0.0,
        seed: int = 100,
    ) -> None:
        import mujoco

        self.model = model
        self.cam_name = cam_name
        self.capture_wh = (int(capture_wh[0]), int(capture_wh[1]))
        self.output_wh = (int(output_wh[0]), int(output_wh[1]))
        self.brightness_range = (float(brightness_range[0]), float(brightness_range[1]))
        self.noise_sigma = float(noise_sigma)
        self._rng = np.random.default_rng(seed)

        # Runtime-only framebuffer expansion (never modifies models/ XML files).
        if int(model.vis.global_.offwidth) < self.capture_wh[0]:
            model.vis.global_.offwidth = self.capture_wh[0]
        if int(model.vis.global_.offheight) < self.capture_wh[1]:
            model.vis.global_.offheight = self.capture_wh[1]

        self._renderer = mujoco.Renderer(
            model, height=self.capture_wh[1], width=self.capture_wh[0]
        )

    def set_rng(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def render_bgr(self, data: Any, *, apply_perturbation: bool = True) -> np.ndarray:
        """Render 16:9 top_view -> cv2.resize(640x480, INTER_AREA) BGR frame."""
        self._renderer.update_scene(data, camera=self.cam_name)
        rgb_16_9 = self._renderer.render()
        bgr_16_9 = cv2.cvtColor(rgb_16_9, cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr_16_9, self.output_wh, interpolation=cv2.INTER_AREA)

        if apply_perturbation:
            lo, hi = self.brightness_range
            if abs(lo - 1.0) > 1e-6 or abs(hi - 1.0) > 1e-6 or self.noise_sigma > 0.0:
                img_f = bgr.astype(np.float32)
                if abs(lo - 1.0) > 1e-6 or abs(hi - 1.0) > 1e-6:
                    scale = float(self._rng.uniform(lo, hi))
                    img_f *= scale
                if self.noise_sigma > 0.0:
                    img_f += self._rng.normal(0.0, self.noise_sigma, size=img_f.shape).astype(np.float32)
                bgr = np.clip(img_f, 0.0, 255.0).astype(np.uint8)
        return bgr

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class HybridCubeVision:
    """SO-101 top-camera cube detector supporting hybrid, hsv_only, and sim_mock modes."""

    def __init__(
        self,
        homography: HomographyCalibrator,
        *,
        mode: str = "hybrid",
        color_name: str = "green",
        hsv_ranges: Optional[Sequence[dict[str, Sequence[int]]]] = None,
        roi_pad_px: int = 14,
        min_contour_area_px: float = 80.0,
        latch_min_dxy_m: float = 0.090,
        latch_min_area_px: float = 200.0,
        multiframe_n: int = 5,
        fallback_to_hsv: bool = True,
        workspace_x_m: tuple[float, float] = (0.22, 0.44),
        workspace_y_m: tuple[float, float] = (-0.11, 0.11),
        spawn_margin_m: float = 0.030,
        spawn_residual_min_area_px: float = 200.0,
        sim_cam: Optional[MuJoCoStretchedTopCam] = None,
    ) -> None:
        if mode not in ("hybrid", "hsv_only", "sim_mock"):
            raise ValueError(f"Unsupported vision mode: {mode}")
        self.homography = homography
        self.mode = mode
        self.color_name = color_name
        self.hsv_ranges = list(hsv_ranges) if hsv_ranges is not None else list(HSV_COLOR_PRESETS[color_name])
        self.roi_pad_px = int(roi_pad_px)
        self.min_contour_area_px = float(min_contour_area_px)
        self.multiframe_n = int(multiframe_n)
        self.fallback_to_hsv = bool(fallback_to_hsv)
        self.workspace_x_m = (float(workspace_x_m[0]), float(workspace_x_m[1]))
        self.workspace_y_m = (float(workspace_y_m[0]), float(workspace_y_m[1]))
        self.spawn_margin_m = float(spawn_margin_m)
        self.spawn_residual_min_area_px = float(spawn_residual_min_area_px)
        self.sim_cam = sim_cam

        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.latch = VisionLatchState.initial(
            min_dxy_m=latch_min_dxy_m,
            min_area_px=latch_min_area_px,
        )
        self._workspace_mask_cache: Optional[tuple[tuple[int, int], np.ndarray]] = None

    def reset_latch(self) -> None:
        self.latch = VisionLatchState.initial(
            min_dxy_m=self.latch.min_dxy_m,
            min_area_px=self.latch.min_area_px,
        )

    def _get_workspace_mask(self, shape_hw: tuple[int, int]) -> np.ndarray:
        if self._workspace_mask_cache is not None and self._workspace_mask_cache[0] == shape_hw:
            return self._workspace_mask_cache[1]
        h, w = shape_hw
        x0, x1 = self.workspace_x_m
        y0, y1 = self.workspace_y_m
        corners_w = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        corners_uv = self.homography.world_points_to_pixel(corners_w, height_offset_m=0.0)
        poly = np.rint(corners_uv).astype(np.int32).reshape(-1, 1, 2)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, poly, 255)
        self._workspace_mask_cache = (shape_hw, mask)
        return mask

    def _segment_and_fit(
        self,
        frame_bgr: np.ndarray,
        roi_mask: Optional[np.ndarray],
        *,
        mode_label: str,
        confidence: float = 1.0,
        roi_bbox: Optional[tuple[int, int, int, int]] = None,
        min_area_px: Optional[float] = None,
    ) -> VisionDetection:
        mask = build_hsv_mask(frame_bgr, self.hsv_ranges)
        if roi_mask is not None:
            mask = cv2.bitwise_and(mask, roi_mask)
        # Gate 6 validated: MORPH_OPEN(3x3 ellipse) + largest contour removes noisy speckles
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return VisionDetection(detected=False, mode_used=mode_label, roi_bbox=roi_bbox)

        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        area_thresh = self.min_contour_area_px if min_area_px is None else float(min_area_px)
        if area < area_thresh or len(largest) < 4:
            return VisionDetection(
                detected=False, contour_area_px=area, mode_used=mode_label, roi_bbox=roi_bbox
            )

        cx_m, cy_m, yaw_m90, world_box4_m, pixel_box4_uv = self.homography.contour_to_world_xy_yaw(
            largest.reshape(-1, 2)
        )
        m = cv2.moments(largest)
        if m["m00"] > 1e-6:
            cu, cv = float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"])
        else:
            cu, cv = float(np.mean(pixel_box4_uv[:, 0])), float(np.mean(pixel_box4_uv[:, 1]))

        return VisionDetection(
            detected=True,
            x_m=cx_m,
            y_m=cy_m,
            yaw_mod_90_rad=yaw_m90,
            contour_area_px=area,
            center_uv=(cu, cv),
            box4_uv=pixel_box4_uv,
            world_box4_m=world_box4_m,
            mode_used=mode_label,
            confidence=float(confidence),
            roi_bbox=roi_bbox,
        )

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        yolo_bbox: Optional[Sequence[float]] = None,
        yolo_detected: bool = False,
        yolo_conf: float = 0.0,
        min_area_px: Optional[float] = None,
    ) -> VisionDetection:
        """Detect cube (x, y, yaw_mod_90) in a 640x480 BGR frame."""
        h, w = frame_bgr.shape[:2]

        if self.mode == "hybrid" and yolo_detected and yolo_bbox is not None and len(yolo_bbox) == 4:
            x1 = max(0, int(np.floor(float(yolo_bbox[0]))) - self.roi_pad_px)
            y1 = max(0, int(np.floor(float(yolo_bbox[1]))) - self.roi_pad_px)
            x2 = min(w, int(np.ceil(float(yolo_bbox[2]))) + self.roi_pad_px)
            y2 = min(h, int(np.ceil(float(yolo_bbox[3]))) + self.roi_pad_px)
            if x2 > x1 + 4 and y2 > y1 + 4:
                roi_mask = np.zeros((h, w), dtype=np.uint8)
                roi_mask[y1:y2, x1:x2] = 255
                det = self._segment_and_fit(
                    frame_bgr,
                    roi_mask,
                    mode_label="hybrid",
                    confidence=yolo_conf if yolo_conf > 0 else 1.0,
                    roi_bbox=(x1, y1, x2, y2),
                    min_area_px=min_area_px,
                )
                if det.detected or not self.fallback_to_hsv:
                    return det

        # hsv_only / sim_mock / hybrid fallback
        ws_mask = self._get_workspace_mask((h, w))
        label = "sim_mock" if self.mode == "sim_mock" else (
            "hybrid_hsv_fallback" if self.mode == "hybrid" else "hsv_only"
        )
        return self._segment_and_fit(
            frame_bgr,
            ws_mask,
            mode_label=label,
            confidence=1.0,
            min_area_px=min_area_px,
        )

    def detect_from_sim(self, mj_data: Any, *, apply_perturbation: bool = True) -> tuple[VisionDetection, np.ndarray]:
        """Render MuJoCo top_view (16:9->4:3 stretched) and run cube detection."""
        if self.sim_cam is None:
            raise RuntimeError("sim_cam is not configured for sim_mock detection.")
        frame = self.sim_cam.render_bgr(mj_data, apply_perturbation=apply_perturbation)
        det = self.detect(frame)
        return det, frame

    def detect_multiframe(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        yolo_bboxes: Optional[Sequence[Optional[Sequence[float]]]] = None,
        yolo_detected_flags: Optional[Sequence[bool]] = None,
        yolo_confs: Optional[Sequence[float]] = None,
    ) -> VisionDetection:
        """Run detection across N frames and aggregate via MultiFramePoseFilter."""
        flt = MultiFramePoseFilter(window_size=max(len(frames_bgr), self.multiframe_n))
        for i, frame in enumerate(frames_bgr):
            bbox = yolo_bboxes[i] if yolo_bboxes is not None else None
            ydet = yolo_detected_flags[i] if yolo_detected_flags is not None else False
            yconf = yolo_confs[i] if yolo_confs is not None else 0.0
            det = self.detect(frame, yolo_bbox=bbox, yolo_detected=ydet, yolo_conf=yconf)
            flt.push(det)
        return flt.aggregate()

    def update_latch(
        self,
        det: VisionDetection,
        tcp_xy: np.ndarray,
        *,
        force: bool = False,
    ) -> tuple[np.ndarray, float, bool]:
        return self.latch.update(det, tcp_xy, force=force)

    def check_cube_in_spawn(
        self,
        frame_bgr: np.ndarray,
        *,
        yolo_bbox: Optional[Sequence[float]] = None,
        yolo_detected: bool = False,
    ) -> tuple[bool, VisionDetection]:
        """Auxiliary empty-grip check: returns True if a cube remains in the spawn region."""
        det = self.detect(
            frame_bgr,
            yolo_bbox=yolo_bbox,
            yolo_detected=yolo_detected,
            min_area_px=self.spawn_residual_min_area_px,
        )
        if not det.detected:
            return False, det
        m = self.spawn_margin_m
        in_x = (SPAWN_X[0] - m) <= det.x_m <= (SPAWN_X[1] + m)
        in_y = (SPAWN_Y[0] - m) <= det.y_m <= (SPAWN_Y[1] + m)
        return bool(in_x and in_y), det

    def check_cube_in_target(
        self,
        frame_bgr: np.ndarray,
        *,
        yolo_bbox: Optional[Sequence[float]] = None,
        yolo_detected: bool = False,
        det: Optional[VisionDetection] = None,
    ) -> tuple[bool, float, VisionDetection]:
        """Post-release visual check: estimate 4-corner margin inside the 50x50 mm target square.

        ``det`` may carry a detection already computed on ``frame_bgr`` (same 10 Hz tick) to avoid
        running ``detect`` twice on one frame; when ``None`` the frame is detected here.
        """
        if det is None:
            det = self.detect(frame_bgr, yolo_bbox=yolo_bbox, yolo_detected=yolo_detected)
        if not det.detected:
            return False, -99.0, det
        if det.world_box4_m is not None:
            pts = det.world_box4_m
        else:
            c, s = np.cos(det.yaw_mod_90_rad), np.sin(det.yaw_mod_90_rad)
            rot = np.array([[c, -s], [s, c]], dtype=np.float64)
            local = np.array(
                [[-CUBE_HALF, -CUBE_HALF], [CUBE_HALF, -CUBE_HALF], [CUBE_HALF, CUBE_HALF], [-CUBE_HALF, CUBE_HALF]]
            )
            pts = np.array([det.x_m, det.y_m]) + local @ rot.T
        mx = TARGET_HALF - np.abs(pts[:, 0] - TARGET_XY[0])
        my = TARGET_HALF - np.abs(pts[:, 1] - TARGET_XY[1])
        margin_mm = float(min(np.min(mx), np.min(my)) * 1000.0)
        return bool(margin_mm >= 0.0), margin_mm, det

    def draw_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        det: Optional[VisionDetection] = None,
        *,
        phase: int = 0,
        tcp_xy: Optional[np.ndarray] = None,
        status_text: str = "",
    ) -> np.ndarray:
        """Render spawn/target zones, rotated cube box, yaw axis, and latch status onto frame."""
        vis = frame_bgr.copy()

        # Draw spawn region (yellow dashed-like rectangle)
        sp_corners = np.array([
            [SPAWN_X[0], SPAWN_Y[0]],
            [SPAWN_X[1], SPAWN_Y[0]],
            [SPAWN_X[1], SPAWN_Y[1]],
            [SPAWN_X[0], SPAWN_Y[1]],
        ], dtype=np.float64)
        sp_uv = np.rint(self.homography.world_points_to_pixel(sp_corners)).astype(np.int32)
        cv2.polylines(vis, [sp_uv.reshape(-1, 1, 2)], True, (0, 210, 255), 1, cv2.LINE_AA)

        # Draw 50x50 mm Advanced target square (cyan/blue)
        tg_corners = np.array([
            [TARGET_XY[0] - TARGET_HALF, TARGET_XY[1] - TARGET_HALF],
            [TARGET_XY[0] + TARGET_HALF, TARGET_XY[1] - TARGET_HALF],
            [TARGET_XY[0] + TARGET_HALF, TARGET_XY[1] + TARGET_HALF],
            [TARGET_XY[0] - TARGET_HALF, TARGET_XY[1] + TARGET_HALF],
        ], dtype=np.float64)
        tg_uv = np.rint(self.homography.world_points_to_pixel(tg_corners)).astype(np.int32)
        cv2.polylines(vis, [tg_uv.reshape(-1, 1, 2)], True, (255, 160, 0), 2, cv2.LINE_AA)

        # Draw red reference dot (0.270, 0.000)
        ru, rv = self.homography.world_xy_to_pixel(0.270, 0.000)
        cv2.drawMarker(vis, (int(round(ru)), int(round(rv))), (0, 0, 255), cv2.MARKER_CROSS, 12, 1)

        if det is not None and det.roi_bbox is not None:
            x1, y1, x2, y2 = det.roi_bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 0), 1)

        if det is not None and det.detected:
            if det.box4_uv is not None:
                box_i = np.rint(det.box4_uv).astype(np.int32)
                cv2.polylines(vis, [box_i.reshape(-1, 1, 2)], True, (0, 255, 0), 2, cv2.LINE_AA)
            cu, cv_p = int(round(det.center_uv[0])), int(round(det.center_uv[1]))
            cv2.circle(vis, (cu, cv_p), 3, (0, 0, 255), -1)
            # Draw orientation vector in world coords projected to pixels
            tip_x = det.x_m + 0.025 * np.cos(det.yaw_mod_90_rad)
            tip_y = det.y_m + 0.025 * np.sin(det.yaw_mod_90_rad)
            tu, tv = self.homography.world_xy_to_pixel(
                tip_x, tip_y, height_offset_m=self.homography.default_cube_height_offset_m
            )
            cv2.arrowedLine(vis, (cu, cv_p), (int(round(tu)), int(round(tv))), (0, 255, 255), 2, tipLength=0.25)

        if tcp_xy is not None:
            tu, tv = self.homography.world_xy_to_pixel(float(tcp_xy[0]), float(tcp_xy[1]))
            cv2.drawMarker(vis, (int(round(tu)), int(round(tv))), (255, 0, 255), cv2.MARKER_DIAMOND, 10, 2)

        # Header HUD
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 44), (15, 15, 15), -1)
        lx, ly = float(self.latch.latched_xy[0]), float(self.latch.latched_xy[1])
        lyaw = float(np.degrees(self.latch.latched_yaw))
        latch_str = "LATCHED" if self.latch.is_latched else "LIVE"
        line1 = f"Phase {phase} | {latch_str} | Cube=({lx*1000:.1f},{ly*1000:.1f})mm yaw={lyaw:+.1f}deg"
        cv2.putText(vis, line1, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 180), 1, cv2.LINE_AA)
        area_s = f"area={det.contour_area_px:.0f}px mode={det.mode_used}" if det is not None else "no-det"
        line2 = f"{area_s} | {status_text}" if status_text else area_s
        cv2.putText(vis, line2, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
        return vis
