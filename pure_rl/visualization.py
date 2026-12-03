"""Top / Front / 3/4 camera overlay renderer for the 20 Hz Pick-and-Place env (docs/archive/pure_rl_10hz_design.md §7.1).

* ``top_view_bgr``    : top camera + spawn region, 50x50 mm target, GT cube box, last observed
                        cube, TCP marker and HUD lines.
* ``front_view_bgr``  : the robot's ``front_view`` camera.
* ``external_view_bgr``: fixed external 3/4 view ``MjvCamera(lookat=[0.31, 0, 0.08], distance=0.72,
                        azimuth=140, elevation=-28)``.
* ``submission_frame``: 3/4 + top dual layout with the mandatory HUD
                        (Trial # / Seed / elapsed time / Hold 0.00~2.00 s).
* ``EpisodeVideoWriter``: 1.0x (20 fps = one frame per 0.05 s control step) MP4 writer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import cv2
import mujoco
import numpy as np

from .timing import CONTROL_HZ, DT
from .kinematics import CUBE_HALF, SPAWN_X, SPAWN_Y, SURFACE_Z, TARGET_HALF, TARGET_XY

FRAME_W = 640
FRAME_H = 480

TARGET_COLOR = (255, 160, 0)
SPAWN_COLOR = (0, 210, 255)
CUBE_COLOR = (40, 225, 40)
LATCH_COLOR = (0, 140, 255)
TCP_COLOR = (255, 0, 255)
TEXT_COLOR = (245, 245, 245)

EXTERNAL_CAMERA = {"lookat": (0.31, 0.0, 0.08), "distance": 0.72, "azimuth": 140.0, "elevation": -28.0}


# ----------------------------------------------------------------------------- drawing helpers
def outlined_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] = TEXT_COLOR,
    scale: float = 0.48,
) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _int_pts(uv: np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(uv, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)


def _rect_world(cx: float, cy: float, hx: float, hy: float, z: float) -> np.ndarray:
    return np.array(
        [[cx - hx, cy - hy, z], [cx + hx, cy - hy, z], [cx + hx, cy + hy, z], [cx - hx, cy + hy, z]],
        dtype=np.float64,
    )


class CameraProjector:
    """Pinhole projection of world points into a named fixed MuJoCo camera image."""

    def __init__(self, model: mujoco.MjModel, cam_name: str, width: int = FRAME_W, height: int = FRAME_H) -> None:
        self.cam_id = int(model.camera(cam_name).id)
        self.fovy = float(model.cam_fovy[self.cam_id])
        self.width = int(width)
        self.height = int(height)

    def project(self, data: mujoco.MjData, pts_world: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
        pos = data.cam_xpos[self.cam_id]
        rot = data.cam_xmat[self.cam_id].reshape(3, 3)  # columns: cam x (right), y (up), z (backward)
        pc = (pts - pos) @ rot
        depth = np.maximum(-pc[:, 2], 1e-6)
        f = 0.5 * self.height / np.tan(0.5 * np.radians(self.fovy))
        u = 0.5 * self.width + f * pc[:, 0] / depth
        v = 0.5 * self.height - f * pc[:, 1] / depth
        return np.stack([u, v], axis=1)


class SceneRenderer:
    """Offscreen renderer bound to one ``PureRLPickPlace20HzEnv`` (EGL compatible)."""

    def __init__(self, environment: Any, width: int = FRAME_W, height: int = FRAME_H) -> None:
        self.env = environment
        self.model = environment.model
        self.width = int(width)
        self.height = int(height)
        if int(self.model.vis.global_.offwidth) < self.width:
            self.model.vis.global_.offwidth = self.width
        if int(self.model.vis.global_.offheight) < self.height:
            self.model.vis.global_.offheight = self.height
        self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        self._top = CameraProjector(self.model, "top_view", self.width, self.height)
        self._ext_cam = mujoco.MjvCamera()
        self._ext_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._ext_cam.lookat[:] = EXTERNAL_CAMERA["lookat"]
        self._ext_cam.distance = float(EXTERNAL_CAMERA["distance"])
        self._ext_cam.azimuth = float(EXTERNAL_CAMERA["azimuth"])
        self._ext_cam.elevation = float(EXTERNAL_CAMERA["elevation"])

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _render(self, camera: Any) -> np.ndarray:
        self._renderer.update_scene(self.env.data, camera=camera)
        return cv2.cvtColor(self._renderer.render(), cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------------ views
    def front_view_bgr(self) -> np.ndarray:
        return self._render("front_view")

    def external_view_bgr(self) -> np.ndarray:
        return self._render(self._ext_cam)

    def top_view_bgr(self, lines: Iterable[str] = ()) -> np.ndarray:
        frame = self._render("top_view")
        data = self.env.data
        z0 = SURFACE_Z + 1e-4

        # spawn region (yellow) and 50x50 mm target square (orange/blue)
        sx, sy = 0.5 * (SPAWN_X[0] + SPAWN_X[1]), 0.5 * (SPAWN_Y[0] + SPAWN_Y[1])
        spawn = _rect_world(sx, sy, 0.5 * (SPAWN_X[1] - SPAWN_X[0]), 0.5 * (SPAWN_Y[1] - SPAWN_Y[0]), z0)
        cv2.polylines(frame, [_int_pts(self._top.project(data, spawn))], True, SPAWN_COLOR, 1, cv2.LINE_AA)
        target = _rect_world(float(TARGET_XY[0]), float(TARGET_XY[1]), TARGET_HALF, TARGET_HALF, z0)
        cv2.polylines(frame, [_int_pts(self._top.project(data, target))], True, TARGET_COLOR, 2, cv2.LINE_AA)

        # ground-truth cube top face
        mon = self.env.mon
        corners = mon.cube_corners(data)
        top4 = corners[np.argsort(corners[:, 2])[4:]]
        uv = self._top.project(data, top4)
        hull = cv2.convexHull(np.rint(uv).astype(np.int32))
        cv2.polylines(frame, [hull], True, CUBE_COLOR, 2, cv2.LINE_AA)

        # last observed cube position used by the policy
        lxy = np.asarray(self.env.cube_observation.xy, dtype=np.float64)
        luv = self._top.project(data, np.array([[lxy[0], lxy[1], SURFACE_Z + 2 * CUBE_HALF]]))[0]
        cv2.drawMarker(frame, tuple(int(round(v)) for v in luv), LATCH_COLOR, cv2.MARKER_TILTED_CROSS, 14, 2)

        # TCP (ground truth gripper frame)
        tcp = data.site_xpos[self.env.action_interface.sid_eef].copy()
        tuv = self._top.project(data, tcp[None, :])[0]
        cv2.drawMarker(frame, tuple(int(round(v)) for v in tuv), TCP_COLOR, cv2.MARKER_DIAMOND, 12, 2)

        for i, line in enumerate(lines):
            outlined_text(frame, str(line), (8, 22 + 22 * i))
        return frame


# ----------------------------------------------------------------------------- HUD / layout
def hud_lines(
    *,
    trial: Optional[int],
    seed: Optional[int],
    info: dict[str, Any],
    action: Optional[np.ndarray] = None,
    title: str = "",
) -> list[str]:
    hold_steps = int(info.get("hold_steps", 0))
    hold_s = hold_steps * DT
    elapsed = float(info.get("elapsed_time_s", 0.0))
    head = []
    if title:
        head.append(title)
    trial_s = f"Trial #{trial}" if trial is not None else "Trial -"
    seed_s = f"Seed {seed}" if seed is not None else "Seed -"
    lines = head + [
        f"{trial_s} | {seed_s} | t={elapsed:5.2f}s | Hold {hold_s:4.2f}/2.00s",
        (
            f"stage={info.get('stage_idx', 0)} lifted={bool(info.get('has_lifted', False))} "
            f"visible={bool(info.get('observation_visible', True))} margin={float(info.get('margin_mm', -99.0)):+.1f}mm"
        ),
    ]
    if action is not None:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        lines.append("a=[" + ", ".join(f"{v:+.2f}" for v in a) + "]")
    if info.get("is_success", False):
        lines.append("SUCCESS (2.00 s hold)")
    elif info.get("failure_reason"):
        lines.append(f"FAIL: {info['failure_reason']}")
    return lines


def submission_frame(renderer: SceneRenderer, lines: Sequence[str]) -> np.ndarray:
    """External 3/4 view (left) + annotated top view (right), HUD on the 3/4 panel."""
    ext = renderer.external_view_bgr()
    for i, line in enumerate(lines):
        outlined_text(ext, str(line), (8, 22 + 22 * i))
    top = renderer.top_view_bgr(())
    outlined_text(top, "top_view", (8, top.shape[0] - 10), (200, 200, 200), 0.42)
    return np.hstack([ext, top])


def summary_card(rows: Sequence[dict[str, Any]], size_wh: tuple[int, int], title: str) -> np.ndarray:
    """End-of-video summary: per-trial ``is_success`` / ``is_success_rule`` / reason / time."""
    w, h = size_wh
    card = np.full((h, w, 3), 18, dtype=np.uint8)
    outlined_text(card, title, (20, 36), (0, 255, 180), 0.8)
    n = len(rows)
    n_ok = sum(bool(r.get("is_success", False)) for r in rows)
    n_rule = sum(bool(r.get("is_success_rule", False)) for r in rows)
    outlined_text(
        card,
        f"success {n_ok}/{n} ({100.0 * n_ok / max(1, n):.0f}%) | rule {n_rule}/{n}",
        (20, 70),
        (255, 255, 255),
        0.65,
    )
    y = 105
    for i, r in enumerate(rows):
        ok = bool(r.get("is_success", False))
        reason = r.get("failure_reason") or ("success" if ok else "timeout_30s")
        margin = r.get("margin_mm")
        margin_text = "--" if margin is None else f"{float(margin):+.1f}mm"
        line = (
            f"#{i + 1:02d} seed={r.get('seed')} success={ok} rule={bool(r.get('is_success_rule', False))} "
            f"t={float(r.get('elapsed_time_s', 0.0)):5.2f}s margin={margin_text} "
            f"col={bool(r.get('collision', False))} | {reason}"
        )
        outlined_text(card, line, (20, y), (80, 255, 80) if ok else (80, 80, 255), 0.5)
        y += 26
        if y > h - 10:
            break
    return card


class EpisodeVideoWriter:
    """1.0x MP4 writer: one frame per 0.05 s control step at 20 fps (no speed-up, no edits)."""

    def __init__(self, path: str | Path, fps: float = CONTROL_HZ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self._writer: Optional[cv2.VideoWriter] = None
        self._size: Optional[tuple[int, int]] = None
        self.frames = 0

    def write(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        if self._writer is None:
            self._size = (w, h)
            self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self._size)
            if not self._writer.isOpened():
                raise RuntimeError(f"Could not open MP4 writer: {self.path}")
        if (w, h) != self._size:
            frame_bgr = cv2.resize(frame_bgr, self._size, interpolation=cv2.INTER_AREA)
        self._writer.write(np.ascontiguousarray(frame_bgr))
        self.frames += 1

    def hold(self, frame_bgr: np.ndarray, seconds: float) -> None:
        for _ in range(max(1, int(round(seconds * self.fps)))):
            self.write(frame_bgr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
