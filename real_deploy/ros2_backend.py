"""ROS 2 Humble robot backend for the SO-101 (Week 6 ``arm_driver`` / Week 9 ``arm_io``).

Ported verbatim from ``so101-pick-place-rl/real_deploy/ros2_node.py`` (``ROS2RobotBackend``)
without the legacy 24D policy controller. ``rclpy`` is imported lazily so the sim loopback and
tests run without ROS 2 installed.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Optional

import numpy as np

from pure_rl.action import DRIVER_CONTROL_HZ, JOINT_NAMES
from pure_rl.latency import JOINT_STATE_PERIOD_S

DRIVER_PROFILES: dict[str, dict[str, Any]] = {
    "arm_io": {
        "joint_state_topic": "/real/joint_states",
        "joint_target_topic": "/joint_targets",
        "torque_mode": "service_setbool",
        "torque_endpoint": "/robot/set_torque",
        "publish_hz": 20.0,
        "control_hz": 30.0,
        "command_timeout_ms": 0.0,
        "max_vel_rad_s": [0.35, 0.35, 0.35, 0.45, 0.55, 0.60],
    },
    "arm_driver": {
        "joint_state_topic": "/joint_states",
        "joint_target_topic": "/joint_targets",
        "torque_mode": "topic_bool",
        "torque_endpoint": "/safety/torque_enable",
        "publish_hz": 1 / JOINT_STATE_PERIOD_S,  # Week 6 joint state rate
        "control_hz": DRIVER_CONTROL_HZ,  # Week 6 hardware control rate
        "command_timeout_ms": 300.0,
        "max_vel_rad_s": [1.0, 1.0, 1.0, 1.5, 2.0, 2.0],
    },
}


class SafetyViolationError(RuntimeError):
    """Raised when a planned or measured state violates safety bounds."""


class CommunicationTimeoutError(RuntimeError):
    """Raised when robot joint state heartbeat exceeds watchdog timeout."""


class ROS2RobotBackend:
    """ROS 2 Humble backend compatible with both Week 9 arm_io and Week 6 arm_driver."""

    def __init__(
        self,
        *,
        driver: str = "arm_io",
        cube_class: str = "cube1",
        top_cam_topic: str = "/top_cam",
        debug_image_topic: str = "/real_deploy/debug_image",
        comm_timeout_s: float = 0.5,
        dry_run: bool = False,
    ) -> None:
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.qos import qos_profile_sensor_data
            from cv_bridge import CvBridge
            from sensor_msgs.msg import Image, JointState
            from std_msgs.msg import Bool, Float32, Float32MultiArray
            from std_srvs.srv import SetBool
        except ImportError as exc:
            raise RuntimeError(
                "ROS 2 Python packages (rclpy, cv_bridge, sensor_msgs, std_msgs, std_srvs) "
                "are not available in this environment. Source ROS 2 Humble or use --sim-loopback."
            ) from exc

        if driver not in DRIVER_PROFILES:
            raise ValueError(f"Unsupported driver: {driver}")

        self._rclpy = rclpy
        self._JointState = JointState
        self._Bool = Bool
        self._SetBool = SetBool
        self._bridge = CvBridge()

        self.driver = driver
        self.profile = DRIVER_PROFILES[driver]
        self.comm_timeout_s = float(comm_timeout_s)
        self.dry_run = bool(dry_run)

        if not rclpy.ok():
            rclpy.init()

        self._lock = threading.Lock()
        self._latest_joints: Optional[np.ndarray] = None
        self._last_joint_time: Optional[float] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._yolo_detected = False
        self._yolo_bbox: Optional[list[float]] = None
        self._yolo_conf = 0.0
        self._episode_t0 = time.monotonic()
        self._stop_event = threading.Event()
        self._torque_enabled = False

        node = Node("so101_pure_rl_node")
        self._node = node

        # Joint state subscription
        node.create_subscription(
            JointState,
            self.profile["joint_state_topic"],
            self._on_joint_state,
            10,
        )
        # Joint target publisher
        self._target_pub = node.create_publisher(
            JointState,
            self.profile["joint_target_topic"],
            10,
        )
        # Torque interface (arm_io uses SetBool service; arm_driver uses Bool topic)
        if self.profile["torque_mode"] == "service_setbool":
            self._torque_client = node.create_client(SetBool, self.profile["torque_endpoint"])
            self._torque_pub = None
        else:
            self._torque_pub = node.create_publisher(Bool, self.profile["torque_endpoint"], 10)
            self._torque_client = None

        # Top camera and Week 7 YOLO detection topics
        node.create_subscription(Image, top_cam_topic, self._on_top_cam, qos_profile_sensor_data)
        prefix = f"/vision/{cube_class}"
        node.create_subscription(Bool, f"{prefix}/detected", self._on_yolo_detected, 10)
        node.create_subscription(Float32MultiArray, f"{prefix}/bbox", self._on_yolo_bbox, 10)
        node.create_subscription(Float32, f"{prefix}/confidence", self._on_yolo_conf, 10)
        self._debug_pub = node.create_publisher(Image, debug_image_topic, qos_profile_sensor_data)

        # Spin ROS callbacks on a dedicated daemon thread so controller loop stays deterministic
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(node)
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()

        node.get_logger().info(
            f"ROS2RobotBackend started | driver={driver} | "
            f"state={self.profile['joint_state_topic']} | target={self.profile['joint_target_topic']} | "
            f"dry_run={self.dry_run}"
        )

    def _spin_loop(self) -> None:
        while not self._stop_event.is_set() and self._rclpy.ok():
            try:
                self._executor.spin_once(timeout_sec=0.02)
            except Exception:
                break

    def _on_joint_state(self, msg: Any) -> None:
        if len(msg.name) != len(msg.position):
            return
        mapping = {
            name: float(pos)
            for name, pos in zip(msg.name, msg.position)
            if name in JOINT_NAMES and math.isfinite(float(pos))
        }
        if all(name in mapping for name in JOINT_NAMES):
            ordered = np.array([mapping[name] for name in JOINT_NAMES], dtype=np.float64)
            with self._lock:
                self._latest_joints = ordered
                self._last_joint_time = time.monotonic()

    def _on_top_cam(self, msg: Any) -> None:
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception:
            return
        with self._lock:
            self._latest_frame = frame

    def _on_yolo_detected(self, msg: Any) -> None:
        with self._lock:
            self._yolo_detected = bool(msg.data)
            if not self._yolo_detected:
                self._yolo_bbox = None

    def _on_yolo_bbox(self, msg: Any) -> None:
        vals = list(msg.data)
        if len(vals) == 4 and all(math.isfinite(float(v)) for v in vals):
            with self._lock:
                self._yolo_bbox = [float(v) for v in vals]

    def _on_yolo_conf(self, msg: Any) -> None:
        with self._lock:
            self._yolo_conf = float(msg.data)

    def wait_for_ready(self, timeout_s: float = 5.0, require_camera: bool = True) -> None:
        """Block until initial joint states (and top_cam frame if required) arrive."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            with self._lock:
                has_j = self._latest_joints is not None
                has_c = (not require_camera) or (self._latest_frame is not None)
            if has_j and has_c:
                self._episode_t0 = time.monotonic()
                return
            time.sleep(0.02)
        raise CommunicationTimeoutError(
            f"Timed out waiting for {self.profile['joint_state_topic']}"
            + (" and /top_cam" if require_camera else "")
        )

    def reset_clock(self) -> None:
        self._episode_t0 = time.monotonic()

    def get_time_s(self) -> float:
        return float(time.monotonic() - self._episode_t0)

    def check_watchdog(self) -> None:
        with self._lock:
            last = self._last_joint_time
        if last is None:
            raise CommunicationTimeoutError("No joint state received yet.")
        age = time.monotonic() - last
        if age > self.comm_timeout_s:
            raise CommunicationTimeoutError(
                f"Joint state stale ({age:.3f}s > {self.comm_timeout_s:.3f}s watchdog limit)."
            )

    def get_joint_positions(self) -> np.ndarray:
        self.check_watchdog()
        with self._lock:
            assert self._latest_joints is not None
            return self._latest_joints.copy()

    def send_joint_target(self, q6: np.ndarray, dt_s: float) -> None:
        t_start = time.monotonic()
        if not self.dry_run:
            msg = self._JointState()
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.name = list(JOINT_NAMES)
            msg.position = [float(v) for v in np.asarray(q6, dtype=np.float64).reshape(6)]
            self._target_pub.publish(msg)
        # Keep publishing pace accurate and respect arm_driver 300 ms timeout
        remain = float(dt_s) - (time.monotonic() - t_start)
        if remain > 0.0:
            time.sleep(remain)

    def get_camera_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def get_yolo_detection(self) -> tuple[bool, Optional[list[float]], float]:
        with self._lock:
            bbox = None if self._yolo_bbox is None else list(self._yolo_bbox)
            return self._yolo_detected, bbox, self._yolo_conf

    def publish_debug_image(self, frame_bgr: np.ndarray) -> None:
        try:
            msg = self._bridge.cv2_to_imgmsg(frame_bgr, encoding="bgr8")
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.header.frame_id = "top_camera"
            self._debug_pub.publish(msg)
        except Exception:
            pass

    def enable_torque(self) -> bool:
        if self.dry_run:
            self._node.get_logger().info("[dry-run] Skipping torque ON.")
            return False
        if self.profile["torque_mode"] == "service_setbool":
            assert self._torque_client is not None
            if not self._torque_client.wait_for_service(timeout_sec=3.0):
                raise RuntimeError(f"Torque service {self.profile['torque_endpoint']} unavailable.")
            req = self._SetBool.Request()
            req.data = True
            fut = self._torque_client.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 3.0:
                time.sleep(0.02)
            if not fut.done() or not fut.result().success:
                msg = fut.result().message if fut.done() else "timeout"
                raise RuntimeError(f"Torque ON failed: {msg}")
            self._torque_enabled = True
            self._node.get_logger().info(f"Torque ON via service: {fut.result().message}")
            return True
        assert self._torque_pub is not None
        self._torque_pub.publish(self._Bool(data=True))
        time.sleep(0.15)
        self._torque_enabled = True
        self._node.get_logger().info("Torque ON published on /safety/torque_enable")
        return True

    def disable_torque(self) -> None:
        if self.dry_run:
            return
        try:
            if self.profile["torque_mode"] == "service_setbool" and self._torque_client is not None:
                if self._torque_client.service_is_ready():
                    req = self._SetBool.Request()
                    req.data = False
                    fut = self._torque_client.call_async(req)
                    t0 = time.monotonic()
                    while not fut.done() and time.monotonic() - t0 < 2.0:
                        time.sleep(0.02)
            elif self._torque_pub is not None:
                self._torque_pub.publish(self._Bool(data=False))
                time.sleep(0.05)
            self._torque_enabled = False
            self._node.get_logger().warning("Servo torque disabled safely.")
        except Exception as exc:
            self._node.get_logger().error(f"Failed to disable torque cleanly: {exc}")

    def close(self) -> None:
        self.disable_torque()
        self._stop_event.set()
        self._spin_thread.join(timeout=1.0)
        self._executor.remove_node(self._node)
        self._node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()


