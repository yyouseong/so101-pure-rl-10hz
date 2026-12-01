"""Real SO-101 ROS 2 adapters reused by the 10 Hz pure-RL controller (design doc §6).

Ported from the previous ``so101-pick-place-rl/real_deploy`` package with imports switched to
``pure_rl.kinematics``. Only the vision / homography / ROS 2 I/O layers live here; the policy
loop itself is ``pure_rl.real_controller``.
"""

__version__ = "2.0.0"
