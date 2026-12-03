"""Timing shared by simulation, evaluation and deployment."""

from .action import FRAME_SKIP

MODEL_TIMESTEP_S = 0.002  # models_pick_place/physicai_arm.xml option timestep
DT = FRAME_SKIP * MODEL_TIMESTEP_S  # week11 control.frame_skip × MJCF timestep
CONTROL_HZ = 1 / DT
EPISODE_TIME_LIMIT_S = 30.0  # TERM_PROJECT.pdf time limit
HOLD_TIME_S = 2.0  # TERM_PROJECT.pdf release hold
MAX_STEPS = round(EPISODE_TIME_LIMIT_S / DT)
HOLD_STEPS_REQUIRED = round(HOLD_TIME_S / DT)
HOLD_SUBSTEPS_REQUIRED = round(HOLD_TIME_S / MODEL_TIMESTEP_S)
