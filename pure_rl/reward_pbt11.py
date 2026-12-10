"""Reward pbt11: pbt10 (pbt9's reward, gripperframe x bound 0.45) with the carry range over the whole workspace.

pbt9 s20060 (3.0M, no success) lifted 55-84 mm but dragged the cube 190-200 mm from the target and parked there:
stage 2's far term max(0, 1 - (e + dz) / 150 mm) is 0 beyond 150 mm, and near = W / (W + hypot(e, u)) is ~0.1, so
nothing pulled the held cube back. pbt11 sets CARRY_E_MAX to 300 mm: the farthest cube-out corner from the target
(x 0.14, y +-0.13) is 284 mm away, so far > 0 anywhere a held cube can be. Everything else is pbt9's
(pbt8 potential + height credit to 40 mm, drag 1.0/mm from stage 1, 0.3/mm in stage 0 after the first success).
config_pbt11.yaml = config_pbt10.yaml + training.target_entropy -3 (SB3 default -4 for the 4D action): pbt9's std
fell 0.045 -> 0.013 by 3M while its grasp rate swung 0-0.65.
User decision 2026-12-10 ("위에꺼 다 반영").
"""

from __future__ import annotations

from .reward_pbt8 import HeightCreditPotential

PBT11_VERSION = "pbt11"
CARRY_E_MAX_M = 0.30


class WideCarryPotential(HeightCreditPotential):
    carry_e_max = CARRY_E_MAX_M
