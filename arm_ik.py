"""Fixed-base arm. X points right and Y points up from the shoulder, in cm."""
import math
from typing import NamedTuple


UPPER_CM = 20.0
FOREARM_CM = 10.0
MIN_REACH_CM = 12.0
MAX_REACH_CM = UPPER_CM + FOREARM_CM
WRIST_FORWARD_DEG = 180.0


class ArmPose(NamedTuple):
    shoulder: float
    elbow: float
    wrist: float

    @property
    def wrist_at_limit(self):
        forearm_pitch = self.shoulder + self.elbow - 180.0
        return abs(forearm_pitch + self.wrist - WRIST_FORWARD_DEG) > 0.01


def solve(x, y):
    """Return the old arm's elbow branch and wrist compensation, or None if unreachable."""
    reach = math.hypot(x, y)
    if not MIN_REACH_CM <= reach <= MAX_REACH_CM:
        return None
    cosine = (reach**2 - UPPER_CM**2 - FOREARM_CM**2) / (2 * UPPER_CM * FOREARM_CM)
    bend = math.acos(max(-1.0, min(1.0, cosine)))
    shoulder = math.degrees(math.atan2(y, x) + math.atan2(FOREARM_CM * math.sin(bend),
                                                          UPPER_CM + FOREARM_CM * math.cos(bend)))
    if not 0 <= shoulder <= 150:  # firmware adds the original +30 degree shoulder trim
        return None
    elbow = 180.0 - math.degrees(bend)
    forearm_pitch = shoulder - math.degrees(bend)
    wrist = max(0.0, min(180.0, WRIST_FORWARD_DEG - forearm_pitch))
    return ArmPose(shoulder, elbow, wrist)
