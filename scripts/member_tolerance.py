"""Noise-tolerant member acceptance.

A member used to be kept only if the online soup's dev loss went down by > 1e-6. On a small dev set (e.g. 207 rows)
a member that helps on the test can look marginally worse from noise: on Qwen2.5-1.5B-Instruct all six members
were rejected by 0.02-0.15% of the dev loss and the run shipped a 1-model soup, while the king kept 8 models and won
by 2.1% on the test.

A member is now kept when the soup with it is not worse than the best soup so far by more than
    tol = min(Z * se, CAP_REL * best)        (paired per-row standard error of the dev-loss change)
    tol = FALLBACK_REL * best                (no per-row losses)
Anchoring on the best soup seen bounds the total drift to one tolerance. Clearly worse members (pythia: 1-14%) are
still rejected. Switch: SN56_MEMBER_TOL (default on)."""
import math
import os
from typing import Optional

import release_defaults

_FALSY = ("0", "false", "no", "off")


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


Z = _float("SN56_MEMBER_TOL_Z", 1.0)
CAP_REL = _float("SN56_MEMBER_TOL_CAP", 0.002)
FALLBACK_REL = _float("SN56_MEMBER_TOL_FALLBACK", 0.0005)


def enabled() -> bool:
    return release_defaults.raw("SN56_MEMBER_TOL").strip().lower() not in _FALSY


def tolerance(best: float, se: Optional[float]) -> float:
    best = abs(float(best))
    if se is not None and math.isfinite(float(se)) and float(se) > 0:
        return min(Z * float(se), CAP_REL * best)
    return FALLBACK_REL * best


def decide(trial: Optional[float], current: Optional[float], best: Optional[float],
           se: Optional[float]) -> tuple:
    """(accept, tol, anchor). Strict rule when disabled or inputs are missing."""
    ok = trial is not None and math.isfinite(float(trial)) and current is not None
    if not ok:
        return False, 0.0, None
    strict = float(trial) < float(current) - 1e-6
    if not enabled() or best is None or not math.isfinite(float(best)):
        return strict, 0.0, current
    anchor = min(float(best), float(current))
    tol = tolerance(anchor, se)
    return bool(strict or float(trial) <= anchor + tol), tol, anchor
