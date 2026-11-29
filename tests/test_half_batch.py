"""CPU checks for v8.5 half_batch.py. Run: python tests/test_half_batch.py"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import half_batch as hb

# accumulation first, then the micro batch, stop at 1 x 1
assert hb.halve(8, 2) == (8, 1)
assert hb.halve(4, 2) == (4, 1)
assert hb.halve(16, 1) == (8, 1)
assert hb.halve(8, 4) == (8, 2)
assert hb.halve(3, 1) == (1, 1)
assert hb.halve(1, 1) is None


def plan(micro, accum, ws=1, n_rows=6462, row_tokens=1224.0):
    return SimpleNamespace(micro=micro, accum=accum, rows=micro * accum * ws, n_rows=n_rows, row_tokens=row_tokens,
                           tokens_est=micro * accum * ws * row_tokens, steps_per_epoch=n_rows // (micro * accum * ws))


# Qwen-Math on the fast node: 8 x 2 = 16 rows, 403 steps/epoch -> 8 rows, 807 steps/epoch (the winner's step count)
p, v3 = plan(8, 2), SimpleNamespace(micro=8, accum=2, rows=16, tokens_est=0.0, steps_per_epoch=0)
why = hb.apply(p, 1, big_data=False, v3=v3)
assert (p.micro, p.accum, p.rows, p.steps_per_epoch) == (8, 1, 8, 807), (why, vars(p))
assert (v3.micro, v3.accum, v3.rows, v3.steps_per_epoch) == (8, 1, 8, 807) and v3.tokens_est == p.tokens_est == 8 * 1224.0
# Qwen2/RAG: 4 x 2 = 8 rows on 20345 rows -> 2543 -> 5086 steps/epoch
p = plan(4, 2, n_rows=20345, row_tokens=2907.0); hb.apply(p, 1, big_data=False)
assert (p.rows, p.steps_per_epoch) == (4, 5086), vars(p)
# v8.6 floor: slow GPU picks 4 x 1 on Qwen2 -> stays 4 rows; 8 x 1 on Math -> 4 rows (allowed)
p = plan(4, 1, n_rows=20345); assert hb.apply(p, 1, big_data=False).startswith("at_floor") and p.rows == 4, vars(p)
p = plan(8, 1); hb.apply(p, 1, big_data=False); assert p.rows == 4, vars(p)
p = plan(2, 2); assert hb.apply(p, 1, big_data=False).startswith("at_floor") and p.rows == 4
assert hb.min_rows() == 4
# untouched: multi-GPU (8B on 2 GPUs), big data, already 1 x 1, switch off
for args, want in (((plan(2, 1, ws=2), 2, False), "multi_gpu"), ((plan(8, 2), 1, True), "big_data"),
                   ((plan(1, 1), 1, False), "at_minimum")):
    p0 = args[0]; r0 = p0.rows
    got = hb.apply(*args); assert got.startswith(want) and p0.rows == r0, (want, got)
os.environ[hb.ENV] = "0"
p = plan(8, 2); assert hb.apply(p, 1, False) == "off" and p.rows == 16
del os.environ[hb.ENV]
assert hb.enabled(), "v8.5 default should be on"
print("ALL OK half_batch")
