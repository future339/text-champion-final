"""Big-dataset mode: fastest batch + main run held to its horizon, and no change at all for small datasets."""
import importlib
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

# probe ladder like a 0.5B model on an H100: speed keeps rising with the batch, 32 is within 90% of... not quite 64
TRIES = [{"micro": m, "accum": 1, "fits": True, "secs": s, "tok_s": m * 300 / s}
         for m, s in ((8, 0.090), (16, 0.150), (32, 0.250), (64, 0.455), (128, 0.920))]


def _fresh(monkeypatch, **env):
    for k in ("SN56_BIG_DATA", "SN56_BIG_DATA_MIN_ROWS", "SN56_BIG_DATA_PACKED_MIN_ROWS", "SN56_BIG_DATA_BATCH_CLOCK",
              "SN56_BIG_DATA_RUN_SHARE"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    import big_data
    importlib.reload(big_data)
    import batch_policy
    importlib.reload(batch_policy)
    return big_data, batch_policy


def _plan(bp, n_rows, total_secs=3600.0):
    # as in train_instruct: the candidates are pre-cut to the probe's own 90% pick, the ladder is the full probe
    probe_pick = bp.choose_rung_read(TRIES, bp.throughput_frac(), ladder=TRIES)[0][0]
    cut = [t for t in TRIES if t["micro"] <= probe_pick]
    return bp.plan_v3(cut, world_size=1, n_rows=n_rows, row_tokens=300.0, total_secs=total_secs, epochs_plan=2.5,
                      ladder=TRIES)


def test_big_dataset_takes_the_fastest_batch(monkeypatch):
    bd, bp = _fresh(monkeypatch)
    off = _fresh(monkeypatch, SN56_BIG_DATA="0")[1]
    base = _plan(off, 74000)
    bd, bp = _fresh(monkeypatch)
    big = _plan(bp, 74000)
    best = max(TRIES, key=lambda t: t["tok_s"])["micro"]
    assert bd.batch_armed() and big.branch == "big_data"
    assert big.micro == best and big.micro > base.micro
    assert big.b_thr_micro == big.micro          # the noise cap cannot pull it back below the fastest batch


def test_small_dataset_is_unchanged(monkeypatch):
    off = _plan(_fresh(monkeypatch, SN56_BIG_DATA="0")[1], 8400)
    bd, bp = _fresh(monkeypatch)
    on = _plan(bp, 8400)
    assert not bd.batch_armed()
    assert (on.micro, on.accum, on.rows, on.branch, on.c_thr) == (off.micro, off.accum, off.rows, off.branch, off.c_thr)


def test_big_dataset_with_plenty_of_time_is_unchanged(monkeypatch):
    bd, bp = _fresh(monkeypatch)
    plan = _plan(bp, 50000, total_secs=360000.0)  # the planned epochs need a tiny share of a 100 h budget
    assert not bd.batch_armed() and plan.branch != "big_data"


@pytest.mark.parametrize("n_train,spe,t,remaining,want", [
    (74000, 1159, 0.353, 3090.0, True),     # Qwen2-0.5B at batch 64: 3 epochs = 1228 s of ~3090 s
    (8395, 262, 0.61, 2100.0, False),       # LFM2.5: below the row floor
    (20000, 312, 0.35, 3000.0, False),      # big-ish but 3 epochs take 11% of the time: members still make sense
    (14000, 610, 0.80, 3000.0, False),      # takes most of the time but below the 15,000 packed-row floor
    (17211, 1075, 0.427, 2899.0, True),     # replay 5b874521 (Qwen2.5-Math-1.5B, 17.2k packed rows): 1.2733 -> 1.2685
])
def test_run_length_trigger(monkeypatch, n_train, spe, t, remaining, want):
    bd, _ = _fresh(monkeypatch)
    assert bd.decide(n_train=n_train, steps_per_epoch=spe, t_per_step=t, remaining_secs=remaining,
                     max_epochs=3.0) is want
    assert bd.active() is want


def test_member_gate_stands_down_only_in_big_mode(monkeypatch):
    bd, _ = _fresh(monkeypatch)
    import train_step_clock as tsc
    importlib.reload(tsc)
    gate = tsc.no_member_fits_gate(remaining_fn=lambda: 2000.0, planned_steps_fn=lambda: 1000, reserve_secs=60.0)
    ok, info = gate(0.5, None, 100, None)        # after the run 1550 s remain, a member needs 610 s: it fits
    assert ok is False and info["big_data"] is False
    bd.decide(n_train=74000, steps_per_epoch=1159, t_per_step=0.353, remaining_secs=3090.0, max_epochs=3.0)
    ok, info = gate(0.5, None, 100, None)
    assert ok is True and info["big_data"] is True


def test_row_floor_is_40000(monkeypatch):
    """min_rows() is the ORIGINAL-example floor of big_batch / branch_members; the triggers use the packed floor."""
    bd, bp = _fresh(monkeypatch)
    assert bd.min_rows() == 40000
    assert bd.packed_min_rows() == 15000
    _plan(bp, 14999)
    assert not bd.batch_armed()
    bd, _ = _fresh(monkeypatch)
    assert bd.batch_trigger(17211, 0.37) is True   # replay 5b874521 (17.2k packed rows, clock share 0.37)
    assert bd.batch_trigger(14999, 0.37) is False
    bd, _ = _fresh(monkeypatch, SN56_BIG_DATA_PACKED_MIN_ROWS="20000")
    assert bd.batch_trigger(17211, 0.37) is False
    bd, bp = _fresh(monkeypatch)
    _plan(bp, 45230)                              # Qwen3-1.7B / OpenThoughts-math, packed
    assert bd.batch_armed()


def test_unpacked_data_keeps_the_token_budget_path(monkeypatch):
    off = _plan(_fresh(monkeypatch, SN56_BIG_DATA="0")[1], 74000)
    bd, bp = _fresh(monkeypatch)
    bd.set_packed(False)
    plan = _plan(bp, 74000)
    assert not bd.batch_armed() and plan.branch != "big_data"
    assert (plan.micro, plan.accum) == (off.micro, off.accum)
