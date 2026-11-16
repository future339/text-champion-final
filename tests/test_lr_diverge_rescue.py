"""cand_v6_a025_lrc: S1 trials pruned as 'diverging' whose loss is below every scored S1 trial are re-admitted;
carry16 is off (the king's fp32 master, whose fit decision carry16 never changed)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


def _e(lr, loss, reason, pruned=True, tier="s1", gen=0):
    return {"tier": tier, "log_lr": math.log10(lr), "lr": lr, "pruned": pruned, "reason": reason, "gen": gen,
            "score": None if pruned else loss, "loss_at_prune": loss if pruned else None}


# The real Qwen2.5-3B (pruned) S1 of the alpha 0.25 run: the two lowest losses were pruned as diverging.
QWEN25_3B = [
    _e(2.92e-05, 6.6677e-02, "diverge(roll=0.075 vs min=0.043)"),
    _e(1.46e-05, 5.5411e-02, "diverge(roll=0.072 vs min=0.040)"),
    _e(4.13e-05, 7.9054e-02, None, pruned=False),
    _e(5.83e-05, 1.2273e-01, "rel(step5 roll=0.260 vs best=0.150)"),
]


def test_rescues_the_falsely_pruned_best_lr():
    import lr_search as ls
    s1 = {math.log10(4.13e-05): 7.9054e-02}
    picks = ls.rescue_picks(QWEN25_3B, s1, 0, ls._DEDUP_TOL)
    lrs = [round(p["lr"], 9) for p, _, _ in picks]
    assert lrs == [1.46e-05], lrs                 # the 2.92e-5 trial (0.0667) is above the new bar 0.0554
    assert abs(picks[0][1] - 5.5411e-02) < 1e-12 and abs(picks[0][2] - 7.9054e-02) < 1e-12


def test_real_divergence_and_rel_prunes_are_never_rescued():
    import lr_search as ls
    log = [_e(1e-4, 3.5, "diverge(roll=6.1 vs min=2.0)"), _e(5e-5, 2.1, None, pruned=False),
           _e(8e-5, 1.9, "rel(step5 roll=2.9 vs best=1.9)"), _e(9e-5, 1.0, "diverge_above_init(score=1.0)")]
    assert ls.rescue_picks(log, {math.log10(5e-5): 2.1}, 0, ls._DEDUP_TOL) == []


def test_no_change_when_nothing_was_falsely_pruned():
    import lr_search as ls
    log = [_e(1e-5, 0.9, None, pruned=False), _e(2e-5, 0.8, None, pruned=False)]
    assert ls.rescue_picks(log, {math.log10(1e-5): 0.9, math.log10(2e-5): 0.8}, 0, ls._DEDUP_TOL) == []


def test_other_generations_and_tiers_ignored():
    import lr_search as ls
    log = [_e(1e-5, 0.01, "diverge(roll=1 vs min=0.5)", gen=1), _e(1e-5, 0.01, "diverge(roll=1 vs min=0.5)", tier="s2")]
    assert ls.rescue_picks(log, {math.log10(3e-5): 0.5}, 0, ls._DEDUP_TOL) == []


def test_switches(monkeypatch):
    import lr_search as ls, precise_update as pu, row_weighted_loss as rwl
    monkeypatch.delenv("SN56_LR_DIVERGE_RESCUE", raising=False)
    assert ls.diverge_rescue_enabled()
    monkeypatch.setenv("SN56_LR_DIVERGE_RESCUE", "0")
    assert not ls.diverge_rescue_enabled()
    monkeypatch.delenv("SN56_MASTER_COMPACT", raising=False)
    assert not pu.master_compact_on()
    assert rwl.DEFAULT_ALPHA == 0.25


def test_no_rescue_when_nothing_was_scored():
    # pythia with carry16 off: all four S1 trials pruned; the king's all-diverged walk must run, not a rescue
    import lr_search as ls
    log = [_e(1.24e-04, 6.9037, "diverge(roll=10.451 vs min=4.742)"), _e(6.22e-05, 5.8646, "diverge(roll=8.112 vs min=3.965)"),
           _e(1.75e-04, 7.5193, "rel(step5 roll=6.326 vs best=4.213)"), _e(8.78e-05, 5.2014, "diverge(roll=8.238 vs min=4.008)")]
    assert ls.rescue_picks(log, {}, 0, ls._DEDUP_TOL) == []
