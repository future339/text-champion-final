"""cand_v6_a025_lrc_tol: members within dev noise of the best soup are kept; clearly worse ones are not."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


def test_near_misses_on_qwen25_instruct_are_kept():
    import member_tolerance as mt
    best = 0.55682
    # real #25 alpha 0.25 trials (soup with member): rejected by 0.0001-0.0008 under the strict rule
    for trial in (0.55697, 0.55692, 0.55719, 0.55763):
        acc, tol, anchor = mt.decide(trial, best, best, se=0.0010)
        assert acc and abs(tol - 0.0010) < 1e-12 and anchor == best, (trial, tol)


def test_cap_limits_the_tolerance():
    import member_tolerance as mt
    acc, tol, _ = mt.decide(0.5585, 0.55682, 0.55682, se=0.05)       # huge se -> capped at 0.2%
    assert abs(tol - 0.002 * 0.55682) < 1e-12 and not acc            # 0.30% worse: rejected


def test_clear_rejections_stay_rejected():
    import member_tolerance as mt
    # real pythia trials: 1-14% worse
    for trial in (3.85100, 3.98231, 3.74728, 4.21436):
        assert not mt.decide(trial, 3.69808, 3.69808, se=0.02)[0]
    # real #25 bagging / short members: 1.7% and 1.0% worse
    assert not mt.decide(0.56632, 0.55682, 0.55682, se=0.0010)[0]
    assert not mt.decide(0.56246, 0.55682, 0.55682, se=0.0010)[0]


def test_drift_is_bounded_by_the_best_soup():
    import member_tolerance as mt
    # after a tolerated member the current soup is 0.5578 but the best stays 0.5568: the next member is judged
    # against 0.5568 + tol, not against 0.5578 + tol
    acc, _, anchor = mt.decide(0.5585, 0.5578, 0.5568, se=0.0010)
    assert anchor == 0.5568 and not acc
    assert mt.decide(0.5577, 0.5578, 0.5568, se=0.0010)[0]           # improves on the current soup: strict accept


def test_fallback_without_per_row_losses():
    import member_tolerance as mt
    acc, tol, _ = mt.decide(0.55697, 0.55682, 0.55682, se=None)
    assert abs(tol - 0.0005 * 0.55682) < 1e-12 and acc


def test_switch_off_is_the_strict_rule(monkeypatch):
    import member_tolerance as mt
    monkeypatch.setenv("SN56_MEMBER_TOL", "0")
    assert not mt.enabled()
    assert mt.decide(0.55697, 0.55682, 0.55682, se=0.001)[0] is False
    assert mt.decide(0.55600, 0.55682, 0.55682, se=0.001)[0] is True


def test_built_on_lrc():
    import lr_search as ls, precise_update as pu
    assert ls.diverge_rescue_enabled() and not pu.master_compact_on()
