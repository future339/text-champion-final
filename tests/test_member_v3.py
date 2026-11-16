"""cand_v6_a025_mv3: seed members before high-LR members when only a few members fit (until high LR has been
accepted in the run); no shortened from-base tail fill."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


def _prices(plan, sb):
    return {k: 1300.0 for k in plan.active_rotation()}


def test_seed_before_high_lr_when_few_slots():
    import spare_budget as sb
    plan = sb.MemberPlanner.build(1296, 8, online=True, n_fit=2, p_dlr=0.87)
    plan.record(sb.T_SEED, True, gain=0.0007, soup_n=2)          # head seed accepted (Qwen-Math)
    ch = plan.choose(_prices(plan, sb), left=5000.0, tail=200.0)
    assert ch.kind == sb.T_SEED, (ch.kind, ch.skipped)
    assert ch.skipped.get(sb.T_DIV_LR) == "seed_first"


def test_high_lr_keeps_its_place_with_many_slots():
    import spare_budget as sb
    plan = sb.MemberPlanner.build(408, 8, online=True, n_fit=6, p_dlr=0.87)   # Sheared: ~6 members
    plan.record(sb.T_SEED, True, gain=0.007, soup_n=2)
    ch = plan.choose(_prices(plan, sb), left=9000.0, tail=200.0)
    assert ch.kind == sb.T_DIV_LR, ch.kind


def test_high_lr_allowed_again_once_accepted():
    import spare_budget as sb
    plan = sb.MemberPlanner.build(1296, 8, online=True, n_fit=2, p_dlr=0.87)
    plan.record(sb.T_DIV_LR, True, gain=0.001, soup_n=2)
    ch = plan.choose(_prices(plan, sb), left=5000.0, tail=200.0)
    assert ch.skipped.get(sb.T_DIV_LR) != "seed_first"


def test_no_from_base_tail_fill():
    import spare_budget as sb
    assert sb.TAIL_FILL is False
    plan = sb.MemberPlanner.build(1296, 8, online=True, n_fit=2)
    opt = sb.TailOption(horizon=1296, price=1300.0, fixed=300.0, tail_fixed=300.0, min_steps=100)
    assert plan.tail_fill("time", {sb.T_SEED: opt}, spendable=900.0).stop == "off"


def test_built_on_the_combined_strategy():
    import member_tolerance as mt, lr_search as ls, precise_update as pu, row_weighted_loss as rwl
    assert mt.enabled() and ls.diverge_rescue_enabled() and not pu.master_compact_on() and rwl.DEFAULT_ALPHA == 0.25
