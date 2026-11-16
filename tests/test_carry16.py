"""carry16 (compact fp32 master: bf16 weight + int16 remainder) must reproduce the king's fp32-master AdamW."""
import os, sys
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import precise_update as pu  # noqa: E402


def _params(seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(4096, generator=g) * 0.02
    b = torch.randn(64, 96, generator=g) * 3.0
    c = torch.tensor([0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 1e-30, -1e-30, 65504.0, 1e-3, -7.25] * 40)
    d = (torch.rand(5000, generator=g) * 2 - 1) * torch.logspace(-12, 4, 5000)
    return [torch.nn.Parameter(x.to(torch.bfloat16)) for x in (a, b, c, d)]


def _opt(params, compact):
    pu.RULES["master"] = pu.CompactMasterAdamW if compact else pu.MasterAdamW
    try:
        return pu.PreciseAdamW(params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, rule="master")
    finally:
        pu.RULES["master"] = pu.CompactMasterAdamW


def _master(opt, p):
    st = opt.state[p]
    return st["master"].view(p.shape) if "master" in st else opt.rule.master(p, st)


def test_roundtrip_exact():
    g = torch.Generator().manual_seed(3)
    m = torch.randn(200000, generator=g) * torch.logspace(-20, 20, 200000)
    p = m.to(torch.bfloat16)
    r, n = pu.remainder_of(m, p)
    back = pu.master_from(p, r)
    exact = (back.view(torch.int32) == m.view(torch.int32))
    assert int((~exact).sum()) == n                          # only the counted ties differ
    assert n <= 10                                           # ~1 in 131k
    if n:
        diff = (back.view(torch.int32) - m.view(torch.int32))[~exact]
        assert bool((diff == -1).all())                      # and only by one fp32 ulp, downwards


def test_state_is_smaller():
    assert pu.CompactMasterAdamW().state_bytes(1_000_000) == 10_000_000
    assert pu.MasterAdamW().state_bytes(1_000_000) == 12_000_000
    ps = _params()
    o = _opt(ps, True)
    for p in ps:
        st = o.state[p]
        assert "master" not in st and st["r16"].dtype == torch.int16 and st["r16"].shape == p.shape


def test_matches_fp32_master_over_many_steps():
    pa, pb = _params(), _params()
    oa, ob = _opt(pa, False), _opt(pb, True)
    g = torch.Generator().manual_seed(7)
    pu.CompactMasterAdamW.nudged = 0
    worst = 0.0
    for step in range(40):
        for x, y in zip(pa, pb):
            gr = (torch.randn(x.shape, generator=g) * (10 ** (step % 5 - 3))).to(torch.bfloat16)
            x.grad, y.grad = gr.clone(), gr.clone()
        oa.step(); ob.step()
        for x, y in zip(pa, pb):
            ma, mb = _master(oa, x), _master(ob, y)
            same_w = torch.equal(x.data, y.data)
            if pu.CompactMasterAdamW.nudged == 0:
                assert same_w and torch.equal(ma, mb), f"step {step}"
            else:
                rel = ((ma - mb).abs() / ma.abs().clamp_min(1e-30)).max()
                worst = max(worst, float(rel))
    assert worst < 1e-6


def test_resync_and_masked_write():
    ps = _params()
    o = _opt(ps, True)
    p = ps[1]
    for q in ps:
        q.grad = torch.ones_like(q)
    o.step()
    with torch.no_grad():
        p.mul_(2)
    o.rule.resync(p, o.state[p])
    assert torch.equal(_master(o, p), p.data.float())        # master = p, like MasterAdamW.resync
    mask = torch.zeros_like(p, dtype=torch.bool); mask[0, :5] = True
    before = _master(o, p).clone()
    o.rule.set_master_masked(p, o.state[p], mask, torch.full((5,), 0.123456789))
    after = _master(o, p)
    assert torch.equal(after[~mask], before[~mask])
    assert torch.allclose(after[mask], torch.full((5,), 0.123456789), rtol=0, atol=1e-8)
    assert torch.equal(p.data[mask], torch.full((5,), 0.123456789).to(torch.bfloat16))


@pytest.mark.skip(reason="cand_v6_a025_lrc: carry16 off (it only replaced an fp32 master that fits; 2x slower steps on LFM, 1.5x on Qwen2.5-3B)")
def test_compact_replaces_fp32_master_by_default():
    assert pu.RULES["master"] is pu.CompactMasterAdamW and pu.master_compact_on()


def test_fit_decision_uses_the_kings_fp32_master_footprint():
    # same state/temp bytes as the original fp32-master rule -> same accept/refuse (carry8 fallback) as the king
    for n in (500_000_000, 3_210_000_000, 4_020_000_000):
        f = pu.footprint("master", n)
        assert f.state_bytes == pu.MasterAdamW().state_bytes(n)
        assert f.step_temp_bytes == pu.MasterAdamW().temp_bytes(min(pu._chunk(), n))
    # while the optimizer that is actually built is carry16
    assert pu.make_rule("master").__class__ is pu.CompactMasterAdamW
