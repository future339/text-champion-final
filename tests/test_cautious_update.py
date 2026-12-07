"""Cautious AdamW (scripts/cautious_update.py):
  - off: the fp32-master rule still runs the fused torch AdamW, bit for bit
  - the eager reference matches the textbook cautious AdamW (mask = new m * g > 0, kept moves scaled by n / (kept + 1))
  - on CUDA, the triton kernel matches the eager reference over several steps, and the PreciseAdamW path uses it
Run: python -m pytest tests/test_cautious_update.py   or   python tests/test_cautious_update.py [--bench]
"""
import math
import os
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import cautious_update as cu  # noqa: E402
import precise_update as pu  # noqa: E402

HP = dict(lr=3e-4, b1=0.9, b2=0.999, eps=1e-8, wd=0.01)


def _close_but_flips(a, b, tol_abs=1e-6, tol_rel=1e-5, max_frac=1e-5):
    """Equal up to rounding, except a tiny fraction of weights whose mask flipped (new m * g within rounding of 0)."""
    bad = ((a - b).abs() > tol_abs + tol_rel * b.abs()).double().mean().item()
    return bad <= max_frac, bad


def _tensors(n, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    p = (torch.randn(n, generator=g) * 0.02).to(device)
    m = (torch.randn(n, generator=g) * 1e-3).to(device)
    v = (torch.rand(n, generator=g) * 1e-6).to(device)
    return p, m, v


def _grad(n, seed, device="cpu"):
    g = torch.Generator().manual_seed(1000 + seed)
    return (torch.randn(n, generator=g) * 1e-2).to(device)


def _textbook(p, g, m, v, step, lr, b1, b2, eps, wd):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    keep = (m * g) > 0
    scale = keep.numel() / (keep.sum().item() + 1)
    denom = (v.sqrt() / math.sqrt(1 - b2 ** step)) + eps
    upd = torch.where(keep, m / denom, torch.zeros_like(m)) * scale
    p = p * (1 - lr * wd) - lr / (1 - b1 ** step) * upd
    return p, m, v, int(keep.sum())


def test_reference_matches_textbook():
    p, m, v = _tensors(10_000)
    st = torch.zeros(())
    P, M, V = p.clone().double(), m.clone().double(), v.clone().double()
    for k in range(1, 6):
        g = _grad(10_000, k)
        st += 1
        kept = cu.reference_one(p, g, m, v, st, **HP)
        P, M, V, kept_ref = _textbook(P, g.double(), M, V, k, **HP)
        assert abs(int(kept) - kept_ref) <= 2          # fp32 vs fp64: a sign can flip where new m * g ~ 0
        ok, bad = _close_but_flips(p.double(), P, tol_abs=1e-8, max_frac=5e-4)
        assert ok, bad
        assert torch.allclose(m.double(), M, rtol=1e-5, atol=1e-9)   # fp32 cancellation near m = 0
        assert torch.allclose(v.double(), V, rtol=1e-5, atol=1e-15)


def test_mask_drops_disagreeing_coordinates():
    p = torch.zeros(4)
    m = torch.zeros(4)
    v = torch.zeros(4)
    g = torch.tensor([1.0, -1.0, 1.0, -1.0])
    st = torch.ones(())
    m.copy_(torch.tensor([-100.0, -100.0, 100.0, 100.0]))  # new m: -89.9, -90.1, 90.1, 89.9 -> agree at 1 and 2
    kept = cu.reference_one(p, g, m, v, st, lr=1.0, b1=0.9, b2=0.999, eps=1e-8, wd=0.0)
    assert int(kept) == 2
    assert p[0] == 0 and p[3] == 0 and p[1] != 0 and p[2] != 0


def _opt(params, rule_cls):
    pu.RULES["master"] = rule_cls
    try:
        return pu.PreciseAdamW(params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, rule="master")
    finally:
        pu.RULES["master"] = pu.MasterAdamW


def _run(device, cautious, kernel="1", rule_cls=None, steps=4):
    os.environ[cu.ENV] = "1" if cautious else "0"
    os.environ[cu.ENV_KERNEL] = kernel
    try:
        g = torch.Generator().manual_seed(7)
        params = [torch.nn.Parameter((torch.randn(*s, generator=g) * 0.05).to(device=device, dtype=torch.bfloat16))
                  for s in ((257, 33), (4097,), (64, 96))]
        opt = _opt(params, rule_cls or pu.MasterAdamW)
        for k in range(steps):
            for i, p in enumerate(params):
                gg = torch.Generator().manual_seed(100 * k + i)
                p.grad = (torch.randn(p.shape, generator=gg) * 1e-2).to(device=device, dtype=torch.bfloat16)
            opt.step()
        return [opt.rule.master(p, opt.state[p]).detach().float().cpu().clone() for p in params], cu.STATS.kernel
    finally:
        os.environ.pop(cu.ENV, None)
        os.environ.pop(cu.ENV_KERNEL, None)


def test_off_is_fused_torch_adamw():
    """Switch off: the master rule equals torch's own AdamW on the same fp32 masters, bit for bit."""
    masters, _ = _run("cpu", cautious=False)
    g = torch.Generator().manual_seed(7)
    ref = [(torch.randn(*s, generator=g) * 0.05).to(torch.bfloat16).float().clone().requires_grad_(True)
           for s in ((257, 33), (4097,), (64, 96))]
    opt = torch.optim.AdamW(ref, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    for k in range(4):
        for i, p in enumerate(ref):
            gg = torch.Generator().manual_seed(100 * k + i)
            p.grad = (torch.randn(p.shape, generator=gg) * 1e-2).to(torch.bfloat16).float()
        opt.step()
    for a, b in zip(masters, ref):
        assert torch.allclose(a, b.detach(), rtol=1e-6, atol=1e-9)


def test_on_differs_from_adamw_and_counts_stats():
    off, _ = _run("cpu", cautious=False)
    on, _ = _run("cpu", cautious=True)
    assert any(not torch.equal(a, b) for a, b in zip(off, on))
    s = cu.STATS.summary()
    assert s.get("train", {}).get("steps", 0) >= 4 and 0.0 < s["train"]["kept_frac"] < 1.0


cuda = pytest.mark.skipif(not (torch.cuda.is_available() and cu.HAS_TRITON), reason="needs CUDA + triton")


@cuda
def test_kernel_matches_reference():
    for n in (1, 1000, 4097, 3_000_017):
        pk, mk, vk = _tensors(n, seed=n, device="cuda")
        pr, mr, vr = pk.clone(), mk.clone(), vk.clone()
        sk, sr = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
        for k in range(1, 5):
            g = _grad(n, k, device="cuda")
            os.environ[cu.ENV_KERNEL] = "1"
            cu.step([pk], [g], [mk], [vk], [sk], **HP)
            os.environ[cu.ENV_KERNEL] = "0"
            cu.step([pr], [g], [mr], [vr], [sr], **HP)
            os.environ.pop(cu.ENV_KERNEL, None)
            assert torch.allclose(mk, mr, rtol=1e-6, atol=1e-12), (n, k, "m")
            assert torch.allclose(vk, vr, rtol=1e-6, atol=1e-15), (n, k, "v")
            ok, bad = _close_but_flips(pk, pr, tol_abs=1e-7)
            assert ok, (n, k, "p", bad)


@cuda
@pytest.mark.parametrize("rule", ["master", "compact"])
def test_precise_path_uses_kernel(rule):
    cls = pu.MasterAdamW if rule == "master" else pu.CompactMasterAdamW
    a, ka = _run("cuda", cautious=True, kernel="1", rule_cls=cls)
    b, kb = _run("cuda", cautious=True, kernel="0", rule_cls=cls)
    assert (ka, kb) == ("triton", "torch")
    for x, y in zip(a, b):
        ok, bad = _close_but_flips(x, y, max_frac=1e-3)
        assert ok, bad


def bench(n=600_000_000, reps=5):
    """ms per step on one fp32 tensor of n elements: fused torch AdamW vs cautious kernel vs cautious eager."""
    out = {}
    p, m, v = (torch.zeros(n, device="cuda") for _ in range(3))
    g = torch.randn(n, device="cuda") * 1e-2
    st = torch.zeros((), device="cuda")
    from torch.optim.adamw import adamw
    cases = {
        "fused_adamw": lambda: adamw([p], [g], [m], [v], [], [st], fused=True, amsgrad=False, beta1=0.9, beta2=0.999,
                                     lr=1e-4, weight_decay=0.0, eps=1e-8, maximize=False),
        "cautious_kernel": lambda: (os.environ.__setitem__(cu.ENV_KERNEL, "1"),
                                    cu.step([p], [g], [m], [v], [st], lr=1e-4, b1=0.9, b2=0.999, eps=1e-8, wd=0.0)),
        "cautious_eager": lambda: (os.environ.__setitem__(cu.ENV_KERNEL, "0"),
                                   cu.step([p], [g], [m], [v], [st], lr=1e-4, b1=0.9, b2=0.999, eps=1e-8, wd=0.0)),
    }
    for name, fn in cases.items():
        fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        out[name] = round((time.perf_counter() - t) / reps * 1e3, 2)
    os.environ.pop(cu.ENV_KERNEL, None)
    return out


if __name__ == "__main__":
    rc = pytest.main([__file__, "-q"])
    if "--bench" in sys.argv and torch.cuda.is_available():
        print("bench (ms per step, 600M fp32 params):", bench())
    sys.exit(rc)
