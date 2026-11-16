import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import gc_tools as gt  # noqa: E402


def test_test_rows_uses_token_budget():
    # Falcon-H1 on 14 Nov: micro 32, max_length 3584, token budget 35840 -> real worst chunk 10 rows
    assert gt.test_rows(32, 3584, 35840) == 10
    assert gt.test_rows(32, 3584, None) == 32
    assert gt.test_rows(4, 2944, 1_000_000) == 4
    assert gt.test_rows(32, 3584, 100) == 1


def test_checkpointed_layers():
    assert gt.checkpointed_layers(8, 1) == list(range(8))
    assert gt.checkpointed_layers(8, 2) == [0, 2, 4, 6]
    assert gt.checkpointed_layers(8, 4) == [0, 1, 2, 4, 5, 6]


@pytest.fixture(scope="module")
def tiny():
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM
    path = snapshot_download("hf-internal-testing/tiny-random-LlamaForCausalLM")
    return lambda: AutoModelForCausalLM.from_pretrained(path)


def _flags(model):
    return [bool(l.gradient_checkpointing) for l in gt._layers(model)]


def test_apply_layouts(tiny):
    m = tiny()
    n = len(gt._layers(m))
    assert n >= 2
    assert gt.apply(m, "full") == n and all(_flags(m))
    assert gt.apply(m, "off") == 0 and not any(_flags(m))
    k = gt.apply(m, "partial", 2)
    assert k == len(gt.checkpointed_layers(n, 2))
    assert _flags(m) == [i in gt.checkpointed_layers(n, 2) for i in range(n)]


def test_partial_layout_trains(tiny):
    m = tiny()
    gt.apply(m, "partial", 2)
    m.train()
    x = torch.randint(3, 500, (2, 16))
    out = m(input_ids=x, labels=x)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert any(p.grad is not None for p in m.parameters())


def test_reapply_follows_recorded_mode(tiny):
    m = tiny()
    gt.MODE.update(mode="partial", keep_every=2, reason="t")
    gt.reapply(m)
    assert _flags(m) == [i in gt.checkpointed_layers(len(_flags(m)), 2) for i in range(len(_flags(m)))]
    m2 = tiny()
    gt.MODE.update(mode="full", keep_every=1, reason="t")
    gt.reapply(m2)
    assert not any(_flags(m2))  # full is applied by the Trainer via args, reapply leaves it alone


class _Base:
    def __init__(self, fail_times):
        self.calls = 0
        self.fail_times = fail_times
        self.args = type("A", (), {"gradient_checkpointing": False})()

    def training_step(self, model, inputs, *a, **k):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return torch.tensor(1.0)


def test_oom_guard_recovers_once(tiny):
    cls = gt.with_gc_oom_guard(_Base)
    t = cls(fail_times=1)
    m = tiny()
    gt.MODE.update(mode="off", keep_every=1, reason="t")
    gt.apply(m, "off")
    out = t.training_step(m, {})
    assert float(out) == 1.0 and t.calls == 2
    assert gt.MODE["mode"] == "full" and gt.MODE["reason"] == "oom_recovered"
    assert all(_flags(m)) and t.args.gradient_checkpointing is True


def test_oom_guard_reraises_when_already_full(tiny):
    cls = gt.with_gc_oom_guard(_Base)
    t = cls(fail_times=5)
    gt.MODE.update(mode="full", keep_every=1, reason="t")
    with pytest.raises(torch.OutOfMemoryError):
        t.training_step(tiny(), {})
    assert t.calls == 1


def test_oom_guard_ignores_other_errors(tiny):
    class Bad(_Base):
        def training_step(self, model, inputs, *a, **k):
            raise ValueError("not memory")
    cls = gt.with_gc_oom_guard(Bad)
    gt.MODE.update(mode="off", keep_every=1, reason="t")
    with pytest.raises(ValueError):
        cls(0).training_step(tiny(), {})


def test_decide_prefers_off_then_partial_then_full(tiny, monkeypatch):
    class Args:
        gradient_checkpointing = True
    calls = []

    def fake_probe(model, layout, *a, **k):
        calls.append(layout)
        return {"fits": layout == ("partial", 4), "reason": "fits" if layout == ("partial", 4) else "oom"}
    monkeypatch.setattr(gt, "_probe", fake_probe)
    m, a = tiny(), Args()
    info = gt.decide(m, a, micro=32, max_length=3584, budget_tokens=35840, vocab=1000, pad_id=0,
                     loss_fn=None, with_position_ids=False, log=lambda *_: None)
    sel = [("selective", 1)] if gt.sac_available() else []      # L7 probed after its self-check passes
    if len(gt._layers(m)) >= 4:
        assert calls == [("off", 1)] + sel + [("partial", 2), ("partial", 4)]
        assert info["mode"] == "partial" and info["keep_every"] == 4 and a.gradient_checkpointing is False
    else:
        assert calls == [("off", 1)] + sel and info["mode"] == "full"
    assert info["rows"] == 10

    monkeypatch.setattr(gt, "_probe", lambda *a, **k: {"fits": False, "reason": "oom"})
    a2 = Args()
    info = gt.decide(tiny(), a2, micro=32, max_length=3584, budget_tokens=None, vocab=1000, pad_id=0,
                     loss_fn=None, with_position_ids=False, log=lambda *_: None)
    assert info["mode"] == "full" and info["rows"] == 32 and a2.gradient_checkpointing is True


def test_decide_never_raises(tiny, monkeypatch):
    class Args:
        gradient_checkpointing = True

    def boom(*a, **k):
        raise RuntimeError("driver gone")
    monkeypatch.setattr(gt, "_probe", boom)
    info = gt.decide(tiny(), Args(), micro=8, max_length=512, budget_tokens=None, vocab=1000,
                     pad_id=0, loss_fn=None, with_position_ids=False, log=lambda *_: None)
    assert info["mode"] == "full" and info["reason"].startswith("decide_error")


def test_required_bytes_counts_fp32_logits():
    # Falcon-H1 14 Nov: probe peak 73.724GB at 10x3584, vocab 32768 -> +4.70GB logits +2GiB
    need = gt.required_bytes(73.724e9, 10, 3584, 32768)
    assert need > 73.774e9
    assert abs(gt.logits_fp32_bytes(10, 3584, 32768) - 4.697e9) < 0.01e9


def test_oom_marker_forces_full_on_relaunch(tiny, tmp_path):
    class Args:
        gradient_checkpointing = False
        output_dir = str(tmp_path)
    (tmp_path / gt.OOM_MARKER).write_text("off")
    info = gt.decide(tiny(), Args(), micro=32, max_length=3584, budget_tokens=35840, vocab=1000,
                     pad_id=0, loss_fn=None, with_position_ids=False, log=lambda *_: None)
    assert info["mode"] == "full" and info["reason"] == "previous_attempt_oom"


def test_oom_guard_writes_marker(tiny, tmp_path):
    cls = gt.with_gc_oom_guard(_Base)
    t = cls(fail_times=1)
    t.args.output_dir = str(tmp_path)
    gt.MODE.update(mode="partial", keep_every=2, reason="t")
    t.training_step(tiny(), {})
    assert (tmp_path / gt.OOM_MARKER).read_text() == "partial"


def test_decide_picks_fastest_fitting_layout(tiny, monkeypatch):
    class Args:
        gradient_checkpointing = True
    times = {("selective", 1): 120.0, ("partial", 2): 100.0, ("partial", 4): 140.0}

    def fake_probe(model, layout, *a, **k):
        if layout == ("off", 1):
            return {"fits": False, "reason": "over_budget"}
        return {"fits": True, "reason": "fits", "step_ms": times[layout]}
    monkeypatch.setattr(gt, "_probe", fake_probe)
    monkeypatch.setattr(gt, "_layers", lambda m: [object()] * 8)
    monkeypatch.setattr(gt, "apply", lambda *a, **k: 0)
    monkeypatch.setattr(gt, "sac_selfcheck", lambda *a, **k: {"ok": True, "reason": "match"})
    monkeypatch.setattr(gt, "L7_ENABLED", True)
    info = gt.decide(tiny(), Args(), micro=8, max_length=512, budget_tokens=None, vocab=1000, pad_id=0,
                     loss_fn=None, with_position_ids=False, log=lambda *_: None)
    assert (info["mode"], info["keep_every"]) == ("partial", 2)          # fastest among those that fit
    times[("selective", 1)] = 80.0
    info = gt.decide(tiny(), Args(), micro=8, max_length=512, budget_tokens=None, vocab=1000, pad_id=0,
                     loss_fn=None, with_position_ids=False, log=lambda *_: None)
    assert info["mode"] == "selective"
    monkeypatch.setattr(gt, "sac_selfcheck", lambda *a, **k: {"ok": False, "reason": "mismatch"})
    info = gt.decide(tiny(), Args(), micro=8, max_length=512, budget_tokens=None, vocab=1000, pad_id=0,
                     loss_fn=None, with_position_ids=False, log=lambda *_: None)
    assert info["mode"] == "partial"                                      # failed self-check -> never selective


def test_l7_off_by_default():
    import importlib, os
    os.environ.pop("SN56_L7", None)
    g = importlib.reload(gt)
    assert g.L7_ENABLED is False and g.sac_available() is False
