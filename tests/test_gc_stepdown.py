"""OOM guard: move one level towards full checkpointing per OOM, redo the step, log; never loop forever."""
import os, sys, types
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import gc_tools as gt  # noqa: E402


def _model():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2)
    return LlamaForCausalLM(cfg)


class _Base:
    def __init__(self, fails, exc=None):
        self.fails, self.calls, self.exc = fails, 0, exc
        self.args = types.SimpleNamespace(gradient_checkpointing=False, output_dir=None)

    def training_step(self, model, inputs, *a, **k):
        self.calls += 1
        if self.calls <= self.fails:
            raise (self.exc or torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))
        return torch.tensor(1.0)


Guarded = type("Guarded", (gt.GcOomGuardMixin, _Base), {})


def _start(mode, keep=1):
    gt.MODE.update(mode=mode, keep_every=keep, reason="test")


def test_ladder_order():
    assert gt.next_lighter("off", 1, 4) == ("partial", 2)
    assert gt.next_lighter("partial", 2, 4) == ("partial", 4)
    assert gt.next_lighter("partial", 4, 4) == ("full", 1)
    assert gt.next_lighter("off", 1, 2) == ("full", 1)          # too few layers for partial


def test_one_oom_steps_down_one_level(capsys):
    m = _model(); _start("off"); gt.apply(m, "off")
    t = Guarded(fails=1)
    assert float(t.training_step(m, {})) == 1.0 and t.calls == 2
    assert (gt.MODE["mode"], gt.MODE["keep_every"]) == ("partial", 2)
    assert t.args.gradient_checkpointing is False                 # partial is per-layer, flag means "full"
    out = capsys.readouterr().out
    assert "Tried to allocate 2.00 GiB" in out and "agora partial(1/2)" in out


def test_three_ooms_reach_full_then_succeed():
    m = _model(); _start("off"); gt.apply(m, "off")
    t = Guarded(fails=3)
    assert float(t.training_step(m, {})) == 1.0 and t.calls == 4
    assert gt.MODE["mode"] == "full" and t.args.gradient_checkpointing is True


def test_oom_in_full_is_raised():
    m = _model(); _start("full"); gt.apply(m, "full")
    with pytest.raises(torch.OutOfMemoryError):
        Guarded(fails=1).training_step(m, {})


def test_non_oom_error_is_not_swallowed():
    m = _model(); _start("off"); gt.apply(m, "off")
    with pytest.raises(ValueError):
        Guarded(fails=1, exc=ValueError("bad batch")).training_step(m, {})
    assert gt.MODE["mode"] == "off"


def test_safety_margin_scales_with_gpu():
    assert gt.safety_bytes(80e9) == pytest.approx(0.06 * 80e9)
    assert gt.safety_bytes(None) == gt.SAFETY_BYTES


def test_allocator_setting_is_set_first():
    src = open(os.path.join(os.path.dirname(__file__), "..", "scripts", "train_instruct.py")).read()
    head = src.split("import host_cpu", 1)[0]
    assert 'setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")' in head
