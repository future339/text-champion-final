"""The memory rehearsal must leave training bitwise unchanged, and tighten layouts when a phase does not fit."""
import json, os, random, sys, tempfile, types
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import bw_tools as bw  # noqa: E402
bw.ENABLED = True       # exercise the (now disabled) B3 path
import gc_tools as gt  # noqa: E402
import rehearsal as rh  # noqa: E402


def _fake_cuda(monkeypatch, peaks):
    """CPU stand-ins for the CUDA memory API; `peaks` is a list of reserved peaks to report, in order."""
    it = iter(peaks)
    state = {"peak": 0.0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: state.update(peak=next(it, 1e9)))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: state["peak"])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0.0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: types.SimpleNamespace(total_memory=80e9))
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda s: None)


def _train(rehearse, monkeypatch, peaks=(1e9,) * 8, steps=6, accum=1):
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, TrainingArguments, Trainer
    from huggingface_hub import snapshot_download
    from utility import MyDataset, DynamicPaddingCollator
    import precise_update as pu
    tok = AutoTokenizer.from_pretrained(snapshot_download("hf-internal-testing/tiny-random-LlamaForCausalLM"))
    tok.pad_token = tok.pad_token or tok.eos_token
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=1024, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                     num_attention_heads=4, num_key_value_heads=2)).to(torch.bfloat16)
    rng = random.Random(0); d = tempfile.mkdtemp(); rows = []
    for _ in range(96):
        n = rng.randint(8, 30); ids = [rng.randrange(3, 1000) for _ in range(n)]
        rows.append({"input_ids": ids, "attention_mask": [1] * n, "labels": [-100] * (n // 2) + ids[n // 2:]})
    json.dump(rows, open(f"{d}/t.json", "w"))
    ds = MyDataset(tok, f"{d}/t.json", 64)
    gt.MODE.update(mode="off", keep_every=1, reason="t"); gt.WARMUP.update(active=False, layout=None)
    gt.WARMUP_MIN.update(layout=None); gt.apply(m, "off")
    rh.INFO.clear(); rh.INFO["done"] = False
    if rehearse:
        _fake_cuda(monkeypatch, list(peaks))
    args = TrainingArguments(output_dir=f"{d}/o", max_steps=steps, per_device_train_batch_size=8, use_cpu=True,
                             gradient_accumulation_steps=accum, report_to=[], save_strategy="no",
                             learning_rate=1e-3, logging_steps=1, bf16=False, seed=0, data_seed=0)
    cls = rh.with_rehearsal(bw.with_batch_warmup(pu.with_precise_update(Trainer)))
    t = cls(model=m, args=args, train_dataset=ds, processing_class=tok,
            data_collator=DynamicPaddingCollator(pad_token_id=tok.pad_token_id, max_length=64))
    t._bw_on = True
    t._rh_on = rehearse
    bw.PLAN.update(active=True, until_step=3, rows=8 * accum, half=4 if accum == 1 else 8, points=[(8, 4.0), (100, 6.0)],
                   inner_updates=0, schedule="noise", split_steps=0, steps_seen=0, acc=0.0)
    t.train()
    monkeypatch.undo()
    return {n: p.detach().clone() for n, p in m.named_parameters()}, dict(bw.PLAN), dict(rh.INFO)


def test_rehearsal_leaves_training_bitwise_unchanged(monkeypatch):
    w0, plan0, _ = _train(False, monkeypatch)
    w1, plan1, info = _train(True, monkeypatch)
    assert info.get("secs") is not None and info["warmup"]["ok"] and info["steady"]["ok"]
    assert plan0["inner_updates"] == plan1["inner_updates"] == 3          # B3 counters restored
    diff = [n for n in w0 if not torch.equal(w0[n], w1[n])]
    assert not diff, f"{len(diff)} tensors differ after rehearsal, e.g. {diff[:3]}"


def test_rehearsal_tightens_when_over_limit(monkeypatch):
    # warm-up: first measurement over the 73.6 GB limit, second fits; steady: first over, second fits
    _, _, info = _train(True, monkeypatch, peaks=[79e9, 60e9, 79e9, 60e9, 30e9])
    assert info["warmup"]["ok"] and info["steady"]["ok"]
    assert gt.WARMUP_MIN["layout"] == ("partial", 4)       # warm-up tightened beyond its default partial 1/2
    assert (gt.MODE["mode"], gt.MODE["keep_every"]) == ("partial", 2)   # steady tightened from off
