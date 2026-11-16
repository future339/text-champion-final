"""B3 warm-up runs with partial checkpointing when L5 chose off/selective, then goes back to L5's layout."""
import json, os, random, sys, tempfile
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import bw_tools as bw  # noqa: E402
bw.ENABLED = True       # exercise the (now disabled) B3 path
import gc_tools as gt  # noqa: E402


def test_layouts():
    gt.MODE.update(mode="off", keep_every=1)
    assert gt.warmup_layout(8) == ("partial", 2) and gt.warmup_layout(2) == ("full", 1)
    gt.MODE.update(mode="selective", keep_every=1)
    assert gt.warmup_layout(8) == ("partial", 2)
    gt.MODE.update(mode="partial", keep_every=4)
    assert gt.warmup_layout(8) == ("partial", 4)                 # already tight enough: unchanged
    gt.MODE.update(mode="full", keep_every=1)


def test_trainer_switches_layout_during_warmup(monkeypatch):
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, TrainingArguments, Trainer
    from huggingface_hub import snapshot_download
    from utility import MyDataset, DynamicPaddingCollator
    tok = AutoTokenizer.from_pretrained(snapshot_download("hf-internal-testing/tiny-random-LlamaForCausalLM"))
    tok.pad_token = tok.pad_token or tok.eos_token
    m = LlamaForCausalLM(LlamaConfig(vocab_size=1024, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                     num_attention_heads=4, num_key_value_heads=2))
    rng = random.Random(0); d = tempfile.mkdtemp(); rows = []
    for _ in range(96):
        n = rng.randint(8, 30); ids = [rng.randrange(3, 1000) for _ in range(n)]
        rows.append({"input_ids": ids, "attention_mask": [1] * n, "labels": [-100] * (n // 2) + ids[n // 2:]})
    json.dump(rows, open(f"{d}/t.json", "w"))
    gt.MODE.update(mode="off", keep_every=1, reason="test"); gt.WARMUP.update(active=False, layout=None)
    gt.apply(m, "off")
    seen = []
    real_apply = gt.apply
    def spy(model, mode, keep_every=1):
        seen.append((mode, keep_every)); return real_apply(model, mode, keep_every)
    monkeypatch.setattr(gt, "apply", spy)
    args = TrainingArguments(output_dir=f"{d}/o", max_steps=6, per_device_train_batch_size=8, use_cpu=True,
                             report_to=[], save_strategy="no", learning_rate=1e-3, logging_steps=1)
    t = bw.with_batch_warmup(Trainer)(model=m, args=args, train_dataset=MyDataset(tok, f"{d}/t.json", 64),
                                      processing_class=tok,
                                      data_collator=DynamicPaddingCollator(pad_token_id=tok.pad_token_id, max_length=64))
    t._bw_on = True
    bw.PLAN.update(active=True, until_step=3, rows=8, half=4, points=[(8, 4.0), (100, 6.0)], inner_updates=0,
                   schedule="noise", split_steps=0, steps_seen=0, acc=0.0)
    t.train()
    assert seen[:1] == [("partial", 2)]                          # tightened when the warm-up started
    assert seen[-1] == ("off", 1)                                 # back to L5's layout after it
    assert len(seen) == 2 and bw.PLAN["inner_updates"] == 3 and t.state.global_step == 6
    assert not any(l.gradient_checkpointing for l in gt._layers(m))


def test_b3_extra_updates_really_run_with_accumulation():
    """Regression: accelerate skipped the mid-window optimizer step, so B3 did nothing with accum >= 2."""
    import precise_update as pu
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, TrainingArguments, Trainer
    from huggingface_hub import snapshot_download
    from utility import MyDataset, DynamicPaddingCollator
    tok = AutoTokenizer.from_pretrained(snapshot_download("hf-internal-testing/tiny-random-LlamaForCausalLM"))
    tok.pad_token = tok.pad_token or tok.eos_token
    gt.MODE.update(mode="full", keep_every=1); gt.WARMUP.update(active=False, layout=None)
    for accum, micro in ((1, 8), (2, 4)):
        torch.manual_seed(0)
        m = LlamaForCausalLM(LlamaConfig(vocab_size=1024, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                         num_attention_heads=4, num_key_value_heads=2)).to(torch.bfloat16)
        rng = random.Random(0); d = tempfile.mkdtemp(); rows = []
        for _ in range(96):
            n = rng.randint(8, 30); ids = [rng.randrange(3, 1000) for _ in range(n)]
            rows.append({"input_ids": ids, "attention_mask": [1] * n, "labels": [-100] * (n // 2) + ids[n // 2:]})
        json.dump(rows, open(f"{d}/t.json", "w"))
        args = TrainingArguments(output_dir=f"{d}/o", max_steps=5, per_device_train_batch_size=micro,
                                 gradient_accumulation_steps=accum, use_cpu=True, report_to=[], save_strategy="no",
                                 learning_rate=1e-3)
        t = bw.with_batch_warmup(pu.with_precise_update(Trainer))(
            model=m, args=args, train_dataset=MyDataset(tok, f"{d}/t.json", 64), processing_class=tok,
            data_collator=DynamicPaddingCollator(pad_token_id=tok.pad_token_id, max_length=64))
        t._bw_on = True
        bw.PLAN.update(active=True, until_step=100, rows=8, half=4, points=[(8, 4.0), (100, 6.0)], inner_updates=0,
                       schedule="noise", split_steps=0, steps_seen=0, acc=0.0, real_inner_steps=0)
        t.train()
        assert pu.unwrap(t.optimizer).n_steps == 10, f"accum={accum}: extra updates did not run"
