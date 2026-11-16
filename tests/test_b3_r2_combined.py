import json, os, random, sys, tempfile
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, "/root/sn56-gradient/G.O.D")
import bw_tools as bw  # noqa: E402
bw.ENABLED = True       # exercise the (now disabled) B3 path
import repair_tools as rt  # noqa: E402
from core.models.model_prep_models import AugmentationConfig, AugmentationScope, AugmentationType  # noqa: E402
from trainer.model_prep.augmentation import augment_model  # noqa: E402


def test_b3_and_r2_together_on_pruned_model(monkeypatch):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    from utility import MyDataset, DynamicPaddingCollator
    tiny = snapshot_download("hf-internal-testing/tiny-random-LlamaForCausalLM")
    monkeypatch.setattr(rt, "MODE", "boost")
    monkeypatch.setattr(rt, "BOOST_STEPS", 4)
    tok = AutoTokenizer.from_pretrained(tiny)
    tok.pad_token = tok.pad_token or tok.eos_token
    rng = random.Random(0)
    d = tempfile.mkdtemp()
    rows = []
    for _ in range(96):
        n = rng.randint(8, 30)
        ids = [rng.randrange(3, 1000) for _ in range(n)]
        rows.append({"input_ids": ids, "attention_mask": [1] * n, "labels": [-100] * (n // 2) + ids[n // 2:]})
    json.dump(rows, open(f"{d}/t.json", "w"))
    m = AutoModelForCausalLM.from_pretrained(tiny)
    augment_model(m, AugmentationConfig(aug_type=AugmentationType.MAGNITUDE_PRUNING,
                                        scope=AugmentationScope.ALL_LAYERS, seed=7, intensity=0.4))
    found = rt.detect(m)
    masks = {k: (v == 0).clone() for k, v in m.named_parameters() if k in found}
    args = TrainingArguments(output_dir=f"{d}/o", max_steps=6, per_device_train_batch_size=8, use_cpu=True,
                             report_to=[], save_strategy="no", learning_rate=1e-3, logging_steps=1, weight_decay=0.0)
    cls = bw.with_batch_warmup(rt.with_repair_boost(Trainer))
    t = cls(model=m, args=args, train_dataset=MyDataset(tok, f"{d}/t.json", 64), processing_class=tok,
            data_collator=DynamicPaddingCollator(pad_token_id=tok.pad_token_id, max_length=64))
    t._bw_on = True
    bw.PLAN.update(active=True, until_step=3, rows=8, half=4, points=[(8, 4.0), (100, 6.0)], inner_updates=0,
                   schedule="noise", split_steps=0, steps_seen=0, acc=0.0)
    res = t.train()
    assert t.state.global_step == 6
    assert bw.PLAN["inner_updates"] == 3                       # B3 split the first 3 steps
    assert torch.isfinite(torch.tensor(res.training_loss))
    p = dict(m.named_parameters())
    filled = sum(float((p[k][masks[k]] != 0).float().mean()) for k in masks) / len(masks)
    assert filled > 0.9                                          # R2 filled the pruned holes
