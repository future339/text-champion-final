import json
import os
import random
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import bw_tools as bw  # noqa: E402
bw.ENABLED = True       # these tests exercise the (now disabled) B3 code itself

FALCON = ({"n_steps": 8, "b_noise_rows": 12.13}, {"n_steps": 100, "b_noise_rows": 93.82})
QMATH = ({"n_steps": 8, "b_noise_rows": 4.09}, {"n_steps": 100, "b_noise_rows": 7.53})


def test_noise_interp_and_reach():
    pts = [(8, 12.13), (100, 93.82)]
    assert bw.noise_at(0, pts) == pytest.approx(12.13)
    assert bw.noise_at(54, pts) == pytest.approx(12.13 + (93.82 - 12.13) * 46 / 92)
    assert bw.noise_at(500, pts) == pytest.approx(93.82)
    assert bw.step_reaching(32, pts) == pytest.approx(8 + (32 - 12.13) * 92 / (93.82 - 12.13))
    assert bw.step_reaching(200, pts) is None


def test_lr_factor_paper_rule():
    assert bw.lr_factor(12.0, 32, 16) == pytest.approx((1 + 12 / 32) / (1 + 12 / 16))
    assert bw.lr_factor(0, 32, 16) == 1.0
    assert bw.lr_factor(5.0, 8, 4) < 1.0


def test_plan_falcon_short_warmup():
    p = bw.plan(rows=32, micro=32, accum=1, steps_per_epoch=723, gns_warmup=FALCON[0], gns_s1=FALCON[1])
    assert p["active"] and p["half"] == 16
    assert 25 <= p["until_step"] <= 35 and p["reason"] == "noise_reaches_batch"   # under the 72-step cap


def test_plan_qmath_long_warmup():
    p = bw.plan(rows=8, micro=4, accum=2, steps_per_epoch=1296, gns_warmup=QMATH[0], gns_s1=QMATH[1])
    assert p["active"] and p["half"] == 4
    assert p["until_step"] == 129 and p["reason"] == "epoch_cap"        # 10% of an epoch (was 648)


def test_plan_inactive_cases():
    assert not bw.plan(rows=32, micro=32, accum=1, steps_per_epoch=700, gns_warmup=None, gns_s1=None)["active"]
    assert not bw.plan(rows=2, micro=2, accum=1, steps_per_epoch=700, gns_warmup=FALCON[0],
                       gns_s1=FALCON[1])["active"]
    p = bw.plan(rows=8, micro=8, accum=1, steps_per_epoch=700, gns_warmup={"n_steps": 8, "b_noise_rows": 50},
                gns_s1={"n_steps": 100, "b_noise_rows": 90})
    assert not p["active"] and p["reason"] == "noise_already_above_batch"
    assert not bw.plan(rows=8, micro=8, accum=3, steps_per_epoch=700, gns_warmup=QMATH[0],
                       gns_s1=QMATH[1])["active"]


def test_split_rows():
    b = {"input_ids": torch.zeros(8, 5, dtype=torch.long), "labels": torch.zeros(8, 5, dtype=torch.long),
         "attention_mask": torch.ones(8, 5, dtype=torch.long)}
    a, c = bw.split_rows(b)
    assert a["input_ids"].shape[0] == 4 and c["labels"].shape[0] == 4
    assert bw.split_rows({"input_ids": torch.zeros(2, 5)}) is None
    assert bw.split_rows({"input_ids": torch.zeros(8, 5), "x": torch.zeros(3)}) is None


@pytest.fixture(scope="module")
def tiny():
    from huggingface_hub import snapshot_download
    return snapshot_download("hf-internal-testing/tiny-random-LlamaForCausalLM")


def _train(tiny, micro, accum, warm, until=100, steps=6):
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    from utility import MyDataset, DynamicPaddingCollator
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
    ds = MyDataset(tok, f"{d}/t.json", 64)
    model = AutoModelForCausalLM.from_pretrained(tiny)
    args = TrainingArguments(output_dir=f"{d}/o", max_steps=steps, per_device_train_batch_size=micro,
                             gradient_accumulation_steps=accum, use_cpu=True, report_to=[],
                             save_strategy="no", learning_rate=1e-3, logging_steps=1)
    cls = bw.with_batch_warmup(Trainer)
    t = cls(model=model, args=args, train_dataset=ds,
            data_collator=DynamicPaddingCollator(pad_token_id=tok.pad_token_id, max_length=64),
            processing_class=tok)
    t._bw_on = warm
    bw.PLAN.update(active=warm, until_step=until, rows=micro * accum,
                   half=(micro // 2 if accum == 1 else micro), points=[(8, 4.0), (100, 6.0)], inner_updates=0)
    res = t.train()
    return t, res


def test_trainer_split_path(tiny):
    t, res = _train(tiny, micro=8, accum=1, warm=True, until=3, steps=6)
    assert t.state.global_step == 6
    assert bw.PLAN["inner_updates"] == 3
    assert torch.isfinite(torch.tensor(res.training_loss))


def test_trainer_accum_path(tiny):
    t, res = _train(tiny, micro=4, accum=2, warm=True, until=100, steps=5)
    assert t.state.global_step == 5
    assert bw.PLAN["inner_updates"] == 5
    assert torch.isfinite(torch.tensor(res.training_loss))


def test_trainer_unarmed_is_plain(tiny):
    t, res = _train(tiny, micro=8, accum=1, warm=False, steps=4)
    assert t.state.global_step == 4 and bw.PLAN["inner_updates"] == 0


# ------------------------------------------------------------ B1 / B2 schedules
def test_target_rows_linear_and_lr():
    assert bw.target_rows("linear", 32, 0, 1000, 1, 1) == 16
    assert bw.target_rows("linear", 32, 250, 1000, 1, 1) == pytest.approx(24)
    assert bw.target_rows("linear", 32, 900, 1000, 1, 1) == 32
    assert bw.target_rows("lr", 32, 0, 1000, 1e-4, 1e-4) == 16
    assert bw.target_rows("lr", 32, 0, 1000, 5e-5, 1e-4) == pytest.approx(24)
    assert bw.target_rows("lr", 32, 0, 1000, 0.0, 1e-4) == 32


def test_split_fraction_and_dither_average():
    assert bw.split_fraction(32, 16) == 1.0 and bw.split_fraction(32, 32) == 0.0
    f = bw.split_fraction(32, 24)
    acc, n = 0.0, 0
    for t in range(3000):
        s, acc = bw.dither(t, f, acc)
        n += int(s)
    avg_rows = 32 / (1 + n / 3000)
    assert avg_rows == pytest.approx(24, rel=0.01)


@pytest.mark.parametrize("sched", ["linear", "lr"])
def test_trainer_schedules(tiny, sched):
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    from utility import MyDataset, DynamicPaddingCollator
    tok = AutoTokenizer.from_pretrained(tiny)
    tok.pad_token = tok.pad_token or tok.eos_token
    rng = random.Random(0)
    d = tempfile.mkdtemp()
    rows = []
    for _ in range(160):
        n = rng.randint(8, 30)
        ids = [rng.randrange(3, 1000) for _ in range(n)]
        rows.append({"input_ids": ids, "attention_mask": [1] * n, "labels": [-100] * (n // 2) + ids[n // 2:]})
    json.dump(rows, open(f"{d}/t.json", "w"))
    ds = MyDataset(tok, f"{d}/t.json", 64)
    args = TrainingArguments(output_dir=f"{d}/o", max_steps=16, per_device_train_batch_size=8,
                             use_cpu=True, report_to=[], save_strategy="no", learning_rate=1e-3,
                             warmup_steps=2, lr_scheduler_type="linear", logging_steps=1)
    t = bw.with_batch_warmup(Trainer)(model=AutoModelForCausalLM.from_pretrained(tiny), args=args,
                                      train_dataset=ds, processing_class=tok,
                                      data_collator=DynamicPaddingCollator(pad_token_id=tok.pad_token_id,
                                                                           max_length=64))
    t._bw_on = True
    p = bw.plan(rows=8, micro=8, accum=1, steps_per_epoch=20, gns_warmup=None, gns_s1=None, schedule=sched)
    assert p["active"]
    t.train()
    assert t.state.global_step == 16
    assert PLAN_OK(bw.PLAN)


def PLAN_OK(p):
    # some, but not all, steps were split, and each split added exactly one update
    return 0 < p["split_steps"] < p["steps_seen"] and p["inner_updates"] == p["split_steps"]


def test_warmup_cap_sheared_like():
    # Sheared 15 Nov: noise reaches the 64-row batch at step ~62, 408 steps/epoch -> capped at 40
    p = bw.plan(rows=64, micro=64, accum=1, steps_per_epoch=408,
                gns_warmup={"n_steps": 8, "b_noise_rows": 19.76}, gns_s1={"n_steps": 100, "b_noise_rows": 94.52})
    assert p["active"] and p["until_step"] == 40 and p["reason"] == "epoch_cap"


def test_b3_is_disabled_in_the_candidate(monkeypatch):
    monkeypatch.setattr(bw, "ENABLED", False)
    p = bw.plan(rows=8, micro=4, accum=2, steps_per_epoch=1296, gns_warmup=QMATH[0], gns_s1=QMATH[1])
    assert not p["active"] and p["reason"] == "disabled"
