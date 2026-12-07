"""CPU checks for candidate M8.2 (distillation dev pass). Run: python tests/test_distill_devpass.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import torch
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments

import distill_devpass as ddv

torch.manual_seed(0)
P = -100

# 1 soft CE == hard CE for one-hot targets; remainder bucket handles truncated targets
lq = torch.log_softmax(torch.randn(5, 30), -1)
y = torch.randint(0, 30, (5,))
v = torch.zeros(5, 4); v[:, 0] = 1.0
i = torch.randint(0, 30, (5, 4)); i[:, 0] = y
hard = -lq.gather(1, y.unsqueeze(1)).squeeze(1)
assert torch.allclose(ddv.soft_ce(lq, v, i), hard, atol=1e-5)
p = lq.exp(); tv, ti = p.topk(30, -1)
assert torch.allclose(ddv.soft_ce(lq, tv, ti), -(p * lq).sum(-1), atol=1e-4)   # full support = entropy
print("soft CE ok (one-hot = hard CE; full support = cross-entropy)")

# 2 member bank: best K by dev loss, RAM cap
os.environ["SN56_DISTILL_K"] = "3"
b = ddv.MemberBank()
st = {"w": torch.randn(10, 10)}
for dl, lab in [(0.9, "a"), (0.7, "b"), (0.8, "c"), (0.95, "d"), (0.6, "e")]:
    b.add(st, dl, lab)
print("bank:", b.labels()); assert b.labels() == ["e", "b", "c"]
os.environ["SN56_DISTILL_RAM_GB"] = "1"
b2 = ddv.MemberBank(); b2.bytes_each = 2 ** 30   # 1 GB members, 1 GB budget -> cap 1 < 2: the bank stays off
assert b2.cap() == 1 and not b2.add(st, 0.5, "x")
b2.bytes_each = 2 ** 28; assert b2.cap() == 3   # 4 fit, K=3
del os.environ["SN56_DISTILL_RAM_GB"]

# 3 real HF Trainer, padded + packed eval rows (left padding, attention mask), teacher targets on the same batches
cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=64, n_positions=64)
m = GPT2LMHeadModel(cfg)
rows = []
for r in range(12):
    ids, lab = [], []
    for _ in range(1 + r % 3):                      # 1-3 packed examples per row
        pr = torch.randint(1, 64, (5,)).tolist(); an = torch.randint(1, 64, (1 + r % 4,)).tolist()
        ids += pr + an; lab += [P] * len(pr) + an
    pad = 40 - len(ids)
    rows.append({"input_ids": [0] * pad + ids, "labels": [P] * pad + lab, "attention_mask": [0] * pad + [1] * len(ids)})
ds = [{k: torch.tensor(v) for k, v in r.items()} for r in rows]
args = TrainingArguments(output_dir=os.path.join(tempfile.mkdtemp(), "o"), per_device_eval_batch_size=4,
                         per_device_train_batch_size=4, report_to=[], use_cpu=True, learning_rate=1e-3)
tr = Trainer(model=m, args=args, train_dataset=ds, eval_dataset=ds)
base = {k: v.detach().clone() for k, v in m.named_parameters()}
os.environ["SN56_DISTILL_K"] = "4"
bank = ddv.MemberBank()
for j in range(4):
    bank.add({k: v + 0.3 * torch.randn_like(v) for k, v in base.items()}, 0.5 + j / 10, f"m{j}")
ddv_gate = ddv.gate
ddv.gate = lambda: -1.0                              # force adoption to test the training path
tg, info = ddv.build_targets(tr, m, bank, lambda: tr.get_eval_dataloader(), log=print)
ddv.gate = ddv_gate
print("targets info:", {k: info[k] for k in ("rows", "dev_soup", "dev_ensemble", "rel", "adopt")})
assert tg is not None and info["rows"] == 12
assert all(torch.equal(p_, base[n]) for n, p_ in m.named_parameters()), "soup weights not restored"
for k, (v_, i_) in tg.items():
    assert v_.shape == i_.shape and v_.shape[1] <= ddv.TOPK and float(v_.float().sum(-1).max()) <= 1.0 + 1e-2

# 4 the wrapped loss inside Trainer.training_step: every eval batch hits its targets, grads flow, method restored
m.train(); tr.current_gradient_accumulation_steps = 1   # set by the dev pass (run_dev_pass) in the pipeline
n_b = 0
with ddv.DistillLoss(tr, tg) as h:
    for batch in tr.get_eval_dataloader():
        loss = tr.training_step(m, batch)
        assert torch.isfinite(loss)
        n_b += 1
print(f"distill loss: {h.hits} batches on ensemble targets, {h.misses} fallback")
assert h.hits == n_b and h.misses == 0
assert any(p_.grad is not None and float(p_.grad.abs().sum()) > 0 for p_ in m.parameters())
assert "compute_loss" not in vars(tr), "compute_loss not restored"
# an unknown row falls back to the original loss
with ddv.DistillLoss(tr, {}) as h2:
    tr.training_step(m, next(iter(tr.get_eval_dataloader())))
assert h2.hits == 0 and h2.misses == 1
# gate: a real ensemble of noisy copies is not adopted with the default 0.5% gate unless it is better
tg2, info2 = ddv.build_targets(tr, m, bank, lambda: tr.get_eval_dataloader(), log=print)
assert (tg2 is not None) == bool(info2["rel"] < -ddv.gate())
print("ALL OK distill")
