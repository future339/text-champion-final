"""CPU checks for candidate M (branch members v3). Run: python tests/test_branch_members.py"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
os.environ.update(SN56_BRANCH_K="4", SN56_BRANCH_AT="0.65", SN56_BRANCH_MIN_STEPS="12")
import torch
import branch_members as bm

# 1 leave-one-shard-out rows
n = 1000
rows = [bm.train_indices(n, k) for k in range(4)]
assert all(len(r) == 750 for r in rows)
left_out = [set(range(n)) - set(r) for r in rows]
assert all(not (left_out[i] & left_out[j]) for i in range(4) for j in range(i + 1, 4))
assert set().union(*left_out) == set(range(n)) and bm.train_indices(n, 2) == rows[2]
assert all(r == sorted(set(r)) for r in rows), "no row repeated"
print("leave-shard-out ok: 4 x 750 rows, the 4 left-out shards partition the set")
assert bm.branch_steps(944, 476) == 351 and bm.keep_frac() == 0.75

# 2 choice: epoch boundary when a0 is more than one epoch in, else the grid point
assert bm.best_match([476, 410, 635], 944, spe=476) == 476
assert bm.best_match([410, 512, 640], 1000, spe=1321) in (640,), bm.best_match([410, 512, 640], 1000, spe=1321)
assert bm.best_match([476], 480, spe=476) is None or bm.best_match([476], 480, spe=476) != 476
print("choice ok: boundary 476 for best 944 (spe 476); grid for a 1-epoch run")

# 3 rollback guard + pruning, simulated a0 runs (with a fake pool / model)
class A:
    best_step = None
    def _can_admit_snapshot(self, m): return True
    def _snapshot(self, m, step=None, consumer=""): return {}
class M:
    def parameters(self): return iter([])
def sim(H, spe, stop, best_at, every=13):
    bm.SNAPS.clear(); bm.STATE["spe"] = spe; a = A(); cb = bm.SnapshotCallback(a, log=lambda *x: None); mx = 0
    for t in range(1, stop + 1):
        if t <= best_at and t % every == 0:
            a.best_step = t
        if t == best_at:
            a.best_step = best_at
        cb.on_step_end(types.SimpleNamespace(), types.SimpleNamespace(max_steps=H, global_step=t), None, model=M())
        mx = max(mx, len(bm.SNAPS))
    kept = sorted(bm.SNAPS); pick = bm.select(best_at)
    return kept, mx, pick, bm.STATE.get("kind")
for H, spe, stop, best, label in [(212, 106, 104, 52, "Nanbeige rollback"), (1908, 476, 1062, 944, "Llama-1B 2 epochs"),
                                  (2642, 1321, 1321, 1320, "1 epoch"), (952, 476, 600, 413, "rollback in epoch 1"),
                                  (3092, 1546, 3092, 3092, "full 2 epochs")]:
    kept, mx, pick, kind = sim(H, spe, stop, best)
    print(f"{label}: kept {kept} (max {mx}) -> pick {pick} ({kind}), branch {bm.branch_steps(best, pick) if pick else '-'} steps")
    assert mx <= bm.max_snaps() and pick is not None
    if best > spe + 16:
        assert kind == "epoch_boundary", label

# 4 apply_trainer
class T: pass
class C: seed = bm.seed_for(3)
t = T(); t.train_dataset = list(range(100)); info = bm.apply_trainer(C, t)
print("apply", info); assert info["applied"] and len(t.train_dataset) == 75
assert bm.is_rms(bm.seed_for(1)) and not bm.is_rms(bm.seed_for(0))

# 5 callback inside a real HF Trainer: epoch-boundary snapshot equals a0 at that step, loads into a fresh model
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments, TrainerCallback
class FakeAvg:
    best_step = None
    def _can_admit_snapshot(self, model): return True
    def _snapshot(self, model, step=None, consumer=""):
        return {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
    def _restore(self, model, st):
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in st: p.data.copy_(st[k])
class Ref(TrainerCallback):
    ref = {}
    def on_step_end(self, args, state, control, model=None, **kw):
        Ref.ref[state.global_step] = {k: p.detach().clone() for k, p in model.named_parameters()}
torch.manual_seed(0)
cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=64, n_positions=32)
m = GPT2LMHeadModel(cfg)
ds = [{"input_ids": torch.randint(0, 64, (16,)), "labels": torch.randint(0, 64, (16,))} for _ in range(96)]
args = TrainingArguments(output_dir=os.path.join(tempfile.mkdtemp(), "out"), max_steps=72,
                         per_device_train_batch_size=4, learning_rate=1e-3, lr_scheduler_type="constant_with_warmup",
                         warmup_steps=2, report_to=[], save_strategy="no", use_cpu=True, logging_steps=1000)
bm.SNAPS.clear(); bm.STATE.update(spe=None)
fa = FakeAvg(); fa.best_step = 70
Trainer(model=m, args=args, train_dataset=ds, callbacks=[bm.SnapshotCallback(fa, log=lambda *x: None), Ref()]).train()
print("spe", bm.STATE["spe"], "kept", sorted(bm.SNAPS))
assert bm.STATE["spe"] == 24 and 48 in bm.SNAPS
assert bm.select(70) == 48 and bm.STATE["kind"] == "epoch_boundary" and bm.ready()
fresh = GPT2LMHeadModel(cfg)
assert bm.load_into(FakeAvg(), fresh)
for k, p in fresh.named_parameters():
    assert torch.equal(p, Ref.ref[48][k]), k
print("epoch-boundary snapshot (step 48) == a0 at step 48, loaded into a fresh model")
bm.release()
print("ALL OK")

# 6 v4: a0 row-order record inside a real HF Trainer -> branch rows = a0's continuation minus shard k
bm.SNAPS.clear(); bm.STATE.update(spe=None)
torch.manual_seed(1)
m = GPT2LMHeadModel(cfg)
from datasets import Dataset
hfds = Dataset.from_dict({"input_ids": [torch.randint(0, 64, (16,)).tolist() for _ in range(96)],
                          "labels": [torch.randint(0, 64, (16,)).tolist() for _ in range(96)]})
fa = FakeAvg(); fa.best_step = 40
args2 = TrainingArguments(output_dir=os.path.join(tempfile.mkdtemp(), "out"), max_steps=40,
                          per_device_train_batch_size=4, learning_rate=1e-3, report_to=[], save_strategy="no",
                          use_cpu=True, logging_steps=1000)
Trainer(model=m, args=args2, train_dataset=hfds, callbacks=[bm.SnapshotCallback(fa, log=lambda *x: None)]).train()
print("record:", bm.REC, "rows", len(bm.ORDER), "marks@10/20/40", bm.MARKS.get(10), bm.MARKS.get(20), bm.MARKS.get(40))
assert bm.REC["ok"] and abs(bm.MARKS[20] - 80) <= 8 and abs(bm.MARKS[40] - 160) <= 8
pick = bm.select(40); rows = bm.STATE["rows"]
print("v4 pick", pick, bm.STATE["kind"], "continuation rows", len(rows), "distinct", len(set(rows)))
assert rows and abs(len(rows) - 4 * (40 - pick)) <= 8
class T2: pass
t2 = T2(); t2.train_dataset = list(range(96)); info = bm.apply_trainer(C, t2)
sh = bm.shard_of(96)
print("apply v4", info)
assert info["mode"] == "a0_continuation_minus_shard" and all(sh[i] != 3 for i in t2.train_dataset.indices)
assert len(t2.train_dataset) == sum(1 for i in rows if sh[i] != 3)
print("ALL OK v4")

# 7 v6.2 epoch tie-break (Llama-3.2-1B-Instruct node 5: spe 477, step 944 0.7044 vs step 413 0.7053)
class P: pass
def pool_of(items):
    p = P(); p.pool = [{"step": s, "loss": l, "state": {"w": s}} for s, l in items]; p.best_step = None
    p.best_loss = None; p.best_state = None; return p
llama = [(413, 0.7053), (472, 0.7107), (476, 0.7071), (767, 0.7101), (826, 0.7176), (885, 0.7187), (944, 0.7044), (952, 0.7118)]
p = pool_of(llama); info = bm.epoch_tiebreak(p, 477, log=print)
assert info["kept"] == "earlier" and p.best_step == 413 and p.best_state == {"w": 413}
assert sorted(e["step"] for e in p.pool) == [413, 472, 476], sorted(e["step"] for e in p.pool)
p = pool_of([(413, 0.7053), (944, 0.6990)]); info = bm.epoch_tiebreak(p, 477, log=print)
assert info["kept"] == "later" and len(p.pool) == 2 and p.best_step is None       # 0.89% better: kept
p = pool_of([(300, 0.70), (413, 0.69)]); assert bm.epoch_tiebreak(p, 477) is None   # best already in epoch 1
p = pool_of([(500, 0.70), (944, 0.69)]); assert bm.epoch_tiebreak(p, 477) is None   # nothing from an earlier epoch
assert bm.epoch_of(477, 477) == 1 and bm.epoch_of(478, 477) == 2 and bm.epoch_of(944, 477) == 2
print("ALL OK v6.2")

# 8 v6.4 defaults: v6.2 branch design (RMS on #1, no half batch), member tolerance on, early t_perturb on
plan = [(k, bm.is_rms(bm.seed_for(k)), bm.batch_div(bm.seed_for(k))) for k in range(4)]
print("v6.4 branch plan (k, RMS, batch divisor):", plan)
assert plan == [(0, False, 1), (1, True, 1), (2, False, 1), (3, False, 1)]
assert not bm.strict_keep() and bm.early_perturb()
os.environ["SN56_BRANCH_RMS_SET"] = "1,3"; os.environ["SN56_BRANCH_DIV_SET"] = "2,3"
assert [(bm.is_rms(bm.seed_for(k)), bm.batch_div(bm.seed_for(k))) for k in range(4)] == [(False, 1), (True, 1), (False, 2), (True, 2)]
del os.environ["SN56_BRANCH_RMS_SET"], os.environ["SN56_BRANCH_DIV_SET"]

# 9 v6.4 rollback guard: a0 best moves from 413 (epoch 1) to 944 (epoch 2); the snapshot for 413 must survive
class A2:
    def __init__(self): self.best_step = None; self.pool = []
    def _can_admit_snapshot(self, m): return True
    def _snapshot(self, m, step=None, consumer=""): return {}
evals = {59: 0.868, 118: 0.783, 177: 0.753, 236: 0.727, 295: 0.713, 354: 0.713, 413: 0.7053, 472: 0.7107, 476: 0.7071,
         531: 0.7188, 590: 0.7232, 649: 0.7245, 708: 0.7256, 767: 0.7101, 826: 0.7176, 885: 0.7187, 944: 0.7044, 1003: 0.8181, 1062: 0.8365}
bm.SNAPS.clear(); bm.STATE["spe"] = 477; a = A2(); cb = bm.SnapshotCallback(a, log=lambda *x: None)
for t in range(1, 1063):
    if t in evals:
        a.pool.append({"step": t, "loss": evals[t]}); a.pool = sorted(a.pool, key=lambda e: e["loss"])[:8]
        a.best_step = min(a.pool, key=lambda e: e["loss"])["step"]
    cb.on_step_end(types.SimpleNamespace(), types.SimpleNamespace(max_steps=1908, global_step=t), None, model=M())
kept = sorted(bm.SNAPS); print("snapshots kept at the end:", kept)
info = bm.epoch_tiebreak(a, 477, log=lambda *x: None); assert info["kept"] == "earlier" and a.best_step == 413
pick = bm.select(413); print("after rollback to 413 -> snapshot", pick, bm.STATE["kind"])
assert pick is not None and pick <= 413 - 16
print("ALL OK v6.4")
