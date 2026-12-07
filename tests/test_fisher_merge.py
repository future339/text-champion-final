"""CPU checks for candidate M7 (importance-weighted merge). Run: python tests/test_fisher_merge.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import torch
import fisher_merge as fm

# 1 equal importances -> plain average
a = {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor([0.0])}
b = {"w": torch.tensor([3.0, 6.0]), "b": torch.tensor([4.0])}
M = fm.FisherMerge(); M.add(a, fm.weights_from({"w": 1.0, "b": 1.0})); M.add(b, fm.weights_from({"w": 5.0, "b": 5.0}))
out = M.merged(); assert torch.allclose(out["w"], torch.tensor([2.0, 4.0])) and torch.allclose(out["b"], torch.tensor([2.0]))
print("equal importance -> plain average: ok", out)

# 2 a member that matters more on a tensor pulls that tensor toward it (eps 0.1)
M = fm.FisherMerge(); M.add(a, fm.weights_from({"w": 9.0, "b": 1.0}, e=0.1)); M.add(b, fm.weights_from({"w": 1.0, "b": 9.0}, e=0.1))
out = M.merged(); print("weighted merge:", {k: v.tolist() for k, v in out.items()})
assert out["w"][0] < 2.0 and out["b"][0] > 2.0     # w follows a, b follows b
assert fm.weights_from({}) == {} and fm.weights_from({"x": 0.0}) == {"x": 1.0}
sk = fm.weights_from({"norm": 1000.0, "a": 1.0, "b": 1.2, "c": 0.8})   # one outlier tensor no longer flattens the rest
print("skewed importances ->", {k: round(v, 2) for k, v in sk.items()}); assert sk["norm"] == fm.clip_hi() and 0.8 < sk["a"] < 1.4

# 3 decide
rows0 = [1.0] * 200; rows1 = [0.99] * 100 + [0.995] * 100
ad, thr, se = fm.decide(1.0, rows0, 0.9925, rows1); print("decide better:", ad, thr, se); assert ad
ad, thr, se = fm.decide(1.0, rows0, 0.9999, [0.9999] * 200); print("decide tiny:", ad, thr); assert not ad
ad, thr, se = fm.decide(1.0, None, 0.5, None); assert not ad   # no paired rows -> never adopt

# 4 importance on a real tiny model through an HF Trainer: finite, per tensor, grads cleared, weights unchanged
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments
torch.manual_seed(0)
cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=64, n_positions=32)
m = GPT2LMHeadModel(cfg)
ds = [{"input_ids": torch.randint(0, 64, (16,)), "labels": torch.randint(0, 64, (16,))} for _ in range(40)]
args = TrainingArguments(output_dir=os.path.join(tempfile.mkdtemp(), "o"), per_device_train_batch_size=4,
                         per_device_eval_batch_size=8, report_to=[], use_cpu=True)
tr = Trainer(model=m, args=args, train_dataset=ds, eval_dataset=ds)
before = {k: v.clone() for k, v in m.state_dict().items()}
imp, nb = fm.tensor_importance(tr, m, limit=3)
print("importance:", nb, "batches,", len(imp), "tensors, sample", sorted(imp.items())[:2])
assert nb == 3 and len(imp) == len([p for p in m.parameters() if p.requires_grad]) and all(v >= 0 for v in imp.values())
assert all(p.grad is None for p in m.parameters())
assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
w = fm.weights_from(imp); ws = sorted(w.values())
assert min(ws) >= fm.eps() - 1e-9 and max(ws) <= fm.clip_hi() + 1e-9 and abs(ws[len(ws) // 2] - (1.0 + fm.eps())) < 0.2
print("weights (median-normalized, clipped): min %.2f median %.2f max %.2f" % (ws[0], ws[len(ws) // 2], ws[-1]))
print("ALL OK fisher")
