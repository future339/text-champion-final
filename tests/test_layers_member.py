"""CPU checks for candidate M8 (t_layers): selection, freeze + noise + train, frozen tensors unchanged."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import torch
import branch_members as bm
import fisher_merge as fm
imp = {"a": 5.0, "b": 1.0, "c": 3.0, "d": 0.1}; numel = {"a": 10, "b": 50, "c": 20, "d": 20}
sel = bm.layer_select(imp, numel, 0.25); print("select 25% (total importance):", sel); assert sel == {"c", "a"}
nd = {"a": 1, "b": 2, "c": 2, "d": 2}   # 'a' is a 1-D norm vector: never selected
sel1 = bm.layer_select(imp, numel, 0.25, ndim=nd); print("select 25%, matrices only:", sel1); assert "a" not in sel1 and sel1 == {"c", "b"}
assert bm.layer_select(imp, numel, 1.0) == {"a", "b", "c", "d"} and bm.layer_select({}, {}) == set()
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments
torch.manual_seed(0)
cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=64, n_positions=32)
base = GPT2LMHeadModel(cfg); a0 = GPT2LMHeadModel(cfg)
with torch.no_grad():
    for p in a0.parameters(): p.add_(0.05 * torch.randn_like(p))
a0_state = {n: p.detach().clone() for n, p in a0.named_parameters()}
m = GPT2LMHeadModel(cfg); m.load_state_dict(base.state_dict())
ds = [{"input_ids": torch.randint(0, 64, (16,)), "labels": torch.randint(0, 64, (16,))} for _ in range(32)]
args = TrainingArguments(output_dir=os.path.join(tempfile.mkdtemp(), "o"), per_device_train_batch_size=4, max_steps=6,
                         learning_rate=1e-2, report_to=[], save_strategy="no", use_cpu=True, logging_steps=100)
tr = Trainer(model=m, args=args, train_dataset=ds, eval_dataset=ds)
named = dict(m.named_parameters())
base_c = {n: p.detach().clone() for n, p in named.items()}
with torch.no_grad():
    for n, p in named.items(): p.copy_(a0_state[n])
imp, nb = fm.tensor_importance(tr, m, limit=2)
sel = bm.layer_select(imp, {n: named[n].numel() for n in imp}, 0.4, ndim={n: named[n].dim() for n in imp})
assert all(named[n].dim() >= 2 for n in sel), "a 1-D tensor was selected"
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    for n, p in named.items():
        if n in sel:
            r = float((p - base_c[n]).pow(2).mean().sqrt()); p.add_(0.5 * r * torch.randn(p.shape, generator=g))
        elif p.dim() >= 2:
            p.requires_grad_(False)
start = {n: p.detach().clone() for n, p in named.items()}
tr.train()
frozen = [n for n in named if n not in sel and named[n].dim() >= 2]
assert all(torch.equal(named[n], a0_state[n]) for n in frozen), "frozen tensors moved"
assert any(not torch.equal(named[n], start[n]) for n in sel), "selected tensors did not train"
print(f"t_layers mechanics: {len(sel)}/{len(named)} tensors trained ({sum(named[n].numel() for n in sel)/sum(p.numel() for p in named.values()):.0%} of weights), frozen ones unchanged")
print("ALL OK layers")
