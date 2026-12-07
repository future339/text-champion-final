"""Candidate M8.2: distillation dev pass.

The post-soup dev pass trains the final soup one epoch on the dev rows with the labels. Here its loss is replaced by

    0.8 * soft CE( ensemble of the accepted full members  ->  student )  +  0.2 * hard CE( labels )

where the ensemble is the PROBABILITY average of up to K accepted full members (no branches), kept as CPU bf16 copies
during the member phase. Offline on MiniCPM5-1B (node 5): the 5-member ensemble beat the weight soup by 1.9% on dev
and 1.9% on test (0.85568 vs 0.87215); as a dev pass, distillation gave 0.86573 vs 0.86742 for the label dev pass
(best score on that task). Distilling on the training rows added nothing (the members already fit them), so only the
held-out dev rows are used.

The teacher targets are computed on the SAME dev batches the dev pass will see (same loader, same inputs incl. the
attention mask: the dev rows are padded and packed), per answer position, in answer-token order (independent of the
padding offset). Rows are keyed by their unpadded token content. Each member pass keeps its top-KEEP tokens per
position; the ensemble is their mean (tokens outside a member's top-KEEP count as 0), cut to the top TOPK, plus one
remainder bucket in the loss.

Gate: distil only when the ensemble's per-row dev loss beats the soup's by more than GATE (relative). 1-GPU only.

Switches: SN56_DISTILL (0 = off by default since v8.3), SN56_DISTILL_K (5), SN56_DISTILL_ALPHA (0.8), SN56_DISTILL_GATE (0.005),
SN56_DISTILL_RAM_GB (48).
"""
import hashlib
import math
import os
import time
from typing import Callable, Optional

import torch

_FALSY = ("0", "false", "no", "off")
TOPK = 64
KEEP = 128


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return float(default)


def enabled() -> bool:
    return os.environ.get("SN56_DISTILL", "0").strip().lower() not in _FALSY


def k_max() -> int:
    return max(2, int(_float("SN56_DISTILL_K", 5)))


def alpha() -> float:
    return min(1.0, max(0.0, _float("SN56_DISTILL_ALPHA", 0.8)))


def gate() -> float:
    return max(0.0, _float("SN56_DISTILL_GATE", 0.005))


def ram_bytes() -> float:
    return max(1.0, _float("SN56_DISTILL_RAM_GB", 48.0)) * 2 ** 30


def _unwrap(model):
    while hasattr(model, "module"):
        model = model.module
    return model


class MemberBank:
    """CPU bf16 copies of the best K accepted full members (by member dev loss), within a RAM budget."""

    def __init__(self) -> None:
        self.items: list = []      # (dev_loss, label, state)
        self.bytes_each: Optional[int] = None

    def cap(self) -> int:
        if not self.bytes_each:
            return k_max()
        return max(0, min(k_max(), int(ram_bytes() // self.bytes_each)))

    def add(self, state: dict, dev_loss: Optional[float], label: str) -> bool:
        if not state:
            return False
        if self.bytes_each is None:
            self.bytes_each = int(sum(v.numel() for v in state.values()) * 2)
        if self.cap() < 2:
            return False
        dl = float(dev_loss) if dev_loss is not None and math.isfinite(float(dev_loss)) else float("inf")
        if len(self.items) >= self.cap() and dl >= self.items[-1][0]:
            return False
        st = {k: v.detach().to("cpu", torch.bfloat16).clone() for k, v in state.items()}
        self.items.append((dl, label, st))
        self.items.sort(key=lambda x: x[0])
        del self.items[self.cap():]
        return True

    def labels(self) -> list:
        return [x[1] for x in self.items]

    def release(self) -> None:
        self.items = []


def _row_key(ids: torch.Tensor, att: Optional[torch.Tensor]) -> str:
    x = ids[att.bool()] if att is not None else ids
    return hashlib.sha1(x.detach().to("cpu", torch.int64).numpy().tobytes()).hexdigest()


def _model_inputs(inputs: dict) -> dict:
    return {k: v for k, v in inputs.items() if k != "labels"}


def _load(model, state: dict) -> None:
    named = dict(_unwrap(model).named_parameters())
    with torch.no_grad():
        for k, v in state.items():
            kk = k[len("module."):] if (k not in named and k.startswith("module.")) else k
            if kk in named:
                named[kk].data.copy_(v.to(device=named[kk].device, dtype=named[kk].dtype))


def _pass(model, loader, device, keep: int, want_topk: bool):
    """One no-grad pass over the dev batches: per row key -> (true-token logp [n], (vals [n,keep], idx [n,keep]))."""
    out = {}
    model.eval()
    with torch.no_grad():
        for inputs in loader:
            inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
            lg_all = model(**_model_inputs(inputs)).logits
            lab = inputs["labels"][:, 1:]
            att = inputs.get("attention_mask")
            for b in range(lab.shape[0]):
                m = lab[b] != -100
                if not bool(m.any()):
                    continue
                lp = torch.log_softmax(lg_all[b, :-1][m].float(), -1)
                true = lp.gather(1, lab[b][m].unsqueeze(1)).squeeze(1).cpu()
                tk = None
                if want_topk:
                    v, i = lp.exp().topk(min(keep, lp.shape[-1]), -1)
                    tk = (v.half().cpu(), i.int().cpu())
                out[_row_key(inputs["input_ids"][b], att[b] if att is not None else None)] = (true, tk)
            del lg_all
    return out


def build_targets(trainer, model, bank: MemberBank, loader_fn: Callable[[], object], log=print,
                  deadline: Optional[float] = None) -> tuple:
    """(targets {row_key: (vals [n,TOPK] fp16, idx [n,TOPK] int32)} or None, info). The model's weights are restored."""
    info = {"members": bank.labels(), "ran": False}
    if len(bank.items) < 2:
        info["reason"] = "few_members"
        return None, info
    device = next(_unwrap(model).parameters()).device
    um = _unwrap(model)
    soup = {n: p.detach().to("cpu").clone() for n, p in um.named_parameters()}
    was_training = um.training
    t0 = time.time()
    try:
        s_pass = _pass(model, loader_fn(), device, KEEP, False)
        per_m = []
        for dl, lab, st in bank.items:
            if deadline is not None and time.time() > deadline:
                info["reason"] = "deadline"
                return None, info
            _load(model, st)
            per_m.append(_pass(model, loader_fn(), device, KEEP, True))
    finally:
        _load(model, soup)
        del soup
        if was_training:
            um.train()
    keys = [k for k in s_pass if all(k in p for p in per_m)]
    if not keys:
        info["reason"] = "no_rows"
        return None, info
    s_loss, e_loss, targets = [], [], {}
    M = len(per_m)
    for k in keys:
        s_loss.append(float(-s_pass[k][0].mean()))
        tl = torch.stack([p[k][0] for p in per_m])                       # [M, n]
        e_loss.append(float(-(torch.logsumexp(tl, 0) - math.log(M)).mean()))
        n = tl.shape[1]
        idx = torch.cat([p[k][1][1].long() for p in per_m], 1)          # [n, M*KEEP]
        val = torch.cat([p[k][1][0].float() for p in per_m], 1) / M
        # mean probability per distinct token: scatter-add into a per-row compact vocabulary
        u, inv = torch.unique(idx, return_inverse=True)
        acc = torch.zeros(n, u.numel())
        acc.scatter_add_(1, inv, val)
        kk = min(TOPK, u.numel())
        v, j = acc.topk(kk, -1)
        targets[k] = (v.half(), u[j].int())
    sd, ed = sum(s_loss) / len(s_loss), sum(e_loss) / len(e_loss)
    rel = ed / sd - 1.0 if sd > 0 else 0.0
    info.update(ran=True, rows=len(keys), dev_soup=round(sd, 5), dev_ensemble=round(ed, 5), rel=round(rel, 5),
                secs=round(time.time() - t0, 1), adopt=bool(rel < -gate()))
    log(f"[sn56][destila] ensemble de {M} membros {bank.labels()}: dev por linha {ed:.5f} vs soup {sd:.5f} "
        f"({rel * 100:+.2f}%, portão -{gate() * 100:.1f}%) -> "
        f"{'dev-pass destilado' if info['adopt'] else 'dev-pass normal'}; {len(keys)} linhas, {info['secs']:.0f}s")
    return (targets if info["adopt"] else None), info


def soft_ce(lq: torch.Tensor, v: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    """Per-position CE to (top-K + remainder) targets. lq: student log-probs [n, V]."""
    lqk = lq.gather(1, i)
    rem_p = (1.0 - v.sum(-1)).clamp_min(0.0)
    rem_q = torch.log1p(-lqk.exp().sum(-1).clamp(max=1 - 1e-6))
    return -(v * lqk).sum(-1) - rem_p * rem_q


class DistillLoss:
    """Context manager: trainer.compute_loss -> 0.8 soft + 0.2 hard on rows with targets (fallback: the original)."""

    def __init__(self, trainer, targets: dict, a: Optional[float] = None) -> None:
        self.trainer, self.targets, self.a = trainer, targets, (alpha() if a is None else a)
        self.orig = None
        self.hits = 0
        self.misses = 0

    def __enter__(self):
        self.had_attr = "compute_loss" in vars(self.trainer)
        self.orig = self.trainer.compute_loss
        tgt, a, orig = self.targets, self.a, self.orig

        def compute_loss(model, inputs, return_outputs=False, **kw):
            lab = inputs["labels"][:, 1:]
            att = inputs.get("attention_mask")
            keys = [_row_key(inputs["input_ids"][b], att[b] if att is not None else None) for b in range(lab.shape[0])]
            rows = [b for b in range(lab.shape[0]) if bool((lab[b] != -100).any())]
            if not rows or any(keys[b] not in tgt for b in rows):
                self.misses += 1
                return orig(model, inputs, return_outputs=return_outputs, **kw)
            try:
                outputs = model(**_model_inputs(inputs))
            except torch.cuda.OutOfMemoryError:
                outputs = None
            if outputs is None:   # full logits did not fit: this batch on the original (label) loss
                self.misses += 1
                torch.cuda.empty_cache()
                return orig(model, inputs, return_outputs=return_outputs, **kw)
            lg = outputs.logits
            losses = []
            for b in rows:
                m = lab[b] != -100
                lq = torch.log_softmax(lg[b, :-1][m].float(), -1)
                v, i = tgt[keys[b]]
                if v.shape[0] != lq.shape[0]:
                    self.misses += 1
                    return orig(model, inputs, return_outputs=return_outputs, **kw)
                hard = -lq.gather(1, lab[b][m].unsqueeze(1)).squeeze(1)
                soft = soft_ce(lq, v.to(lq.device).float(), i.to(lq.device).long())
                losses.append((a * soft + (1.0 - a) * hard).mean())
            self.hits += 1
            loss = torch.stack(losses).mean()
            return (loss, outputs) if return_outputs else loss

        self.trainer.compute_loss = compute_loss
        return self

    def __exit__(self, *exc):
        if self.orig is not None:
            if self.had_attr:
                self.trainer.compute_loss = self.orig
            else:
                vars(self.trainer).pop("compute_loss", None)   # the class method is back
        return False
