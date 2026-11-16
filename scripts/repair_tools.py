"""Repair of validator magnitude pruning (G.O.D trainer/model_prep/augmentation.py).

The validator may zero the smallest |w| fraction q (0.25-0.50) of chosen weight matrices. That leaves
a signature no clean model has: >=20% exact zeros AND a gap -- no non-zero |w| below the cut-off t.
Every pruned weight was originally inside (-t, t), so repaired values are clamped to [-t, t].

R1 "phase": before the LR search, train ONLY the pruned entries for a short phase (<= PHASE_FRAC of the
          budget, <= PHASE_STEPS steps) with a per-tensor Adam step of t/STEP_DIV, no weight decay.
          The repaired tensors are kept on CPU and re-applied whenever the model is reloaded (members).
R2 "boost": no separate phase; for the first BOOST_STEPS optimizer steps of every trainer the update of
          the pruned entries is multiplied by BOOST (fading to 1x), clamped to [-t, t]. During LR warm-up the
          pruned entries step as at the peak LR (x peak/lr, capped at WARM_CAP); a tensor stops being boosted
          once its pruned entries regrow to TARGET * t/sqrt(3), the expected size of what pruning removed.
Anything unexpected -> repair is skipped and training proceeds exactly as the base strategy. Never raises.
"""
import math
import os
import time
from typing import Optional

import torch

MODE = os.environ.get("SN56_REPAIR_MODE", "boost")   # build constant: "phase" (R1) or "boost" (R2)
MIN_ZERO_FRAC = 0.20
GAP_REL = 0.05            # min non-zero |w| must be >= GAP_REL * median non-zero |w|
SAMPLE = 1 << 20
PHASE_FRAC = 0.04
PHASE_STEPS = 150
PHASE_ROWS = 4
PHASE_MAX_LEN = 1024
STEP_DIV = 30.0           # Adam step per element ~ t/30 -> can reach the cut-off in ~30 steps
BOOST = 8.0
BOOST_STEPS = 300         # boost window (R2: 150)
WARM_CAP = 16.0          # during LR warm-up the pruned entries step as at the peak LR, at most x16
TARGET = 1.0             # stop boosting a tensor once rms(pruned entries) reaches TARGET * t/sqrt(3)
CHECK_EVERY = 25
LOG_AT = (600, 1200, 2400)

INFO: dict = {"detected": False, "tensors": 0, "pruned_elems": 0, "mode": MODE, "status": "not_run"}
_REPAIRED: dict = {}      # name -> CPU tensor (R1), re-applied on reload


def log(msg: str) -> None:
    print(f"[sn56][repair] {msg}", flush=True)


def _skip_name(name: str) -> bool:
    n = name.lower()
    return "norm" in n or "embed" in n or "bias" in n or not n.endswith("weight")


@torch.no_grad()
def detect_tensor(p: torch.Tensor) -> Optional[float]:
    """Return the cut-off t if this tensor carries the pruning signature, else None."""
    if p.dim() < 2 or p.numel() < 1024:
        return None
    flat = p.detach().reshape(-1)
    if flat.numel() > SAMPLE:
        idx = torch.randint(0, flat.numel(), (SAMPLE,), device=flat.device,
                            generator=torch.Generator(device=flat.device).manual_seed(0))
        s = flat[idx].float()
    else:
        s = flat.float()
    zf = float((s == 0).float().mean())
    if zf < MIN_ZERO_FRAC:
        return None
    nz = flat[flat != 0].abs().float()
    if nz.numel() < 16:
        return None
    t = float(nz.min())
    sub = nz if nz.numel() <= SAMPLE else nz[torch.randint(0, nz.numel(), (SAMPLE,), device=nz.device)]
    med = float(sub.median())
    if not (math.isfinite(t) and med > 0 and t >= GAP_REL * med):
        return None
    return t


@torch.no_grad()
def detect(model) -> dict:
    """{name: t} for every pruned weight matrix."""
    out = {}
    try:
        for name, p in model.named_parameters():
            if _skip_name(name):
                continue
            t = detect_tensor(p)
            if t is not None:
                out[name] = t
    except Exception as exc:
        log(f"detect failed ({type(exc).__name__}: {str(exc)[:120]}) -> no repair")
        return {}
    return out


def _summary(model, found: dict) -> None:
    params = dict(model.named_parameters())
    n = sum(int((params[k] == 0).sum()) for k in found)
    INFO.update(detected=bool(found), tensors=len(found), pruned_elems=n)
    tot = sum(1 for k in params if not _skip_name(k))
    log(f"pruning signature in {len(found)}/{tot} weight matrices, {n} zeroed entries"
        + (f", t range {min(found.values()):.2e}..{max(found.values()):.2e}" if found else ""))


# ------------------------------------------------------------------ R1: repair phase
def run_phase(model, dataloader, budget_secs: float) -> None:
    """Train only the pruned entries. Leaves the model untouched on any failure."""
    INFO["status"] = "phase_start"
    found = detect(model)
    _summary(model, found)
    if not found:
        INFO["status"] = "clean_model"
        return
    params = dict(model.named_parameters())
    backup = {}
    was_training = model.training
    req = {k: p.requires_grad for k, p in params.items()}
    state = {}
    try:
        dev = next(model.parameters()).device
        need = sum(params[k].numel() for k in found) * (1 + 2 + 2 + 2)   # mask + m + v + grad (bf16)
        if dev.type == "cuda":
            free, _ = torch.cuda.mem_get_info(dev)
            if free < need + (6 << 30):
                INFO["status"] = f"skip_memory(need={need >> 20}MiB free={free >> 20}MiB)"
                log(INFO["status"])
                return
        for k, p in params.items():
            p.requires_grad_(k in found)
        for k in found:
            p = params[k]
            state[k] = {"mask": (p.data == 0), "m": torch.zeros_like(p.data), "v": torch.zeros_like(p.data),
                        "t": found[k]}
        secs_cap = max(0.0, PHASE_FRAC * float(budget_secs))
        model.train()
        t0, step, losses = time.time(), 0, []
        b1, b2, eps = 0.9, 0.999, 1e-12
        it = iter(dataloader)
        while step < PHASE_STEPS and (time.time() - t0) < secs_cap:
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dataloader)
                batch = next(it)
            ids = batch["input_ids"][:PHASE_ROWS, :PHASE_MAX_LEN].to(dev)
            am = batch.get("attention_mask")
            am = am[:PHASE_ROWS, :PHASE_MAX_LEN].to(dev) if am is not None else torch.ones_like(ids)
            lab = batch.get("labels")
            lab = lab[:PHASE_ROWS, :PHASE_MAX_LEN].to(dev) if lab is not None else ids.clone()
            if int((lab[:, 1:] != -100).sum()) == 0:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(input_ids=ids, attention_mask=am, labels=lab, use_cache=False)
            loss = out.loss
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite repair loss")
            loss.backward()
            step += 1
            frac = 1.0 - step / float(PHASE_STEPS + 1)           # linear decay of the step size
            with torch.no_grad():
                for k, st in state.items():
                    p = params[k]
                    if p.grad is None:
                        continue
                    g = p.grad.float() * st["mask"]
                    st["m"].mul_(b1).add_((1 - b1) * g)
                    st["v"].mul_(b2).add_((1 - b2) * g * g)
                    mh = st["m"].float() / (1 - b1 ** step)
                    vh = st["v"].float() / (1 - b2 ** step)
                    upd = (mh / (vh.sqrt() + eps)) * st["mask"]
                    t = st["t"]
                    if k not in backup:
                        backup[k] = p.data.detach().to("cpu", copy=True)
                    newv = (p.data.float() - (t / STEP_DIV) * frac * upd).clamp_(-t, t)
                    p.data.copy_(torch.where(st["mask"], newv, p.data.float()).to(p.dtype))
                    p.grad = None
            losses.append(float(loss.detach()))
        for k in found:
            _REPAIRED[k] = params[k].data.detach().to("cpu", copy=True)
        n = max(1, min(10, len(losses) // 4))
        INFO["status"] = "repaired"
        INFO.update(steps=step, secs=round(time.time() - t0, 1),
                    loss_first=round(sum(losses[:n]) / n, 4) if losses else None,
                    loss_last=round(sum(losses[-n:]) / n, 4) if losses else None)
        log(f"phase done: {step} steps in {INFO['secs']}s, loss {INFO['loss_first']} -> {INFO['loss_last']}")
    except Exception as exc:
        INFO["status"] = f"phase_failed:{type(exc).__name__}"
        log(f"phase failed ({type(exc).__name__}: {str(exc)[:160]}) -> restoring pruned weights")
        with torch.no_grad():
            for k, v in backup.items():
                params[k].data.copy_(v.to(params[k].device))
        _REPAIRED.clear()
    finally:
        for k, p in params.items():
            p.requires_grad_(req[k])
            p.grad = None
        state.clear()
        model.train(was_training)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@torch.no_grad()
def reapply(model) -> None:
    """Copy the R1-repaired tensors into a freshly loaded model (members). Never raises."""
    if not _REPAIRED:
        return
    try:
        params = dict(model.named_parameters())
        n = 0
        for k, v in _REPAIRED.items():
            p = params.get(k)
            if p is not None and tuple(p.shape) == tuple(v.shape):
                p.data.copy_(v.to(device=p.device, dtype=p.dtype))
                n += 1
        log(f"re-applied {n} repaired tensors to reloaded model")
    except Exception as exc:
        log(f"reapply failed ({type(exc).__name__}) -> model stays as loaded")


# ------------------------------------------------------------------ R2: boosted updates
# ------------------------------------------------------------------ regrowth measurement
def warmup_factor(opt) -> float:
    """peak/current LR while the schedule is below its peak (LR warm-up), capped at WARM_CAP; else 1."""
    try:
        g = opt.param_groups[0]
        peak, cur = float(g.get("initial_lr", g["lr"])), float(g["lr"])
    except Exception:
        return 1.0
    if cur <= 0 or peak <= cur:
        return 1.0
    return min(WARM_CAP, peak / cur)


@torch.no_grad()
def regrowth(entries: dict) -> dict:
    """{name: rms(pruned entries) / (t/sqrt(3))}: 1.0 = the expected size of the weights pruning removed."""
    out = {}
    for n, e in entries.items():
        p, m, t = e["p"], e["mask"], float(e["t"])
        if m.device != p.device:
            m = m.to(p.device)
        v = p.data[m].float()
        out[n] = float(v.pow(2).mean().sqrt()) / (t / math.sqrt(3.0)) if v.numel() else 0.0
    return out


def _log_ratios(rr: dict, step: int, extra: str = "") -> None:
    if not rr:
        return
    v = sorted(rr.values())
    INFO.setdefault("regrowth", []).append({"step": step, "median": v[len(v) // 2], "min": v[0], "max": v[-1]})
    log(f"regrowth passo {step}: mediana {v[len(v) // 2]:.2f} (min {v[0]:.2f}, max {v[-1]:.2f}) de t/sqrt(3)"
        + (f"; {extra}" if extra else ""))


def _log_regrowth(trainer, step: int, when: str) -> None:
    try:
        _log_ratios(regrowth(trainer._rb_watch), step, when)
    except Exception as exc:
        log(f"regrowth log failed ({type(exc).__name__}: {str(exc)[:80]})")


def _park_masks(trainer) -> None:
    """After the window the masks only serve the log: move them to host memory."""
    try:
        for e in trainer._rb_watch.values():
            e["mask"] = e["mask"].to("cpu")
    except Exception:
        trainer._rb_watch = {}


class RepairBoostMixin:
    """Multiply the update of pruned entries by BOOST (fading to 1x) for the first BOOST_STEPS steps."""

    def _rb_setup(self, model):
        self._rb = {}
        if MODE != "boost":
            return
        try:
            found = detect(model)
            _summary(model, found)
            if not found:
                INFO["status"] = "clean_model"
                return
            params = dict(model.named_parameters())
            need = sum(params[k].numel() for k in found) * 3
            dev = next(model.parameters()).device
            if dev.type == "cuda":
                free, _ = torch.cuda.mem_get_info(dev)
                if free < need + (3 << 30):
                    INFO["status"] = f"skip_memory(need={need >> 20}MiB free={free >> 20}MiB)"
                    log(INFO["status"])
                    return
            self._rb = {k: {"p": params[k], "mask": params[k].data == 0, "t": t} for k, t in found.items()}
            INFO["status"] = "boost_armed"
        except Exception as exc:
            self._rb = {}
            log(f"boost setup failed ({type(exc).__name__}) -> plain training")

    def training_step(self, model, inputs, *args, **kwargs):
        if not hasattr(self, "_rb"):
            self._rb_setup(model)
            if self._rb:
                self._rb_wrap()
        return super().training_step(model, inputs, *args, **kwargs)

    def _rb_wrap(self):
        opt = self.optimizer
        inner = opt.step
        trainer = self
        base = getattr(opt, "optimizer", opt)          # AcceleratedOptimizer -> PreciseAdamW / AdamW
        trainer._rb_watch = {n: dict(e) for n, e in trainer._rb.items()}   # masks kept for the regrowth log

        def _master(p):
            # The king's PreciseAdamW keeps an fp32 master copy and writes it back into p every step;
            # the boost must act on that master or the next step would undo it.
            st = getattr(base, "state", {}).get(p) or {}
            m = st.get("master")
            if torch.is_tensor(m) and m.numel() == p.numel():
                return m.view(p.shape), st
            return None, st

        def _compact(st):
            # carry16 master (bf16 weight + int16 remainder): read/write it through the rule.
            rule = getattr(base, "rule", None)
            return rule if (st and "r16" in st and hasattr(rule, "set_master_masked")) else None

        def step(*a, **kw):
            s = int(getattr(trainer.state, "global_step", 0) or 0)
            if s in LOG_AT and getattr(trainer, "_rb_watch", None):
                _log_regrowth(trainer, s, "depois da janela")
            if not trainer._rb or s >= BOOST_STEPS:
                return inner(*a, **kw)
            k = 1.0 + (BOOST - 1.0) * (1.0 - s / float(BOOST_STEPS))
            k *= warmup_factor(base)
            try:
                old = {}
                for n, e in trainer._rb.items():
                    src, st0 = _master(e["p"])
                    rc = _compact(st0)
                    if rc is not None:
                        old[n] = rc.master(e["p"], st0)[e["mask"]].float()
                    else:
                        old[n] = (src if src is not None else e["p"].data)[e["mask"]].float()
            except Exception:
                trainer._rb = {}
                return inner(*a, **kw)
            out = inner(*a, **kw)
            try:
                with torch.no_grad():
                    rule = getattr(base, "rule", None)
                    for n, e in trainer._rb.items():
                        p, m, t = e["p"], e["mask"], e["t"]
                        mast, st = _master(p)
                        rc = _compact(st)
                        if rc is not None:
                            new = rc.master(p, st)[m].float()
                            val = (old[n] + k * (new - old[n])).clamp_(-t, t)
                            rc.set_master_masked(p, st, m, val)
                            continue
                        src = mast if mast is not None else p.data
                        new = src[m].float()
                        val = (old[n] + k * (new - old[n])).clamp_(-t, t)
                        if mast is not None:
                            mast[m] = val.to(mast.dtype)
                        p.data[m] = val.to(p.dtype)
                        if mast is None and rule is not None and st:
                            rule.resync(p, st)              # carry rules: drop this tensor's remainder
                    e0 = trainer._rb
                    if s == 0:
                        log(f"boost on: x{BOOST:g} fading to 1x over {BOOST_STEPS} steps, peak-LR step during "
                            f"warm-up (cap x{WARM_CAP:g}), stop per tensor at regrowth {TARGET:g}, {len(e0)} tensors, "
                            f"master={'compact' if _compact(_master(next(iter(e0.values()))['p'])[1]) else ('yes' if _master(next(iter(e0.values()))['p'])[0] is not None else 'no')}")
                    if (s + 1) % CHECK_EVERY == 0:
                        rr = regrowth(trainer._rb)
                        done = [n for n, r in rr.items() if r >= TARGET]
                        for n in done:
                            trainer._rb.pop(n, None)
                        _log_ratios(rr, s + 1, f"x{k:.1f}, {len(done)} tensores no alvo, {len(trainer._rb)} seguem")
            except Exception as exc:
                log(f"boost step failed ({type(exc).__name__}: {str(exc)[:120]}) -> boost off")
                trainer._rb = {}
            if (s + 1 >= BOOST_STEPS or not trainer._rb) and getattr(trainer, "_rb_open", True):
                trainer._rb_open = False
                log(f"boost window done at step {s + 1}")
                _log_regrowth(trainer, s + 1, "fim da janela")
                trainer._rb = {}
                _park_masks(trainer)
            return out
        opt.step = step


_CLASSES: dict = {}


def with_repair_boost(cls):
    if MODE != "boost":
        return cls
    if cls not in _CLASSES:
        _CLASSES[cls] = type(f"RepairBoost{cls.__name__}", (RepairBoostMixin, cls), {})
    return _CLASSES[cls]
