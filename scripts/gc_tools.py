"""Gradient-checkpointing decisions that use the GPU memory the run really has.

1. Test shape: the king tested `micro x max_length` rows at full length, but when the token
   budget is engaged no real chunk ever exceeds `budget_tokens` (rows x padded width). Testing a
   batch ~3x larger than anything training produces made checkpointing stay on with ~30GB idle.
   The test now uses the largest chunk the run can actually produce.
2. Partial checkpointing: if fully off does not fit, checkpoint only a share of the decoder
   layers (every 2nd, then 3 of 4) and keep the largest saving that fits.
3. OOM recovery: if a real training step still runs out of memory while checkpointing is
   relaxed, free memory, switch to full checkpointing for the rest of the run and redo the step.

The chosen mode is recorded so models rebuilt later (soup members) get the same layout.
"""
import gc
import math
import os
import time
from typing import Optional

import torch

SAFETY_BYTES = 2 * 1024 ** 3
SAFETY_FRAC = 0.06          # margin = max(SAFETY_BYTES, 6% of the GPU) on top of the measured reserved peak
OOM_MARKER = ".sn56_gc_oom"

MODE = {"mode": "full", "keep_every": 1, "reason": "not_decided"}


def _layers(model) -> list:
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        return []
    return [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]


def test_rows(micro: int, max_length: int, budget_tokens: Optional[int]) -> int:
    """Rows of a full-length test chunk: never more than the token budget lets a step use."""
    micro, max_length = max(1, int(micro)), max(1, int(max_length))
    if budget_tokens and int(budget_tokens) > 0:
        return max(1, min(micro, int(budget_tokens) // max_length))
    return micro


def logits_fp32_bytes(rows: int, seq_len: int, vocab: int) -> int:
    """Full fp32 logits that real training can materialise (accelerate converts model outputs
    to fp32; the logits loss path keeps them) but the synthetic probe does not."""
    return int(rows) * int(seq_len) * int(vocab) * 4


def safety_bytes(total: Optional[float] = None) -> float:
    return max(float(SAFETY_BYTES), SAFETY_FRAC * float(total or 0))


def required_bytes(peak: float, rows: int, seq_len: int, vocab: int, total: Optional[float] = None) -> float:
    return float(peak) + logits_fp32_bytes(rows, seq_len, vocab) + safety_bytes(total)


def _b3_in_build() -> bool:
    """True when this build carries the B3 batch warm-up (its steps add a mid-step clip + optimizer step)."""
    try:
        import bw_tools
        return bool(getattr(bw_tools, "ENABLED", True)) and getattr(bw_tools, "SCHEDULE", None) in ("noise", "linear", "lr")
    except Exception:
        return False


def _b3_like_step(model, batch, loss_fn, optimizer, scheduler, max_grad_norm) -> None:
    """Replay what a B3 warm-up step does: first half fwd+bwd, clip + optimizer step, second half."""
    import batch_policy
    n = int(batch["input_ids"].shape[0])
    if n < 2:
        return
    h = n // 2
    halves = [{k: (v[:h] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n else v) for k, v in batch.items()},
              {k: (v[h:] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n else v) for k, v in batch.items()}]
    batch_policy._fwd_bwd(model, halves[0], loss_fn)
    batch_policy._opt_step(model, optimizer, scheduler, max_grad_norm)
    model.zero_grad(set_to_none=True)
    batch_policy._fwd_bwd(model, halves[1], loss_fn)
    batch_policy._opt_step(model, optimizer, scheduler, max_grad_norm)


def _rowloss_mode(model) -> Optional[str]:
    m = model
    while m is not None:
        mode = getattr(m, "_sn56_rowloss_mode", None)
        if mode is not None:
            return mode
        m = getattr(m, "module", None)
    return None


def _marker(training_args) -> Optional[str]:
    d = getattr(training_args, "output_dir", None)
    return os.path.join(d, OOM_MARKER) if d else None


def checkpointed_layers(n_layers: int, keep_every: int) -> list:
    """Indices of layers that keep checkpointing. keep_every=2 -> every 2nd layer is
    checkpointed (half the activation memory saved), keep_every=4 -> 3 of 4 are checkpointed."""
    if keep_every <= 1:
        return list(range(n_layers))
    if keep_every == 2:
        return [i for i in range(n_layers) if i % 2 == 0]
    return [i for i in range(n_layers) if i % keep_every != keep_every - 1]


# ------------------------------------------------------------------ L7: selective checkpointing
# Inside each checkpointed layer, keep the outputs of the expensive ops (matmuls, attention kernels,
# convolutions) and recompute only the cheap element-wise ones in the backward pass. Recomputation runs
# the same ops on the same inputs, so values (and gradients) are unchanged; only memory/speed change.
_SAVE_PACKETS = None


def _save_packets() -> set:
    global _SAVE_PACKETS
    if _SAVE_PACKETS is None:
        pk = set()
        aten = torch.ops.aten
        for name in ("mm", "addmm", "bmm", "baddbmm", "_scaled_mm", "convolution", "_convolution",
                     "_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
                     "_scaled_dot_product_cudnn_attention", "_flash_attention_forward",
                     "_efficient_attention_forward"):
            op = getattr(aten, name, None)
            if op is not None:
                pk.add(op)
        for lib, names in (("flash_attn", ("_flash_attn_forward", "_flash_attn_varlen_forward")),):
            ns = getattr(torch.ops, lib, None)
            for name in names:
                op = getattr(ns, name, None) if ns is not None else None
                if op is not None:
                    pk.add(op)
        _SAVE_PACKETS = pk
    return _SAVE_PACKETS


def _sac_policy(ctx, func, *args, **kwargs):
    from torch.utils.checkpoint import CheckpointPolicy
    packet = getattr(func, "overloadpacket", func)
    return CheckpointPolicy.MUST_SAVE if packet in _save_packets() else CheckpointPolicy.PREFER_RECOMPUTE


def _sac_context():
    from torch.utils.checkpoint import create_selective_checkpoint_contexts
    return create_selective_checkpoint_contexts(_sac_policy)


L7_ENABLED = os.environ.get("SN56_L7", "0").strip().lower() not in ("0", "false", "no", "off")


def sac_available() -> bool:
    if not L7_ENABLED:          # L7 off in the candidate until an A/B shows it helps
        return False
    try:
        from torch.utils.checkpoint import create_selective_checkpoint_contexts, CheckpointPolicy  # noqa: F401
        return bool(_save_packets())
    except Exception:
        return False


def apply(model, mode: str, keep_every: int = 1) -> int:
    """Put `model` in the given layout. Returns the number of checkpointed layers."""
    if mode == "off":
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        return 0
    if mode == "selective":
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False, "context_fn": _sac_context})
        layers = _layers(model)
        for layer in layers:
            layer.gradient_checkpointing = True
        return len(layers)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = _layers(model)
    if mode == "partial" and layers:
        keep = set(checkpointed_layers(len(layers), keep_every))
        for i, layer in enumerate(layers):
            layer.gradient_checkpointing = i in keep
        return len(keep)
    return len(layers)


WARMUP = {"active": False, "layout": None}
WARMUP_MIN = {"layout": None}       # set by the rehearsal when the default warm-up layout did not fit
GUARD = {"on": True}                # the rehearsal turns the OOM guard off so it sees OOMs itself
_ORDER = {("off", 1): 0, ("selective", 1): 1, ("partial", 2): 2, ("partial", 4): 3, ("full", 1): 4}


def warmup_layout(n_layers: int) -> tuple:
    """Layout for B3 warm-up steps: B3's split step needs more memory than a plain step, so relaxed layouts
    (off / selective) are tightened to partial 1/2 (full if the model has too few layers). Partial and full
    are kept as they are."""
    if MODE["mode"] in ("off", "selective"):
        lay = ("partial", 2) if n_layers >= 4 else ("full", 1)
    else:
        lay = (MODE["mode"], MODE["keep_every"])
    m = WARMUP_MIN.get("layout")
    if m is not None and _ORDER.get(tuple(m), 0) > _ORDER.get(lay, 0):
        lay = tuple(m)
    return lay


def warmup_enter(model, log=print) -> None:
    """Called by B3 when its warm-up starts. Never raises."""
    try:
        if WARMUP["active"]:
            return
        lay = warmup_layout(len(_layers(model)))
        WARMUP.update(active=True, layout=lay)
        if lay != (MODE["mode"], MODE["keep_every"]):
            apply(model, *lay)
            log(f"[sn56][gc] aquecimento B3: checkpointing {lay[0]}(1/{lay[1]}) durante o aquecimento "
                f"(depois volta a {MODE['mode']}(1/{MODE['keep_every']}))")
    except Exception as exc:
        log(f"[sn56][gc] aquecimento B3: falha ao ajustar ({type(exc).__name__}); usando full")
        try:
            apply(model, "full")
        except Exception:
            pass


def warmup_exit(model, log=print) -> None:
    """Called by B3 when its warm-up ends: back to the chosen layout (MODE may have been tightened by an OOM)."""
    try:
        if not WARMUP["active"]:
            return
        WARMUP.update(active=False)
        lay = (MODE["mode"], MODE["keep_every"])
        if lay != WARMUP["layout"]:
            apply(model, *lay)
            log(f"[sn56][gc] aquecimento B3 terminado: checkpointing de volta a {lay[0]}(1/{lay[1]})")
    except Exception as exc:
        log(f"[sn56][gc] aquecimento B3: falha ao restaurar ({type(exc).__name__}); mantendo o atual")


def reapply(model) -> None:
    """Rebuilt models (soup members) get the recorded layout. Never raises."""
    try:
        if MODE["mode"] in ("partial", "selective"):
            apply(model, MODE["mode"], MODE["keep_every"])
    except Exception:
        pass


def _probe(model, layout, micro, seq_len, vocab, pad_id, loss_fn, with_position_ids,
           training_args, headroom_frac=None) -> dict:
    """Same measurement as clock_hygiene.gc_off_fits (fwd+bwd+optimizer step on a synthetic
    full-length batch, peak vs headroom budget), for a given checkpointing layout."""
    import batch_policy
    device = next(model.parameters()).device
    hr = batch_policy.headroom() if headroom_frac is None else headroom_frac
    total = torch.cuda.get_device_properties(device).total_memory
    budget = total * hr - batch_policy.trainable_bytes(model)
    apply(model, *layout)
    optimizer, scheduler, opt_name = batch_policy.build_probe_optimizer(model, training_args)
    if optimizer is None:
        return {"fits": False, "reason": f"no_probe_optimizer:{opt_name}"}
    was_training = model.training
    model.train()
    batch = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        batch = batch_policy._synthetic_batch(micro, seq_len, vocab, device, pad_id, with_position_ids)
        mgn = float(getattr(training_args, "max_grad_norm", 0.0) or 0.0)
        batch_policy._fwd_bwd(model, batch, loss_fn)
        batch_policy._opt_step(model, optimizer, scheduler, mgn)
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        batch_policy._fwd_bwd(model, batch, loss_fn)          # timed second pass (kernels warm)
        torch.cuda.synchronize(device)
        step_ms = (time.perf_counter() - t0) * 1000.0
        batch_policy._opt_step(model, optimizer, scheduler, mgn)
        b3 = _b3_in_build()
        if b3:
            model.zero_grad(set_to_none=True)
            _b3_like_step(model, batch, loss_fn, optimizer, scheduler, mgn)
        torch.cuda.synchronize(device)
        # Reserved (not only allocated) peak: what the caching allocator really holds, fragmentation included.
        peak = float(max(torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)))
        # Full fp32 logits only exist in real training when the loss reads them (logits mode).
        # The chunked hidden-state path never materialises them, and its per-chunk logits are
        # already part of the measured peak.
        hidden_mode = loss_fn is not None and _rowloss_mode(model) == "hidden"
        need = required_bytes(peak, micro, seq_len, 0 if hidden_mode else vocab, total)
        fits = need <= budget
        return {"fits": fits, "reason": "fits" if fits else "over_budget", "loss_mode": _rowloss_mode(model), "b3": b3,
                "step_ms": round(step_ms, 1),
                "peak_gb": round(peak / 1e9, 3), "need_gb": round(need / 1e9, 3),
                "budget_gb": round(budget / 1e9, 3)}
    except Exception as exc:
        oom = batch_policy._is_oom(exc)
        return {"fits": False, "reason": "oom" if oom else f"error:{type(exc).__name__}",
                "budget_gb": round(budget / 1e9, 3)}
    finally:
        model.zero_grad(set_to_none=True)
        del batch
        batch_policy.release_probe_optimizer(model, optimizer, scheduler, True)
        torch.cuda.empty_cache()
        if not was_training:
            model.eval()


@torch.no_grad()
def _grads_cpu(model) -> dict:
    return {n: p.grad.detach().float().cpu() for n, p in model.named_parameters() if p.grad is not None}


def sac_selfcheck(model, vocab: int, pad_id: int, loss_fn, with_position_ids: bool, rows: int = 2,
                  seq: int = 128) -> dict:
    """Gradients with selective checkpointing must equal gradients without checkpointing, up to the GPU's own
    run-to-run noise (measured as off vs off). Any failure -> selective is not used. Never raises."""
    import batch_policy
    out = {"ok": False}
    try:
        device = next(model.parameters()).device
        was_training = model.training
        model.train()
        batch = batch_policy._synthetic_batch(rows, seq, vocab, device, pad_id, with_position_ids)
        runs = []
        for layout in (("off", 1), ("off", 1), ("selective", 1)):
            apply(model, *layout)
            model.zero_grad(set_to_none=True)
            batch_policy._fwd_bwd(model, batch, loss_fn)
            runs.append(_grads_cpu(model))
        model.zero_grad(set_to_none=True)
        a, b, c = runs
        if not a or a.keys() != c.keys():
            out["reason"] = "grad_sets_differ"
            return out
        def rel(x, y):
            num = sum(float((x[k] - y[k]).norm()) ** 2 for k in x) ** 0.5
            den = sum(float(x[k].norm()) ** 2 for k in x) ** 0.5
            return num / max(den, 1e-30)
        noise, diff = rel(a, b), rel(a, c)
        out.update(noise=noise, diff=diff)
        out["ok"] = bool(diff <= max(2.0 * noise, 1e-6))
        out["reason"] = "match" if out["ok"] else "mismatch"
        if not was_training:
            model.eval()
    except Exception as exc:
        out["reason"] = f"error:{type(exc).__name__}:{str(exc)[:120]}"
    finally:
        try:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        except Exception:
            pass
    return out


def decide(model, training_args, *, micro: int, max_length: int, budget_tokens: Optional[int],
           vocab: int, pad_id: int, loss_fn, with_position_ids: bool, log=print) -> dict:
    """Try off, then partial (every 2nd, then 3 of 4 layers checkpointed), else full.
    Applies the winner to `model` and `training_args`. Never raises."""
    rows = test_rows(micro, max_length, budget_tokens)
    info = {"rows": rows, "seq_len": int(max_length), "budget_tokens": budget_tokens}
    mk = _marker(training_args)
    if mk and os.path.exists(mk):
        MODE.update(mode="full", keep_every=1, reason="previous_attempt_oom")
        apply(model, "full")
        training_args.gradient_checkpointing = True
        info.update(MODE)
        log(f"[sn56][gc] decisão: full (tentativa anterior teve OOM com checkpointing relaxado)")
        return info
    try:
        n_layers = len(_layers(model))
        def _run(layout):
            r = _probe(model, layout, rows, max_length, vocab, pad_id, loss_fn,
                       with_position_ids, training_args)
            log(f"[sn56][gc] teste {layout[0]}(1/{layout[1]}) em {rows}x{max_length}: "
                f"{r.get('reason')} perda={r.get('loss_mode')} b3={r.get('b3')} pico(reservado)={r.get('peak_gb')}GB necessário={r.get('need_gb')}GB "
                f"orçamento={r.get('budget_gb')}GB passo={r.get('step_ms')}ms")
            return r
        r_off = _run(("off", 1))
        if r_off.get("fits"):
            MODE.update(mode="off", keep_every=1, reason=r_off["reason"])
        else:
            cands = []
            if n_layers >= 1 and sac_available():
                chk = sac_selfcheck(model, vocab, pad_id, loss_fn, with_position_ids)
                log(f"[sn56][gc] L7 seletivo autoteste: {chk.get('reason')} diff={chk.get('diff')} ruído={chk.get('noise')}")
                if chk.get("ok"):
                    cands.append(("selective", 1))
            if n_layers >= 4:
                cands += [("partial", 2), ("partial", 4)]
            fits = []
            for layout in cands:
                r = _run(layout)
                if r.get("fits"):
                    ms = r.get("step_ms")
                    fits.append((float(ms) if ms is not None else float("inf"), layout, r))
            if fits:
                fits.sort(key=lambda x: x[0])
                ms, layout, r = fits[0]
                MODE.update(mode=layout[0], keep_every=layout[1],
                            reason=("fits" if ms == float("inf") else f"fastest_fit({ms:.0f}ms)"))
            else:
                MODE.update(mode="full", keep_every=1, reason="nothing_lighter_fits")
    except Exception as exc:
        MODE.update(mode="full", keep_every=1, reason=f"decide_error:{type(exc).__name__}")
    try:
        if MODE["mode"] == "off":
            training_args.gradient_checkpointing = False
            apply(model, "off")
        elif MODE["mode"] in ("partial", "selective"):
            training_args.gradient_checkpointing = False
            apply(model, MODE["mode"], MODE["keep_every"])
        else:
            apply(model, "full")
    except Exception as exc:
        MODE.update(mode="full", keep_every=1, reason=f"apply_error:{type(exc).__name__}")
        training_args.gradient_checkpointing = True
        apply(model, "full")
    info.update(MODE)
    log(f"[sn56][gc] decisão: {MODE['mode']} (1/{MODE['keep_every']}) motivo={MODE['reason']} "
        f"teste={rows}x{max_length}")
    return info


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    t = str(exc).lower()
    return "out of memory" in t or "cudnn_status_alloc_failed" in t


LADDER = [("off", 1), ("partial", 2), ("partial", 4), ("full", 1)]


def next_lighter(mode: str, keep_every: int, n_layers: int) -> tuple:
    """Next layout that keeps more memory free: off -> partial 1/2 -> partial 1/4 -> full.
    Selective (L7) goes to partial 1/4, which stores clearly less than it."""
    if mode == "selective":
        return ("partial", 4) if n_layers >= 4 else ("full", 1)
    try:
        i = LADDER.index((mode, int(keep_every)))
    except ValueError:
        return ("full", 1)
    for cand in LADDER[i + 1:]:
        if cand[0] == "partial" and n_layers < 4:
            continue
        return cand
    return ("full", 1)


def _mem_note() -> str:
    try:
        if torch.cuda.is_available():
            return (f"alocado={torch.cuda.memory_allocated() / 1e9:.1f}GB reservado={torch.cuda.memory_reserved() / 1e9:.1f}GB "
                    f"pico={torch.cuda.max_memory_allocated() / 1e9:.1f}GB")
    except Exception:
        pass
    return ""


class GcOomGuardMixin:
    """If a training step runs out of memory while checkpointing is relaxed (off/partial), move this
    model one level towards full checkpointing and redo the step; repeat until full. Logs every event."""

    def training_step(self, model, inputs, *args, **kwargs):
        for _ in range(len(LADDER)):
            prev, msg = None, ""
            try:
                return super().training_step(model, inputs, *args, **kwargs)
            except Exception as exc:
                if MODE["mode"] == "full" or not _is_oom(exc) or not GUARD["on"]:
                    raise
                prev, msg = dict(MODE), str(exc).splitlines()[0][:200]
            # Outside the except block: the failed step's traceback (and the activations it pins)
            # is released only once we have left it.
            m = model
            while hasattr(m, "module"):
                m = m.module
            m.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            nxt = next_lighter(prev["mode"], prev["keep_every"], len(_layers(m)))
            MODE.update(mode=nxt[0], keep_every=nxt[1], reason="oom_recovered")
            mk = _marker(self.args)
            if mk:
                try:
                    os.makedirs(os.path.dirname(mk), exist_ok=True)
                    open(mk, "w").write(prev["mode"])
                except Exception:
                    pass
            apply(m, nxt[0], nxt[1])
            # Same convention as decide(): the args flag means "full"; partial is applied per layer.
            self.args.gradient_checkpointing = nxt[0] == "full"
            print(f"[sn56][gc] OOM com checkpointing {prev['mode']}(1/{prev['keep_every']}) [{msg}] {_mem_note()}; "
                  f"agora {nxt[0]}(1/{nxt[1]}) e passo refeito", flush=True)
        return super().training_step(model, inputs, *args, **kwargs)


_CLASSES: dict = {}


def with_gc_oom_guard(cls):
    if cls not in _CLASSES:
        _CLASSES[cls] = type(f"GcGuard{cls.__name__}", (GcOomGuardMixin, cls), {})
    return _CLASSES[cls]
