"""Memory rehearsal before training: catch an OOM before it can happen, without changing training.

On the a0 trainer's first training step, before the real one:
  1. save the trainable weights (CPU) and the RNG state;
  2. run REAL optimizer steps through the full trainer stack (B3 split, R2 boost, OOM guard, token budget,
     row-weighted loss, PreciseAdamW) on the worst batch the data can produce (its longest rows):
       - a B3 warm-up step (if B3 is armed) with the warm-up layout,
       - a steady-state step with L5's chosen layout,
       - one no-grad evaluation forward;
  3. measure the reserved-memory peak of each; if it is above LIMIT_FRAC of the GPU (or it OOMs), tighten that
     phase's checkpointing one level (off -> partial 1/2 -> partial 1/4 -> full) and rehearse it again;
  4. restore the weights and RNG, reset the optimizer to fresh state and every counter the steps touched.
Training then starts from exactly the state it would have had. Never raises; on any internal error it
restores and continues with the current layouts.
"""
import gc
import time
from typing import Optional

import torch

LIMIT_FRAC = 0.92          # rehearsed reserved peak must stay below 92% of the GPU (~6.4 GB margin on 80 GB)
MAX_SECS = 180.0
MAX_TRIES = 4
INFO: dict = {"done": False}


def _log(msg: str) -> None:
    print(f"[sn56][ensaio] {msg}", flush=True)


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    t = str(exc).lower()
    return "out of memory" in t or "cudnn_status_alloc_failed" in t


def _unwrap(model):
    while hasattr(model, "module"):
        model = model.module
    return model


def worst_rows(trainer, n: int) -> list:
    """Indices of the n longest training rows (padded width drives activation memory)."""
    ds = trainer.train_dataset
    lengths = getattr(ds, "lengths", None)
    try:
        if lengths is not None and len(lengths) == len(ds):
            order = sorted(range(len(lengths)), key=lambda i: -int(lengths[i]))
            return order[:n]
    except Exception:
        pass
    return list(range(min(n, len(ds))))


def _reset_optimizer(opt_wrapped) -> None:
    import precise_update
    opt = precise_update.unwrap(opt_wrapped)
    if opt is not None:
        rule = opt.rule
        if hasattr(rule, "_tid"):
            rule._tid = 0
        if hasattr(rule, "n_fp32_params"):
            rule.n_fp32_params = 0
        for group in opt.param_groups:
            for p in group["params"]:
                st = opt.state[p]
                st.clear()
                rule.init_state(p, st)
        opt.n_steps = 0
        opt.dirty = True
        return
    inner = getattr(opt_wrapped, "optimizer", opt_wrapped)
    inner.state.clear()            # torch optimizers build fresh state lazily


class RehearsalMixin:
    """Outermost trainer mixin. Only a trainer with `_rh_on = True` rehearses, once per process."""

    def training_step(self, model, inputs, *args, **kwargs):
        if getattr(self, "_rh_on", False) and not INFO["done"]:
            INFO["done"] = True
            try:
                self._rh_run(model)
            except Exception as exc:          # never let the rehearsal stop training
                _log(f"falhou ({type(exc).__name__}: {str(exc)[:160]}); seguindo com os layouts atuais")
        return super().training_step(model, inputs, *args, **kwargs)

    # ------------------------------------------------------------------ helpers
    def _rh_batch(self, rows: list) -> dict:
        ds = self.train_dataset
        return self.data_collator([ds[i] for i in rows])

    def _rh_window(self, model, batch: dict) -> None:
        """One optimizer step's worth of real work: accum micro-steps + clip + optimizer step."""
        n_items = batch["labels"][..., 1:].ne(-100).sum()
        accum = max(1, int(self.args.gradient_accumulation_steps))
        self._bw_calls = 0
        for _ in range(accum):
            super().training_step(model, batch, n_items)
        gn = float(getattr(self.args, "max_grad_norm", 0.0) or 0.0)
        if gn > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gn)
        # The real optimizer (accelerate's wrapper skips steps outside its sync points).
        inner = getattr(self.optimizer, "optimizer", self.optimizer)
        inner.step()
        inner.zero_grad(set_to_none=True)

    def _rh_eval(self, model, batch: dict) -> None:
        was = model.training
        model.eval()
        try:
            with torch.no_grad():
                b = self._prepare_inputs(dict(batch))
                model(**b)
        finally:
            model.train(was)

    def _rh_measure(self, fn, model) -> tuple:
        dev = next(model.parameters()).device
        torch.cuda.synchronize(dev)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        err = None
        try:
            fn()
            torch.cuda.synchronize(dev)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            err = str(exc).splitlines()[0][:160]
        peak = float(max(torch.cuda.max_memory_reserved(dev), torch.cuda.max_memory_allocated(dev)))
        if err is not None:
            self.optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
        return peak, err

    # ------------------------------------------------------------------ main
    def _rh_run(self, model) -> None:
        import gc_tools
        try:
            import bw_tools
        except Exception:
            bw_tools = None
        if not torch.cuda.is_available():
            return
        t0 = time.time()
        base = _unwrap(model)
        dev = next(base.parameters()).device
        total = float(torch.cuda.get_device_properties(dev).total_memory)
        limit = LIMIT_FRAC * total
        n_layers = len(gc_tools._layers(base))
        micro = int(self.args.per_device_train_batch_size)
        batch = self._rh_batch(worst_rows(self, micro))
        width = int(batch["input_ids"].shape[-1])

        # ---- save everything the rehearsal steps can touch
        weights = {n: p.detach().to("cpu", copy=True) for n, p in base.named_parameters() if p.requires_grad}
        rng_cpu = torch.get_rng_state()
        rng_cuda = torch.cuda.get_rng_state_all()
        plan_saved = dict(bw_tools.PLAN) if bw_tools is not None else None
        attrs = {k: getattr(self, k) for k in ("_bw_calls", "_bw_decided_step", "_bw_split_now", "_bw_gc_in",
                                               "_bw_window") if hasattr(self, k)}
        rw = getattr(self, "_rw_window", None)
        rw_rem = getattr(rw, "remaining", None) if rw is not None else None
        gc_tools.GUARD["on"] = False
        report = {"rows": micro, "width": width, "limit_gb": round(limit / 1e9, 1)}
        try:
            warm_armed = bool(bw_tools is not None and bw_tools.PLAN.get("active") and getattr(self, "_bw_on", False))
            phases = (["warmup"] if warm_armed else []) + ["steady", "eval"]
            for phase in phases:
                for attempt in range(MAX_TRIES):
                    if time.time() - t0 > MAX_SECS:
                        _log(f"tempo esgotado ({MAX_SECS:.0f}s); fase {phase} não ensaiada")
                        break
                    if phase == "warmup":
                        gc_tools.WARMUP.update(active=False, layout=None)
                        self._bw_gc_in = False
                        bw_tools.PLAN.update(plan_saved)
                        fn = (lambda: self._rh_window(model, batch))
                    elif phase == "steady":
                        if bw_tools is not None:
                            bw_tools.PLAN["active"] = False      # plain step; B3's mixin restores L5's layout
                        fn = (lambda: self._rh_window(model, batch))
                    else:
                        fn = (lambda: self._rh_eval(model, batch))
                    peak, err = self._rh_measure(fn, model)
                    lay = (gc_tools.WARMUP.get("layout") if phase == "warmup" else
                           (gc_tools.MODE["mode"], gc_tools.MODE["keep_every"]))
                    ok = err is None and peak <= limit
                    _log(f"{phase}: layout {lay} pico(reservado)={peak / 1e9:.1f}GB limite={limit / 1e9:.1f}GB "
                         f"{'ok' if ok else ('OOM: ' + err if err else 'acima do limite')} em {micro}x{width}")
                    report[phase] = {"layout": lay, "peak_gb": round(peak / 1e9, 1), "ok": ok}
                    if ok:
                        break
                    if phase == "warmup":
                        cur = gc_tools.WARMUP.get("layout") or gc_tools.warmup_layout(n_layers)
                        nxt = gc_tools.next_lighter(cur[0], cur[1], n_layers)
                        gc_tools.WARMUP_MIN.update(layout=nxt)
                        _log(f"warmup: apertando para {nxt}")
                    elif phase == "steady":
                        nxt = gc_tools.next_lighter(gc_tools.MODE["mode"], gc_tools.MODE["keep_every"], n_layers)
                        gc_tools.MODE.update(mode=nxt[0], keep_every=nxt[1], reason="rehearsal")
                        gc_tools.apply(base, *nxt)
                        self.args.gradient_checkpointing = nxt[0] == "full"
                        _log(f"steady: apertando para {nxt}")
                    else:
                        break                      # eval has no checkpointing knob; reported only
                    if (phase == "warmup" and gc_tools.WARMUP_MIN["layout"] == ("full", 1) and attempt > 0) or \
                            (phase == "steady" and gc_tools.MODE["mode"] == "full" and attempt > 0):
                        break
        finally:
            # ---- restore: training starts exactly as without the rehearsal
            with torch.no_grad():
                for n, p in base.named_parameters():
                    if n in weights:
                        p.data.copy_(weights[n].to(p.device, non_blocking=False))
            del weights
            try:
                self.optimizer.zero_grad(set_to_none=True)
            except Exception:
                pass
            _reset_optimizer(self.optimizer)
            torch.set_rng_state(rng_cpu)
            torch.cuda.set_rng_state_all(rng_cuda)
            if bw_tools is not None and plan_saved is not None:
                bw_tools.PLAN.clear()
                bw_tools.PLAN.update(plan_saved)
            for k in ("_bw_calls", "_bw_decided_step", "_bw_split_now", "_bw_gc_in", "_bw_window"):
                if k in attrs:
                    setattr(self, k, attrs[k])
                elif hasattr(self, k):
                    delattr(self, k)
            if rw is not None and rw_rem is not None:
                self._rw_window = rw
                rw.remaining = rw_rem
            gc_tools.GUARD["on"] = True
            gc_tools.WARMUP.update(active=False, layout=None)
            gc_tools.apply(base, gc_tools.MODE["mode"], gc_tools.MODE["keep_every"])
            try:
                import precise_update
                precise_update.weights_changed()
            except Exception:
                pass
            gc.collect()
            torch.cuda.empty_cache()
        report["secs"] = round(time.time() - t0, 1)
        INFO.update(report)
        _log(f"concluído em {report['secs']}s; layout final steady={gc_tools.MODE['mode']}(1/{gc_tools.MODE['keep_every']})"
             f" warmup={gc_tools.WARMUP_MIN.get('layout') or 'padrão'}")


_CLASSES: dict = {}


def with_rehearsal(cls):
    if cls not in _CLASSES:
        _CLASSES[cls] = type(f"Rehearsal{cls.__name__}", (RehearsalMixin, cls), {})
    return _CLASSES[cls]
