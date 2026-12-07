"""Cautious AdamW update (Liang et al. 2024, "Cautious Optimizers: Improving Training with One Line of Code").

Plain AdamW moves every weight by m_hat / (sqrt(v_hat) + eps). The cautious rule keeps that move only where it points
the same way as the current gradient (new first moment * gradient > 0) and drops it elsewhere. The kept moves are
scaled by numel / (kept + 1) per tensor, so the update keeps its overall size. The moments, the bias correction and the
decoupled weight decay are AdamW's.

Used by precise_update's fp32-master rule (single GPU: LR search, main run, members, dev pass) when SN56_CAUTIOUS is on.
Off (the default) leaves the fused torch AdamW call untouched. The carry8 rule (probe) and multi-GPU runs (stock
optimizer) never use it.

On CUDA with triton each tensor takes two passes: a count pass (kept coordinates, from the new first moment computed
on the fly) and one fused update pass that writes m, v and the fp32 master. Bias corrections come from the step tensor
inside the kernel, so the step needs no host sync. The eager torch path (CPU, no triton, SN56_CAUTIOUS_KERNEL=0) is
the reference the kernel is tested against.

Switches: SN56_CAUTIOUS (release default "0"), SN56_CAUTIOUS_KERNEL (default "1"),
SN56_CAUTIOUS_STATS=<path> (write the kept fraction per phase every STATS_EVERY optimizer steps; unset = no writes).
"""
import json
import math
import os
import time
from typing import Optional

import torch

import release_defaults

ENV = "SN56_CAUTIOUS"
ENV_KERNEL = "SN56_CAUTIOUS_KERNEL"
ENV_STATS = "SN56_CAUTIOUS_STATS"
STATS_EVERY = 50
COUNT_BLOCK = 4096
UPDATE_BLOCK = 1024
_FALSY = ("0", "false", "no", "off", "")

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = tl = None
    HAS_TRITON = False


def enabled() -> bool:
    return release_defaults.raw(ENV).strip().lower() not in _FALSY


def kernel_wanted() -> bool:
    return os.environ.get(ENV_KERNEL, "1").strip().lower() not in _FALSY


if HAS_TRITON:
    @triton.jit
    def _neg_expm1(x):
        """1 - exp(x) for x <= 0, accurate near 0 (the bias corrections 1 - beta^step of the first steps)."""
        small = x * (1.0 + x * (0.5 + x * (0.16666666666666666 + x * 0.041666666666666664)))
        return -tl.where(tl.abs(x) < 0.01, small, tl.exp(x) - 1.0)

    @triton.jit(do_not_specialize=["n"])
    def _count_kernel(g_ptr, m_ptr, cnt_ptr, n, b1, omb1, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < n
        g = tl.load(g_ptr + offs, mask=ok, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=ok, other=0.0)
        m_new = b1 * m + omb1 * g
        keep = ((m_new * g) > 0.0) & ok
        tl.atomic_add(cnt_ptr, tl.sum(keep.to(tl.int32), axis=0))

    @triton.jit(do_not_specialize=["n"])
    def _update_kernel(p_ptr, g_ptr, m_ptr, v_ptr, cnt_ptr, step_ptr, n, nf, lr, b1, omb1, log_b1, b2, omb2,
                       log_b2, eps, wd, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < n
        step = tl.load(step_ptr)
        kept = tl.load(cnt_ptr).to(tl.float32)
        scale = nf / (kept + 1.0)
        bc1 = _neg_expm1(step * log_b1)
        bc2 = _neg_expm1(step * log_b2)
        g = tl.load(g_ptr + offs, mask=ok, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=ok, other=0.0)
        v = tl.load(v_ptr + offs, mask=ok, other=0.0)
        p = tl.load(p_ptr + offs, mask=ok, other=0.0)
        m_new = b1 * m + omb1 * g
        v_new = b2 * v + omb2 * g * g
        denom = tl.sqrt(v_new) / tl.sqrt(bc2) + eps
        upd = tl.where((m_new * g) > 0.0, m_new / denom, 0.0) * scale
        p = p * (1.0 - lr * wd) - (lr / bc1) * upd
        tl.store(m_ptr + offs, m_new, mask=ok)
        tl.store(v_ptr + offs, v_new, mask=ok)
        tl.store(p_ptr + offs, p, mask=ok)


@torch.no_grad()
def reference_one(p, g, m, v, step_t, *, lr, b1, b2, eps, wd) -> torch.Tensor:
    """Eager cautious AdamW on one tensor (step_t already incremented). Returns the kept count (0-dim)."""
    step = float(step_t)
    bc1 = 1.0 - b1 ** step
    bc2 = 1.0 - b2 ** step
    g = g.to(torch.float32)
    m.mul_(b1).add_(g, alpha=1.0 - b1)
    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
    keep = (m * g) > 0
    kept = keep.sum()
    scale = float(keep.numel()) / (kept.to(torch.float32) + 1.0)
    if wd:
        p.mul_(1.0 - lr * wd)
    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
    upd = torch.where(keep, m / denom, torch.zeros_like(m)) * scale
    p.add_(upd, alpha=-lr / bc1)
    return kept


def _triton_one(p, g, m, v, step_t, cnt, *, lr, b1, b2, eps, wd) -> None:
    n = p.numel()
    # 1 - beta and log(beta) in double on the host: (1 - beta) formed in fp32 is off by ~1e-5 relative for 0.999
    omb1, omb2 = 1.0 - float(b1), 1.0 - float(b2)
    _count_kernel[(triton.cdiv(n, COUNT_BLOCK),)](g, m, cnt, n, float(b1), omb1, BLOCK=COUNT_BLOCK, num_warps=8)
    _update_kernel[(triton.cdiv(n, UPDATE_BLOCK),)](p, g, m, v, cnt, step_t, n, float(n), float(lr), float(b1), omb1,
                                                    math.log(b1), float(b2), omb2, math.log(b2), float(eps),
                                                    float(wd), BLOCK=UPDATE_BLOCK, num_warps=4)


def _kernel_ok(*ts) -> bool:
    return all(t.is_cuda and t.is_contiguous() and t.dtype == torch.float32 for t in ts)


@torch.no_grad()
def step(params: list, grads: list, exp_avgs: list, exp_avg_sqs: list, steps: list, *, lr: float, b1: float,
         b2: float, eps: float, wd: float) -> None:
    """Cautious AdamW over a list of fp32 tensors, in place (same arguments as the fused torch call it replaces)."""
    if not params:
        return
    torch._foreach_add_(steps, 1.0)
    dev = params[0].device
    use_kernel = HAS_TRITON and kernel_wanted() and dev.type == "cuda"
    cnt = torch.zeros(len(params), dtype=torch.int32 if use_kernel else torch.int64, device=dev)
    n_total = 0
    for i, (p, g, m, v, st) in enumerate(zip(params, grads, exp_avgs, exp_avg_sqs, steps)):
        n = p.numel()
        if n == 0:
            continue
        n_total += n
        g = g.contiguous()
        if use_kernel and _kernel_ok(p, g, m, v) and st.is_cuda and st.dtype == torch.float32:
            _triton_one(p, g, m, v, st, cnt[i:i + 1], lr=lr, b1=b1, b2=b2, eps=eps, wd=wd)
        else:
            cnt[i] = reference_one(p, g, m, v, st, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd)
    STATS.add(cnt, n_total, "triton" if use_kernel else "torch")


class _Stats:
    """Kept fraction per optimizer phase, on device; read back (one sync) only when a stats file is written."""

    def __init__(self):
        self.kept: dict = {}
        self.n: dict = {}
        self.steps: dict = {}
        self.kernel = ""
        self._pending = None
        self._last_phase: Optional[str] = None
        self._since_write = 0

    def add(self, cnt: torch.Tensor, n: int, kernel: str) -> None:
        s = cnt.sum().to(torch.float64)
        if self._pending is None:
            self._pending = [s, int(n)]
        else:
            self._pending[0] = self._pending[0] + s
            self._pending[1] += int(n)
        self.kernel = kernel

    def end_step(self, phase: str) -> None:
        if self._pending is None:
            return
        s, n = self._pending
        self._pending = None
        self.kept[phase] = s if phase not in self.kept else self.kept[phase] + s
        self.n[phase] = self.n.get(phase, 0) + n
        self.steps[phase] = self.steps.get(phase, 0) + 1
        self._since_write += 1
        changed = self._last_phase is not None and phase != self._last_phase
        self._last_phase = phase
        if self._since_write >= STATS_EVERY or changed or self.steps[phase] == 1:
            self.write()

    def summary(self) -> dict:
        return {ph: {"steps": self.steps[ph],
                     "kept_frac": (float(self.kept[ph]) / self.n[ph]) if self.n.get(ph) else None}
                for ph in self.steps}

    def write(self) -> None:
        self._since_write = 0
        path = os.environ.get(ENV_STATS, "").strip()
        if not path:
            return
        try:
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"kernel": self.kernel, "phases": self.summary(), "time": time.time()}, f)
            os.replace(tmp, path)
        except OSError:
            pass


STATS = _Stats()
